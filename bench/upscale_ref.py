#!/usr/bin/env python3
"""Reference RealESRGAN x2 upscale stage (the exact bench_enhance.py semantics).

Loads raw f32 BHWC frames, runs spandrel + torch with per_batch, and reports
wall time, host RSS, torch allocator peaks, and whole-GPU NVML used-memory peak.
"""

import argparse
import ctypes
import json
import os
import threading
import time

import numpy as np
import torch


class NvmlSampler:
    class Memory(ctypes.Structure):
        _fields_ = [("total", ctypes.c_uint64),
                    ("free", ctypes.c_uint64),
                    ("used", ctypes.c_uint64)]

    def __init__(self, index):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self.lib.nvmlInit_v2.restype = ctypes.c_int
        self.lib.nvmlShutdown.restype = ctypes.c_int
        self.lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        self.lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [
            ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        self.lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        self.lib.nvmlDeviceGetMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(self.Memory)]

        if self.lib.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit_v2 failed")
        self.device = ctypes.c_void_p()
        if self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.device)) != 0:
            self.lib.nvmlShutdown()
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({index}) failed")
        self.baseline = self.read()
        self.peak = self.baseline
        self.stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def read(self):
        mem = self.Memory()
        if self.lib.nvmlDeviceGetMemoryInfo(self.device, ctypes.byref(mem)) != 0:
            return 0
        return mem.used

    def _loop(self):
        while not self.stop:
            self.peak = max(self.peak, self.read())
            time.sleep(0.01)

    def finish(self):
        self.stop = True
        self.thread.join()
        self.peak = max(self.peak, self.read())
        self.lib.nvmlShutdown()
        mb = 1024 * 1024
        return self.baseline / mb, self.peak / mb, (self.peak - self.baseline) / mb


def mb(n):
    return round(n / (1024 * 1024), 1)


def rss_mb():
    rss = hwm = 0.0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) / 1024
    return round(rss, 1), round(hwm, 1)


def reset_peak_rss():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def load_upscale_model(path, device, dtype):
    from spandrel import ModelLoader

    state = torch.load(path, map_location="cpu", weights_only=True)
    if any(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    desc = ModelLoader().load_from_state_dict(state).eval()
    model = desc.model.to(device=device, dtype=dtype).eval()
    return model, desc.scale, desc.architecture.name


@torch.inference_mode()
def upscale(frames, model, device, per_batch, dtype):
    in_img = frames.movedim(-1, -3).to(dtype)
    outs = []
    for start in range(0, in_img.shape[0], per_batch):
        sub = model(in_img[start:start + per_batch].to(device))
        outs.append(sub.float().cpu())
    return torch.cat(outs, dim=0).permute(0, 2, 3, 1).contiguous()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-f32", required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--model", default="/opt/comfyui/models/upscale_models/RealESRGAN_x2plus.pth")
    ap.add_argument("--per-batch", type=int, default=1)
    ap.add_argument("--precision", choices=["float16", "float32", "bfloat16"], default="float16")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--nvml-index", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--dump-f32", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--cudnn-benchmark", action="store_true")
    ap.add_argument("--warmup", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda", args.gpu)
    dtype = {"float16": torch.float16, "float32": torch.float32,
             "bfloat16": torch.bfloat16}[args.precision]

    t0 = time.perf_counter()
    model, scale, arch = load_upscale_model(args.model, device, dtype)
    load_seconds = time.perf_counter() - t0
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True

    data = np.memmap(args.input_f32, dtype="<f4", mode="r",
                     shape=(args.frames, args.height, args.width, 3))
    frames = torch.from_numpy(np.array(data))
    baseline = rss_mb()[0]
    if args.warmup:
        dummy = torch.zeros((1, 3, args.height, args.width), device=device, dtype=dtype)
        with torch.inference_mode():
            model(dummy)
        torch.cuda.synchronize()

    runs = []
    for i in range(1, args.repeat + 1):
        sampler = NvmlSampler(args.nvml_index)
        reset_peak_rss()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = upscale(frames, model, device, args.per_batch, dtype)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        rss_after, rss_peak = rss_mb()
        gpu_baseline, gpu_peak, gpu_delta = sampler.finish()
        alloc = mb(torch.cuda.max_memory_allocated())
        reserved = mb(torch.cuda.max_memory_reserved())
        if i == 1 and args.dump_f32:
            os.makedirs(os.path.dirname(os.path.abspath(args.dump_f32)), exist_ok=True)
            out.numpy().astype(np.float32).tofile(args.dump_f32)
        row = dict(run=i, seconds=round(seconds, 6), frames=args.frames,
                   values=int(out.numel()), rss_after_mb=rss_after,
                   rss_peak_mb=rss_peak, baseline_delta_mb=round(rss_peak - baseline, 1),
                   gpu_peak_alloc_mb=alloc, gpu_peak_reserved_mb=reserved,
                   gpu_nvml_baseline_mb=round(gpu_baseline, 1),
                   gpu_nvml_peak_mb=round(gpu_peak, 1),
                   gpu_nvml_delta_mb=round(gpu_delta, 1))
        runs.append(row)
        print(f"run {i}: {seconds:.4f}s {args.frames} frames rss={rss_peak:.1f} MB "
              f"gpu_alloc={alloc:.1f} MB gpu_peak={gpu_peak:.1f} MB delta={gpu_delta:.1f} MB")
        del out

    seconds = sorted(r["seconds"] for r in runs)
    report = dict(
        implementation="python-torch",
        label=args.label,
        input=dict(path=args.input_f32, width=args.width, height=args.height,
                   frames=args.frames),
        model=dict(path=args.model, arch=arch, scale=scale,
                   precision=args.precision, per_batch=args.per_batch),
        output=dict(width=args.width * scale, height=args.height * scale),
        model_load_seconds=round(load_seconds, 6),
        baseline_rss_mb=baseline,
        runs=runs,
        median_seconds=round(np.median(seconds), 6),
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()

