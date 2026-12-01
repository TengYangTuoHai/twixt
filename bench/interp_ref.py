#!/usr/bin/env python3
"""Reference RIFE v4.26 interpolation stage (bench_enhance.interpolate)."""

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


def load_interp_model(path, device, dtype):
    from comfy_extras.frame_interpolation_models.ifnet import IFNet, detect_rife_config
    from comfy_extras.frame_interpolation_models.film_net import FILMNet
    from safetensors.torch import load_file

    if path.endswith(".safetensors"):
        sd = load_file(path)
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    if "extract.extract_sublevels.convs.0.0.conv.weight" in sd:
        model = FILMNet()
        model.load_state_dict(sd)
        return model.eval().to(device=device, dtype=dtype), "FILM"

    sd = {k.removeprefix("module.").removeprefix("flownet."): v for k, v in sd.items()}
    key_map = {}
    for k in sd:
        for i in range(5):
            if k.startswith(f"block{i}."):
                key_map[k] = f"blocks.{i}.{k[len(f'block{i}.'):]}"
    if key_map:
        sd = {key_map.get(k, k): v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith(("teacher.", "caltime."))}
    head_ch, channels = detect_rife_config(sd)
    model = IFNet(head_ch=head_ch, channels=channels)
    model.load_state_dict(sd)
    return model.eval().to(device=device, dtype=dtype), "RIFE"


class ScriptedRife:
    """Adapter exposing the eager IFNet cache API around a TorchScript module."""

    pad_align = 64

    def __init__(self, path, device):
        self.module = torch.jit.load(path, map_location=device).eval()

    def extract_features(self, img):
        return self.module.extract_features(img)

    def __call__(self, img0, img1, timestep, cache):
        b = img0.shape[0]
        return self.module(
            img0, img1, timestep,
            cache["img0"].expand(b, -1, -1, -1),
            cache["img1"].expand(b, -1, -1, -1),
        )


@torch.inference_mode()
def interpolate(images, model, multiplier, device, dtype, out_dtype=torch.float32,
                out_device=torch.device("cpu"), batch=None):
    from comfy.ldm.common_dit import pad_to_patch_size

    num_frames = images.shape[0]
    if num_frames < 2 or multiplier < 2:
        return images
    align = getattr(model, "pad_align", 1)
    H, W = images.shape[1], images.shape[2]

    def prepare_frame(idx):
        frame = images[idx:idx + 1].movedim(-1, 1).to(dtype=dtype, device=device)
        if align > 1:
            frame = pad_to_patch_size(frame, (align, align), padding_mode="reflect")
        return frame

    total_pairs = num_frames - 1
    num_interp = multiplier - 1
    t_values = [t / multiplier for t in range(1, multiplier)]
    total_out = total_pairs * multiplier + 1
    result = torch.empty((total_out, 3, H, W), dtype=out_dtype, device=out_device)
    result[0] = images[0].movedim(-1, 0).to(out_dtype)
    out_idx = 1

    sample = prepare_frame(0)
    ts = torch.tensor(t_values, device=device, dtype=dtype).reshape(num_interp, 1, 1, 1)
    ts = ts.expand(-1, 1, sample.shape[2], sample.shape[3])
    del sample

    batch = num_interp if batch is None else max(1, min(batch, num_interp))
    feat_cache = {}
    prev = None
    for i in range(total_pairs):
        img0 = prev if prev is not None else prepare_frame(i)
        img1 = prepare_frame(i + 1)
        prev = img1
        feat_cache["img0"] = feat_cache.pop("next") if "next" in feat_cache else model.extract_features(img0)
        feat_cache["img1"] = model.extract_features(img1)
        feat_cache["next"] = feat_cache["img1"]

        j = 0
        while j < num_interp:
            b = min(batch, num_interp - j)
            mids = model(img0.expand(b, -1, -1, -1), img1.expand(b, -1, -1, -1),
                         timestep=ts[j:j + b], cache=feat_cache)
            result[out_idx:out_idx + b] = mids[:, :, :H, :W].to(out_dtype)
            out_idx += b
            j += b
        result[out_idx] = images[i + 1].movedim(-1, 0).to(out_dtype)
        out_idx += 1

    return result.movedim(1, -1).clamp_(0.0, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-f32", required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--multiplier", type=int, default=2)
    ap.add_argument("--batch", type=int, default=0,
                    help="timesteps per forward; defaults to multiplier-1")
    ap.add_argument("--model", default="/opt/comfyui/models/frame_interpolation/rife_v4.26.safetensors")
    ap.add_argument("--script", default="",
                    help="TorchScript module exported by export_rife_script.py")
    ap.add_argument("--precision", choices=["float16", "float32"], default="float16")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--nvml-index", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--cudnn-benchmark", action="store_true")
    ap.add_argument("--dump-f32", default="")
    ap.add_argument("--dump-run", type=int, default=1)
    ap.add_argument("--json", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--no-texpr-fuser", action="store_true")
    ap.add_argument("--no-texpr-reductions", action="store_true")
    args = ap.parse_args()
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    if args.no_texpr_fuser:
        torch._C._jit_set_texpr_fuser_enabled(False)
    if args.no_texpr_reductions:
        torch._C._jit_set_texpr_reductions_enabled(False)

    device = torch.device("cuda", args.gpu)
    dtype = torch.float16 if args.precision == "float16" else torch.float32
    t0 = time.perf_counter()
    if args.script:
        model, kind = ScriptedRife(args.script, device), "RIFE-scripted"
    else:
        model, kind = load_interp_model(args.model, device, dtype)
    load_seconds = time.perf_counter() - t0

    data = np.memmap(args.input_f32, dtype="<f4", mode="r",
                     shape=(args.frames, args.height, args.width, 3))
    frames = torch.from_numpy(np.array(data))
    baseline = rss_mb()[0]
    total_out = (args.frames - 1) * args.multiplier + 1
    if args.warmup:
        warm = interpolate(frames, model, args.multiplier, device, dtype,
                           batch=args.batch or None)
        del warm
        torch.cuda.synchronize()
    runs = []
    for i in range(1, args.repeat + 1):
        sampler = NvmlSampler(args.nvml_index)
        reset_peak_rss()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = interpolate(frames, model, args.multiplier, device, dtype,
                          batch=args.batch or None)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        rss_after, rss_peak = rss_mb()
        gpu_baseline, gpu_peak, gpu_delta = sampler.finish()
        if i == args.dump_run and args.dump_f32:
            os.makedirs(os.path.dirname(os.path.abspath(args.dump_f32)), exist_ok=True)
            out.numpy().astype(np.float32).tofile(args.dump_f32)
        runs.append(dict(run=i, seconds=round(seconds, 6), frames=total_out,
                         values=int(out.numel()), rss_after_mb=rss_after,
                         rss_peak_mb=rss_peak,
                         gpu_peak_alloc_mb=mb(torch.cuda.max_memory_allocated()),
                         gpu_peak_reserved_mb=mb(torch.cuda.max_memory_reserved()),
                         gpu_nvml_baseline_mb=round(gpu_baseline, 1),
                         gpu_nvml_peak_mb=round(gpu_peak, 1),
                         gpu_nvml_delta_mb=round(gpu_delta, 1)))
        print(f"run {i}: {seconds:.4f}s {total_out} frames rss={rss_peak:.1f} MB "
              f"gpu_peak={gpu_peak:.1f} MB delta={gpu_delta:.1f} MB")
        del out

    seconds = sorted(r["seconds"] for r in runs)
    report = dict(
        implementation="python-torch-rife-script" if args.script else "python-torch-rife",
        label=args.label,
        input=dict(path=args.input_f32, width=args.width, height=args.height,
                   frames=args.frames),
        model=dict(path=args.script or args.model, kind=kind, multiplier=args.multiplier,
                   precision=args.precision,
                   batch=args.batch or args.multiplier - 1),
        output=dict(frames=total_out, width=args.width, height=args.height),
        model_load_seconds=round(load_seconds, 6),
        baseline_rss_mb=baseline,
        runs=runs,
        median_seconds=round(float(np.median(seconds)), 6),
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()

