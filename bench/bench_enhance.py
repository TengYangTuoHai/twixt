#!/usr/bin/env python3
"""Standalone benchmark for the bl-video-enhance pipeline (RealESRGAN x2 + RIFE + H.264).

Reproduces custom_nodes/bl-video-enhance/nodes.py stage by stage, without the
ComfyUI graph executor, so a single process can be timed and its memory
measured. Every stage copies the semantics of the node it replaces:

  source ──▶ decode (PyAV → IMAGE float32 BHWC CPU)                 VHS / comfy VideoFromFile
         ──▶ RealESRGAN x2, per_batch, fp16, to CPU                 ImageUpscaleWithModelBatched (KJNodes)
         ──▶ PIL Lanczos to (W,H)                                   ImageScale upscale_method=lanczos
         ──▶ blend 0.5 with PIL Lanczos of the source               ImageBlend normal
         ──▶ RIFE xN, result on CPU float32                         FrameInterpolate
         ──▶ resample to the target fps                             resample_frames()
         ──▶ libx264 yuv420p crf16 + audio mux                      VHS_VideoCombine h264-mp4

Deliberate fidelity notes (these are the current node's real behaviour, not an
idealised version):
  * comfy.utils.lanczos() is PIL per frame and round-trips through uint8.
  * FrameInterpolate allocates its output tensor on the *intermediate* device,
    which is CPU unless ComfyUI was started with --fp16-intermediates
    (comfyui-1 is not), so the interpolated frames are CPU float32.
  * The upscale model is loaded with spandrel exactly like UpscaleModelLoader.

Usage (inside a ComfyUI container):
  python bench_enhance.py --video /instance/input/bench_1s_lemon.mp4 \
      --resolution 1080p --target-fps 120 --repeat 2
"""

import argparse
import contextlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

UPSCALE_MODEL = "/opt/comfyui/models/upscale_models/RealESRGAN_x2plus.pth"
INTERP_MODEL = "/opt/comfyui/models/frame_interpolation/rife_v4.26.safetensors"
RESOLUTIONS = ["480p", "720p", "1080p", "1440p", "2160p"]
MAX_DIMENSION = 7680
ALL_STAGES = ["decode", "upscale", "lanczos", "blend", "interp", "encode"]


# --------------------------------------------------------------------------- util

def mb(n):
    return round(n / (1024 * 1024), 1)


def rss_mb():
    """(current RSS, peak RSS) of this process in MiB."""
    rss = hwm = 0.0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) / 1024
    return round(rss, 1), round(hwm, 1)


def reset_peak_rss():
    # VmHWM can only be reset by writing to /proc/self/clear_refs (Linux >= 4.0).
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


@dataclass
class Stage:
    name: str
    seconds: float = 0.0
    gpu_peak_alloc_mb: float = 0.0
    gpu_peak_reserved_mb: float = 0.0
    gpu_alloc_after_mb: float = 0.0
    rss_after_mb: float = 0.0
    rss_peak_mb: float = 0.0
    note: str = ""


class Timer:
    def __init__(self, device):
        self.device = device
        self.rows = []

    @contextlib.contextmanager
    def stage(self, name, note=""):
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        reset_peak_rss()
        t0 = time.perf_counter()
        holder = {}
        yield holder
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rss, hwm = rss_mb()
        row = Stage(name=name, seconds=round(dt, 3))
        if cuda:
            row.gpu_peak_alloc_mb = mb(torch.cuda.max_memory_allocated())
            row.gpu_peak_reserved_mb = mb(torch.cuda.max_memory_reserved())
            row.gpu_alloc_after_mb = mb(torch.cuda.memory_allocated())
        row.rss_after_mb = rss
        row.rss_peak_mb = hwm
        row.note = note if isinstance(note, str) else ""
        if holder.get("note"):
            row.note = holder["note"]
        self.rows.append(row)


def preset_dimensions(source_width, source_height, resolution):
    short_edge = int(resolution.removesuffix("p"))
    factor = min(short_edge / min(source_width, source_height),
                 MAX_DIMENSION / max(source_width, source_height))
    return (max(2, 2 * round(source_width * factor / 2)),
            max(2, 2 * round(source_height * factor / 2)))


# --------------------------------------------------------------------------- stages

def probe(path):
    import av
    with av.open(path) as c:
        if not c.streams.video:
            raise SystemExit(f"no video stream in {path}")
        s = c.streams.video[0]
        # VideoFromFile.get_components() reports average_rate, which is what
        # video_frames() hands to enhance_graph. base_rate would differ (a
        # 62-frame/5.125 s clip is 12.0 as a stream rate, 12.097 as an average).
        rate = s.average_rate or s.base_rate or 24
        fps = float(rate)
        return dict(width=s.width, height=s.height, fps=fps,
                    duration=float(c.duration / 1000000) if c.duration else 0.0,
                    has_audio=bool(c.streams.audio))


def decode(path, limit=0):
    import av
    frames = []
    with av.open(path) as c:
        stream = c.streams.video[0]
        for frame in c.decode(stream):
            frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")).float().div_(255.0))
            if limit and len(frames) >= limit:
                break
    if not frames:
        raise SystemExit("no frames decoded")
    return torch.stack(frames)


def load_upscale_model(path, device, dtype):
    from spandrel import ModelLoader
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
        sd = {k.removeprefix("module."): v for k, v in sd.items()}
    desc = ModelLoader().load_from_state_dict(sd).eval()
    model = desc.model.to(device=device, dtype=dtype).eval()
    return model, desc.scale, desc.architecture.name


@torch.inference_mode()
def upscale(frames, model, device, per_batch, dtype):
    """ImageUpscaleWithModelBatched: per_batch, no tiling, result on CPU."""
    in_img = frames.movedim(-1, -3).to(dtype)
    outs = []
    for start in range(0, in_img.shape[0], per_batch):
        sub = model(in_img[start:start + per_batch].to(device))
        outs.append(sub.float().cpu())
    return torch.cat(outs, dim=0).permute(0, 2, 3, 1).contiguous()


def lanczos_resize(images, width, height):
    """comfy.utils.lanczos(): PIL per frame, uint8 round trip, CPU only."""
    from PIL import Image
    out = []
    for image in images:
        arr = np.clip(255. * image.numpy(), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr).resize((width, height), resample=Image.Resampling.LANCZOS)
        out.append(torch.from_numpy(np.array(img).astype(np.float32) / 255.0))
    return torch.stack(out)


def blend(original, enhanced, factor):
    """ImageBlend, mode=normal: image1*(1-f) + image2*f, clamped."""
    return torch.clamp(original * (1 - factor) + enhanced * factor, 0, 1)


def load_interp_model(path, device, dtype):
    """FrameInterpolationModelLoader._detect_and_load, minus the patcher."""
    from comfy_extras.frame_interpolation_models.ifnet import IFNet, detect_rife_config
    from comfy_extras.frame_interpolation_models.film_net import FILMNet

    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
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


@torch.inference_mode()
def interpolate(images, model, multiplier, device, dtype, out_dtype=torch.float32,
                out_device=torch.device("cpu")):
    """FrameInterpolate.execute(), including its CPU result tensor."""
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

    batch = num_interp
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


def resample_frames(images, source_fps, target_fps, multiplier):
    """resample_frames() from nodes.py (the exact_fps path included)."""
    source_frames = (len(images) - 1) // multiplier + 1
    output_frames = max(1, round(source_frames * target_fps / source_fps))
    interpolated_fps = source_fps * multiplier
    if interpolated_fps == target_fps and output_frames <= len(images):
        return images[:output_frames]
    indices = torch.arange(output_frames, dtype=torch.float64) * (interpolated_fps / target_fps)
    indices = indices.round().long().clamp_(max=len(images) - 1)
    return [images[i] for i in indices.tolist()]


def ffmpeg_bin():
    for cand in (shutil.which("ffmpeg"), "/usr/bin/ffmpeg"):
        if cand:
            return cand
    raise SystemExit("ffmpeg not found in the container")


@torch.inference_mode()
def encode(frames, fps, width, height, crf, out_path, audio_source=None):
    """VHS_VideoCombine, format video/h264-mp4, crf as configured."""
    ff = ffmpeg_bin()
    silent = out_path + ".silent.mp4"
    args = [ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-color_range", "pc", "-colorspace", "rgb", "-color_primaries", "bt709",
            "-color_trc", "iec61966-2-1", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
            "-vf", "scale=out_color_matrix=bt709",
            "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", silent]
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in frames:
            proc.stdin.write(f.mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy().tobytes())
    except BrokenPipeError:
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.wait()
        raise SystemExit(f"ffmpeg died while writing frames: {err[-2000:]}")
    finally:
        with contextlib.suppress(Exception):
            proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"ffmpeg encode failed ({rc}): {err[-2000:]}")
    if audio_source:
        mux = [ff, "-v", "error", "-y", "-i", silent, "-i", audio_source,
               "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac",
               "-shortest", out_path]
        rc = subprocess.run(mux, capture_output=True)
        if rc.returncode != 0:
            raise SystemExit(f"ffmpeg mux failed: {rc.stderr.decode()[-2000:]}")
        os.remove(silent)
    else:
        os.replace(silent, out_path)


# --------------------------------------------------------------------------- driver

def run_once(args, timer, loaded):
    info = loaded["probe"]
    stages = set(args.stages)
    width, height = args.width, args.height
    out = {}

    with timer.stage("decode", note="" if "decode" in stages else "skipped") as h:
        if "decode" in stages:
            images = decode(args.video, args.limit_frames)
        else:
            images = torch.zeros((1, 2, 2, 3))
        n = images.shape[0]
        h["note"] = f"{n} frames {images.shape[2]}x{images.shape[1]}"
    original_frames = images

    if "upscale" in stages:
        with timer.stage("upscale") as h:
            model = loaded["upscale_model"]
            images = upscale(images, model, timer.device, args.per_batch, loaded["dtype"])
            h["note"] = (f"x{loaded['upscale_scale']} {loaded['upscale_arch']} "
                         f"per_batch={args.per_batch} {args.precision} -> "
                         f"{images.shape[2]}x{images.shape[1]}")

    if "lanczos" in stages:
        with timer.stage("lanczos") as h:
            images = lanczos_resize(images, width, height)
            h["note"] = f"PIL lanczos {images.shape[2]}x{images.shape[1]}"
    else:
        # keep the declared output size for the encode stage
        if images.shape[2] != width or images.shape[1] != height:
            images = lanczos_resize(images, width, height)

    if "blend" in stages:
        with timer.stage("blend") as h:
            # the graph resizes the *pre-upscale* frames for the blend, from the same decoder pass
            original = lanczos_resize(original_frames, width, height)
            images = blend(original, images, args.blend)
            h["note"] = f"blend {args.blend}"

    multiplier = 1
    if "interp" in stages:
        source_fps = info["fps"]
        if args.fps_mode == "exact":
            multiplier = max(1, min(16, math.ceil(args.target_fps / source_fps)))
        else:
            multiplier = max(1, min(16, math.floor(args.target_fps / source_fps + 0.5)))
        with timer.stage("interp") as h:
            if multiplier > 1:
                model = loaded["interp_model"]
                images = interpolate(images, model, multiplier, timer.device, loaded["interp_dtype"])
            h["note"] = (f"x{multiplier} {loaded['interp_kind']} -> {len(images)} frames "
                         f"{args.interp_out}")

    output_fps = args.output_fps or (args.target_fps if multiplier > 1 else info["fps"])

    if "encode" in stages:
        with timer.stage("encode") as h:
            if "interp" in stages:
                images = resample_frames(images, info["fps"], output_fps, multiplier)
            if isinstance(images, list):
                images = torch.stack(images)
            n = len(images)
            h["note"] = f"{n} frames @ {output_fps} fps crf={args.crf} x264"
            audio = args.video if (args.with_audio and args.audio_source) else None
            encode(images, output_fps, width, height, args.crf, args.out_mp4, audio)
            h["note"] += f" -> {mb(os.path.getsize(args.out_mp4))} MB"
            out["output_frames"] = n
            out["output_fps"] = output_fps
            out["output_mb"] = mb(os.path.getsize(args.out_mp4))

    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--resolution", choices=RESOLUTIONS)
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--target-fps", type=float, default=120.0)
    ap.add_argument("--fps-mode", choices=["exact", "round"], default="exact",
                    help="exact = VideoEnhance (ceil), round = VideoEnhanceBatch")
    ap.add_argument("--output-fps", type=float, default=0)
    ap.add_argument("--blend", type=float, default=0.5)
    ap.add_argument("--per-batch", type=int, default=8)
    ap.add_argument("--precision", choices=["float16", "float32", "bfloat16"], default="float16")
    ap.add_argument("--repeat", type=int, default=1,
                    help="run the whole pipeline N times (per-run numbers, not an average)")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--limit-frames", type=int, default=0)
    ap.add_argument("--stages", default=",".join(ALL_STAGES),
                    help=f"comma list of {','.join(ALL_STAGES)}")
    ap.add_argument("--with-audio", type=int, default=1)
    ap.add_argument("--audio-source", type=int, default=1,
                    help="mux the source audio track into the output (as the node does)")
    ap.add_argument("--interp-out", choices=["cpu-fp32", "cpu-fp16", "cuda-fp16", "cuda-fp32"],
                    default="cpu-fp32")
    ap.add_argument("--upscale-model", default=UPSCALE_MODEL)
    ap.add_argument("--interp-model", default=INTERP_MODEL)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", default="/tmp/vebench/out")
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    args.stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in args.stages:
        if s not in ALL_STAGES:
            raise SystemExit(f"unknown stage {s}")

    if not (args.width and args.height):
        if not args.resolution:
            raise SystemExit("need --resolution or --width/--height")
    info = probe(args.video)
    if not (args.width and args.height):
        args.width, args.height = preset_dimensions(info["width"], info["height"], args.resolution)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.video))[0]
    args.out_mp4 = os.path.join(args.out_dir, f"{stem}_{args.width}x{args.height}_{int(args.target_fps)}fps.mp4")

    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.precision]

    out_dtypes = {"cpu-fp32": (torch.float32, torch.device("cpu")),
                  "cpu-fp16": (torch.float16, torch.device("cpu")),
                  "cuda-fp16": (torch.float16, device),
                  "cuda-fp32": (torch.float32, device)}

    loaded = dict(probe=info, upscale_scale=1, upscale_arch="", interp_kind="", dtype=dtype,
                  interp_dtype=dtype)

    # Models are loaded outside the timed stages (the graph caches them across prompts too).
    t0 = time.perf_counter()
    if "upscale" in args.stages:
        loaded["upscale_model"], loaded["upscale_scale"], loaded["upscale_arch"] = \
            load_upscale_model(args.upscale_model, device, dtype)
    if "interp" in args.stages:
        loaded["interp_model"], loaded["interp_kind"] = load_interp_model(args.interp_model, device, dtype)
    load_s = round(time.perf_counter() - t0, 2)
    base_rss, _ = rss_mb()

    reports = []
    for i in range(args.repeat):
        timer = Timer(device)
        extra = run_once(args, timer, loaded)
        rows = [asdict(r) for r in timer.rows]
        total = round(sum(r["seconds"] for r in rows), 3)
        peak_alloc = max((r["gpu_peak_alloc_mb"] for r in rows), default=0)
        peak_rsv = max((r["gpu_peak_reserved_mb"] for r in rows), default=0)
        peak_rss = max((r["rss_peak_mb"] for r in rows), default=0)
        reports.append(dict(run=i + 1, stages=rows, total_seconds=total,
                            gpu_peak_alloc_mb=peak_alloc, gpu_peak_reserved_mb=peak_rsv,
                            cpu_peak_rss_mb=peak_rss, **extra))

    src_seconds = info.get("duration") or 0
    report = dict(
        label=args.label, video=args.video, out=args.out_mp4,
        input=info, output=dict(width=args.width, height=args.height,
                                target_fps=args.target_fps, blend=args.blend,
                                per_batch=args.per_batch, precision=args.precision,
                                crf=args.crf, stages=args.stages,
                                interp_out=args.interp_out),
        gpu=torch.cuda.get_device_name(args.gpu),
        torch=torch.__version__,
        model_load_seconds=load_s, baseline_rss_mb=base_rss,
        runs=reports,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
