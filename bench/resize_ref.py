#!/usr/bin/env python3
"""Reference PIL Lanczos resize stage (bench_enhance.lanczos_resize)."""

import argparse
import json
import os
import time

import numpy as np
import torch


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


def lanczos_resize(images, width, height):
    from PIL import Image

    out = []
    for image in images:
        arr = np.clip(255. * image.numpy(), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr).resize((width, height), resample=Image.Resampling.LANCZOS)
        out.append(torch.from_numpy(np.array(img).astype(np.float32) / 255.0))
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-f32", required=True)
    ap.add_argument("--src-width", type=int, required=True)
    ap.add_argument("--src-height", type=int, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--dump-f32", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    data = np.memmap(args.input_f32, dtype="<f4", mode="r",
                     shape=(args.frames, args.src_height, args.src_width, 3))
    frames = torch.from_numpy(np.array(data))
    baseline = rss_mb()[0]
    runs = []
    for i in range(1, args.repeat + 1):
        reset_peak_rss()
        t0 = time.perf_counter()
        out = lanczos_resize(frames, args.width, args.height)
        seconds = time.perf_counter() - t0
        rss_after, rss_peak = rss_mb()
        if i == 1 and args.dump_f32:
            os.makedirs(os.path.dirname(os.path.abspath(args.dump_f32)), exist_ok=True)
            out.numpy().astype(np.float32).tofile(args.dump_f32)
        runs.append(dict(run=i, seconds=round(seconds, 6), frames=args.frames,
                         values=int(out.numel()), rss_after_mb=rss_after,
                         rss_peak_mb=rss_peak,
                         baseline_delta_mb=round(rss_peak - baseline, 1)))
        print(f"run {i}: {seconds:.4f}s peak_rss={rss_peak:.1f} MB")
        del out

    seconds = sorted(r["seconds"] for r in runs)
    report = dict(
        implementation="python-pil",
        label=args.label,
        input=dict(path=args.input_f32, width=args.src_width,
                   height=args.src_height, frames=args.frames),
        output=dict(width=args.width, height=args.height),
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

