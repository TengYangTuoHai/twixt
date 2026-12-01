#!/usr/bin/env python3
"""Reference PIL-resize + blend stage (bench_enhance blend stage)."""

import argparse
import json
import os
import time

import numpy as np
import torch

from resize_ref import lanczos_resize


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


def blend(original, enhanced, factor):
    return torch.clamp(original * (1 - factor) + enhanced * factor, 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original-f32", required=True)
    ap.add_argument("--enhanced-f32", required=True)
    ap.add_argument("--src-width", type=int, required=True)
    ap.add_argument("--src-height", type=int, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--factor", type=float, default=0.5)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--dump-f32", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    orig_data = np.memmap(args.original_f32, dtype="<f4", mode="r",
                          shape=(args.frames, args.src_height, args.src_width, 3))
    enh_data = np.memmap(args.enhanced_f32, dtype="<f4", mode="r",
                         shape=(args.frames, args.height, args.width, 3))
    original = torch.from_numpy(np.array(orig_data))
    enhanced = torch.from_numpy(np.array(enh_data))
    baseline = rss_mb()[0]
    runs = []
    for i in range(1, args.repeat + 1):
        reset_peak_rss()
        t0 = time.perf_counter()
        resized = lanczos_resize(original, args.width, args.height)
        out = blend(resized, enhanced, args.factor)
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
        del out, resized

    seconds = sorted(r["seconds"] for r in runs)
    report = dict(
        implementation="python-pil-blend",
        label=args.label,
        input=dict(original=args.original_f32, enhanced=args.enhanced_f32,
                   width=args.src_width, height=args.src_height,
                   frames=args.frames, factor=args.factor),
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

