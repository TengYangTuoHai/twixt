#!/usr/bin/env python3
"""Reference H.264 encode stage, matching bench_enhance.encode()."""

import argparse
import json
import os
import time

import numpy as np
import torch

from bench_enhance import encode, rss_mb, reset_peak_rss


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-f32", required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audio-source", default="")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--json", default="")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    data = np.memmap(args.input_f32, dtype="<f4", mode="r",
                     shape=(args.frames, args.height, args.width, 3))
    frames = torch.from_numpy(data)
    baseline = rss_mb()[0]
    runs = []
    for i in range(1, args.repeat + 1):
        reset_peak_rss()
        t0 = time.perf_counter()
        encode(frames, args.fps, args.width, args.height, args.crf, args.output,
               args.audio_source or None)
        seconds = time.perf_counter() - t0
        rss_after, rss_peak = rss_mb()
        size = os.path.getsize(args.output)
        runs.append(dict(run=i, seconds=round(seconds, 6), frames=args.frames,
                         output_bytes=size, rss_after_mb=rss_after,
                         rss_peak_mb=rss_peak))
        print(f"run {i}: {seconds:.4f}s {args.frames} frames "
              f"{size / (1024 * 1024):.1f} MB peak_rss={rss_peak:.1f} MB")

    seconds = sorted(r["seconds"] for r in runs)
    median = (seconds[len(seconds) // 2] if len(seconds) % 2
              else (seconds[len(seconds) // 2 - 1] + seconds[len(seconds) // 2]) / 2)
    report = dict(
        implementation="python-torch-encode",
        label=args.label,
        input=dict(path=args.input_f32, width=args.width, height=args.height,
                   frames=args.frames, fps=args.fps),
        output=dict(path=args.output, crf=args.crf, bytes=runs[0]["output_bytes"]),
        baseline_rss_mb=baseline,
        median_seconds=round(median, 6),
        runs=runs,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
