#!/usr/bin/env python3
"""Reference decode stage: the exact decode() from bench_enhance.py.

Use this to measure PyAV + torch on the same clip as the Rust decoder, and to
dump raw little-endian float32 BHWC frames for byte-level comparison.

  python decode_ref.py --video /instance/input/bench_1s_lemon.mp4 \
      --repeat 3 --json /tmp/vebench/out/py.json \
      --dump-f32 /tmp/vebench/out/py.f32
"""

import argparse
import json
import os
import time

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


def probe(path):
    import av

    with av.open(path) as c:
        if not c.streams.video:
            raise SystemExit(f"no video stream in {path}")
        s = c.streams.video[0]
        rate = s.average_rate or s.base_rate or 24
        return dict(codec=s.codec_context.name, width=s.width, height=s.height,
                    fps=float(rate),
                    duration=float(c.duration / 1000000) if c.duration else None,
                    nb_frames=s.frames, pix_fmt=s.codec_context.format.name)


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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--limit-frames", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--label", default="")
    ap.add_argument("--dump-f32", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    info = probe(args.video)
    baseline = rss_mb()[0]
    runs = []
    for i in range(1, args.repeat + 1):
        reset_peak_rss()
        t0 = time.perf_counter()
        images = decode(args.video, args.limit_frames)
        seconds = time.perf_counter() - t0
        rss_after, rss_peak = rss_mb()
        if i == 1 and args.dump_f32:
            os.makedirs(os.path.dirname(os.path.abspath(args.dump_f32)), exist_ok=True)
            with open(args.dump_f32, "wb") as f:
                f.write(images.numpy().tobytes(order="C"))
        nbytes = images.numel() * images.element_size()
        row = dict(
            run=i,
            seconds=round(seconds, 6),
            frames=int(images.shape[0]),
            values=int(images.numel()),
            bytes=int(nbytes),
            rss_after_mb=rss_after,
            rss_peak_mb=rss_peak,
            total_peak_rss_mb=rss_peak,
            baseline_delta_mb=round(rss_peak - baseline, 1),
        )
        runs.append(row)
        print(f"run {i}: {seconds:.4f}s {row['frames']} frames "
              f"{row['values'] / 1e6 / seconds:.1f} Mf32/s "
              f"peak={rss_peak:.1f} MB delta={row['baseline_delta_mb']:.1f} MB")
        del images

    seconds = sorted(r["seconds"] for r in runs)
    median = (seconds[len(seconds) // 2] if len(seconds) % 2
              else (seconds[len(seconds) // 2 - 1] + seconds[len(seconds) // 2]) / 2)
    report = dict(
        implementation="python-pyav",
        label=args.label,
        input=dict(path=args.video, **info),
        limit_frames=args.limit_frames,
        baseline_rss_mb=baseline,
        runs=runs,
        total_seconds=round(sum(seconds), 6),
        min_seconds=seconds[0],
        median_seconds=round(median, 6),
        max_seconds=seconds[-1],
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()

