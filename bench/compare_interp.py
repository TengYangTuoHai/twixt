#!/usr/bin/env python3
"""Compare PyTorch and Rust RIFE interpolation stages."""

import argparse
import json
from statistics import median


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--py", required=True)
    ap.add_argument("--rs", required=True)
    ap.add_argument("--py-dump", default="")
    ap.add_argument("--rs-dump", default="")
    args = ap.parse_args()
    with open(args.py) as f:
        py = json.load(f)
    with open(args.rs) as f:
        rs = json.load(f)
    print(f"output frames: {py['output']['frames']}  {py['output']['width']}x{py['output']['height']}")
    print(f"{'impl':<18} {'median':>9} {'host peak':>11} {'GPU peak':>10} {'GPU delta':>10}")
    rows = []
    for name, doc in [("python-torch", py), ("rust-tch", rs)]:
        runs = doc["runs"]
        seconds = median(r["seconds"] for r in runs)
        peak = median(r["rss_peak_mb"] for r in runs)
        gpu_peak = median(r["gpu_nvml_peak_mb"] for r in runs)
        gpu_delta = max(r["gpu_nvml_delta_mb"] for r in runs)
        print(f"{name:<18} {seconds:>8.4f}s {peak:>9.1f} MB {gpu_peak:>8.1f} MB {gpu_delta:>8.1f} MB")
        rows.append(dict(seconds=seconds, peak=peak, gpu_peak=gpu_peak, gpu_delta=gpu_delta))
    py_row, rs_row = rows
    if rs_row["seconds"]:
        print(f"\nspeed: {py_row['seconds'] / rs_row['seconds']:.2f}x")
    if rs_row["peak"]:
        print(f"host peak RSS: {py_row['peak'] / rs_row['peak']:.2f}x smaller in rust")
    if rs_row["gpu_delta"]:
        print(f"GPU NVML delta: {py_row['gpu_delta'] / rs_row['gpu_delta']:.2f}x smaller in rust")
    print(f"python torch allocator peak: {median(r['gpu_peak_alloc_mb'] for r in py['runs']):.1f} MB "
          f"(reserved {median(r['gpu_peak_reserved_mb'] for r in py['runs']):.1f} MB)")

    if args.py_dump and args.rs_dump:
        import hashlib
        import os

        def digest(path):
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            return h.hexdigest(), os.path.getsize(path)

        a, sa = digest(args.py_dump)
        b, sb = digest(args.rs_dump)
        print(f"\npython dump: {sa} bytes sha256={a}")
        print(f"rust   dump: {sb} bytes sha256={b}")
        print("bit-identical" if a == b else "DIFFERENT")


if __name__ == "__main__":
    main()

