#!/usr/bin/env python3
"""Compare PyTorch and Rust/tch upscale stages."""

import argparse
import json
from statistics import median


def med(rows, key):
    return median(r[key] for r in rows) if rows else 0.0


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

    py_runs = py["runs"]
    rs_runs = rs["runs"]
    print(f"input: {py['input']['path']}  {py['input']['width']}x{py['input']['height']} "
          f"x {py['input']['frames']} frames")
    print(f"{'impl':<12} {'median':>9} {'host peak':>11} {'host payload':>13} "
          f"{'GPU peak':>10} {'GPU delta':>10}")

    rows = []
    for name, doc, runs in [("python", py, py_runs), ("rust-tch", rs, rs_runs)]:
        seconds = med(runs, "seconds")
        host_peak = med(runs, "rss_peak_mb")
        host_payload = host_peak - doc.get("baseline_rss_mb", 0)
        gpu_peak = med(runs, "gpu_nvml_peak_mb")
        gpu_delta = max(r["gpu_nvml_delta_mb"] for r in runs) if runs else 0.0
        print(f"{name:<12} {seconds:>8.4f}s {host_peak:>9.1f} MB {host_payload:>11.1f} MB "
              f"{gpu_peak:>8.1f} MB {gpu_delta:>8.1f} MB")
        rows.append(dict(name=name, seconds=seconds, host_peak=host_peak,
                         host_payload=host_payload, gpu_peak=gpu_peak, gpu_delta=gpu_delta))

    py_row, rs_row = rows
    if rs_row["seconds"]:
        print(f"\nspeed: {py_row['seconds'] / rs_row['seconds']:.2f}x")
    if rs_row["host_peak"]:
        print(f"host peak RSS: {py_row['host_peak'] / rs_row['host_peak']:.2f}x smaller in rust")
    if rs_row["gpu_delta"]:
        print(f"GPU NVML delta: {py_row['gpu_delta'] / rs_row['gpu_delta']:.2f}x smaller in rust")
    print(f"python torch allocator peak: {med(py_runs, 'gpu_peak_alloc_mb'):.1f} MB "
          f"(reserved {med(py_runs, 'gpu_peak_reserved_mb'):.1f} MB)")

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

