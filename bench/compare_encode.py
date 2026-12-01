#!/usr/bin/env python3
"""Compare Python and Rust H.264 encode stages."""

import argparse
import hashlib
import json
import os
from statistics import median


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest(), os.path.getsize(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--py", required=True)
    ap.add_argument("--rs", required=True)
    ap.add_argument("--py-mp4", default="")
    ap.add_argument("--rs-mp4", default="")
    args = ap.parse_args()
    with open(args.py) as f:
        py = json.load(f)
    with open(args.rs) as f:
        rs = json.load(f)

    print(f"{'impl':<20} {'median':>9} {'host peak':>11} {'output':>10}")
    rows = []
    for name, doc in [("python-torch", py), ("rust", rs)]:
        seconds = median(r["seconds"] for r in doc["runs"])
        peak = median(r["rss_peak_mb"] for r in doc["runs"])
        size = doc["output"]["bytes"] / (1024 * 1024)
        print(f"{name:<20} {seconds:>8.4f}s {peak:>9.1f} MB {size:>8.1f} MB")
        rows.append((seconds, peak, size))
    if rows[1][0]:
        print(f"\nspeed: {rows[0][0] / rows[1][0]:.2f}x")
    if rows[1][1]:
        print(f"host peak RSS: {rows[0][1] / rows[1][1]:.2f}x smaller in rust")

    if args.py_mp4 and args.rs_mp4:
        a, sa = digest(args.py_mp4)
        b, sb = digest(args.rs_mp4)
        print(f"\npython mp4: {sa} bytes sha256={a}")
        print(f"rust   mp4: {sb} bytes sha256={b}")
        print("bit-identical" if a == b else "DIFFERENT")


if __name__ == "__main__":
    main()
