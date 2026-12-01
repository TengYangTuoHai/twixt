#!/usr/bin/env python3
"""Compare Python PIL and Rust resize/blend stages."""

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
    runs_py, runs_rs = py["runs"], rs["runs"]
    print(f"{'impl':<14} {'median':>9} {'host peak':>11} {'host payload':>13}")
    rows = []
    for name, doc, runs in [("python-pil", py, runs_py), ("rust", rs, runs_rs)]:
        seconds = median(r["seconds"] for r in runs)
        peak = median(r["rss_peak_mb"] for r in runs)
        payload = peak - doc.get("baseline_rss_mb", 0)
        print(f"{name:<14} {seconds:>8.4f}s {peak:>9.1f} MB {payload:>11.1f} MB")
        rows.append(dict(seconds=seconds, peak=peak, payload=payload))
    if rows[1]["seconds"]:
        print(f"\nspeed: {rows[0]['seconds'] / rows[1]['seconds']:.2f}x")
    if rows[1]["peak"]:
        print(f"host peak RSS: {rows[0]['peak'] / rows[1]['peak']:.2f}x smaller in rust")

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

