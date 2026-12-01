#!/usr/bin/env python3
"""Compare the original PyAV decode stage with the Rust decoder.

The Python JSON can come from bench_enhance.py (--stages decode) or from the
equivalent decode_ref.py. The Rust JSON comes from
`enhance-engine decode --json ...`.
"""

import argparse
import json
from statistics import median


def median_of(values):
    return median(values) if values else 0.0


def py_runs(doc):
    runs = []
    for run in doc["runs"]:
        stages = run.get("stages")
        if stages is not None:
            stage = next((s for s in stages if s["name"] == "decode"), None)
            if stage is None:
                continue
            runs.append(dict(
                run=run["run"],
                seconds=stage["seconds"],
                frames=int(stage["note"].split()[0]) if stage.get("note") else 0,
                values=0,
                rss_peak_mb=stage["rss_peak_mb"],
                total_peak_mb=stage["rss_peak_mb"],
            ))
        else:
            runs.append(dict(
                run=run["run"],
                seconds=run["seconds"],
                frames=run["frames"],
                values=run["values"],
                rss_peak_mb=run["rss_peak_mb"],
                total_peak_mb=run["total_peak_rss_mb"],
            ))
    return runs


def rs_runs(doc):
    return [dict(
        run=r["run"],
        seconds=r["seconds"],
        frames=r["frames"],
        values=r["values"],
        rss_peak_mb=r["rss_peak_mb"],
        total_peak_mb=r["total_peak_rss_mb"],
    ) for r in doc["runs"]]


def summarize(name, doc, runs):
    base = doc.get("baseline_rss_mb", 0.0)
    peak = median_of([r["total_peak_mb"] for r in runs])
    delta = peak - base
    seconds = median_of([r["seconds"] for r in runs])
    frames = runs[-1]["frames"] if runs else 0
    fps = frames / seconds if seconds else 0.0
    print(f"{name:<12} {seconds:>8.4f}s {fps:>8.1f} fps {peak:>9.1f} MB "
          f"{delta:>9.1f} MB {base:>8.1f} MB")
    return dict(name=name, seconds=seconds, fps=fps, peak=peak, delta=delta,
                baseline=base, frames=frames)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--py", required=True)
    ap.add_argument("--rs", required=True)
    ap.add_argument("--py-dump", default="")
    ap.add_argument("--rs-dump", default="")
    args = ap.parse_args()

    with open(args.py) as f:
        py_doc = json.load(f)
    with open(args.rs) as f:
        rs_doc = json.load(f)

    print(f"clip: {rs_doc['input']['path']}")
    print(f"{'impl':<12} {'median':>9} {'throughput':>11} {'peak RSS':>12} "
          f"{'payload':>12} {'runtime':>11}")
    py = summarize("python", py_doc, py_runs(py_doc))
    rs = summarize("rust", rs_doc, rs_runs(rs_doc))

    if py["seconds"]:
        speed = py["seconds"] / rs["seconds"]
        print(f"\nspeed: {speed:.2f}x ({'faster' if speed >= 1 else 'slower'} in rust)")
    if rs["peak"]:
        print(f"absolute peak RSS: {py['peak'] / rs['peak']:.2f}x smaller in rust")
    if rs["delta"]:
        print(f"decode payload RSS: {py['delta'] / rs['delta']:.2f}x smaller in rust")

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

