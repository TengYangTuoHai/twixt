#!/usr/bin/env python3
"""Compare two raw little-endian float32 arrays of identical length."""

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    a = np.fromfile(args.a, dtype="<f4")
    b = np.fromfile(args.b, dtype="<f4")
    if a.size != b.size:
        raise SystemExit(f"size mismatch: {a.size} vs {b.size}")
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff**2))
    print(f"values={a.size} max_abs={np.max(np.abs(diff)):.9g} mse={mse:.9g}")
    print(f"differing={int(np.count_nonzero(diff))}")
    print(f"psnr={10.0 * np.log10(1.0 / mse):.3f} dB" if mse else "bit-identical")


if __name__ == "__main__":
    main()
