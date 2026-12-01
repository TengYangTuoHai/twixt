#!/usr/bin/env python3
"""Compare two raw float32 BHWC dumps (run inside the ComfyUI container)."""

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--per-frame", action="store_true")
    args = ap.parse_args()

    shape = (args.frames, args.height, args.width, 3)
    a = np.memmap(args.a, dtype="<f4", mode="r", shape=shape)
    b = np.memmap(args.b, dtype="<f4", mode="r", shape=shape)
    diff = a - b
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    max_abs = float(np.max(np.abs(diff)))
    print(f"shape={shape} max_abs={max_abs:.9g} mse={mse:.9g}")
    if mse == 0:
        print("bit-identical")
    else:
        psnr = float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)
        print(f"psnr={psnr:.3f} dB  differing_values={int(np.count_nonzero(diff))}")
    if args.per_frame:
        for i in range(args.frames):
            d = diff[i]
            frame_mse = float(np.mean(d.astype(np.float64) ** 2))
            frame_max = float(np.max(np.abs(d)))
            print(f"  frame {i}: max_abs={frame_max:.9g} mse={frame_mse:.9g}")


if __name__ == "__main__":
    main()

