#!/usr/bin/env python3
"""Run a scripted RIFE module from raw BCHW dumps for cross-checking."""

import argparse

import numpy as np
import torch


def load(path, shape):
    return torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(shape)).cuda().half()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--channels", type=int, default=3)
    ap.add_argument("--feat-channels", type=int, default=4)
    ap.add_argument("--timestep", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--second-out", default="")
    ap.add_argument("--warp-out", default="")
    ap.add_argument("--block-out-prefix", default="")
    ap.add_argument("--no-texpr-fuser", action="store_true")
    ap.add_argument("--no-texpr-reductions", action="store_true")
    args = ap.parse_args()
    if args.no_texpr_fuser:
        torch._C._jit_set_texpr_fuser_enabled(False)
    if args.no_texpr_reductions:
        torch._C._jit_set_texpr_reductions_enabled(False)

    h, w = args.height, args.width
    img0 = load(f"{args.dir}/rs_img0.f32", (1, args.channels, h, w))
    img1 = load(f"{args.dir}/rs_img1.f32", (1, args.channels, h, w))
    f0 = load(f"{args.dir}/rs_f0.f32", (1, args.feat_channels, h, w))
    f1 = load(f"{args.dir}/rs_f1.f32", (1, args.feat_channels, h, w))
    ts = torch.full((1, 1, h, w), args.timestep, device="cuda", dtype=torch.float16)
    module = torch.jit.load(args.script).cuda().eval()
    with torch.inference_mode():
        out = module(img0, img1, ts, f0, f1)
        if args.second_out:
            out2 = module(img0, img1, ts, f0, f1)
            out2.float().contiguous().cpu().numpy().tofile(args.second_out)
        if args.warp_out:
            warped = module.warp_out(img0, f0[:, :2])
            warped.float().contiguous().cpu().numpy().tofile(args.warp_out)
        if args.block_out_prefix:
            block_input = torch.cat((img0, img1, f0, f1, ts), 1)
            for name in ("fd", "mask", "feat"):
                tensor = getattr(module, f"block0_{name}")(block_input)
                tensor.float().contiguous().cpu().numpy().tofile(
                    f"{args.block_out_prefix}{name}.f32")
    out.detach().float().contiguous().cpu().numpy().tofile(args.out)
    print(f"wrote {args.out} shape={tuple(out.shape)}")


if __name__ == "__main__":
    main()
