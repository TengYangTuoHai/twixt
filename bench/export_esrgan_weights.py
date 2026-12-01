#!/usr/bin/env python3
"""Export the RealESRGAN state dict into a plain .pt for tch::VarStore::load."""

import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="/opt/comfyui/models/upscale_models/RealESRGAN_x2plus.pth")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    state = torch.load(args.model, map_location="cpu", weights_only=True)
    if any(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    state = {k: v.float() for k, v in state.items()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(state, args.out)
    print(f"{args.out}: {len(state)} tensors, {os.path.getsize(args.out)} bytes")


if __name__ == "__main__":
    main()

