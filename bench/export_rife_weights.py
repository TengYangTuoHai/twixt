#!/usr/bin/env python3
"""Export RIFE v4.26 safetensors to a tch-loadable .pt + print config."""

import argparse
import os

import torch
from safetensors.torch import load_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="/opt/comfyui/models/frame_interpolation/rife_v4.26.safetensors")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    state = load_file(args.model)
    state = {k.removeprefix("module.").removeprefix("flownet."): v for k, v in state.items()}
    key_map = {}
    for k in state:
        for i in range(5):
            if k.startswith(f"block{i}."):
                key_map[k] = f"blocks.{i}.{k[len(f'block{i}.'):]}"
    if key_map:
        state = {key_map.get(k, k): v for k, v in state.items()}
    state = {k: v.float() for k, v in state.items() if not k.startswith(("teacher.", "caltime."))}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(state, args.out)
    head_ch = state["encode.cnn3.weight"].shape[1]
    channels = [state[f"blocks.{i}.conv0.1.0.weight"].shape[0] for i in range(5)]
    print(f"{args.out}: {len(state)} tensors, head_ch={head_ch}, channels={channels}, "
          f"{os.path.getsize(args.out)} bytes")


if __name__ == "__main__":
    main()

