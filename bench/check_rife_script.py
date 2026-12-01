#!/usr/bin/env python3
"""Compare a scripted RIFE module against the eager ComfyUI implementation."""

import argparse
import os

import numpy as np
import torch

from interp_ref import load_interp_model
from comfy.ldm.common_dit import pad_to_patch_size
from export_rife_script import RifeScript, load_state, make_warp_buffers


def diff(name, a, b):
    d = (a.float() - b.float()).abs()
    print(f"{name}: shape={tuple(a.shape)} max={d.max().item():.6g} "
          f"mean={d.mean().item():.6g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-f32", required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--model",
                    default="/opt/comfyui/models/frame_interpolation/rife_v4.26.safetensors")
    ap.add_argument("--timestep", type=float, default=0.5)
    ap.add_argument("--dump-dir", default="")
    args = ap.parse_args()

    device = torch.device("cuda")
    dtype = torch.float16
    print(f"cudnn enabled={torch.backends.cudnn.enabled} "
          f"benchmark={torch.backends.cudnn.benchmark} "
          f"deterministic={torch.backends.cudnn.deterministic}")
    model, kind = load_interp_model(args.model, device, dtype)
    scripted = torch.jit.load(args.script, map_location=device).eval()
    print(f"script buffers: base_grid={scripted.base_grid.dtype} "
          f"flow_div={scripted.flow_div.dtype}")
    print(f"eager kind={kind}, script={args.script}")

    data = np.memmap(args.input_f32, dtype="<f4", mode="r",
                     shape=(args.frames, args.height, args.width, 3))
    frames = [torch.from_numpy(np.array(data[i])).cuda().half() for i in range(args.frames)]
    align = getattr(model, "pad_align", 1)
    imgs = [pad_to_patch_size(f[None].movedim(-1, 1), (align, align),
                              padding_mode="reflect") for f in frames]
    for i, im in enumerate(imgs):
        print(f"img{i}: shape={tuple(im.shape)} stride={im.stride()} "
              f"contiguous={im.is_contiguous()}")
    eager_module = RifeScript(*imgs[0].shape[-2:])
    missing, unexpected = eager_module.load_state_dict(load_state(args.model), strict=False)
    if missing or unexpected:
        print(f"state_dict missing={missing} unexpected={unexpected}")
    eager_module.eval().cuda().half()
    eager_module.base_grid, eager_module.flow_div = make_warp_buffers(
        imgs[0].shape[-2], imgs[0].shape[-1], device)

    with torch.inference_mode():
        fe = [model.extract_features(im) for im in imgs]
        fs = [scripted.extract_features(im) for im in imgs]
        for i in range(args.frames):
            diff(f"feat{i}", fe[i], fs[i])
            print(f"feat{i}: stride={fs[i].stride()} contiguous={fs[i].is_contiguous()}")

        ph, pw = imgs[0].shape[-2:]
        ts = torch.full((1, 1, ph, pw), args.timestep, device=device, dtype=dtype)
        cat0 = torch.cat((imgs[0], imgs[1], fe[0], fe[1], ts), 1)
        o_fd, o_mask, o_feat = model.blocks[0](cat0, None, scale=16)
        n_fd, n_mask, n_feat = eager_module.blocks[0](cat0, None, scale=16)
        diff("block0_fd", o_fd, n_fd)
        diff("block0_mask", o_mask, n_mask)
        diff("block0_feat", o_feat, n_feat)
        model._build_warp_grids(ph, pw, device)
        o_w0 = model.warp(imgs[0], o_fd[:, :2])
        o_w1 = model.warp(imgs[1], o_fd[:, 2:4])
        n_w0 = eager_module._warp(imgs[0], n_fd[:, :2])
        n_w1 = eager_module._warp(imgs[1], n_fd[:, 2:4])
        diff("block0_warp0", o_w0, n_w0)
        diff("block0_warp1", o_w1, n_w1)
        o_cat1 = torch.cat((o_w0, o_w1, model.warp(fe[0], o_fd[:, :2]),
                            model.warp(fe[1], o_fd[:, 2:4]), ts, o_mask, o_feat), 1)
        n_cat1 = torch.cat((n_w0, n_w1, eager_module._warp(fe[0], n_fd[:, :2]),
                            eager_module._warp(fe[1], n_fd[:, 2:4]), ts, n_mask, n_feat), 1)
        o_fd1, o_mask1, o_feat1 = model.blocks[1](o_cat1, o_fd, scale=8)
        n_fd1, n_mask1, n_feat1 = eager_module.blocks[1](n_cat1, n_fd, scale=8)
        diff("block1_fd", o_fd1, n_fd1)
        diff("block1_mask", o_mask1, n_mask1)
        diff("block1_feat", o_feat1, n_feat1)
        o_flow = o_fd.add_(o_fd1)
        n_flow = n_fd + n_fd1
        diff("flow1", o_flow, n_flow)
        o_w0 = model.warp(imgs[0], o_flow[:, :2])
        o_w1 = model.warp(imgs[1], o_flow[:, 2:4])
        n_w0 = eager_module._warp(imgs[0], n_flow[:, :2])
        n_w1 = eager_module._warp(imgs[1], n_flow[:, 2:4])
        o_cat2 = torch.cat((o_w0, o_w1, model.warp(fe[0], o_flow[:, :2]),
                            model.warp(fe[1], o_flow[:, 2:4]), ts, o_mask1, o_feat1), 1)
        n_cat2 = torch.cat((n_w0, n_w1, eager_module._warp(fe[0], n_flow[:, :2]),
                            eager_module._warp(fe[1], n_flow[:, 2:4]), ts, n_mask1, n_feat1), 1)
        diff("cat2", o_cat2, n_cat2)
        o_fd2, o_mask2, o_feat2 = model.blocks[2](o_cat2, o_flow, scale=4)
        n_fd2, n_mask2, n_feat2 = eager_module.blocks[2](n_cat2, n_flow, scale=4)
        diff("block2_fd", o_fd2, n_fd2)
        diff("block2_mask", o_mask2, n_mask2)
        diff("block2_feat", o_feat2, n_feat2)
        o_flow = o_flow.add_(o_fd2)
        n_flow = n_flow + n_fd2
        diff("flow2", o_flow, n_flow)
        o_w0 = model.warp(imgs[0], o_flow[:, :2])
        o_w1 = model.warp(imgs[1], o_flow[:, 2:4])
        n_w0 = eager_module._warp(imgs[0], n_flow[:, :2])
        n_w1 = eager_module._warp(imgs[1], n_flow[:, 2:4])
        o_cat3 = torch.cat((o_w0, o_w1, model.warp(fe[0], o_flow[:, :2]),
                            model.warp(fe[1], o_flow[:, 2:4]), ts, o_mask2, o_feat2), 1)
        n_cat3 = torch.cat((n_w0, n_w1, eager_module._warp(fe[0], n_flow[:, :2]),
                            eager_module._warp(fe[1], n_flow[:, 2:4]), ts, n_mask2, n_feat2), 1)
        diff("cat3", o_cat3, n_cat3)
        o_fd3, o_mask3, o_feat3 = model.blocks[3](o_cat3, o_flow, scale=2)
        n_fd3, n_mask3, n_feat3 = eager_module.blocks[3](n_cat3, n_flow, scale=2)
        o_fd3b, o_mask3b, o_feat3b = model.blocks[3](o_cat3, o_flow, scale=2)
        diff("block3_repeat_fd", o_fd3, o_fd3b)
        diff("block3_repeat_mask", o_mask3, o_mask3b)
        n_fd3b, n_mask3b, n_feat3b = eager_module.blocks[3](o_cat3, o_flow, scale=2)
        diff("block3_cross_fd", o_fd3, n_fd3b)
        diff("block3_cross_mask", o_mask3, n_mask3b)
        diff("block3_fd", o_fd3, n_fd3)
        diff("block3_mask", o_mask3, n_mask3)
        diff("block3_feat", o_feat3, n_feat3)
        o_flow = o_flow.add_(o_fd3)
        n_flow = n_flow + n_fd3
        diff("flow3", o_flow, n_flow)
        o_w0 = model.warp(imgs[0], o_flow[:, :2])
        o_w1 = model.warp(imgs[1], o_flow[:, 2:4])
        n_w0 = eager_module._warp(imgs[0], n_flow[:, :2])
        n_w1 = eager_module._warp(imgs[1], n_flow[:, 2:4])
        o_cat4 = torch.cat((o_w0, o_w1, model.warp(fe[0], o_flow[:, :2]),
                            model.warp(fe[1], o_flow[:, 2:4]), ts, o_mask3, o_feat3), 1)
        n_cat4 = torch.cat((n_w0, n_w1, eager_module._warp(fe[0], n_flow[:, :2]),
                            eager_module._warp(fe[1], n_flow[:, 2:4]), ts, n_mask3, n_feat3), 1)
        diff("cat4", o_cat4, n_cat4)
        o_fd4, o_mask4, o_feat4 = model.blocks[4](o_cat4, o_flow, scale=1)
        n_fd4, n_mask4, n_feat4 = eager_module.blocks[4](n_cat4, n_flow, scale=1)
        diff("block4_fd", o_fd4, n_fd4)
        diff("block4_mask", o_mask4, n_mask4)
        diff("block4_feat", o_feat4, n_feat4)
        o_flow = o_flow.add_(o_fd4)
        n_flow = n_flow + n_fd4
        diff("flow4", o_flow, n_flow)
        o_final = torch.lerp(model.warp(imgs[1], o_flow[:, 2:4]),
                             model.warp(imgs[0], o_flow[:, :2]),
                             torch.sigmoid(o_mask4))
        n_final = torch.lerp(eager_module._warp(imgs[1], n_flow[:, 2:4]),
                             eager_module._warp(imgs[0], n_flow[:, :2]),
                             n_mask4.sigmoid())
        diff("final", o_final, n_final)
        eager = model(imgs[0], imgs[1], timestep=ts,
                      cache={"img0": fe[0], "img1": fe[1]})
        script_out = scripted(imgs[0], imgs[1], ts, fs[0], fs[1])
        eager_module_out = eager_module(imgs[0], imgs[1], ts, fe[0], fe[1])
        diff("eager_module_mid", eager, eager_module_out)
        diff("mid", eager, script_out)
        diff("mid_clamped", eager.clamp(0, 1), script_out.clamp(0, 1))
        if args.dump_dir:
            os.makedirs(args.dump_dir, exist_ok=True)
            for name, tensor in [
                ("img0", imgs[0]), ("img1", imgs[1]),
                ("f0", fs[0]), ("f1", fs[1]), ("mid", script_out),
                ("base_grid", scripted.base_grid),
                ("flow_div", scripted.flow_div),
            ]:
                tensor.detach().float().contiguous().cpu().numpy().tofile(
                    os.path.join(args.dump_dir, f"py_{name}.f32"))


if __name__ == "__main__":
    main()
