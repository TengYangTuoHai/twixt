#!/usr/bin/env python3
"""Export a scriptable RIFE v4.26 IFNet to TorchScript for tch::CModule."""

import argparse
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


class Head(nn.Module):
    def __init__(self, out_ch=4):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, out_ch, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(torch.addcmul(x, self.conv(x), self.beta))


class IFBlock(nn.Module):
    def __init__(self, in_planes, c):
        super().__init__()
        self.conv0 = nn.Sequential(
            nn.Sequential(nn.Conv2d(in_planes, c // 2, 3, 2, 1), nn.LeakyReLU(0.2, True)),
            nn.Sequential(nn.Conv2d(c // 2, c, 3, 2, 1), nn.LeakyReLU(0.2, True)),
        )
        self.convblock = nn.Sequential(*(ResConv(c) for _ in range(8)))
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x: torch.Tensor, flow: Optional[torch.Tensor], scale: int):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear")
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear").div_(scale)
            x = torch.cat((x, flow), 1)
        feat = self.convblock(self.conv0(x))
        tmp = F.interpolate(
            self.lastconv(feat), scale_factor=float(scale), mode="bilinear"
        )
        return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]


class RifeScript(nn.Module):
    def __init__(self, ph: int, pw: int, head_ch=4, channels=(192, 128, 96, 64, 32)):
        super().__init__()
        self.encode = Head(head_ch)
        block_in = [7 + 2 * head_ch] + [8 + 4 + 8 + 2 * head_ch] * 4
        self.blocks = nn.ModuleList(
            [IFBlock(block_in[i], channels[i]) for i in range(5)]
        )
        self.scale_list = [16, 8, 4, 2, 1]
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, ph, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, pw, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer(
            "base_grid", torch.stack((grid_x, grid_y), dim=0).unsqueeze(0), persistent=True
        )
        self.register_buffer(
            "flow_div",
            torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0], dtype=torch.float32),
            persistent=True,
        )

    def _warp(self, img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        b = img.shape[0]
        flow_norm = torch.cat(
            (flow[:, 0:1] / self.flow_div[0], flow[:, 1:2] / self.flow_div[1]), 1
        ).float()
        grid = (self.base_grid.expand(b, -1, -1, -1) + flow_norm).permute(0, 2, 3, 1)
        return F.grid_sample(
            img.float(), grid, mode="bilinear", padding_mode="border", align_corners=True
        ).to(img.dtype)

    @torch.jit.export
    def extract_features(self, img: torch.Tensor) -> torch.Tensor:
        return self.encode(img)

    @torch.jit.export
    def base_grid_out(self) -> torch.Tensor:
        return self.base_grid

    @torch.jit.export
    def flow_div_out(self) -> torch.Tensor:
        return self.flow_div

    @torch.jit.export
    def warp_out(self, img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        return self._warp(img, flow)

    @torch.jit.export
    def block0_fd(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks[0](x, None, 16)[0]

    @torch.jit.export
    def block0_mask(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks[0](x, None, 16)[1]

    @torch.jit.export
    def block0_feat(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks[0](x, None, 16)[2]

    def forward(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
        timestep: torch.Tensor,
        f0: torch.Tensor,
        f1: torch.Tensor,
    ) -> torch.Tensor:
        fd, mask, feat = self.blocks[0](
            torch.cat((img0, img1, f0, f1, timestep), 1), None, self.scale_list[0]
        )
        flow = fd
        warped0 = self._warp(img0, flow[:, :2])
        warped1 = self._warp(img1, flow[:, 2:4])
        fd, mask, feat = self.blocks[1](
            torch.cat(
                (
                    warped0,
                    warped1,
                    self._warp(f0, flow[:, :2]),
                    self._warp(f1, flow[:, 2:4]),
                    timestep,
                    mask,
                    feat,
                ),
                1,
            ),
            flow,
            self.scale_list[1],
        )
        flow = flow + fd
        warped0 = self._warp(img0, flow[:, :2])
        warped1 = self._warp(img1, flow[:, 2:4])
        fd, mask, feat = self.blocks[2](
            torch.cat(
                (
                    warped0,
                    warped1,
                    self._warp(f0, flow[:, :2]),
                    self._warp(f1, flow[:, 2:4]),
                    timestep,
                    mask,
                    feat,
                ),
                1,
            ),
            flow,
            self.scale_list[2],
        )
        flow = flow + fd
        warped0 = self._warp(img0, flow[:, :2])
        warped1 = self._warp(img1, flow[:, 2:4])
        fd, mask, feat = self.blocks[3](
            torch.cat(
                (
                    warped0,
                    warped1,
                    self._warp(f0, flow[:, :2]),
                    self._warp(f1, flow[:, 2:4]),
                    timestep,
                    mask,
                    feat,
                ),
                1,
            ),
            flow,
            self.scale_list[3],
        )
        flow = flow + fd
        warped0 = self._warp(img0, flow[:, :2])
        warped1 = self._warp(img1, flow[:, 2:4])
        fd, mask, feat = self.blocks[4](
            torch.cat(
                (
                    warped0,
                    warped1,
                    self._warp(f0, flow[:, :2]),
                    self._warp(f1, flow[:, 2:4]),
                    timestep,
                    mask,
                    feat,
                ),
                1,
            ),
            flow,
            self.scale_list[4],
        )
        flow = flow + fd
        warped0 = self._warp(img0, flow[:, :2])
        warped1 = self._warp(img1, flow[:, 2:4])
        return torch.lerp(warped1, warped0, mask.sigmoid())


def make_warp_buffers(ph, pw, device):
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1.0, 1.0, ph, device=device, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, pw, device=device, dtype=torch.float32),
        indexing="ij",
    )
    base_grid = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0)
    flow_div = torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0],
                            device=device, dtype=torch.float32)
    return base_grid, flow_div


def load_state(path):
    sd = load_file(path)
    sd = {k.removeprefix("module.").removeprefix("flownet."): v for k, v in sd.items()}
    key_map = {}
    for k in sd:
        for i in range(5):
            if k.startswith(f"block{i}."):
                key_map[k] = f"blocks.{i}.{k[len(f'block{i}.'):]}"
    if key_map:
        sd = {key_map.get(k, k): v for k, v in sd.items()}
    return {k: v for k, v in sd.items() if not k.startswith(("teacher.", "caltime."))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="/opt/comfyui/models/frame_interpolation/rife_v4.26.safetensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--width", type=int, required=True)
    args = ap.parse_args()
    ph = (args.height + 63) // 64 * 64
    pw = (args.width + 63) // 64 * 64
    model = RifeScript(ph, pw)
    model.load_state_dict(load_state(args.model), strict=False)
    model.eval().cuda().half()
    # The warp grid must stay float32; regenerating avoids fp16 quantization.
    model.base_grid, model.flow_div = make_warp_buffers(
        ph, pw, model.base_grid.device)
    scripted = torch.jit.script(model)
    scripted.save(args.out)
    print(f"{args.out}: padded={ph}x{pw}, {os.path.getsize(args.out)} bytes")


if __name__ == "__main__":
    main()

