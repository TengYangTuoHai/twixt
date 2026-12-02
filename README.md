# enhance-engine

用 Rust 重写视频增强链路的推理引擎，目标是在保持输出质量的同时降低耗时和内存占用。

当前覆盖：

```
decode -> RealESRGAN x2 upscale -> fused resize/blend post
       -> RIFE v4.26 interp -> fps resample -> H.264 encode
```

运行时不需要 Python；依赖 libtorch/cuDNN 和 ffmpeg。

## 目录

| 路径 | 内容 |
|---|---|
| `rust/` | Rust 引擎、各阶段实现和 CLI |
| `bench/` | Python 参考实现、对比脚本、容器运行脚本 |
| `docs/` | 设计/对比文档与归档结果 |
| `docs/results/` | decode / upscale / post / interp / encode / chain 的 JSON 和对比文本 |

## 快速开始

完整引擎（含 upscale / interp / encode / chain）：

```sh
cargo build --release --manifest-path rust/Cargo.toml \
  --features "resize upscale"
```

常用入口：

```sh
# 单阶段
rust/target/release/enhance-engine decode --input video.mp4
rust/target/release/enhance-engine encode \
  --input-f32 frames.f32 --width 1920 --height 1080 --frames 120 \
  --fps 120 --output out.mp4

# 整链
LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH \
  rust/target/release/enhance-engine chain \
    --input video.mp4 --output out.mp4 \
    --width 1920 --height 1080 --target-fps 120 \
    --upscale-model real_esrgan_x2.pt \
    --interp-model rife_v4.26.pt \
    --warmup --json chain.json
```

`chain` 默认对超过 32 帧的素材启用流式 decode，并按 8 个源帧分块；`--no-stream-decode`
可关闭流式，`--chunk-frames 0` 可关闭分块。

## 结果摘要

- decode：与原版 PyAV/torch 输出逐字节一致。
- upscale：与 PyTorch 输出逐字节一致，主机峰值 RSS 约低 2.15×。
- post：fused resize + blend，相对原版约 25×。
- interp：RIFE native/JIT，1080p ×6 相对原版约 2.2–2.4×（阶段峰值）。
- encode：单次对比输出 MP4 bit-identical；x264 多线程不保证重复运行字节一致。
- 整链 1080p/120、1 秒：Python `15.265 s / 8216 MB` → Rust
  `5.826 s / 1669 MB`（2.62× 更快，4.92× 更省主机内存，3 次中位数）。
- 10 秒流式：Python `148.6 s / 72.3 GB` → Rust `49.2 s / 1.69 GB`。
- 4K 1 秒：Python `42.89 s / 28.3 GB` → Rust `13.38 s / 2.68 GB`，输出 120 帧。

## 文档

- `docs/rust-decode-stage.md`
- `docs/rust-upscale-stage.md`
- `docs/rust-post-stage.md`
- `docs/rust-interp-stage.md`
- `docs/rust-encode-stage.md`
- `docs/rust-chain-stage.md`
- `docs/video-enhance-bench.md`

## 已知边界

- 仍依赖 libtorch/cuDNN 和 ffmpeg C 库，不是零 C/CUDA 依赖的纯 Rust 实现。
- x264 默认多线程，编码结果不保证重复运行字节一致；整链正确性用解码后 PSNR。
- 流式 decode 需要已知总帧数（probe 的 `nb_frames` 或 `--limit-frames`）。
- 异步 decode 与 chunk 计算重叠的版本出现过阻塞，已回退到稳定同步流式路径。
