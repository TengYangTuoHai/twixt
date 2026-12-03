# twixt

[English](README.md) | **简体中文**

[![CI](https://github.com/TengYangTuoHai/twixt/actions/workflows/ci.yml/badge.svg)](https://github.com/TengYangTuoHai/twixt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.99.1%2B-orange.svg)](https://www.rust-lang.org/)

用 Rust 重写视频增强链路的推理引擎，目标是在保持输出质量的同时降低耗时和内存占用。

当前覆盖：

```
decode -> RealESRGAN x2 upscale -> fused resize/blend post
       -> RIFE v4.26 interp -> fps resample -> H.264 encode
```

运行时不需要 Python；依赖 libtorch/cuDNN 和 ffmpeg。

## 版本管理

正式发布统一使用 `主版本.次版本.修订号` 三段数字。当前版本 `0.1.3` 对应 Git 标签 `0.1.3`；本地用 `docker compose build` 构建的镜像沿用同一编号，仓库不发布预构建镜像。后续修复递增修订号。

发布时更新 `rust/Cargo.toml` 的包版本、`rust/Cargo.lock` 的引擎条目、`compose.yaml` 的镜像标签和 Dockerfile 的 `org.opencontainers.image.version`。在 GPU 主机验证 `docker compose exec api twixt --version` 和 `/health` 后，为该发布提交创建同号的 Git 附注标签。

## 目录

| 路径 | 内容 |
|---|---|
| `rust/` | Rust 引擎、各阶段实现和 CLI |
| `bench/` | Python 参考实现、对比脚本、容器运行脚本 |
| `docs/` | 设计/对比文档与归档结果 |
| `docs/results/` | decode / upscale / post / interp / encode / chain 的 JSON 和对比文本 |

## 环境要求

| 依赖 | 版本 | 用途 |
|---|---|---|
| Rust | 1.99.1 或更新 | 构建引擎，与 Dockerfile 中的工具链一致 |
| NVIDIA 驱动 | 支持 CUDA 13.0 | GPU 推理与 NVENC 编码 |
| PyTorch / libtorch | 2.13.0 | `upscale`、`interp` 的推理后端 |
| FFmpeg | 含 `ffmpeg` 与 `ffprobe` | 以子进程方式负责解码、探测与封装 |
| Docker + Compose | 可选 | 容器化部署 |

只构建默认 feature 时不需要 CUDA、libtorch 和 FFmpeg。`build.rs` 通过 `LIBTORCH` 环境变量定位 libtorch，未设置时用 `python -c 'import torch'` 探测。

## 模型权重

仓库不包含模型权重。运行 `upscale`、`interp`、`chain` 和 `serve` 前需要两份导出的 TorchScript 权重：

- `real_esrgan_x2.pt`：由 `bench/export_esrgan_weights.py` 导出
- `rife_v4.26.pt`：由 `bench/export_rife_weights.py` 导出

把两份文件放进项目根目录的 `models/`。该目录随仓库提供 `models/README.md`，克隆后即存在，目录内其余内容都被 `.gitignore` 忽略。Docker 部署时它会被只读挂载到容器的 `/models`，`compose.yaml` 设置了 `create_host_path: false`，目录被删掉会直接启动失败。权重来自上游 Real-ESRGAN 与 RIFE，请遵循各自许可证。

## 快速开始

完整引擎（含 upscale / interp / encode / chain）：

```sh
cargo build --release --manifest-path rust/Cargo.toml \
  --features "resize upscale"
```

常用入口：

```sh
# 单阶段
rust/target/release/twixt decode --input video.mp4
rust/target/release/twixt encode \
  --input-f32 frames.f32 --width 1920 --height 1080 --frames 120 \
  --fps 120 --output out.mp4

# 整链
LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH \
  rust/target/release/twixt chain \
    --input video.mp4 --output out.mp4 \
    --width 1920 --height 1080 --target-fps 120 \
    --upscale-model real_esrgan_x2.pt \
    --interp-model rife_v4.26.pt \
    --warmup --json chain.json
```

`chain` 默认对超过 32 帧的素材启用流式 decode，并按 8 个源帧分块；`--no-stream-decode`
可关闭流式，`--chunk-frames 0` 可关闭分块。

## HTTP API

### Docker 部署

在 Linux x86-64 的 NVIDIA GPU 主机上安装 Docker Compose 和 NVIDIA Container Toolkit，使用支持 CUDA 13.0 的驱动。镜像包含引擎、libtorch、CUDA 用户态库和 FFmpeg。将导出的 `real_esrgan_x2.pt` 和 `rife_v4.26.pt` 放进项目的 `models/` 目录，两份权重会只读挂载到 `/models`。

```sh
docker compose up -d --build --wait
curl --fail http://127.0.0.1:18080/health

curl --fail -H 'Content-Type: video/mp4' --data-binary @input.mp4 \
  'http://127.0.0.1:18080/v1/enhance?width=1920&height=1080&target_fps=60&blend=0.3&crf=20' \
  --output enhanced.mp4
```

默认使用宿主机 GPU `0`，端口只发布到 `127.0.0.1:18080`。可在 `compose.yaml` 同目录的 `.env` 中设置 `GPU_DEVICE`、`MODEL_DIR`、`HTTP_PORT` 和 `BIND_ADDRESS`。同一 Docker 主机上的其他容器加入 `twixt_default` 网络后，可通过 `http://api:8080` 调用。用 `docker compose logs -f api` 查看服务日志。

### 单个视频使用多张 GPU

`chain` 和 `serve` 都接受逗号分隔的 CUDA 设备编号。例如在宿主机上给原命令加 `--gpu 1,2`，即可用 GPU 1 和 GPU 2 处理同一条视频。每张卡加载一份超分模型，需要插帧时再加载一份 RIFE 模型。各卡并行处理连续帧块，相邻块共享插帧所需的边界帧。引擎按全片的时间顺序重采样和编码，音轨沿用同一条编码链路。

以下命令在端口 `18081` 启动独立的双卡实例。

```sh
GPU_DEVICE_1=1 GPU_DEVICE_2=2 HTTP_PORT=18081 \
  docker compose -p twixt-multigpu -f compose.yaml -f compose.multigpu.yaml up -d --build --wait
curl --fail http://127.0.0.1:18081/health
```

覆盖文件把两张宿主机 GPU 映射进容器，服务通过 `ENHANCE_GPUS=0,1` 选择容器内的两张卡。`POST /v1/enhance` 的调用方式与单卡相同。默认 `ENHANCE_WORKERS=1` 表示一个视频同时使用两张卡。调大它会让多个视频共享这组卡，每个视频分别占用模型显存。直接运行 `serve` 时，`--gpu` 优先于 `ENHANCE_GPUS`。

双卡实例也可以启用 NVENC。在上述部署命令前设置 `ENHANCE_NVENC_CQ=23 NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`，发送请求时省略 `crf`。GPU 1、2 的 4K60 测量见[双卡 NVENC 复测](docs/rust-chain-stage.md#9-gpu-12-的-4k60-复测)。

多卡模式根据全片的重采样顺序计算每块实际需要输出多少帧。在 RGB24 输出缓冲预算允许时，一张卡可以连续处理多个源帧。`--chunk-frames N` 可进一步限制每块的源帧数。`--chunk-frames 0` 和 `--no-stream-decode` 会先将源帧解码到内存，再向各卡分配工作。基准 JSON 的 `total_seconds` 是整链墙钟耗时（排除显式预热），超分和插帧阶段记录各卡累计工作时间。

1080p60 和 4K60 的单视频耗时与成片质量对照见[双卡测试记录](docs/rust-chain-stage.md#7-单视频多卡实测2026-12-02)。

### 四卡 4K60 与 NVENC

在配有 NVENC 的 GPU 主机上，以下配置使用宿主机 GPU 4–7 为单条视频并行推理，由第一张卡的 NVENC 编码 H.264。四卡实例使用容器的 `video` 驱动能力，默认质量为 CQ 23。调整 `ENHANCE_NVENC_CQ` 可选择 1–51 的整数。

```sh
HTTP_PORT=18082 docker compose -p twixt-fourgpu \
  -f compose.yaml -f compose.fourgpu.yaml up -d --build --wait
curl --fail -H 'Content-Type: video/mp4' --data-binary @input.mp4 \
  'http://127.0.0.1:18082/v1/enhance?width=3840&height=2160&target_fps=60' \
  --output enhanced-4k.mp4
```

命令行在原有 `chain` 参数后添加 `--gpu 0,1,2,3 --nvenc-cq 23` 即可复现容器内的配置。省略 `--nvenc-cq` 时默认使用 x264 CRF 16。HTTP 客户端省略 `crf` 时沿用服务设置，显式传入 `crf` 时该请求使用 x264。CQ 和 CRF 属于不同编码器的质量控制参数，相同数值可能产出不同的画质和体积。[四卡 4K60 测试记录](docs/rust-chain-stage.md#8-四卡-4k60-与-nvenc)

### 本机运行

在能运行 `chain` 的 GPU 环境中，用 `server` feature 构建。它包含整链所需的 `upscale` 和 `resize`。启动时指定两份导出权重，可用 `--gpu` 选择 CUDA 设备，默认设备为 `0`。

```sh
cargo build --release --manifest-path rust/Cargo.toml --features server
rust/target/release/twixt serve \
  --upscale-model /models/real_esrgan_x2.pt \
  --interp-model /models/rife_v4.26.pt
```

默认监听 `127.0.0.1:8080`，同机程序可直接调用。要供可信内网的其他机器访问，启动时加 `--bind 0.0.0.0:8080`。服务使用明文 HTTP，无鉴权。

```sh
curl --fail http://127.0.0.1:8080/health

curl --fail --show-error \
  -H 'Content-Type: video/mp4' \
  --data-binary @input.mp4 \
  'http://127.0.0.1:8080/v1/enhance?width=1920&height=1080&target_fps=60' \
  --output enhanced.mp4
```

`POST /v1/enhance` 接收 MP4 文件的原始字节，支持 `video/mp4` 和 `application/octet-stream`。视频至少需要两帧，上传上限为 1 GiB。`width` 和 `height` 是必填的输出尺寸，各自取 2 到 4096 之间的偶数。`target_fps` 可取 1 到 240，默认 120。

| 可选查询参数 | 范围 | 默认值 | 作用 |
|---|---|---|---|
| `blend` | 0 到 1，含两端 | `0.5` | 混合时增强画面的占比。`0` 取直接缩放的原画面，`1` 取全部增强结果。 |
| `crf` | 0 到 51 的整数 | 跟随服务配置，通常为 x264 CRF 16 | 显式指定 x264 编码质量。数值越低，压缩损失通常越少，文件通常越大。 |

请求同步等待，成功时返回 `200` 和 `video/mp4` 响应体，输入带音轨时一并编码为 AAC。多个调用方可以同时上传。视频通过预检后，按就绪顺序等待空闲 GPU 工作进程。增强结束即释放工作进程，结果可以边下载边处理下一个视频。客户端读取超时应覆盖排队和增强时间。`GET /health` 在增强期间仍可用，返回 `200` 和 `ok`。

每个实例默认同时增强 1 个视频，额外接收 4 个请求。可在 Compose 的 `.env` 中设置 `ENHANCE_WORKERS` 和 `ENHANCE_QUEUE_SIZE`，再运行 `docker compose up -d` 生效。本机运行时也可设置同名环境变量。每个工作进程在每张所选 GPU 上加载自己的模型，并行数应按显存和视频尺寸设置。队列长度可以设为 `0`。

例如 `ENHANCE_WORKERS=2`、`ENHANCE_QUEUE_SIZE=4` 时，最多有 6 个请求处于上传、预检、排队、增强或等待开始回传的阶段。容量用满时，新请求返回 `429`，调用方可稍后重试。已开始回传的结果单独计数，此配置下最多同时回传 6 份。排队期间调用方需保持连接。

增强接口的错误响应为 `{"error":"..."}`。参数错误或空上传返回 `400`，上传连续 60 秒无数据返回 `408`，超出上传上限返回 `413`，Content-Type 不支持返回 `415`，视频预检失败返回 `422`，引擎执行失败返回 `500`。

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

## 许可证

源码以 [MIT](LICENSE) 发布。第三方组件（libtorch、CUDA、FFmpeg、x264）的许可证，以及分发 Docker 镜像时需要满足的 GPL 组件义务，见 [NOTICE](NOTICE)。

## 贡献

开发环境、构建命令、提交前检查和 PR 规范见 [CONTRIBUTING.md](CONTRIBUTING.md)。变更记录见 [CHANGELOG.md](CHANGELOG.md)。安全问题不要开公开 issue，请按 [SECURITY.md](SECURITY.md) 私下报告。
