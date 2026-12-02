# enhance-engine

用 Rust 重写视频增强链路的推理引擎，目标是在保持输出质量的同时降低耗时和内存占用。

当前覆盖：

```
decode -> RealESRGAN x2 upscale -> fused resize/blend post
       -> RIFE v4.26 interp -> fps resample -> H.264 encode
```

运行时不需要 Python；依赖 libtorch/cuDNN 和 ffmpeg。

## 版本管理

正式发布统一使用 `主版本.次版本.修订号` 三段数字。当前版本 `0.1.2` 对应 Git 标签 `0.1.2` 和 Docker 镜像 `enhance-engine:0.1.2`。后续修复递增修订号。

发布时更新 `rust/Cargo.toml` 的包版本、`rust/Cargo.lock` 的引擎条目、`compose.yaml` 的镜像标签和 Dockerfile 的 `org.opencontainers.image.version`。在 GPU 主机验证 `docker compose exec api enhance-engine --version` 和 `/health` 后，为该发布提交创建同号的 Git 附注标签。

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

默认使用宿主机 GPU `0`，端口只发布到 `127.0.0.1:18080`。可在 `compose.yaml` 同目录的 `.env` 中设置 `GPU_DEVICE`、`MODEL_DIR`、`HTTP_PORT` 和 `BIND_ADDRESS`。同一 Docker 主机上的其他容器加入 `enhance-engine_default` 网络后，可通过 `http://api:8080` 调用。用 `docker compose logs -f api` 查看服务日志。

### 本机运行

在能运行 `chain` 的 GPU 环境中，用 `server` feature 构建。它包含整链所需的 `upscale` 和 `resize`。启动时指定两份导出权重，可用 `--gpu` 选择 CUDA 设备，默认设备为 `0`。

```sh
cargo build --release --manifest-path rust/Cargo.toml --features server
rust/target/release/enhance-engine serve \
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
| `crf` | 0 到 51 的整数 | `16` | H.264 编码质量。数值越低，压缩损失通常越少，文件通常越大。 |

请求同步等待，成功时返回 `200` 和 `video/mp4` 响应体，输入带音轨时一并编码为 AAC。多个调用方可以同时上传。视频通过预检后，按就绪顺序等待空闲 GPU 工作进程。增强结束即释放工作进程，结果可以边下载边处理下一个视频。客户端读取超时应覆盖排队和增强时间。`GET /health` 在增强期间仍可用，返回 `200` 和 `ok`。

每个实例默认同时增强 1 个视频，额外接收 4 个请求。可在 Compose 的 `.env` 中设置 `ENHANCE_WORKERS` 和 `ENHANCE_QUEUE_SIZE`，再运行 `docker compose up -d` 生效。本机运行时也可设置同名环境变量。每个工作进程在所选 GPU 上加载自己的模型，并行数应按显存和视频尺寸设置。队列长度可以设为 `0`。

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
