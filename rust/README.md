# enhance-engine (Rust)

视频增强推理引擎的 Rust 实现。当前已实现 **decode、upscale、resize/blend/post、
RIFE interp、H.264 encode**；decode 把视频解成归一化的 `float32` RGB 帧
（BHWC，`[0,1]`），与原版 `bench_enhance.py` 的 `decode()` 逐字节一致。

完整对比数据见 [`../docs/rust-decode-stage.md`](../docs/rust-decode-stage.md)。

## 构建

```sh
cargo build --release
# 产物：rust/target/release/enhance-engine
```

静态构建（可在没有 Rust/较老 glibc 的机器上直接跑，只依赖 `ffmpeg`/`ffprobe`）：

```sh
RUSTFLAGS="-C target-feature=+crt-static" \
  CARGO_TARGET_DIR=rust/target-static \
  cargo build --release --target x86_64-unknown-linux-gnu
# 产物：rust/target-static/x86_64-unknown-linux-gnu/release/enhance-engine
```

## 用法

```sh
# 物化全部 f32 帧，语义与原版 decode 相同（用于对照）
./target/release/enhance-engine decode \
    --input /instance/input/bench_1s_lemon.mp4 \
    --repeat 5 --workers 8 --threads 2 \
    --json /tmp/rs.json

# 流式：逐帧转换后丢弃，内存 O(帧)，供下一阶段消费
./target/release/enhance-engine decode \
    --input /instance/input/bench_1s_lemon.mp4 \
    --mode stream --repeat 5 --workers 8 --threads 2

# 导出一份 raw little-endian f32 BHWC，用于逐字节对比
./target/release/enhance-engine decode \
    --input /instance/input/bench_1s_lemon.mp4 \
    --dump-f32 /tmp/rs.f32 --hash
```

主要参数：

| 参数 | 说明 |
|---|---|
| `--mode retain` | 保留全部帧（默认，对应原版行为） |
| `--mode stream` | 不保留帧，只做解码 + f32 转换；引擎后续应使用该模式 |
| `--workers N` | 颜色转换线程数，默认 `min(CPU, 8)` |
| `--threads N` | FFmpeg 解码线程数，默认自动；本机 720p/960p 测试 `2` 最优 |
| `--limit-frames N` | 只解前 N 帧 |
| `--json FILE` | 输出 JSON 报告（每个 run 的时间 / RSS / 子进程 RSS） |
| `--dump-f32 FILE` | retain 模式下导出 raw f32 |

## 实现

```
ffmpeg (-threads 2, rgb24) ── stdout pipe (1 MiB) ──▶ reader thread
                                                        │ 4 个 frame buffer 循环
                                                        ▼
                                        f32 LUT 转换（8 线程，逐帧并行）
                                                        │
                                      ┌─────────────────┴─────────────────┐
                                      ▼                                   ▼
                                retain: Vec<f32>                    stream: 单帧 scratch
```

- `rgb24` 由容器内的 FFmpeg 输出，PyAV 的 `to_ndarray("rgb24")` 走同一套 swscale，
  因此像素在进入 f32 转换前已经一致。
- `u8 → f32` 用 256 项 LUT（`i as f32 / 255.0`），已验证与 `torch.div_(255.0)`
  的输出 **bit-identical**。
- reader 线程与转换重叠：5 s 素材上 pipe 读取 0.324 s，转换 0.045 s，总耗时 0.328 s。
- `retain` 会预分配整段 f32，峰值约为 payload 的 1 倍；原版 `torch.stack`
  在列表 + 拷贝期间约为 2 倍。
- `stream` 的 Rust 进程常驻约 3–24 MB；当前峰值由 FFmpeg 子进程（约 133–235 MB）决定。

## 已知边界

- 解码通过 FFmpeg **子进程**完成，存在进程启动与 pipe 拷贝开销；1 s 短片的 retain
  模式因此略慢于 PyAV。下一步可改用 in-process libavcodec（FFI）。
- `--threads 2` 是 720p/960p 这组素材的最优值；4K 或更长素材建议重新扫
  `--threads 2/4/8`。FFmpeg auto 线程在小素材上反而更慢、更吃内存。
- 输出帧 bit-identical 的前提是 FFmpeg/PyAV 都使用 swscale 的 rgb24 路径。
- `--mode stream` 目前只做“解码 + 转换 + 丢弃”，下一阶段接入 upscale 后才是完整的流式引擎。
- 本次二进制在开发机（glibc 2.43）构建，所需最高符号为 `GLIBC_2.39`；
  验证容器 `comfyui-1` 是 glibc 2.39。换到更老的环境请用上面的静态构建，
  或在目标环境内构建。

## upscale（RealESRGAN x2）

第二步 `upscale` 用 `tch` 直接链接容器里的 libtorch，原生实现 RRDBNet。
它需要 `--features upscale`，默认构建仍保持 decode-only：

```sh
export LIBTORCH_USE_PYTORCH=1
export LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
cargo build --release --features upscale
```

先把原 state dict 导出成 tch 可加载的 `.pt`：

```sh
python bench/export_esrgan_weights.py --out /tmp/real_esrgan_x2.pt
```

运行：

```sh
./target/release/enhance-engine upscale \
    --input-f32 /tmp/input.f32 --width 1280 --height 720 --frames 24 \
    --model /tmp/real_esrgan_x2.pt \
    --per-batch 1 --precision half --nvml-index 0 --repeat 3
```

- 输出与 PyTorch 原版逐字节一致（`max_abs=0`）。
- 720p/24 帧：Rust 4.462 s vs PyTorch 4.106 s（0.92×，多次 0.84–0.92×）；
  主机峰值 RSS 2208 MB vs 4739 MB（2.15× 更低）；GPU 峰值基本持平。
- `--cudnn-benchmark` / `--warmup` 可用，但本组测试没有收益。
- 完整数据与瓶颈分析见 `docs/rust-upscale-stage.md`。

## resize / blend / fused post

upscale 之后的两段 CPU 后处理也已在 Rust 中实现（`--features resize`，不需要 CUDA）：

```sh
cargo build --release --features resize

# 只做 Lanczos resize
./target/release/enhance-engine resize \
    --input-f32 /tmp/upscaled.f32 --src-width 2560 --src-height 1440 \
    --width 1920 --height 1080 --frames 24 --workers 8

# resize original + blend
./target/release/enhance-engine blend \
    --original-f32 /tmp/original.f32 --enhanced-f32 /tmp/resized.f32 \
    --src-width 1280 --src-height 720 \
    --width 1920 --height 1080 --frames 24 --factor 0.5 --workers 8

# 融合：original 与 upscaled enhanced 各自 resize 后直接 blend
./target/release/enhance-engine post \
    --original-f32 /tmp/original.f32 --enhanced-f32 /tmp/upscaled.f32 \
    --src-width 1280 --src-height 720 \
    --enhanced-width 2560 --enhanced-height 1440 \
    --width 1920 --height 1080 --frames 24 --factor 0.5 --workers 8
```

- 使用 `fast_image_resize` Lanczos3，保留与原版一致的 `uint8` 往返。
- resize 19.8×、blend 13.8×、融合 post 25.2×，主机峰值 RSS 低 2–3×。
- 数值不是 bit-identical：PSNR 59.6 / 70.1 / 64.3 dB，`max_abs ≤ 4/255`。
- 完整数据见 `docs/rust-post-stage.md`。

## interp（RIFE v4.26）

补帧用两种后端实现，都需要 `--features "resize upscale"`（`tch` + 容器 libtorch）：

- `--model`：Rust 原生逐算子实现，加载 `export_rife_weights.py` 导出的 `.pt`；
- `--jit`：加载 `export_rife_script.py` 导出的 fp16 TorchScript 整图，一个 pair 一次 FFI。
  JIT 模块是 fp16 的，必须搭配 `--precision half`（默认）。

```sh
# 原生权重 / TorchScript 整图
python bench/export_rife_weights.py --out /tmp/rife.pt
python bench/export_rife_script.py --height 1080 --width 1920 \
    --out /tmp/rife_1080p.pt

# 纯 Rust 后端
./target/release/enhance-engine interp \
    --input-f32 /tmp/post.f32 --width 1920 --height 1080 --frames 24 \
    --multiplier 6 --model /tmp/rife.pt \
    --batch 3 --warmup --repeat 6 --json /tmp/native.json

# TorchScript 后端（默认融合；小图严格回归加 --no-jit-fuse）
./target/release/enhance-engine interp \
    --input-f32 /tmp/post.f32 --width 1920 --height 1080 --frames 24 \
    --multiplier 6 --jit /tmp/rife_1080p.pt \
    --batch 3 --warmup --repeat 6 --json /tmp/jit.json
```

- 1080p、24 帧、×6：Python 3.152 s → Rust native 1.469 s（2.15×）/ jit 1.336 s（2.36×）；
  主机峰值 RSS 5527 MB → 4712/4741 MB。
- ×2：Python 0.874 s → native 0.421 s（2.07×）/ jit 0.453 s（1.93×）。
- PSNR：×6 83.06/83.08 dB，×2 83.56/83.23 dB（对 Python eager，fp16 数值噪声）。
- `--warmup` 会完整跑一遍未计时的补帧，覆盖所有 batch 形状和输出 buffer；正式测速务必带上。
- JIT 默认开启 TensorExpr 融合；64×64 小图融合会改变 fp16 数值，需要严格回归时用 `--no-jit-fuse`。
- 完整数据与瓶颈分析见 `docs/rust-interp-stage.md`。

## encode（H.264）

`encode` 用 Rust 逐帧转换 raw f32 → rgb24，再通过 pipe 调用 ffmpeg/libx264。
运行时不需要 Python，默认构建即可使用：

```sh
./target/release/enhance-engine encode \
    --input-f32 /tmp/interp.f32 --width 1920 --height 1080 --frames 139 \
    --fps 120 --crf 16 --output /tmp/out.mp4 \
    --repeat 2 --json /tmp/encode.json
```

- 1080p、139 帧、120 fps、crf=16：Python 3.890 s → Rust 3.977 s（0.98×）；
  主机峰值 RSS 3803 → 3679 MB；本次单次对比 MP4 **bit-identical**
  （x264 多线程重复运行不保证字节一致）。
- 瓶颈是 libx264，不是 Rust 转换；两边几乎全部时间都在编码器内。
- 可选 `--audio-source`：视频编码与 AAC 音频封装在同一 ffmpeg 进程内完成，
  不再生成 silent 临时文件或复制整段视频流。
- 完整数据见 `docs/rust-encode-stage.md`。

## chain（整链）

`chain` 在单个 Rust 进程里串起 decode → upscale → fused post → RIFE interp →
resample → encode，运行时不需要 Python。需要 `--features "upscale resize"`。

```sh
LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH \
  ./target/release/enhance-engine chain \
    --input /instance/input/bench_1s_lemon.mp4 \
    --output /tmp/out.mp4 --width 1920 --height 1080 --target-fps 120 \
    --upscale-model /tmp/real_esrgan_x2.pt \
    --interp-model /tmp/rife_v4.26.pt \
    --per-batch 1 --interp-batch 3 --warmup \
    --json /tmp/chain.json
```

- 1080p/120、24 帧输入：Python 24.743 s / 8208 MB → Rust 17.984 s / 2938 MB
  （1.38× 更快，主机峰值 RSS 2.79× 更低，默认 chunk=8、带音频；3 次中位数）。
- 输出 120 帧；与 Python 解码后视频 PSNR 约 50.7 dB（Lanczos/fp16/x264 差异）。
- decode、upscale 和 post 内部使用 RGB24；模型输入在 GPU 上归一化，不再把整片
  原始视频物化成 f32。
- interp 按 batch 将结果直接转成 u8，通过 2 帧有界队列交给独立编码线程；resample
  只发送最终需要的帧，不再物化整个 chunk 的 f32 插值结果。
- 当 `target-fps / source-fps` 不是整数时，只计算最终重采样会选中的 RIFE 时间步。
- 分块插帧按输出索引筛选原帧，只对需要送入编码器的原帧执行 FP32 到 RGB24 的转换。
- `chain` 和 `upscale` 支持 `--upscale-channels-last`，以 channels-last 内存布局执行超分卷积，默认关闭。在 RTX 6000D 上，24 帧 720p 输入转 1080p60（FP16、`--per-batch 1`），开启后超分从 3.18 秒降至 2.36 秒，整链从 5.14 秒降至 4.37 秒。两组各跑三次，取中位数，计时排除预热。不同布局可能产生细微的浮点舍入差异。
- chunk 边界复用上一块最后一帧的 post 结果，不再重复执行该帧的 upscale/post。
- `--decode-threads 2` 是默认值，`0` 恢复 FFmpeg 自动线程。
- `--warmup` 创建的模型实例会直接用于正式运行，不再重复加载。
- 默认对 >32 帧素材启用流式 decode：5 秒 `73.1 s / 3.20 GB`，
  10 秒 `137.4 s / 3.22 GB`；短素材自动走 retain-chunk，`--no-stream-decode` 可强制关闭。
- 4K（1 秒 / 120 fps / chunk=8）：`60.0 s / 6.84 GB`，120 帧。
- 完整数据见 `docs/rust-chain-stage.md`。

分块模式的 `interp_seconds` 排除向编码器提交帧的耗时。`encode_enqueue_seconds`
记录复制和入队的总耗时，其中 `encode_queue_wait_seconds` 是队列已满时等待空位的时间。
`encode_finish_seconds` 记录提交最后一帧后等待队列排空、FFmpeg 退出和替换输出文件的时间。
`encode_seconds` 是入队和收尾两项之和。后台 FFmpeg 的编码工作可以与解码、超分、
后处理和插帧重叠。输出帧数取自 FFmpeg，短音轨触发 `-shortest` 时可能少于提交帧数。

