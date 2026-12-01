# Rust 推理引擎 · 第一步：decode

> 记录日期：2026-12-01
> 目标：用 Rust 重写视频增强链路的第一步 `decode`，并与 `bench/bench_enhance.py` 的原版
> PyAV + torch 实现对比**速度**、**内存**和**输出一致性**。
> 原始 JSON：`docs/results/decode-stage/`。

---

## 1. 结论摘要

| # | 结论 |
|---|---|
| 1 | Rust decode 的输出与原版**逐字节一致**：720p/24 帧、960×960/62 帧两份 dump 的 SHA-256 完全相同，`max_abs=0`。 |
| 2 | 5.13 s / 960×960 素材：`retain` 模式 **0.543 s vs 0.599 s（1.10×）**，峰值 RSS **893 MB vs 1902 MB（2.13× 更低）**。 |
| 3 | 同一素材的 `stream` 模式：**0.328 s vs 0.599 s（1.82×）**，峰值 RSS **251 MB vs 1902 MB（7.57× 更低）**。 |
| 4 | 1 s / 720p 素材：`stream` **0.207 s vs 0.287 s（1.39×）**，RSS **153 MB vs 1100 MB（7.19× 更低）**；`retain` 因进程启动/pipe 固定开销在 **0.88–0.97×** 之间波动，属于短素材的噪声区间。 |
| 5 | 瓶颈已经清楚：`stream` 的 0.328 s 里有 0.324 s 花在 **FFmpeg→Rust 的 RGB24 pipe** 上；转换（0.045 s）已完全被重叠。 |
| 6 | 原版峰值约为 payload 的 **2 倍**（`torch.stack` 的列表 + 拷贝）；Rust `retain` 的 Rust 进程约 **1 倍**（含 FFmpeg 子进程约 1.5 倍），`stream` 约 **0 倍**。 |
| 7 | 当前峰值的主项是 **FFmpeg 子进程（133–235 MB）**，不是 Rust 进程。下一步上 in-process libavcodec 可直接消掉这部分。 |

---

## 2. 实现

Rust crate 在 `rust/`，只实现 `decode` 子命令，无第三方 Rust 依赖。

```
ffmpeg (-threads N, rgb24) ── stdout pipe (1 MiB) ──▶ reader thread
                                                        │ 4 个 frame buffer 循环
                                                        ▼
                                        u8 → f32 LUT（8 线程，逐帧并行）
                                                        │
                                      ┌─────────────────┴─────────────────┐
                                      ▼                                   ▼
                                retain: Vec<f32>                    stream: 单帧 scratch
```

关键点：

1. **FFmpeg 输出 `rgb24`**。容器内 FFmpeg 6.1.1 与 PyAV 18.1 使用同一套 swscale，
   PyAV 的 `frame.to_ndarray("rgb24")` 与 `ffmpeg -pix_fmt rgb24` 在测试素材上逐字节相同。
2. **LUT 转换**。`LUT[i] = i as f32 / 255.0`，256 项；实测与
   `torch.from_numpy(...).float().div_(255.0)` 的 raw f32 完全一致。
3. **reader / converter 重叠**。reader 线程只负责从 pipe 读整帧；主线程用 4 个
   frame buffer 的循环池做转换并写目标。这样 pipe I/O 和颜色转换不再串行。
4. **retain 精确预分配**。按 `nb_frames × H × W × 3` 预留 `Vec<f32>`，不做
   “列表 + stack” 的二次拷贝。
5. **stream 复用单帧 scratch**。Rust 进程 RSS 降到 3–24 MB，为下一阶段流式消费做准备。
6. **可调线程**。`--threads` 控制 FFmpeg 解码线程，`--workers` 控制转换线程。

本机这组素材的最优配置是 `--threads 2 --workers 8`：
FFmpeg auto 线程在 1 s / 720p 上反而更慢，子进程 RSS 也从约 216 MB 降到 133 MB。

---

## 3. 测量方法

全部在 `comfyui-1` 容器内、同一份素材上完成，GPU 主机 CPU 为 Xeon Gold 6430。

- **原版**：`bench/run_bench.sh comfyui-1 ... --stages decode`，即
  `bench_enhance.py` 的 `decode()`：PyAV 解码 → `to_ndarray("rgb24")` →
  `torch.float().div_(255)` → `torch.stack()`。
- **Rust**：`enhance-engine decode`，同一容器、同一 FFmpeg 6.1.1。
- **耗时**：整段 decode 的墙钟时间；不含 ffprobe、模型加载与 dump 写盘。
- **RSS**：每个 run 前写 `/proc/self/clear_refs`，结束后读 `VmHWM`。
  Rust 另起 1 ms 采样线程读 FFmpeg 子进程的 `VmHWM`；表中 `total` 为
  “Rust 进程 + FFmpeg 子进程”的上界（两者可能不同时达到峰值）。
- **稳定性**：复跑采用**每轮交替执行**原版 / Rust retain / Rust stream，720p 跑 10 轮、
  5 s 跑 8 轮，表中取中位数；GPU 主机为共享环境，第一轮批跑与复跑的原始 JSON 都保留。
- **一致性**：两份 raw f32 dump 用 `sha256sum` 与 `compare_f32.py` 比较。

复现：

```sh
# 本地构建
cargo build --release --manifest-path rust/Cargo.toml

# 同步到 GPU 宿主机（bench 脚本会用 docker cp 进容器）
scp rust/target/release/enhance-engine gpu:~/dev/code/enhance-engine/rust-enhance-engine

# GPU 宿主机
cd ~/dev/code/enhance-engine/bench
./run_decode_compare.sh comfyui-1 \
    --video /instance/input/s1_12fps.mp4 \
    --repeat 5 --workers 8 --threads 2 --dump
```

---

## 4. 结果

### 4.1 速度与内存

| 素材 | 模式 | 原版 PyAV | Rust | 速度 | 原版峰值 | Rust 峰值 | 内存 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.00 s / 1280×720 / 24 帧 | retain | 0.287 s | 0.297 s | 0.97× | 1100 MB | 391 MB | 2.81× |
| 1.00 s / 1280×720 / 24 帧 | stream | 0.287 s | **0.207 s** | **1.39×** | 1100 MB | **153 MB** | **7.19×** |
| 5.13 s / 960×960 / 62 帧 | retain | 0.599 s | **0.543 s** | **1.10×** | 1902 MB | 893 MB | 2.13× |
| 5.13 s / 960×960 / 62 帧 | stream | 0.599 s | **0.328 s** | **1.82×** | 1902 MB | **251 MB** | **7.57×** |

说明：

- `retain`：返回全片 `float32` BHWC，语义与原版 `decode()` 完全一致。
- `stream`：逐帧转换后交给下一阶段，不保留整片；这是后续推理引擎实际应使用的形态。
- 1 s `retain` 略慢，主要是 FFmpeg 子进程启动 + pipe 的固定开销；素材拉长到 5 s 后
  `retain` 稳定反超 1.10×。独立复验中 1 s `retain` 还出现过 0.88×，因此不要把
  1 s `retain` 的 0.97× 当作稳定差距；`stream` 在两种长度下都更快。

### 4.2 payload 与峰值 RSS

| 素材 | f32 payload | 原版 payload RSS | Rust retain（Rust 进程） | Rust retain（含子进程） | Rust stream（含子进程） |
|---|---:|---:|---:|---:|---:|
| 720p / 24 帧 | 253 MiB | 481 MB | 257 MB | 391 MB | 153 MB |
| 960×960 / 62 帧 | 654 MiB | 1284 MB | 661 MB | 893 MB | 251 MB |

原版的 `torch.stack()` 在拷贝期间同时持有逐帧 list 和最终 tensor，峰值约为 payload 的 2 倍；
Rust `retain` 的 Rust 进程预分配后约为 1 倍，额外的 ~130–235 MB 来自 FFmpeg 子进程；
`stream` 的 Rust 进程只剩常量级缓冲，峰值由子进程决定。

5 s / 960×960 的峰值拆解：

| 项 | RSS |
|---|---:|
| 原版：torch + PyAV 基线 | 618 MB |
| 原版：decode 峰值 | 1902 MB |
| Rust retain：Rust 进程 | 661 MB |
| Rust retain：FFmpeg 子进程 | 232 MB |
| Rust retain：合计 | 893 MB |
| Rust stream：Rust 进程 | 19 MB |
| Rust stream：FFmpeg 子进程 | 233 MB |
| Rust stream：合计 | 251 MB |

### 4.3 单阶段拆解

Rust 内部计时（中位数）：

| 素材 / 模式 | reader | convert | total | FFmpeg 子进程峰值 |
|---|---:|---:|---:|---:|
| 720p retain | 0.286 s | 0.177 s | 0.297 s | 133 MB |
| 720p stream | 0.203 s | 0.019 s | 0.207 s | 133 MB |
| 5 s retain | 0.540 s | 0.443 s | 0.543 s | 232 MB |
| 5 s stream | 0.324 s | 0.045 s | 0.328 s | 233 MB |

`reader` 与 `convert` 是重叠执行的，二者之和大于 `total`。retain 的 `convert` 明显更贵，
因为它包含整段目标 `Vec<f32>` 的扩容/清零和 page fault；stream 复用单帧 buffer，转换几乎免费。

### 4.4 输出一致性

| 素材 | 帧数 / 形状 | SHA-256 | 结果 |
|---|---|---|---|
| 720p / 24 帧 | `(24,720,1280,3)` f32 | `ca592bf0…ca522a` | `max_abs=0`，bit-identical |
| 960×960 / 62 帧 | `(62,960,960,3)` f32 | `0a0674cb…c0bd` | `max_abs=0`，bit-identical |

### 4.5 容器外运行

`decode` 只依赖 `ffmpeg` / `ffprobe`，不依赖 ComfyUI、PyAV、torch，也不使用 CUDA。
验证容器外运行时，宿主机的 glibc 是 2.35，而当前动态二进制要求 2.39，所以做了一份
静态构建：

```sh
RUSTFLAGS="-C target-feature=+crt-static" \
  CARGO_TARGET_DIR=rust/target-static \
  cargo build --release --target x86_64-unknown-linux-gnu \
  --manifest-path rust/Cargo.toml
# rust/target-static/x86_64-unknown-linux-gnu/release/enhance-engine
# static-pie, 约 1.8 MB
```

在 GPU 宿主机直接执行（素材路径是容器 `/instance` 的 bind mount 源目录）：

```sh
/tmp/enhance-engine-static decode \
  --input /mnt/ai_generate/comfy/user1/input/bench_1s_lemon.mp4 \
  --repeat 5 --workers 8 --threads 2
```

| 运行位置 | FFmpeg | retain | stream | retain 峰值 | stream 峰值 |
|---|---|---:|---:|---:|---:|
| `comfyui-1` 容器内 | 6.1.1 | 0.297 s | 0.207 s | 391 MB | 153 MB |
| GPU 宿主机、容器外 | 4.4.2 | 0.338 s | 0.261 s | 346 MB | 98 MB |

- 容器外 dump 与容器内 PyAV 参考仍然 **SHA-256 完全相同**（`ca592bf0…ca522a`，`max_abs=0`）。
- 宿主机峰值更低，是因为 FFmpeg 4.4 子进程约 84 MB；容器内 6.1.1 子进程约 133 MB。
- 速度差异不是同一 FFmpeg 版本的 A/B：宿主机 PyAV/torch 不可用，且 FFmpeg 版本不同；
  这里的结论是**可移植性**，不是性能排名。
- 生产上可以把 decode 作为独立 CPU worker 跑在宿主机/另一容器里，GPU 阶段再进入
  CUDA 进程；两条链路之间用流式 buffer 传递即可。

---

## 5. 瓶颈与下一步

1. **pipe 是 stream 的当前上限**。5 s stream 总 0.328 s，reader 0.324 s；转换已隐藏。
   想继续提速，需要把 FFmpeg 从子进程改成 in-process（libavcodec FFI），
   同时消除 pipe 拷贝和 133–235 MB 的子进程 RSS。
2. **1 s retain 的固定成本**。短素材上子进程启动占比高；in-process 后这部分也会消失。
3. **RGB24 是 3 B/像素**。若改成 `yuv420p` 管道（1.5 B/像素）可把 pipe 量减半，
   但需要在 Rust 里复刻 swscale 的色度上采样与 BT.709 limited-range 转换，
   很难保持 bit-identical；适合作为 in-process 之后的第二方案。
4. **下一步应进入 upscale**。decode 只占整链的 1–2 %；RealESRGAN 的 `per_batch`
   和 `torch.stack` 才是原版 14.7 GB 显存与长任务 RSS 的主因。

---

## 6. 文件

| 文件 | 作用 |
|---|---|
| `rust/src/main.rs` | CLI、run 循环、JSON 报告 |
| `rust/src/decode.rs` | ffprobe、FFmpeg 子进程、reader/convert 流水线 |
| `rust/src/metrics.rs` | RSS/HWM 读取、子进程 HWM 采样 |
| `bench/decode_ref.py` | 原版 decode 的独立参考实现（可 dump） |
| `bench/run_decode_compare.sh` | 宿主机一键对比 + bit-exact 检查 |
| `bench/compare_decode.py` | 两份 JSON 的速度 / 内存对比 |
| `bench/compare_f32.py` | 容器内 raw f32 逐元素比较 |
| `docs/results/decode-stage/rerun/` | 交替复跑的原始 JSON（本文主表） |
| `docs/results/decode-stage/*.json` | 第一轮批跑 JSON |
| `docs/results/decode-stage/host/` | 容器外静态二进制在 GPU 宿主机上的 JSON |

原始 JSON（复跑，主表）：

| 文件 | 内容 |
|---|---|
| `rerun/py_720p.json` | 原版 720p/1 s，10 轮 |
| `rerun/py_5s.json` | 原版 960×960/5.13 s，8 轮 |
| `rerun/rs_720p.json` | Rust retain 720p，10 轮 |
| `rerun/rs_720p_stream.json` | Rust stream 720p，10 轮 |
| `rerun/rs_5s.json` | Rust retain 5.13 s，8 轮 |
| `rerun/rs_5s_stream.json` | Rust stream 5.13 s，8 轮 |
| `host/retain_720p.json` | 容器外 retain 720p，5 轮 |
| `host/stream_720p.json` | 容器外 stream 720p，5 轮 |

