# Rust 推理引擎 · 整链集成

`chain` 把原链路放进一个 Rust 进程：

```
decode → RealESRGAN x2 upscale → fused resize/blend post
       → RIFE native interp → fps resample → H.264 encode
```

运行时不启动 Python；使用 libtorch/cuDNN、fast_image_resize 和 ffmpeg C 库。

## 1. 实现

入口：`rust/src/pipeline.rs`。

- decode：流式/retain 内部帧统一为 RGB24，只有独立单阶段兼容接口保留 f32；
- upscale：`run_rgb24()` 先传 u8 到 GPU，再执行归一化和 fp16 转换，默认 `per_batch=1`；
- post：`post_rgb24_frames()`，把 original 和 enhanced 各自 resize 到目标尺寸后融合，
  不物化两份中间 resize 结果；
- interp：`InterpRunner::run_with_prefix_to()`，RIFE native，×6，默认 `interp_batch=3`；
  batch 结果在 GPU 上转 u8 后立即回传；
- resample：只生成帧索引，不复制整段视频；
- RIFE 只对最终 resample 会选中的时间步执行前向，目标帧率低于插值帧率时跳过无效计算；
- encode：`AsyncEncoder` 使用 2 帧有界队列，在独立线程中把 RGB24 写入 ffmpeg/libx264。

整链没有临时 raw f32 文件；interp 输出不再整块物化，编码从第一个插值 batch 开始运行。
chunk 间复用上一块最后一帧的 post 结果，音频与视频在一次 ffmpeg 调用中完成封装。

## 2. 性能

输入：`/instance/input/bench_1s_lemon.mp4`，1280×720、24 帧、23.999808 fps；
输出：1920×1080、120 帧、120 fps、crf=16。

| 实现 | 总耗时 | 主机峰值 RSS | 输出 |
|---|---:|---:|---:|
| Python `bench_enhance.py`（per_batch=1） | 24.743 s | 8207.5 MB | 120 帧 1.1 MB |
| Rust `chain`（per_batch=1，warmup，chunk=8，默认带音频） | **17.984 s** | **2937.9 MB** | 120 帧 1.1 MB |

相对原版：**1.38× 更快，主机峰值 RSS 2.79× 更低**（最近 3 次中位数）。
`--warmup` 的 0.815 s 在计时外。

分阶段：

| 阶段 | Python | Rust |
|---|---:|---:|
| decode | 0.264 s | 0.364 s |
| upscale | 4.207 s | 5.504 s |
| lanczos + blend | 7.766 + 3.346 s | 0.397 s（融合 post） |
| interp | 3.414 s | 5.949 s |
| resample | — | ~0 s（只算索引） |
| encode | 5.746 s | 5.275 s |

说明：

- Python 的总耗时不含 2.39 s 模型加载；Rust 的 `total_seconds` 包含阶段内模型加载，
  但 warmup 在计时外，所以这里的 1.38× 是偏保守的。
- Rust 的 post 融合是整链最大收益：Python 的 PIL Lanczos + blend 合计约 11.1 s，
  Rust 只有约 0.39 s。
- 历史结果按旧实现采集。默认按 8 个源帧分块；当前实现缓存块边界 post 帧，
  不再重新 upscale/post 边界帧，RIFE 输出不会重复或丢帧。
  1 秒素材跨负载跑多次为 14.2–19.3 s；最近 3 次为 17.7–18.5 s，
  中位数 18.0 s，峰值稳定在约 2.94 GB。
- 5 秒素材：全物化 `73.759 s / 20814.8 MB`；chunk=24 `77.102 s / 7282.4 MB`；
  chunk=8 `67.809 s / 3990.8 MB`。
- 10 秒素材：chunk=8 `138.950 s / 5234.1 MB`，时间近似线性，内存只随
  仍保留的原始帧缓慢增长。

### 4K 压测

1 秒 / 24 帧输入，输出 3840×2160 / 120 fps，chunk=8、warmup、带音频：

```
total 60.009 s, host peak 6838.8 MB, 120 frames
decode 0.348 / upscale 5.434 / post 1.138 /
interp 25.676 / resample 0.000 / encode 25.877
```

4K 下 interp 和 encode 各占约 43%，内存仍由 chunk 限制在约 6.8 GB。
- 流式 decode（默认对 >32 帧素材启用）：
  - 5 秒：`73.121 s / 3203.9 MB`（模型跨 chunk 复用）；
  - 10 秒：`137.437 s / 3216.0 MB`；
  - 原始帧不再整段保留，10 秒峰值只比 5 秒高约 12 MB。
- 模型复用后 5 秒流式从 `73.762 s` 略降到 `73.121 s`，10 秒从 `141.667 s`
  降到 `137.437 s`；峰值因模型常驻从 `3060 MB` 升到约 `3.2 GB`。
- 短素材（≤32 帧）仍走 retain-chunk，避免流式 decode 的管道开销；可用
  `--no-stream-decode` 强制关闭流式 decode。
- 流式路径需要已知总帧数（probe 的 `nb_frames` 或 `--limit-frames`）；两者都没有时
  会回退到 retain-chunk。

### 2026-12-02 优化复测

当前实现改用 RGB24 内部帧、GPU 端 u8 输出、按需 RIFE 时间步、chunk 边界复用和
异步 x264 写入。下表在同一台 RTX 6000D、同一容器内，用新旧二进制对照：

| 场景 | 旧版 | 当前 | 加速 | 旧峰值 RSS | 当前峰值 RSS | 输出 |
|---|---:|---:|---:|---:|---:|---:|
| 1080p / 120，24 帧，3 次中位数 | 15.204 s | **5.826 s** | **2.61×** | 2941 MB | **1669 MB** | 120 帧 |
| 1080p / 120，241 帧 | 141.502 s | **49.232 s** | **2.87×** | 3247 MB | **1693 MB** | 1205 帧 |
| 4K / 120，24 帧 | 39.467 s | **13.375 s** | **2.95×** | 6842 MB | **2677 MB** | 120 帧 |
| 1080p / 60，24 帧 | 10.798 s | **5.349 s** | **2.02×** | 2443 MB | **1675 MB** | 60 帧 |

新旧输出解码后 PSNR 分别为 50.85–50.99 / 49.43 / 53.10 / 51.26 dB。
同一新版重复运行之间约 50.97 dB，差异与 x264 多线程调度相当。
1 秒场景为旧/新交替 3 轮取中位数，其余场景为单轮对照。

本次归档：

- `docs/results/chain-stage/optimized_1s.json`
- `docs/results/chain-stage/optimized_10s.json`
- `docs/results/chain-stage/optimized_4k.json`
- `docs/results/chain-stage/optimized_60fps.json`
- `docs/results/chain-stage/baseline_1s_rerun.json`
- `docs/results/chain-stage/baseline_10s_rerun.json`
- `docs/results/chain-stage/baseline_4k_rerun.json`
- `docs/results/chain-stage/baseline_60fps_rerun.json`
- `docs/results/chain-stage/optimized_compare.txt`

### 与 Python 原版对比

使用同一容器、同一原始 Python 参考脚本 `bench/bench_enhance.py`、相同输入、
`per_batch=1`、fp16、CRF 16 和音频输出重新测量：

| 场景 | Python | 当前 Rust | 加速 | Python RSS | Rust RSS | 内存降低 | PSNR | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p / 120，1 秒，3 次中位数 | 15.265 s | **5.826 s** | **2.62×** | 8216 MB | **1669 MB** | **4.92×** | 50.69 dB | 0.9947 |
| 1080p / 120，10 秒 | 148.621 s | **49.232 s** | **3.02×** | 72278 MB | **1693 MB** | **42.69×** | 49.15 dB | 0.9939 |
| 4K / 120，1 秒 | 42.889 s | **13.375 s** | **3.21×** | 28318 MB | **2677 MB** | **10.58×** | 52.90 dB | 0.9964 |
| 1080p / 60，1 秒 | 12.680 s | **5.349 s** | **2.37×** | 5150 MB | **1675 MB** | **3.08×** | 51.09 dB | 0.9950 |

Python 和 Rust 的模型加载/warmup 都在总耗时外。Python 单次运行统计进程 RSS；
Rust 同为进程 RSS，但内部改为逐 batch/逐帧流式，峰值不再随全片长度线性物化。
PSNR 为 Python 输出与当前 Rust 输出解码后的整段比较。
Python 对旧 Rust 与 Python 对当前 Rust 的 PSNR 差异不超过 0.04 dB，说明本轮优化
没有引入可测的质量回退；剩余差异来自原有 Lanczos、fp16 和 x264 路径。

Python 原始 JSON：

- `docs/results/chain-stage/python_1s_rerun.json`
- `docs/results/chain-stage/python_10s_rerun.json`
- `docs/results/chain-stage/python_4k_rerun.json`
- `docs/results/chain-stage/python_60fps_rerun.json`

## 3. 正确性

解码 Python/Rust 两个 MP4 后比较：

```
PSNR y=49.482 dB u=54.573 dB v=55.617 dB average=50.681 dB
```

差异来自：

- `fast_image_resize` 与 PIL Lanczos 不是 bit-identical（单阶段 PSNR 约 64 dB）；
- RIFE fp16 的数值噪声（单阶段 PSNR 约 83 dB）；
- x264 多线程编码本身不保证重复运行字节一致。

因此整链对比使用解码后的视频 PSNR，而不是 MP4 哈希。

## 4. 复现

```sh
docker exec -w /tmp/vebench comfyui-1 bash -lc '
  LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH \
  ./twixt-full chain \
    --input /instance/input/bench_1s_lemon.mp4 \
    --output /tmp/vebench/out/chain_full.mp4 \
    --width 1920 --height 1080 --target-fps 120 \
    --upscale-model /tmp/vebench/out/real_esrgan_x2.pt \
    --interp-model /tmp/vebench/out/rife_v4.26.pt \
    --per-batch 1 --interp-batch 3 --chunk-frames 8 \
    --warmup \
    --json /tmp/vebench/out/chain_full.json'
```

Python 参考：

```sh
docker exec -w /opt/comfyui -e PYTHONPATH=/opt/comfyui comfyui-1 \
  python /tmp/vebench/bench_enhance.py \
    --video /instance/input/bench_1s_lemon.mp4 \
    --resolution 1080p --target-fps 120 \
    --per-batch 1 --repeat 1 \
    --json /tmp/vebench/out/py_chain.json
```

视频 PSNR：

```sh
docker exec comfyui-1 ffmpeg -v info \
  -i /tmp/vebench/out/bench_1s_lemon_1920x1080_120fps.mp4 \
  -i /tmp/vebench/out/chain_full.mp4 \
  -lavfi '[0:v][1:v]psnr' -f null -
```

## 5. 结果文件

- `docs/results/chain-stage/py_chain.json`
- `docs/results/chain-stage/chain_full.json`（全物化版本）
- `docs/results/chain-stage/chain_full2.json`（内存优化版本）
- `docs/results/chain-stage/chain_full_audio.json`（带音频、无 warmup）
- `docs/results/chain-stage/chain_warm.json`（warmup 主结果）
- `docs/results/chain-stage/chain_default8b.json`（chunk=8 主结果）
- `docs/results/chain-stage/chain_5s_chunk8.json`
- `docs/results/chain-stage/chain_10s_chunk8.json`
- `docs/results/chain-stage/chain_stream_1s.json`
- `docs/results/chain-stage/chain_stream_5s.json`
- `docs/results/chain-stage/chain_stream_5s_reuse.json`
- `docs/results/chain-stage/chain_stream_10s.json`
- `docs/results/chain-stage/chain_stream_10s_reuse.json`
- `docs/results/chain-stage/chain_4k_1s.json`
- `docs/results/chain-stage/chain_accept.json`（最终验收 run）
- `docs/results/chain-stage/compare.txt`

## 6. 下一步

- 复用 chunk 间的 upscale/interp 模型实例，减少每块模型加载；
- decode 与 chunk 计算重叠：尝试过“独立解码线程 + 有界 channel”，但在当前
  ffmpeg/torch 组合下出现长时间阻塞，已回退到稳定的同步流式路径；后续需要
  更细的线程栈/超时诊断再启用。
- 4K/竖屏/更长素材压测；
- 音频链：当前 `--no-audio` 已验证；默认会从源视频封装 AAC；
- 若 encode 仍需提速，单独评估 NVENC / x264 preset，不和当前 bit-identical 目标混在一起。

## 7. 单视频多卡实测（2026-12-02）

在 `ssh gpu` 的独立测试容器内，使用两张 NVIDIA RTX 6000D。单卡为宿主机 GPU 1，双卡为 GPU 1 和 GPU 2。输入取自 `2f94364958b863b949c4b605f92617de_raw.mp4`，源尺寸 1344×768，24 fps，带 AAC 音轨。截取命令如下。

```sh
ffmpeg -i 2f94364958b863b949c4b605f92617de_raw.mp4 -t 4.042 \
  -c:v libx264 -threads 4 -preset fast -crf 16 -c:a aac input.mp4
```

容器内分别运行 `chain --gpu 0` 和 `chain --gpu 0,1`，使用相同的 fp16 模型、`--target-fps 60 --output-fps 60 --crf 16`，4K 另加 `--limit-frames 48`。各配置交错运行三次，每次启动新进程。表中是 `docker exec` 端到端墙钟中位数，包含初始化、解码、双模型推理、x264 编码和音频封装。

| 输出 | 源帧数 | 成片帧数 | 单卡 | 双卡 | 加速比 | 单卡 / 双卡成片 PSNR |
|---|---:|---:|---:|---:|---:|---:|
| 1920×1080 / 60 fps | 98 | 243 | 23.79 s | 14.26 s | 1.67× | 52.97 dB |
| 3840×2160 / 60 fps | 48 | 120 | 33.52 s | 30.56 s | 1.10× | 56.48 dB |

4K 的三次单卡耗时为 27.59–34.58 s，双卡为 29.01–32.92 s，两组区间有重叠。双卡 4K 首轮等待编码队列约 9.97 s，结束编码另耗时约 5.01 s。

两组的单、双卡输出具有相同的帧数、帧率、音视频时长和解码音轨哈希。1080p 三轮双卡任务中，宿主机均采集到同一个引擎 PID 出现在两张 GPU 上。1080p 单卡重复两次的成片 PSNR 为 53.16 dB。同一素材通过双卡 HTTP 接口返回 200，耗时 14.78 s，输出 243 帧。

另用 CRF 0 对照逐帧输出。59.94 fps、分块大小为 3 的测试中，单卡对双卡的最低逐帧 PSNR 为 79.46 dB。关闭插帧并降到 12 fps 时，解码后的 5 帧逐字节一致。无总帧数的 MKV 用预热和 95 fps 重采样输出 44 帧，最低逐帧 PSNR 为 80.72 dB。另验证了重复卡号、不可见卡号和模型加载失败时的错误退出及已有输出文件保护。

各次计时、主进程峰值内存和质量对照保存在 [双卡实测数据](results/chain-stage/multi_gpu_1080p_4k.json)。

## 8. 四卡 4K60 与 NVENC

2026-12-02，在同一台共享主机的 RTX 6000D 上，依次选用宿主机 GPU 4、4–5、4–7，处理上一节素材的前 48 个源帧，每次生成 120 帧 3840×2160 / 60 fps 视频。每组运行三次。下表记录宿主机从启动 `docker exec` 到命令退出的中位数，括号内是最短和最长耗时。每次运行都重新加载模型。

| 实现与编码设置 | 单卡耗时（秒） | 双卡耗时（秒） | 四卡耗时（秒） |
|---|---:|---:|---:|
| 原实现，x264 CRF 16 | 31.78（22.17–52.58） | 25.86（24.59–57.53） | 15.37（15.33–43.00） |
| 优化后，x264 CRF 16 | — | — | 12.34（11.19–13.39） |
| 优化后，NVENC CQ 23 | 21.28（21.24–21.32） | 17.30（16.69–18.28） | 11.42（10.96–11.71） |

原实现的 GPU 并行处理超分和插帧，所有结果进入同一条 FFmpeg 编码链。每个 4K RGB24 帧约 23.7 MiB，120 帧要向 FFmpeg 输送 2.78 GiB。多卡分块还受输出缓冲区预算限制，此例每块只有一个源帧，原实现向下一张卡交接时每次都另外复制约 94.9 MiB 的浮点 RGB 数据。原版四卡的三次编码队列等待分别为 32.04、0.52、0.42 秒。阶段会重叠，单次最长等待不能视为每条视频可节省的时间。旧版的一次单卡和一次双卡测量与测试镜像编译重叠，各轮宿主机负载也有波动。

优化版在单帧块间共享只读边界帧，在顺序输出时把已经分配的 RGB24 帧直接交给异步编码器。`--nvenc-cq 23` 将 H.264 编码交给所选第一张卡的 NVENC，使用 `p5`、HQ 和 VBR CQ，软件色彩转换使用 8 个 FFmpeg 滤镜线程。四卡新版的编码收尾中位数从 x264 的 1.21 秒降到 NVENC 的 0.42 秒。四卡主进程峰值 RSS 的中位数分别为原版 x264 2930 MiB、新版 x264 2607 MiB、新版 NVENC 2612 MiB。每轮四卡测试均采样到同一个推理进程同时出现在四个 GPU UUID 上。

质量对照使用独立一次四卡推理、以 x264 CRF 0 编码的 YUV420P 成片作参考，逐帧对齐全部 120 帧。PSNR 包含重复执行模型时的数值波动。下表的文件大小使用十进制 MB。

| 四卡编码设置 | MP4 大小 | 平均 PSNR | 最低逐帧 PSNR |
|---|---:|---:|---:|
| 新版 x264 CRF 16 | 3.11 MB | 56.05 dB | 54.79 dB |
| 新版 NVENC CQ 23 | 2.51 MB | 57.00 dB | 55.75 dB |
| 新版 NVENC CQ 16 | 8.50 MB | 58.54 dB | 57.07 dB |

这组输出的分辨率、帧率、逐流时长、BT.709 色彩标记及解码后的音轨 SHA-256 一致。CQ 23 是这次四卡测试服务的取值。其他片源的码率和质量需要单独衡量。

使用完整 15 秒原片（360 源帧）另测一次。NVENC CQ 23 的单卡耗时 135.47 秒，四卡耗时 62.16 秒，四卡处理速度为每秒 14.48 个输出帧。两份成片均为 900 帧，解码音轨哈希一致，单卡和四卡成片间的 PSNR 为 56.55 dB。

四卡基准完成后，宿主机 GPU 7 开始被其他负载占用。98 源帧、24→60 fps 的四卡 HTTP 请求在这张卡上分配显存失败，返回 HTTP 500。随后同一容器内使用 GPU 4–6 的临时 HTTP 监听完成了该请求。另以原生 60 fps 的小素材验证了四卡 HTTP 输出 4K60，默认 NVENC 和显式 `crf` 选择的 x264 均返回 200。各次计时和逐帧校验见[四卡原始测量](results/chain-stage/four_gpu_4k60.json)。

## 9. GPU 1、2 的 4K60 复测

2026-12-02，独立测试容器在 `ssh gpu` 主机的 `127.0.0.1:18082` 提供服务。宿主机上的两张 RTX 6000D（GPU 1、2）在容器内对应 CUDA 0、1。以下测试均处理单条视频，单卡使用 GPU 1，双卡使用 GPU 1、2。短片取 1344×768、24 fps 输入的前 48 帧，输出 120 帧 3840×2160、60 fps 的 H.264。

### 编码队列对双卡的影响

先沿用第 8 节的固定分块以比较编码器。单、双卡和编码器设置交错各跑三次。

| 编码设置 | 单卡中位数（最短–最长） | 双卡中位数（最短–最长） | 同编码器单卡 / 双卡 |
|---|---:|---:|---:|
| x264 CRF 16 | 40.06 s（38.76–47.39） | 37.77 s（35.75–44.52） | 1.06× |
| NVENC CQ 23 | 20.51 s（20.32–20.63） | 16.55 s（15.98–16.70） | 1.24× |

使用双卡时，切换到 NVENC 将编码队列等待中位数从 26.86 秒降到 1.05 秒，编码收尾从 5.36 秒降到 0.46 秒，短片总耗时降至原来的 44%。编码队列等待与 GPU 工作重叠。每轮双卡测量均在两张卡上观察到同一个推理进程。各轮计时包含进程启动、模型加载和封装收尾。宿主机由多个任务共享，短片测试期间有一个限制在两个 CPU 核心上的低优先级镜像编译任务。

固定分块服务默认使用 NVENC CQ 23。对完整的 98 源帧样片，省略 `crf` 的请求耗时 33.38 秒，显式传入 `crf=16` 的请求耗时 54.01 秒。两次均返回 HTTP 200，输出 243 帧 H.264 4K60 和 AAC。两份成片解码后的音轨 SHA-256 一致，全部 243 帧之间的平均 PSNR 为 55.02 dB。这里衡量两次推理和编码所得成片的相似度。

完整 15 秒原片（360 源帧，输出 900 帧）使用同一 NVENC CQ 23 配置，各跑一次。单卡耗时 138.29 秒，双卡耗时 106.32 秒，加速 1.30×，双卡实际每秒生成 8.46 个输出帧。两份成片大小分别为 35.76 MB 和 35.75 MB，解码音轨 SHA-256 相同，900 帧之间的平均 PSNR 为 56.55 dB。短片的单卡与双卡 NVENC 输出之间为 58.87 dB，双卡 x264 CRF 16 与双卡 NVENC CQ 23 输出之间为 56.34 dB。

### 按实际输出帧数分块

24→60 fps 时，引擎先以 3 倍时间精度插帧，再按整条视频的时间戳选帧。固定分块为每个源帧预留 3 个 4K RGB24 输出位置，在每块 128 MiB 的预算下只能分到 1 个源帧。新版先查询全片重采样表，按该块实际选中的输出数分配连续源帧。相邻帧因此可以在同一个工作线程内共享插帧特征，缩放和混合也能在一个块内并行。单个源帧已超过预算时，仍以一个源帧为最小工作单元。

相同双卡、相同 CQ 23 的短片交错对照中，固定分块三轮中位数为 17.01 秒（16.89–17.28），新版为 15.43 秒（15.01–15.55），耗时减少 9.3%。主进程峰值 RSS 的中位数从 1911 MiB 升至 2350 MiB。两种分块所得 120 帧的平均 PSNR 为 58.87 dB，解码音轨一致。

完整 15 秒原片的双卡耗时由 106.32 秒降至 **94.88 秒**，减少 10.8%。这项分块调整只用于多卡路径。相对于同一 NVENC 单卡的 138.29 秒，最终双卡加速 **1.46×**，实际每秒生成 **9.49 个 4K 输出帧**。双卡后处理累计工作时间从 63.39 秒降至 36.31 秒，两项计时均为各工作线程之和。单卡与新版双卡的全部 900 帧平均 PSNR 为 56.55 dB，最低逐帧 PSNR 为 53.81 dB，音视频流属性及解码音轨哈希相同。

### 已部署版本的复核

完整原片测试和部署后的引擎可执行文件 SHA-256 相同。在 `18082` 上部署后，重新对 48 源帧样片交错测量三轮。

| 配置 | 三轮中位数 | 最短–最长 |
|---|---:|---:|
| GPU 1，NVENC CQ 23 | 20.52 s | 20.06–20.77 s |
| GPU 1、2，NVENC CQ 23 | 15.28 s | 15.21–15.91 s |
| GPU 1、2，x264 CRF 16 | 15.75 s | 15.74–16.01 s |

相同 NVENC 设置下，短片的双卡加速为 1.34×。部署后这三轮中，双卡 x264 的编码队列等待中位数为 1.70 秒，NVENC 为 1.58 秒，切换编码器的整体收益约为 3%。结合固定分块阶段观测到的 26.86 秒 x264 队列等待，共享主机不同时段的编码瓶颈差异很大。

在 `18082` 上提交 98 源帧的完整 HTTP 请求，默认 NVENC CQ 23 耗时 26.97 秒，显式传 `crf=16` 耗时 28.48 秒。两次均返回 200，输出 243 帧 4K60 和 AAC。输入音频略短于视频，FFmpeg 使用 `-shortest` 封装。两份成片分别为 7.28 MB、8.21 MB，解码音轨哈希一致，243 帧之间的平均 PSNR 为 55.03 dB。

包括峰值内存、编码队列等待、实际推理卡数和逐帧质量对照在内的逐次记录见 [GPU 1、2 的 4K60 测量数据](results/chain-stage/gpu12_4k60.json)。
