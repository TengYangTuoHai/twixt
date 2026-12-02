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
  ./enhance-engine-full chain \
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
