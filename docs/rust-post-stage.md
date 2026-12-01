# Rust 推理引擎 · 第三/四步：Lanczos + blend

> 记录日期：2026-12-01
> 目标：用 Rust 实现 upscale 之后的 `lanczos`（1440p → 1080p）和 `blend`
> （original 720p → 1080p 后与 enhanced 混合），并对比原版 PIL + torch。
> 原始 JSON：`docs/results/post-stage/`。

---

## 1. 结论摘要

| # | 结论 |
|---|---|
| 1 | `resize`：Python **2.913 s** → Rust **0.147 s（19.8×）**，峰值 RSS **3703 → 1783 MB（2.08× 更低）**。 |
| 2 | `blend`：Python **1.644 s** → Rust **0.119 s（13.8×）**，峰值 RSS **4435 → 1498 MB（2.96× 更低）**。 |
| 3 | 融合 `post`（original 与 enhanced 各自 Lanczos 后直接 blend）：Python **5.498 s** → Rust **0.218 s（25.2×）**，峰值 RSS **5901 → 1994 MB（2.96× 更低）**。 |
| 4 | 融合后不再物化 597 MB 的 1080p enhanced 中间结果，耗时和内存都优于两步分开。 |
| 5 | 数值上**不是 bit-identical**：`fast_image_resize` 与 PIL 的 Lanczos 定点实现不同；resize PSNR **59.6 dB**、blend **70.1 dB**、融合 post **64.3 dB**，`max_abs ≤ 4/255`。 |
| 6 | 这一段的收益远大于 upscale：视频后处理从 ~5.5 s 降到 ~0.22 s。 |

---

## 2. 实现

### 2.1 resize

```sh
enhance-engine resize --input-f32 FILE \
  --src-width 2560 --src-height 1440 \
  --width 1920 --height 1080 --frames 24 --workers 8
```

- 与 `comfy.utils.lanczos` 相同：f32 → `uint8`（截断）→ Lanczos3 → `/255` → f32。
- 使用 `fast_image_resize 6.2` 的 Lanczos3；SIMD 加速。
- 24 帧按 worker 并行，每个 worker 复用 `Resizer` 和 u8 buffer。
- 输出直接写预分配的 BHWC f32，不做 `torch.stack`，峰值约为 payload 的 1 倍。

### 2.2 blend

```sh
enhance-engine blend --original-f32 original.f32 --enhanced-f32 enhanced.f32 \
  --src-width 1280 --src-height 720 \
  --width 1920 --height 1080 --frames 24 --factor 0.5
```

- 对 original 每帧 Lanczos 到目标尺寸，再
  `clamp(original*(1-f) + enhanced*f, 0, 1)`。
- enhanced 输入已经是目标尺寸（1080p），与原版 blend 段一致。

### 2.3 fused post

```sh
enhance-engine post --original-f32 original.f32 --enhanced-f32 upscaled.f32 \
  --src-width 1280 --src-height 720 \
  --enhanced-width 2560 --enhanced-height 1440 \
  --width 1920 --height 1080 --frames 24 --factor 0.5
```

- 每帧同时把 original 和 enhanced resize 到目标尺寸，然后直接 blend。
- 不写 1080p enhanced 中间文件；这是实际推理引擎应该使用的形态。
- 计算与「resize(enhanced) → blend(original resize)」等价，输出 PSNR 与两步一致（64.27 dB）。

---

## 3. 测量方法

全部在 `comfyui-1` 容器内，纯 CPU：

- 输入：720p original（decode 输出 `py.f32`）和 1440p enhanced
  （upstream upscale 输出 `upscale_720p.f32`），24 帧。
- 原版：`bench/resize_ref.py` / `bench/blend_ref.py` / `bench/post_ref.py`，
  逐行复刻 `bench_enhance.lanczos_resize()` / `blend()`。
- Rust：`enhance-engine resize|blend|post`，`--workers 8`。
- 每档 3 轮，取中位数；RSS 用 `/proc/self/clear_refs` + `VmHWM`。
- 数值：raw f32 dump 后用 `compare_f32.py` 计算 PSNR / max abs。

---

## 4. 结果

### 4.1 resize（1440p → 1080p，24 帧）

| 指标 | Python PIL | Rust | 对比 |
|---|---:|---:|---:|
| 耗时 | 2.913 s | **0.147 s** | **19.8×** |
| 主机峰值 RSS | 3703 MB | **1783 MB** | **2.08× 更低** |
| PSNR vs Python | — | **59.56 dB** | max_abs 0.0157 |

### 4.2 blend（720p original → 1080p + enhanced）

| 指标 | Python PIL+torch | Rust | 对比 |
|---|---:|---:|---:|
| 耗时 | 1.644 s | **0.119 s** | **13.8×** |
| 主机峰值 RSS | 4435 MB | **1498 MB** | **2.96× 更低** |
| PSNR vs Python | — | **70.12 dB** | max_abs 0.0118 |

### 4.3 fused post（1440p enhanced + 720p original → 1080p）

| 指标 | Python 两步串联 | Rust fused | 对比 |
|---|---:|---:|---:|
| 耗时 | 5.498 s | **0.218 s** | **25.2×** |
| 主机峰值 RSS | 5901 MB | **1994 MB** | **2.96× 更低** |
| PSNR vs Python | — | **64.27 dB** | max_abs 0.0118 |

> Python 两步串联的 5.498 s 是 `post_ref.py` 在同一段计时里执行
> `Lanczos(original) + Lanczos(enhanced) + blend` 的结果；它对应真实计算图的
> `lanczos` + `blend` 两段之和。

---

## 5. 数值差异

`fast_image_resize` 的 Lanczos3 与 PIL 的 Lanczos 不是同一个定点实现：

- 小随机图（64×64 → 48×48）差异最大，PSNR 45.5 dB；
- 真实视频帧上差异明显更小：resize 59.6 dB、blend 70.1 dB、融合 64.3 dB；
- `max_abs` 约 3–4 个 uint8 LSB，肉眼基本不可见。

如果后续必须与 ComfyUI 逐字节一致，需要移植 Pillow `resample.c` 的
固定点 Lanczos（`PRECISION_BITS`、边界扩展、系数归一化、16-bit 中间值）。
当前实现优先速度/内存，数值上属于“视觉等价”。

---

## 6. 复现

```sh
# 构建（不需要 CUDA/libtorch）
cargo build --release --features resize

# 生成 1440p enhanced
docker exec -w /opt/comfyui comfyui-1 python /tmp/vebench/upscale_ref.py \
  --input-f32 /tmp/vebench/out/py.f32 \
  --width 1280 --height 720 --frames 24 \
  --per-batch 1 --dump-f32 /tmp/vebench/out/upscale_720p.f32

# resize
./run_resize_compare.sh comfyui-1 \
  --input-f32 /tmp/vebench/out/upscale_720p.f32 \
  --src-width 2560 --src-height 1440 \
  --width 1920 --height 1080 --frames 24 \
  --repeat 3 --workers 8 --dump

# blend
./run_blend_compare.sh comfyui-1 \
  --original-f32 /tmp/vebench/out/py.f32 \
  --enhanced-f32 /tmp/vebench/out/py_resize.f32 \
  --src-width 1280 --src-height 720 \
  --width 1920 --height 1080 --frames 24 --factor 0.5 \
  --repeat 3 --workers 8 --dump

# fused post
./run_post_compare.sh comfyui-1 \
  --original-f32 /tmp/vebench/out/py.f32 \
  --enhanced-f32 /tmp/vebench/out/upscale_720p.f32 \
  --src-width 1280 --src-height 720 \
  --enhanced-width 2560 --enhanced-height 1440 \
  --width 1920 --height 1080 --frames 24 --factor 0.5 \
  --repeat 3 --workers 8 --dump
```

---

## 7. 文件

| 文件 | 作用 |
|---|---|
| `rust/src/post.rs` | resize / blend / fused post，多帧并行 |
| `bench/resize_ref.py` | PIL Lanczos 参考实现 |
| `bench/blend_ref.py` | PIL resize + blend 参考实现 |
| `bench/post_ref.py` | graph-equivalent 两段串联参考实现 |
| `bench/compare_post.py` | 速度 / RSS / dump 对比 |
| `bench/run_resize_compare.sh` | resize 一键对比 |
| `bench/run_blend_compare.sh` | blend 一键对比 |
| `bench/run_post_compare.sh` | fused post 一键对比 |
| `docs/results/post-stage/` | 三组原始 JSON 与 PSNR 文本 |

