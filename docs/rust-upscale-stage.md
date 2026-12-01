# Rust 推理引擎 · 第二步：upscale（RealESRGAN x2）

> 记录日期：2026-12-01
> 目标：用 Rust 原生实现 RealESRGAN x2plus 的 RRDBNet，在容器内与 PyTorch 原版对比
> 速度、主机内存、GPU 显存和输出一致性。
> 原始 JSON：`docs/results/upscale-stage/`。

---

## 1. 结论摘要

| # | 结论 |
|---|---|
| 1 | Rust 原生 RRDBNet 输出与 PyTorch **逐字节一致**：SHA-256 相同，`max_abs=0`。 |
| 2 | 720p/24 帧、`per_batch=1`、fp16：Python **4.106 s**，Rust **4.462 s**，速度 **0.92×**（多次运行 0.84–0.92×）。 |
| 3 | 主机内存是明确收益：峰值 **4739 MB → 2208 MB（2.15× 更低）**，upscale 相关 payload **3340 → 1447 MB（2.31× 更低）**。 |
| 4 | GPU 峰值基本持平：**4929 MB → 5027 MB（+2 %）**；首次运行 GPU 增量 **2700 → 2610 MB（1.03× 更低）**。 |
| 5 | 模型加载 Rust 快约一个数量级：**1.91 s → 0.25 s（7.6×）**。 |
| 6 | `per_batch=8` 对两边都更差：GPU 峰值约 **23 GB**、耗时更长；`per_batch=1` 才是正确配置。 |
| 7 | Rust 慢的 8–16 % 不是数值/算法差异，而是 host 侧逐算子 FFI、同步和输出 staging；下一步应做整图 C++/TensorRT/ORT 或 CUDA Graph。 |

---

## 2. 实现

Rust 侧用 `tch 0.26` 直接链接容器里的 PyTorch 2.13.0 / CUDA 13 libtorch，
原生实现 spandrel 的 `ESRGAN` 结构：

```
input [N,3,H,W] f16
  └─ pad to multiple of 2 (reflect)
  └─ pixel_unshuffle(2)            -> [N,12,H/2,W/2]
  └─ conv_first 12→64
  └─ 23 × RRDB (每个 3 × RDB, 每个 RDB 5 个 3×3 conv)
  └─ conv_body 64→64 + shortcut
  └─ upsample×2 → conv_up1 64→64 → LReLU
  └─ upsample×2 → conv_up2 64→64 → LReLU
  └─ conv_hr 64→64 → LReLU
  └─ conv_last 64→3
  └─ crop 到 [N,3,2H,2W]
```

关键实现点：

1. **权重直接加载原 state dict**：Python 侧 `torch.save(sd)` 成 `.pt`，
   Rust 用 `VarStore::load` 按 `conv_first.*`、`body.N.rdbM.convK.*` 等原名加载。
2. **原生 in-place LeakyReLU**：C++ shim 调 `at::leaky_relu_(t, 0.2)`，
   对齐 PyTorch 的 `nn.LeakyReLU(0.2, inplace=True)`。这是显存明显下降的关键。
3. **`c10::InferenceMode`**：tch 没有暴露 `inference_mode`，通过 C++ shim 打开，
   对齐原版 `@torch.inference_mode()`。
4. **输入**：CPU 上先转 fp16，再按 `per_batch` 搬到 GPU，避免整段 f32 上 GPU。
5. **输出**：GPU 上做 NCHW→NHWC `permute+contiguous`，`copy_data` 直接写进
   预分配的 BHWC f32 buffer；不产生 Python 的 `torch.cat` + 大 `contiguous` 双份峰值。
6. **GPU 显存**：Rust 用 NVML 采样整卡 `used`；Python 同时记录 torch allocator 与 NVML。

---

## 3. 测量方法

全部在 `comfyui-1` 容器内，GPU 为 RTX 6000D（容器内 CUDA device 0 / NVML index 0）。

- 输入：`decode` 阶段生成的 raw f32 BHWC，1280×720、24 帧；两边使用同一个
  `/tmp/vebench/out/py.f32`（decode 已证明 bit-identical）。
- 原版：`bench/upscale_ref.py`，逐行复刻 `bench_enhance.upscale()`：
  `frames.movedim(-1,-3).to(fp16)` → `per_batch` → `model(...)` →
  `sub.float().cpu()` → `torch.cat` → `permute/contiguous`。
- Rust：`enhance-engine upscale --per-batch 1 --precision half`。
- 模型加载在计时之外，与 `bench_enhance.py` 的“模型缓存跨 prompt”一致。
- 计时：`torch.cuda.synchronize()` / `tch::Cuda::synchronize()` 前后墙钟。
- 主机 RSS：每轮前写 `/proc/self/clear_refs`，结束后读 `VmHWM`。
- GPU：`per_batch=1` 跑 3 轮、`per_batch=8` 跑 2 轮，表中取中位数；
  NVML delta 只在第 1 轮有意义（第 2 轮起 allocator 已缓存，baseline=peak），
  因此 delta 列取首轮/最大值。

> 容器内的 NVML 只看到一张 GPU（index 0），对应宿主机的 GPU 2。

---

## 4. 结果

### 4.1 `per_batch=1`（推荐）

| 指标 | Python/PyTorch | Rust/tch | 对比 |
|---|---:|---:|---:|
| 阶段耗时（中位数） | **4.106 s** | 4.462 s | **0.92×** |
| 主机峰值 RSS | 4739 MB | **2208 MB** | **2.15× 更低** |
| 主机 payload（峰值−基线） | 3340 MB | **1447 MB** | **2.31× 更低** |
| GPU NVML 峰值 | 4929 MB | 5027 MB | +2.0 % |
| GPU NVML 首次增量 | 2700 MB | 2610 MB | 1.03× 更低 |
| torch alloc / reserved | 1864 / 2634 MB | — | — |
| 模型加载 | 1.91 s | **0.25 s** | **7.6× 更快** |

### 4.2 `per_batch=8`（不推荐）

| 指标 | Python/PyTorch | Rust/tch |
|---|---:|---:|
| 阶段耗时 | 4.964 s | 5.412 s |
| 主机峰值 RSS | 4741 MB | 2478 MB |
| GPU NVML 峰值 | 22949 MB | 23047 MB |
| GPU NVML 首次增量 | 20720 MB | 20630 MB |
| torch alloc / reserved | 14685 / 20654 MB | — |

两边的 `per_batch=8` 都比 `per_batch=1` 慢，并且多吃约 20 GB 显存。
这与第一步文档里“`per_batch=1` 已是吞吐最优”的结论一致。

### 4.3 输出一致性

| 输出 | 形状 | SHA-256 | 结果 |
|---|---|---|---|
| 720p → 1440p / 24 帧 | `(24,1440,2560,3)` f32 | `86e1ac39…483a` | `max_abs=0`，bit-identical |

---

## 5. 为什么 Rust 慢约 10 %

两边调用的是**同一套 ATen/cuDNN kernel、同一份权重、同一个 fp16 路径**，
且输出逐字节相同，所以核心 GPU 计算量没有差异。差异在 host 侧：

1. Rust 每个算子都要跨一次 tch FFI；原版 Python 虽然也逐算子调用，但
   PyTorch 的 C++ dispatcher 路径更短。
2. Rust 的 per-batch 输出要同步拷回 host；原版在最后统一 `torch.cat` + `contiguous`，
   由 PyTorch 的并行 CPU kernel 处理。
3. 已经试过但**没有收益**的选项：
   - TorchScript traced 模型（Python 内 eager vs traced 都是 3.63 s）；
   - cuDNN autotune + warmup（Rust 4.51 s，仍 0.88×）；
   - `per_batch=8`（更慢、更吃显存）。

内部计时（Rust，`per_batch=1`）显示 forward launch 约 1.5 s，输出/同步约 2.8 s；
两者合计就是 4.4 s 左右。下一阶段若要进一步提速，应做**整图执行**：
C++ `torch::nn` 整图 runner、TensorRT、ONNX Runtime CUDA EP，或 CUDA Graph 捕获固定 shape 的 forward。
这些都能把逐算子 FFI 和重复同步消掉。

内存方面，Rust 的优势来自：

- 不加载 Python/torch/spandrel 运行时（基线 760 MB vs 1397 MB）；
- 不构造 `torch.cat` 的中间 1 GB NCHW 张量；
- 输出直接写预分配 BHWC buffer。

GPU 峰值几乎持平，是因为激活值本身占主导，且两边都用同一个 libtorch caching allocator。
想进一步降 GPU 显存，需要流式/分块或更激进的融合。

---

## 6. 复现

### 6.1 构建

`upscale` 需要 libtorch/CUDA；建议在 `local/comfyui:v0.45.0` 的 builder 容器里构建
（容器自带 PyTorch 2.13 / CUDA 13 和 g++）：

```sh
export PATH=/opt/rust/1.99.1-x86_64-unknown-linux-gnu/bin:/opt/venv/bin:$PATH
export CARGO_HOME=/tmp/cargo-home
export LIBTORCH_USE_PYTORCH=1
export LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
cargo build --release --features upscale
```

默认 `cargo build --release` 仍只构建 decode，不链接 libtorch。

### 6.2 运行

```sh
# 生成 720p/24 帧的 raw f32（已有 decode 产物可跳过）
docker exec -w /opt/comfyui comfyui-1 python /tmp/vebench/decode_ref.py \
    --video /instance/input/bench_1s_lemon.mp4 \
    --dump-f32 /tmp/vebench/out/py.f32

# 容器内对比
cd ~/dev/code/enhance-engine/bench
./run_upscale_compare.sh comfyui-1 \
    --input-f32 /tmp/vebench/out/py.f32 \
    --width 1280 --height 720 --frames 24 \
    --per-batch 1 --repeat 3 --nvml-index 0 --dump \
    --bin /tmp/enhance-engine-upscale
```

---

## 7. 文件

| 文件 | 作用 |
|---|---|
| `rust/src/upscale.rs` | 原生 RRDBNet、per-batch、NVML 采样、JSON 报告 |
| `rust/src/leaky_relu.cpp` | 原生 in-place LeakyReLU / InferenceMode shim |
| `rust/build.rs` | libtorch、libtorch_cuda、NVML 链接参数 |
| `bench/export_esrgan_weights.py` | 原 `.pth` → tch 可加载的 `.pt` |
| `bench/upscale_ref.py` | 原版 PyTorch upscale 参考实现 |
| `bench/compare_upscale.py` | 速度 / 主机 RSS / GPU NVML 对比 |
| `bench/run_upscale_compare.sh` | 容器内一键对比 + bit-exact 检查 |
| `docs/results/upscale-stage/` | 本次 pb1 / pb8 原始 JSON 与对比文本 |

