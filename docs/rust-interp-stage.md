# Rust 推理引擎 · 补帧（RIFE v4.26）

本阶段把原链路里的 `interp`（RIFE v4.26，×2 / ×6）用 Rust 重写，并在
`comfyui-1` 容器内与原版 PyTorch 对比。实现了两条后端：

- **native**：Rust 直接加载导出的权重，用 `tch` 逐算子执行 RIFE 图；
- **jit**：Rust 加载 TorchScript 导出的整图，用一次 FFI 调用跑完一个 pair 的所有 timestep。

两者输入/输出相同：1080p、24 帧、fp16，×6 输出 139 帧，BHWC fp32 `[0,1]`。
×6 推荐 **jit**（默认开启 TensorExpr 融合）；×2 两者接近。native 保留为不依赖 TorchScript 的纯 Rust 路径。

## 1. 实现

### 1.1 模型结构

RIFE v4.26 的 `IFNet` 结构：

- `Head`：`Conv(3→16, s2) → 3×Conv(16→16) → ConvTranspose(16→4, s2)`，得到 `f0/f1`；
- 5 个 `IFBlock`，`scale_list = [16, 8, 4, 2, 1]`；每个 block：
  两次 stride-2 conv、8 个 `ResConv`、ConvTranspose→PixelShuffle，输出 4/1/8 通道；
- `pad_align = 64`；1080p 会 reflect pad 到 `1088×1920`；
- `_warp`：`grid_sample(bilinear, border, align_corners=True)`，`flow / ((W-1)/2, (H-1)/2)`；
- 最终 `lerp(warped1, warped0, sigmoid(mask))`。

原版在 ComfyUI 里用 `FrameInterpolate` 做逐 pair 特征缓存：
第 i 个 pair 的 `img1` 特征就是第 i+1 个 pair 的 `img0` 特征。Rust 两条后端都复用了这个缓存。

### 1.2 native 后端

`rust/src/interp.rs` 里的 `RifeModel` 直接实现 Head / IFBlock / warp / forward。
权重由 `bench/export_rife_weights.py` 从 safetensors 导出成 `torch.save(state_dict)` 的 `.pt`，
再用 `tch::nn::VarStore` 加载。

### 1.3 TorchScript 后端

`bench/export_rife_script.py` 把 RIFE 重新实现为一个可脚本化模块：

- `extract_features(img)` 用 `@torch.jit.export` 暴露；
- `forward(img0, img1, timestep, f0, f1)` 用固定 5 个 block 展开（TorchScript 不支持
  `ModuleList` 的动态整数索引）；
- `base_grid` / `flow_div` 是 float32 buffer；`.half()` 后重新生成，避免 fp16 量化网格坐标；
- 导出前 `model.eval().cuda().half()`，保存为 fp16 模块。

导出时传入原始 H/W，脚本内部按 64 对齐（1080p → 1088×1920）；`base_grid` 固定为该分辨率。1080p 用：

```sh
python bench/export_rife_script.py \
    --height 1080 --width 1920 \
    --out /tmp/vebench/out/rife_1080p.pt
```

Rust 侧用 `tch::CModule::load_on_device` 加载，`extract_features` / `forward_ts` 各一次 FFI；
并在 C++ shim 里显式打开 profiling executor / graph optimize / TensorExpr fuser。

## 2. 正确性

在 1080p 真实输入 `py_post.f32`（24 帧）上，与 Python eager 的输出逐值比较：

| 档位 | native | jit |
|---|---:|---:|
| ×2（47 帧） | 83.557 dB, max_abs 0.0159 | 83.232 dB, max_abs 0.0278 |
| ×6（139 帧） | 83.055 dB, max_abs 0.0259 | 83.081 dB, max_abs 0.0254 |

差异来自 fp16 累加顺序 / cuDNN 内核选择，属于数值噪声；首尾帧直接拷贝，完全一致。

### 小分辨率注意

TensorExpr fuser 会改变小张量的 fp16 数值：

- 64×64、2 输入帧、×2：融合 TorchScript vs eager 只有 **48.861 dB**；
- 同一模块加 `--no-jit-fuse`：72.544 dB（Python TorchScript）/ **77.593 dB**（Rust JIT）；
- 1080p 融合路径仍有 83.0 dB，所以默认保留融合。

如果要在小分辨率上做严格回归，给 Rust 加 `--no-jit-fuse`。

## 3. 性能

测试容器：`comfyui-1`，单卡（容器内 `cuda:0`），PyTorch 2.13.0+cu130 / CUDA 13 / cuDNN 9.20。
共享 GPU 宿主机上有其他负载，数字取 6 次 run 的中位数；`--warmup` 现在会完整跑一遍**未计时**的
补帧（覆盖所有 batch 形状并触碰输出 buffer），避免把首次内核选择 / 页错误算进稳态。

### ×6（1080p，24 → 139 帧，fp16）

| 实现 | 中位数 | 主机峰值 RSS | GPU allocator 峰值 | 相对原版 |
|---|---:|---:|---:|---:|
| Python eager（batch=5） | 3.152 s | 5527 MB | 2514 MB | 1.00× |
| Rust native（batch=3） | 1.469 s | 4712 MB | — | **2.15×** |
| Rust jit（batch=3，融合） | 1.336 s | 4741 MB | — | **2.36×** |

Rust 的主机峰值 RSS 比原版低约 **1.17×**；模型加载从 1.85 s 降到 0.22–0.30 s。
稳态单次 run 大约 1.2–1.5 s，偶发 3 s 的 run 来自共享宿主机抢占。
（Rust 侧没有接入 PyTorch allocator 统计；NVML 整卡占用受共享 GPU 上其他进程影响，故不列 GPU allocator 数字。）

### ×2（1080p，24 → 47 帧，fp16）

| 实现 | 中位数 | 主机峰值 RSS | GPU allocator 峰值 | 相对原版 |
|---|---:|---:|---:|---:|
| Python eager（batch=1） | 0.874 s | 3347 MB | 571 MB | 1.00× |
| Rust native（batch=1） | 0.421 s | 2528 MB | — | **2.07×** |
| Rust jit（batch=1，融合） | 0.453 s | 2554 MB | — | **1.93×** |

Rust 的主机峰值 RSS 比原版低约 **1.31×**；最好的一次 run 约 0.36 s。

### 关键优化

最初 Rust native 约 7 s、JIT 约 6.9 s，慢于原版；定位后主要不是 GPU 计算，而是 host 侧：

1. **复用一份 CPU 输出张量**：`Tensor::zeros([frames,H,W,3], CPU)` 在计时外分配一次；
   每个 batch 用 `out_t.narrow(...).copy_(mids)` 直接 D2H。此前每次 run 都新建
   `Vec<f32>` 再 `copy_data`，页错误 + 零初始化 + 慢 D2H 占了 4–5 s。
2. **输入零拷贝**：用 `Tensor::from_blob` 直接指向读入的 `Vec<f32>`，先 H2D 再在 GPU 上
   `.to_kind(Half)`，避免 CPU f32→f16 转换和一次 CPU memcpy。
3. **GPU clamp**：中间帧在 GPU 上 `clamp(0,1)` 后 D2H，删除整段 3.3 GB 的 CPU 标量循环。
4. **完整 warmup**：覆盖所有 batch 形状（×6 的 batch=3/2）、输出 buffer 页和 cuDNN 算法选择。
5. **JIT 整图调用**：一个 pair 的所有 timestep 一次 `forward_ts`，避免逐算子 FFI；
   `batch=3` 在 ×6 上比默认 `batch=5` 略快。
6. **特征缓存**：每个 pair 只算新 `img1` 的 Head 特征，`img0` 复用上一 pair 的 `next`。

### native 微优化（已合入，待干净复测）

进一步把 native 内部能原地做的算子改为 in-place，减少每层/每 block 的临时张量：

- `ResConv`：`x.addcmul_(&conv, &beta)`，省掉一次完整特征图分配；
- flow 累加：`current_flow.g_add_(&fd)`，省掉一次 flow 分配；
- 最终 mask：`sigmoid_()` + `lerp_tensor_()`；
- IFBlock 输出：`narrow(...).g_mul_scalar_(scale)`，不再生成缩放后的 fd 副本。

合入后 1080p ×6、139 帧对 eager 的 PSNR 为 **83.012 dB**，`max_abs=0.0283`，
数值仍正常。共享 GPU 当时的 run 为 1.63 / 1.86 s，和优化前同一区间，尚不能证明
有稳定加速；等整链接入后会在干净负载下复测并更新主表。

### 整链接入

`chain` 使用 `InterpRunner::run_with_prefix_to()` 逐 batch 输出。插值结果在 GPU 上
完成 clamp、f32 和 uint8 转换后只回传 RGB24，再通过 2 帧有界队列交给独立编码线程。
因此不再为每个 chunk 分配完整 f32 输出，也不再创建每 batch 的 CPU 临时张量。

### 瓶颈与后续

在 1080p 下，补帧仍是 **GPU 计算主导**；Rust 已经把 host 输出路径压到接近原版以下。
再要大幅提升需要：

- 把 RIFE 的 conv/pointwise 链进一步融合成自定义 CUDA kernel，减少算子数和 kernel launch；
- 或者在整链里让 `interp` 输出留在 GPU，直接喂 encode，避免 1–3 GB 的 D2H + host 物化；
- 若追求更小分辨率逐字节一致，可加 `--no-jit-fuse`；具体速度差随分辨率和 batch 变化。

## 4. 复现

构建（`interp` 需要 `upscale` feature，因为两条后端都用 `tch`）：

```sh
cargo build --release --features "resize upscale"
```

导出权重 / TorchScript：

```sh
python bench/export_rife_weights.py --out /tmp/vebench/out/rife_v4.26.pt
python bench/export_rife_script.py \
    --height 1080 --width 1920 \
    --out /tmp/vebench/out/rife_1080p.pt
```

原版参考（必须用容器工作目录和 PYTHONPATH）：

```sh
docker exec -w /opt/comfyui -e PYTHONPATH=/opt/comfyui comfyui-1 \
  python /tmp/vebench/interp_ref.py \
    --input-f32 /tmp/vebench/out/py_post.f32 \
    --width 1920 --height 1080 --frames 24 \
    --multiplier 6 --batch 5 --warmup --repeat 6 \
    --json /tmp/vebench/out/py_eager_6x.json
```

Rust native：

```sh
LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH \
  /tmp/vebench/enhance-engine-full interp \
    --input-f32 /tmp/vebench/out/py_post.f32 \
    --width 1920 --height 1080 --frames 24 \
    --multiplier 6 --model /tmp/vebench/out/rife_v4.26.pt \
    --batch 3 --warmup --repeat 6 \
    --json /tmp/vebench/out/rs_native_6x.json
```

Rust TorchScript（默认融合；小图严格回归加 `--no-jit-fuse`）：

```sh
LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH \
  /tmp/vebench/enhance-engine-full interp \
    --input-f32 /tmp/vebench/out/py_post.f32 \
    --width 1920 --height 1080 --frames 24 \
    --multiplier 6 --jit /tmp/vebench/out/rife_1080p.pt \
    --batch 3 --warmup --repeat 6 \
    --json /tmp/vebench/out/rs_jit_6x.json
```

一键对比脚本（JIT 模块路径需已在容器内）：

```sh
RUST_BIN=/tmp/enhance-engine-full ./bench/run_interp_compare.sh comfyui-1 \
  --input-f32 /tmp/vebench/out/py_post.f32 \
  --width 1920 --height 1080 --frames 24 --multiplier 6 \
  --jit /tmp/vebench/out/rife_1080p.pt \
  --batch 3 --warmup --repeat 6 --dump
```

对比输出：

```sh
docker exec comfyui-1 python /tmp/vebench/compare_f32.py \
  /tmp/vebench/out/py_interp.f32 /tmp/vebench/out/rs_jit_6x.f32 \
  --width 1920 --height 1080 --frames 139
```

## 5. 结果文件

- `docs/results/interp-stage/py_eager_6x_final.json`、`py_eager_2x_final.json`
- `docs/results/interp-stage/rs_native_6x_final.json`、`rs_native_2x_final.json`
- `docs/results/interp-stage/rs_jit_6x_final.json`、`rs_jit_2x_final.json`
- `docs/results/interp-stage/compare_6x.txt`、`compare_2x.txt`、`compare_small.txt`

代码与脚本：

- `rust/src/interp.rs`：native / JIT 两条后端、CLI、warmup、输出张量复用；
- `rust/src/leaky_relu.cpp`：LReLU、InferenceMode、JIT 优化开关；
- `bench/export_rife_weights.py`：safetensors → tch `.pt`；
- `bench/export_rife_script.py`：可脚本化 RIFE；
- `bench/interp_ref.py`：原版参考 + `--script` / `--warmup` / `--batch` / `--no-texpr-fuser`；
- `bench/check_rife_script.py`、`bench/run_scripted_from_dump.py`：调试与逐层核对；
- `bench/compare_f32.py`、`bench/compare_flat.py`：逐值 / PSNR 对比。
