# bench — 视频增强（超分 + 补帧）单拎出来测

把 `comfyui-manager/custom_nodes/bl-video-enhance/nodes.py` 展开后的链路从 ComfyUI 计算图里
拆成可逐阶段计时的脚本，测**速度**与**内存**（GPU 显存 + 主机内存）。

完整方法、全部数据与瓶颈分析见 [`../docs/video-enhance-bench.md`](../docs/video-enhance-bench.md)，
原始结果 JSON 在 [`../docs/results/`](../docs/results/)。
Rust decode 的第一步实现与对比见 [`../docs/rust-decode-stage.md`](../docs/rust-decode-stage.md)。

## 文件

| 文件 | 作用 |
|---|---|
| `bench_enhance.py` | 逐阶段复刻 `nodes.py` 的链路，可只跑指定阶段，每阶段单独测耗时/显存 |
| `decode_ref.py` | 原版 decode 的独立参考实现，可 dump raw f32 帧用于逐字节对比 |
| `compare_decode.py` | 对比原版与 Rust decode 的耗时 / RSS |
| `compare_f32.py` | 在容器内比较两份 raw f32 帧（max abs diff / PSNR） |
| `run_decode_compare.sh` | 在 GPU 宿主机上一键跑原版与 Rust decode 对比 |
| `export_esrgan_weights.py` | 把 RealESRGAN `.pth` 导出为 tch 可加载的 `.pt` |
| `upscale_ref.py` | 原版 PyTorch RealESRGAN x2 参考实现（可 dump） |
| `compare_upscale.py` | 对比原版与 Rust upscale 的耗时 / RSS / GPU 显存 |
| `run_upscale_compare.sh` | 在 GPU 宿主机上一键跑原版与 Rust upscale 对比 |
| `resize_ref.py` | PIL Lanczos resize 参考实现 |
| `blend_ref.py` | PIL resize + blend 参考实现 |
| `post_ref.py` | graph-equivalent 的 resize(original)+resize(enhanced)+blend |
| `compare_post.py` | resize/blend/post 的耗时 / RSS / dump 对比 |
| `run_resize_compare.sh` | 一键对比 resize |
| `run_blend_compare.sh` | 一键对比 blend |
| `run_post_compare.sh` | 一键对比融合 post |
| `export_rife_weights.py` | RIFE safetensors → tch 可加载的 `.pt` |
| `export_rife_script.py` | 导出可脚本化的 fp16 RIFE TorchScript 整图 |
| `interp_ref.py` | RIFE 原版参考；支持 `--script` / `--batch` / `--warmup` |
| `check_rife_script.py` | 逐层比较 TorchScript RIFE 与 eager |
| `run_scripted_from_dump.py` | 用 Rust dump 的输入/特征复跑 TorchScript，定位差异 |
| `compare_flat.py` | 比较两份任意长度的 raw f32（max/MSE/PSNR） |
| `run_interp_compare.sh` | 一键对比补帧 |
| `encode_ref.py` | 原版 ffmpeg/libx264 编码参考实现 |
| `compare_encode.py` | 对比编码耗时 / RSS / MP4 SHA-256 |
| `run_encode_compare.sh` | 一键对比 H.264 encode |
| `run_graph.py` | 走 ComfyUI HTTP API 跑**真实**的 `LoadVideo → VideoEnhance`，作对照基准（含逐帧 PSNR 用输出） |
| `run_bench.sh` | 把 `bench_enhance.py` 拷进容器 `/tmp/vebench` 执行，只做 `docker cp` + `docker exec`，不动实例文件 |
| `sweep_perbatch.sh` | `per_batch` 扫描（超分段） |
| `sweep_matrix.sh` | `per_batch` × 精度、补帧结果落点扫描 |

## 用法

在能 `ssh gpu` 的机器上：

```sh
# 全流程：1080p / 120 fps，跑两遍
./run_bench.sh comfyui-1 --video /instance/input/bench_1s_lemon.mp4 \
    --resolution 1080p --target-fps 120 --repeat 2 --json /tmp/vebench/out/r.json

# 只测超分段，改 per_batch
./run_bench.sh comfyui-1 --video /instance/input/bench_1s_lemon.mp4 \
    --resolution 1080p --stages decode,upscale --per-batch 4

# 真实图对照（宿主机需能访问 127.0.0.1:8188）
python3 run_graph.py --video bench_1s_lemon.mp4 --resolution 1080p --fps 120 \
    --out ~/out/graph.mp4

# Rust decode 与原版对比（在 GPU 宿主机执行）
./run_decode_compare.sh comfyui-1 --video /instance/input/s1_12fps.mp4 \
    --repeat 5 --workers 8 --threads 2

# Rust upscale 与原版对比（在 GPU 宿主机执行）
./run_upscale_compare.sh comfyui-1 \
    --input-f32 /tmp/vebench/out/py.f32 \
    --width 1280 --height 720 --frames 24 \
    --per-batch 1 --repeat 3 --nvml-index 0 --dump

# Rust fused post 与原版对比
./run_post_compare.sh comfyui-1 \
    --original-f32 /tmp/vebench/out/py.f32 \
    --enhanced-f32 /tmp/vebench/out/upscale_720p.f32 \
    --src-width 1280 --src-height 720 \
    --enhanced-width 2560 --enhanced-height 1440 \
    --width 1920 --height 1080 --frames 24 --factor 0.5 \
    --repeat 3 --workers 8 --dump

# Rust RIFE（TorchScript 后端，1080p ×6）
RUST_BIN=/tmp/enhance-engine-full ./run_interp_compare.sh comfyui-1 \
    --input-f32 /tmp/vebench/out/py_post.f32 \
    --width 1920 --height 1080 --frames 24 \
    --multiplier 6 --jit /tmp/vebench/out/rife_1080p.pt \
    --batch 3 --repeat 6 --warmup

# H.264 encode（1080p 139 帧）
RUST_BIN=/tmp/enhance-engine-full ./run_encode_compare.sh comfyui-1 \
    --input-f32 /tmp/vebench/out/py_interp.f32 \
    --width 1920 --height 1080 --frames 139 \
    --fps 120 --crf 16 --repeat 2
```

主要参数：

| 参数 | 说明 |
|---|---|
| `--stages` | `decode,upscale,lanczos,blend,interp,encode` 的子集，默认全跑 |
| `--resolution` | `480p/720p/1080p/1440p/2160p`（短边，按原宽高比算长边）；或用 `--width/--height` |
| `--target-fps` | 目标帧率；`--fps-mode exact` 复刻 `VideoEnhance`，`round` 复刻 `VideoEnhanceBatch` |
| `--per-batch` / `--precision` | 超分分批与精度，默认 8 / float16 |
| `--interp-out` | `cpu-fp32`（当前节点行为）/`cpu-fp16`/`cuda-fp16`/`cuda-fp32` |
| `--repeat` | 整条链路跑几遍，每遍单独打印，不取平均 |
| `--json` | 结果落盘的路径（容器内路径） |

## 注意

- 脚本默认**跑满全部阶段**；真实节点会按 `resize_mode` 跳过不需要的段（目标尺寸等于源尺寸时是 `keep`，
  超分 / Lanczos / blend 都不下发）。要复现某一档的真实行为，得用 `--stages` 显式对齐。
- 必须在目标容器内跑（依赖 ComfyUI 的 `comfy_extras`、spandrel、PyAV），`run_bench.sh` 已处理
  `-w /opt/comfyui -e PYTHONPATH=/opt/comfyui`。
- 容器 `/tmp` 在重启后会被清空，`--json` 写在那里要注意及时拷出。
- 测量口径：`torch.cuda.max_memory_allocated/reserved`（每阶段 reset）、`/proc/self/status` 的
  `VmHWM`（每阶段写 `clear_refs` 清零）、真实图另用 `nvidia-smi` 200 ms 采样整卡占用。
