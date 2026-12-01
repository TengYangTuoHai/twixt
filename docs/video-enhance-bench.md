# 视频增强（超分 + 补帧）现状实测

> 记录日期：2026-12-01
> 被测对象：`comfyui-manager/custom_nodes/bl-video-enhance/nodes.py`
> 目的：把「超分 + 补帧」这一段从 ComfyUI 计算图里单拎出来，先量清楚**速度**和**内存**（GPU 显存 + 主机内存），作为后续改造的基线。

---

## 1. 结论摘要

| # | 结论 |
|---|---|
| 1 | 真实图 `VideoEnhance` 处理 1 s / 1280×720 素材到 **1080p/120**：**20.2 s**（exec），整卡显存 **16.6 GB**，主机内存峰值 **8.2 GB**。 |
| 2 | 显存**只由 `per_batch` 决定，与片长无关**；主机内存**随帧数线性增长**，是整条链路最先撞墙的地方。 |
| 3 | 默认 `per_batch=8` 既慢又吃显存：`per_batch=1` 快 15 %、显存少 8 倍（14.7 GB → 1.9 GB）。KJNodes 那条超分路径不切 tile，批越大只是线性吃显存。 |
| 4 | 1080p 下单阶段耗时里 **CPU 侧占 56 %**（decode + PIL Lanczos + blend + 编码），GPU 只占约 44 %。2160p 时 CPU 占比升到 74 %。 |
| 5 | 补帧结果落在 **CPU float32**（实例没开 `--fp16-intermediates`），1080p 每帧 24.9 MB，10 s 的 1080p/60 任务光补帧结果就是约 15 GB。 |
| 6 | 单拎出来的脚本与真实图输出逐帧 **PSNR 47.6 / 49.0 dB**，耗时只差 5–15 % —— 说明脱离计算图后没有丢掉真实开销，后续以它做优化对比是可信的。 |

---

## 2. 测试环境

| 项 | 值 |
|---|---|
| 主机 | `ssh gpu`（10.8.68.56），**GPU 2** |
| 容器 | `comfyui-1`，镜像 `local/comfyui:v0.45.0`（ComfyUI 0.45.0） |
| GPU | NVIDIA RTX 6000D，85651 MiB，容器基线占用约 1.2 GB |
| ComfyUI 启动参数 | `--listen 0.0.0.0 --port 8188 --input-directory /instance/input --output-directory /instance/output --user-directory /instance/user --default-device 0`，**没有** `--fp16-intermediates`（故中间张量为 CPU float32），**没有** `--gpu-only` |
| Python / torch | 3.12.3 / 2.13.0+cu130（CUDA 13.0） |
| 相关库 | spandrel 0.4.2、PyAV 18.1.0、Pillow、ffmpeg（容器内） |
| 模型 | `upscale_models/RealESRGAN_x2plus.pth`、`frame_interpolation/rife_v4.26.safetensors` |

**素材**（均在 `user1/input/`）：

| 文件 | 分辨率 | 帧数 | 时长 | 音轨 |
|---|---|---|---|---|
| `bench_1s_lemon.mp4` | 1280×720 | 24 | 1.02 s | 有 |
| `s1_12fps.mp4` | 960×960 | 62 | 5.13 s | 无 |
| `loop10s.mp4`（由 `s1_12fps.mp4` 循环拼出） | 960×960 | 124 | 10.29 s | 无 |

> 只使用了 `comfyui-1`（GPU 2）。`comfyui-2` 与 GPU 7 上的实例全程未触碰。

---

## 3. 被测实现：现在的链路长什么样

`nodes.py` 里 `VideoEnhance` / `VideoEnhanceBatch` 都只是**组装计算图**，真正的实现是 ComfyUI 原生节点加两个插件节点。展开后：

```
                ┌──────────────────────────────────────────────────────────────┐
LoadVideo ──▶   │ 1  decode   VideoFromFile.get_components()   PyAV → 全片 IMAGE │
(VIDEO)         │             float32 BHWC 常驻 CPU 内存                       │
                ├──────────────────────────────────────────────────────────────┤
                │ 2  upscale  ImageUpscaleWithModelBatched (KJNodes)           │
                │             RealESRGAN x2、per_batch 分批、模型 fp16、        │
                │             不切 tile、结果 .cpu() 回内存                     │
                ├──────────────────────────────────────────────────────────────┤
                │ 3  lanczos  ImageScale(upscale_method=lanczos)               │
                │             comfy.utils.lanczos：PIL 逐帧 + uint8 往返        │
                ├──────────────────────────────────────────────────────────────┤
                │ 4  blend    ImageBlend(normal)                               │
                │             orig*(1-f) + enhanced*f                          │
                │             （orig = 超分前的帧再 Lanczos 到目标尺寸）        │
                ├──────────────────────────────────────────────────────────────┤
                │ 5  interp   FrameInterpolate（ComfyUI 原生）                  │
                │             RIFE v4.26，num_interp=倍率-1 一次批量前向，      │
                │             输出张量落在 intermediate_device() = CPU         │
                ├──────────────────────────────────────────────────────────────┤
                │ 6  encode   VideoEnhanceEncode → VHS_VideoCombine             │
                │             rawvideo 管道 → libx264 yuv420p crf16 → mux 音轨  │
                └──────────────────────────────────────────────────────────────┘
```

关键代码位置：

| 阶段 | 文件 | 要点 |
|---|---|---|
| 解码 / 帧率 | `comfy_api/latest/_input_impl/video_types.py:772` | 帧率取 `average_rate`（不是 `base_rate`）——这一点会影响补帧倍率，`s1_12fps` 是 12.097 而不是 12.0 |
| 超分 | `comfyui-kjnodes/nodes/image_nodes.py:1093` | `upscale_model.to(device, dtype)` 后按 `per_batch` 分批，逐批 `.cpu()`，**没有 tile** |
| Lanczos | `comfy/utils.py:1130` | 每帧 `PIL.Image.resize(LANCZOS)`，经 uint8 往返 |
| 补帧 | `comfy_extras/nodes_frame_interpolation.py:78` | `result = torch.empty(..., device=intermediate_device())`；带特征缓存（img1 复用为下一对的 img0） |
| 编码 | `comfyui-videohelpersuite/video_formats/h264-mp4.json` | `libx264 -pix_fmt yuv420p -crf 16`，另有 BT.709 色彩参数 |
| 倍率 | `nodes.py:resample_frames` + `enhance_graph` | `VideoEnhance` 用 `ceil(target_fps/source_fps)`，`VideoEnhanceBatch` 用四舍五入 |

---

## 4. 测试方法

### 4.1 两个测量入口

| 入口 | 作用 | 为什么需要 |
|---|---|---|
| `bench_enhance.py` | 逐阶段复刻上面的链路，**每阶段单独计时 + 测显存**，可只跑指定阶段 | 计算图里各节点共享一次前向，测不出单阶段开销；也无法做参数扫描 |
| `run_graph.py` | 通过 ComfyUI HTTP API 提交 `LoadVideo → VideoEnhance`，轮询 `/history` | 作为**对照基准**，验证单拎出来的脚本没有偏离真实开销 |

脚本当前所在：

- 本仓：`bench/`（`bench_enhance.py`、`run_graph.py`、`run_bench.sh`、`sweep_*.sh`）
- GPU 主机：`~/dev/code/enhance-engine/bench/`（同一份，从本地 scp 过去）
- 容器内执行位置：`/tmp/vebench/`（`docker cp` 进去，不动实例文件）

用法：

```sh
# 全流程，1080p/120，跑两遍
./run_bench.sh comfyui-1 --video /instance/input/bench_1s_lemon.mp4 \
    --resolution 1080p --target-fps 120 --repeat 2 --json /tmp/vebench/out/r.json

# 只测超分阶段，改 per_batch
./run_bench.sh comfyui-1 --video /instance/input/bench_1s_lemon.mp4 \
    --resolution 1080p --stages decode,upscale --per-batch 4

# 真实图对照
python3 run_graph.py --video bench_1s_lemon.mp4 --resolution 1080p --fps 120
```

参数：`--stages` ∈ `decode,upscale,lanczos,blend,interp,encode`；
`--interp-out` ∈ `cpu-fp32`（当前节点行为）/`cpu-fp16`/`cuda-fp16`/`cuda-fp32`；
`--fps-mode exact`（`VideoEnhance`）/`round`（`VideoEnhanceBatch`）。

> 脚本默认**跑满全部阶段**，而真实节点会按 `resize_mode` 跳过不必要的那几段（例如目标尺寸等于源尺寸时是 `keep`）。
> 要复现某一档的真实行为，得用 `--stages` 显式对齐；两者不一致时文中都已标出。

### 4.2 复刻的保真度如何验证

同一素材、同一参数，脚本输出与真实图输出各自解码后逐帧比 PSNR：

| 场景 | 真实图 | 脚本 | 逐帧 PSNR（avg / Y） |
|---|---|---|---|
| 1080p/120，1 s 片 | `20.2 s` | `18.5–19.9 s` | **47.6 / 46.3 dB** |
| 1080p/60，5.1 s 片 | `33.0 s` | `28.7 s` | **49.0 / 47.6 dB** |

47–49 dB 意味着只剩解码器/编码器的数值噪声，**不是另一个算法**。耗时真实图略慢 5–15 %，来自 `LoadVideo` 的额外解码、预览 PNG 生成与 `SaveVideo` 封装——属于实例级开销，与本次要优化的算法段无关。

### 4.3 指标怎么取的

| 指标 | 取法 |
|---|---|
| 阶段耗时 | `torch.cuda.synchronize()` 前后 + `perf_counter`，每阶段独立同步 |
| GPU 峰值 alloc / reserved | 每阶段前 `torch.cuda.reset_peak_memory_stats()`，阶段后读 `max_memory_allocated / max_memory_reserved` |
| 主机 RSS 峰值 | 每阶段前写 `/proc/self/clear_refs`（`VmHWM` 清零），阶段后读 `VmRSS` / `VmHWM` |
| 真实图的整卡占用 | 200 ms 采样 `nvidia-smi --query-gpu=memory.used` 取峰值（含实例基线） |
| 稳定性 | 每档跑 2 遍，两遍数字都在文中给出（不取平均，避免掩盖抖动） |

模型加载（约 2.1 s）在所有计时之外，与计算图跨 prompt 缓存模型的行为一致。

---

## 5. 测试结果

### 5.1 分辨率 / 帧率矩阵

1 s / 1280×720 / 24 帧素材，`per_batch=8`、`precision=float16`、`blend=0.5`、`crf=16`、目标 120 fps（24 → 120 帧）：

| 目标 | 节点选到的 `resize_mode` | 超分在做什么 | 总耗时 | GPU 峰值 alloc / reserved | 主机 RSS 峰值 | 相对实时 |
|---|---|---|---|---|---|---|
| 720p | `keep`（目标=源尺寸，超分整段跳过） | 不跑 | **4.0–5.1 s** | 1.2 / 1.8 GB | 4.2 GB | 4–5× |
| 1080p | `upscale` | x2 → 2560×1440 → Lanczos 降到 1920×1080 | 18.5–19.9 s | 14.7 / 20.7 GB | 8.2 GB | 20× |
| 1440p | `upscale` | x2 → 2560×1440，正好等于目标（Lanczos 空转一次） | 22.7–23.3 s | 14.7 / 20.7 GB | 13.4 GB | 22× |
| 2160p | `upscale` | x2 → 2560×1440，再 Lanczos 升到 3840×2160 | 77.0 s | 14.7 / 20.7 GB | **28.3 GB** | 75× |

> 「相对实时」= 处理耗时 / 素材时长。120 fps 输出下这是 24 帧进 120 帧出的成本。
> **720p 这一行是真实节点行为**：`resize_mode=auto` 发现目标等于源尺寸就选 `keep`，超分 / Lanczos / blend 三段全部不下发，只剩解码 + 补帧 + 编码。
> 若强制走超分再缩回 720p（脚本默认跑满所有阶段），同样素材是 11.5–12.4 s、14.7 GB 显存 —— 即「超分再缩小」比「什么都不做」贵约 3 倍。

720p `keep` 路径的单阶段（两遍，只有三段）：

| 阶段 | 耗时 | GPU 峰值 | RSS 峰值 |
|---|---|---|---|
| decode | 0.28–0.33 s | 18 MB | 1.7 GB |
| interp | 1.40–1.87 s | 1.19 GB | 3.0 GB |
| encode | 2.30–2.93 s | 18 MB | 4.2 GB |

**1080p/120 的单阶段**（表中是第二遍 19.9 s；第一遍 18.5 s，两遍的阶段拆分未单独归因，猜测是首次 CUDA 分配与 x264 预热，属未验证）：

| 阶段 | 耗时 | 占比 | GPU 峰值 | RSS 峰值 | 说明 |
|---|---|---|---|---|---|
| decode | 0.25 s | 1 % | 59 MB | 1.8 GB | 24 帧 1280×720 fp32 |
| upscale | 4.80 s | 24 % | **14.7 GB** | 4.7 GB | x2 → 2560×1440 |
| lanczos | 3.98 s | 20 % | — | 3.7 GB | PIL 逐帧 → 1920×1080 |
| blend | 2.21 s | 11 % | — | 4.3 GB | 与超分前的帧混合 |
| interp | 4.01 s | 20 % | 2.5 GB | 6.0 GB | x6 → 139 帧，结果 CPU fp32 |
| encode | 4.70 s | 24 % | — | 8.2 GB | 120 帧 → libx264 |

`nvidia-smi` 实测整卡峰值 **16.6 GB** = 14.7 GB torch alloc + 约 1.2 GB 实例基线 + CUDA context。

**2160p/120 的单阶段**（CPU 段全面爆掉）：

| 阶段 | 耗时 | RSS 峰值 |
|---|---|---|
| decode | 0.24 s | 1.4 GB |
| upscale | 4.77 s | 4.5 GB |
| lanczos | 18.56 s | 7.0 GB |
| blend | 14.97 s | 12.7 GB |
| interp | 15.29 s | 19.2 GB |
| encode | 23.11 s | 28.3 GB |

超分耗时与 1080p 几乎相同（4.8 s）——因为 x2 模型的输出尺寸只取决于**源**分辨率（720p → 1440p），
2160p 的额外成本全部落在后面的 Lanczos 放大 和 4K 编码上。

### 5.2 片长：主机内存线性增长，显存不变

960×960 素材 → 1080p/60（`per_batch=8`、fp16）：

| 输入 | 输出帧 | 总耗时 | 单输出帧耗时 | GPU 峰值 alloc | 主机 RSS 峰值 |
|---|---|---|---|---|---|
| 62 帧 / 5.13 s | 308 | **28.7 s** | 93 ms | 14.7 GB | 10.9 GB |
| 124 帧 / 10.29 s | 617 | **57.2 s** | 93 ms | 14.7 GB | **20.6 GB** |

- 耗时对片长严格线性（93 ms/输出帧）；
- **显存与片长无关**，只由 `per_batch` 和帧分辨率决定；
- **主机内存随帧数线性涨**：1080p 一帧 fp32 是 24.9 MB，补帧后的全部帧在编码结束前都留在内存里。

### 5.3 `per_batch` × 精度（只跑 decode + upscale）

1080p 目标、24 帧、每档两遍：

| per_batch | 精度 | 耗时（两遍） | GPU 峰值 alloc | GPU 峰值 reserved |
|---|---|---|---|---|
| 1 | fp16 | **4.09 / 3.96 s** | 1.86 GB | 2.63 GB |
| 2 | fp16 | 4.39 / 4.28 s | 3.70 GB | 5.20 GB |
| 4 | fp16 | 4.64 / 4.42 s | 7.36 GB | 10.35 GB |
| 8（默认） | fp16 | 4.77 / 4.54 s | 14.69 GB | 20.65 GB |
| 16 | fp16 | 4.84 s | 22.70 GB | 34.96 GB |
| 1 | fp32 | 7.31 / 7.09 s | 3.73 GB | — |
| 2 | fp32 | 7.85 / 7.57 s | 7.39 GB | — |
| 4 | fp32 | 8.18 / 7.92 s | 14.72 GB | — |
| 8 | fp32 | 8.33 / 8.06 s | 29.37 GB | — |

**`per_batch=1` 已经是吞吐最优。** 继续加批只线性吃显存、吞吐还略降（显存带不动、调度开销上升）。
fp32 相对 fp16 慢约 1.9 倍、显存约 2 倍。

### 5.4 补帧结果落点

单独跑 `decode + lanczos + interp`（24 帧 → x6 → 139 帧 @1080p，两遍）：

| 结果落点 | 耗时 | GPU 峰值 alloc |
|---|---|---|
| `cpu-fp32`（当前节点行为） | 3.39 / 3.16 s | 2.52 GB |
| `cpu-fp16` | 3.32 / 3.18 s | 2.52 GB |
| `cuda-fp16` | 3.34 / 3.08 s | 2.52 GB |

单段看不出差别：这一段里输入帧本身就占住了峰值。但整链 RSS 峰值（5.1 / 5.2 两张表）说明
补帧输出 `pairs×multiplier+1` 帧被**全量物化**在 CPU fp32 张量里，
1440p 以上时 `encode` 之前的峰值就是它造成的（1440p/120 的 interp 段 RSS 9.3 GB → encode 段 13.4 GB）。

### 5.5 真实图对照

| 场景 | 真实图 `VideoEnhance` exec / wall | 脚本 | 整卡显存峰值 |
|---|---|---|---|
| 1080p/120，1 s 片 | 20.2 s / 20.7 s | 18.5–19.9 s | 16.64 GB |
| 1080p/60，5.1 s 片 | 33.0 s / 33.5 s | 28.7 s | 16.64 GB |

真实图的 `execution_start → execution_success` 与 `wall` 相差不到 0.5 s，说明排队/上传不是瓶颈。
两次真实跑的显存峰值完全一致（16640 MiB），可复现性良好。

---

## 6. 瓶颈分析

```
1080p / 120fps，19.9 s 总耗时
GPU 侧  ████████████████████░░░░░░░░░░░░░░░░░░░░  44 %   upscale 4.8 + interp 4.0
CPU 侧  ██████████████████████████████░░░░░░░░░░  56 %   decode .3 + lanczos 4.0 + blend 2.2 + encode 4.7
```

1. **CPU 侧过半，且随分辨率超线性恶化**（2160p 时 74 %）。具体是三件事：
   - `comfy.utils.lanczos()` 是 **PIL 逐帧** + numpy uint8 往返，纯单线程；
   - `blend` 在 CPU fp32 上对全量帧做 `a*f1+b*f2`，并额外做一次完整 Lanczos；
   - `VideoEnhanceEncode` 逐帧 `tobytes()` 灌 ffmpeg 管道，Python 单线程。
2. **显存由 `per_batch` 决定**，默认 8 是这条链路上唯一能一按就把 14.7 GB 掉到 1.9 GB 的旋钮。
3. **主机内存是最先撞墙的资源**，因为它同时持有：超分结果、Lanczos 结果、补帧输入、补帧输出。
   1080p/60 的 10 s 素材已经 20.6 GB；容器没有内存上限，主机总内存 251 GB，但多任务并发时会互相挤。
4. **x2 模型对 2160p 目标贡献有限**：源 720p 经 x2 只有 1440p，到 2160p 剩下的放大由 Lanczos 完成。
   想真正 4K 超分需要换 x4 模型或分块放大，这是精度问题，不只是性能问题。
5. `interp` 的输出落点（CPU fp32）在单段测不出差异，但它是长任务内存峰值的来源；
   改成 `cuda-fp16` 或流式（边补边编码）能直接砍掉这一块。

---

## 7. 复现步骤

```sh
# 0. 前置：能 ssh gpu，且 comfyui-1 在跑（不改它任何配置）
scp -r bench gpu:~/dev/code/enhance-engine/

# 1. 冒烟（6 帧，480p）
$HOME/dev/code/enhance-engine/bench/run_bench.sh comfyui-1 \
    --video /instance/input/bench_1s_lemon.mp4 --resolution 480p \
    --target-fps 48 --limit-frames 6

# 2. 分辨率矩阵（每档两遍）
for r in 720p 1080p 1440p 2160p; do
  $HOME/dev/code/enhance-engine/bench/run_bench.sh comfyui-1 \
      --video /instance/input/bench_1s_lemon.mp4 --resolution $r \
      --target-fps 120 --repeat 2 --json /tmp/vebench/out/r_$r.json
done

# 3. per_batch / 精度 / 补帧落点扫描
bash $HOME/dev/code/enhance-engine/bench/sweep_matrix.sh

# 4. 真实图对照 + 逐帧 PSNR
python3 $HOME/dev/code/enhance-engine/bench/run_graph.py \
    --video bench_1s_lemon.mp4 --resolution 1080p --fps 120 \
    --out /tmp/graph.mp4
ffmpeg -i graph.mp4 -i standalone.mp4 -lavfi "[0:v][1:v]psnr" -f null -
```

### 原始结果

归档在 `docs/results/`（`bench_enhance.py --json` 的原始输出，可直接复算本文的每一张表）：

| 文件 | 内容 |
|---|---|
| `r_1080p120.json` | 1080p/120 全链路，两遍 |
| `r_2160p120.json` | 2160p/120 全链路 |
| `r_5s_1080p60.json`、`r_10s_1080p60.json` | 5.1 s、10.3 s 素材 → 1080p/60 |
| `r_upscale_pb1..16.json` | 超分段 `per_batch` 1/2/4/8/16（fp16） |
| `smoke.json` | 冒烟（6 帧，480p/48） |

未归档、只以本文表格形式保留的档位：720p `keep`、720p 强制全阶段、1440p/120、
`per_batch`×精度矩阵、补帧结果落点。原因是 `comfyui-1` 在 13:28 被重启过一次（`ExitCode=0`、`RestartCount=0`，
不是 OOM、不是测试导致的崩溃），容器 `/tmp` 随之清空，那几档的 JSON 没来得及拷出。
数字来自首次测量，未重跑。

## 8. 未覆盖 / 待确认

- [ ] 容器 `comfyui-1` 与 `comfyui-6` 共享 GPU 2，本次测试期间 `comfyui-6` 空闲；并发下的表现未测。
- [ ] `VideoEnhanceBatch` 的**分段**路径（`frame_load_cap` + `trim_first` + 外部拼接）未单独计时。
- [ ] 4K 以上（`--resolution` 上限 2160p）与竖屏 9:16 只做了尺寸换算验证，未跑满流程。
- [ ] 补帧模型 FILM（`film_net_fp16.safetensors`）未对比，只有 RIFE v4.26。
- [ ] 未测 GPU 20/30 系或显存更小的卡，`per_batch` 的最优值在 24 GB 卡上可能不同。
- [ ] 测试期间留下的产物：容器 `/tmp/vebench/`；实例 `user1/output/blenhance/` 下 4 组测试视频（约 13 MB，来自两次真实图对照跑）。

---

## 9. 后续：Rust 推理引擎

推理引擎从第一步 `decode` 开始重写，实现与对比见
[`rust-decode-stage.md`](rust-decode-stage.md)。要点：

- 输出与原版 PyAV/torch **逐字节一致**（720p/24 帧、960×960/62 帧两份 dump 的 SHA-256 相同）；
- 5.13 s / 960×960：`retain` 0.543 s vs 0.599 s（1.10×），峰值 893 MB vs 1902 MB；
  `stream` 0.328 s vs 0.599 s（1.82×），峰值 251 MB vs 1902 MB；
- 当前 stream 的瓶颈已定位为 FFmpeg 子进程的 RGB24 pipe，下一步是 in-process libavcodec，
  然后进入 upscale 阶段。

## 10. Rust 推理引擎 · upscale

第二步 `upscale`（RealESRGAN x2）已用 Rust 原生实现，详细对比见
[`rust-upscale-stage.md`](rust-upscale-stage.md)。要点：

- 输出与 PyTorch **逐字节一致**；
- 720p/24 帧、`per_batch=1`：Python 4.106 s vs Rust 4.462 s（0.92×，多次 0.84–0.92×）；
- 主机峰值 RSS **4739 MB → 2208 MB（2.15× 更低）**；
- GPU 峰值 **4929 MB → 5027 MB（+2 %）**，首次增量 2700 → 2610 MB；
- `per_batch=8` 两边都更差（GPU 峰值约 23 GB），`per_batch=1` 最优；
- 剩余速度差主要是 host 侧逐算子 FFI / 同步，下一步是整图 C++、TensorRT/ORT 或 CUDA Graph。

## 11. Rust 推理引擎 · Lanczos + blend

upscale 之后的 Lanczos 与 blend 已用 Rust 实现，详见
[`rust-post-stage.md`](rust-post-stage.md)。要点：

- resize：Python 2.913 s → Rust 0.147 s（19.8×），峰值 RSS 3703 → 1783 MB；
- blend：Python 1.644 s → Rust 0.119 s（13.8×），峰值 RSS 4435 → 1498 MB；
- 融合 post（两边各自 resize 后直接 blend）：Python 5.498 s → Rust 0.218 s（25.2×），
  峰值 RSS 5901 → 1994 MB；
- 不是 bit-identical（`fast_image_resize` vs PIL Lanczos），PSNR 59.6 / 70.1 / 64.3 dB，
  `max_abs ≤ 4/255`；如需逐字节一致需移植 Pillow 的定点 Lanczos。

## 12. Rust 推理引擎 · RIFE 补帧

补帧（RIFE v4.26）已用 Rust 重写，提供 native（逐算子 `tch`）和 TorchScript
（整图一次 FFI）两条后端，详见 [`rust-interp-stage.md`](rust-interp-stage.md)。要点：

- 1080p、24 帧、×6（139 帧）：Python 3.152 s → Rust native 1.469 s（2.15×）/
  jit 1.336 s（2.36×）；主机峰值 RSS 5527 MB → 4712/4741 MB；
- 1080p、24 帧、×2（47 帧）：Python 0.874 s → native 0.421 s（2.07×）/
  jit 0.453 s（1.93×）；主机峰值 RSS 3347 MB → 2528/2554 MB；
- PSNR：×6 83.06/83.08 dB，×2 83.56/83.23 dB（对 Python eager，fp16 数值噪声）；
- 关键收益来自 host 侧输出路径：复用 CPU 输出张量、`copy_` D2H、输入 `from_blob`
  零拷贝、GPU clamp、完整 warmup；此前 7 s 左右的耗时主要是 `Vec` 零初始化 / 页错误 / 慢 D2H；
- JIT 默认开启 TensorExpr 融合；64×64 小图融合会改变 fp16 数值（约 49 dB），
  严格回归用 `--no-jit-fuse`（同尺寸 77.6 dB）；1080p 融合路径仍有 83.0 dB。

## 13. Rust 推理引擎 · H.264 encode

最后一段 encode 已用 Rust + ffmpeg/libx264 重写，详见
[`rust-encode-stage.md`](rust-encode-stage.md)。要点：

- 1080p、139 帧、120 fps、crf=16：Python 3.890 s → Rust 3.977 s（0.98×），
  主机峰值 RSS 3803 → 3679 MB；
- 本次单次对比输出 MP4 **bit-identical**（1,218,866 bytes，SHA-256 相同）；
  x264 多线程重复运行不保证字节一致，整链比较使用解码后 PSNR；
- 瓶颈是 libx264，不是 Rust 的 f32→rgb24 转换；继续换语言不会显著提速，
  要提速需要 NVENC / 更快 preset，但会改变码流或画质；
- 运行时不需要 Python；`--audio-source` 已支持音频封装，本次性能对比未启用。

## 14. Rust 推理引擎 · 整链

`chain` 已在单进程内串起 decode → upscale → fused post → RIFE → resample → encode，
详见 [`rust-chain-stage.md`](rust-chain-stage.md)。1080p/120、24 帧输入：

| 实现 | 总耗时 | 主机峰值 RSS |
|---|---:|---:|
| Python `bench_enhance.py` | 24.743 s | 8208 MB |
| Rust `chain`（含 warmup，chunk=8） | **17.984 s** | **2938 MB** |

- 1.38× 更快，主机峰值 RSS 2.79× 更低；
- 最大收益来自 fused post：Python PIL Lanczos + blend 约 11.1 s，Rust 约 0.39 s；
- resample 只生成帧索引，encode 按索引取帧，避免复制 3.3 GB；
- 解码后视频 PSNR 约 50.7 dB，差异来自 Lanczos/fp16/x264，MP4 不保证字节一致。
- 5 秒素材：全物化 `73.8 s / 20.8 GB` → chunk=8 `67.8 s / 4.0 GB`；
  10 秒 chunk=8 `139.0 s / 5.2 GB`，内存不再随 interp 输出线性增长。
- 流式 decode（默认 >32 帧启用）：5 秒 `73.1 s / 3.20 GB`，10 秒 `137.4 s / 3.22 GB`；
  原始帧不再整段保留，10 秒峰值只比 5 秒高约 12 MB。
- 4K 压测（1 秒、120 fps、chunk=8）：`60.0 s / 6.84 GB`，120 帧；
  interp 25.7 s、encode 25.9 s，是 4K 的主要耗时。
