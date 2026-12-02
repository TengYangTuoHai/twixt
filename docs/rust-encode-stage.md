# Rust 推理引擎 · H.264 encode

本阶段把原链路的 `encode`（VHS_VideoCombine → ffmpeg/libx264）用 Rust 重写，
运行时不需要 Python。输入是补帧后的 raw f32 BHWC `[0,1]` 帧，输出 MP4。

## 1. 实现

`rust/src/encode.rs`：

- 读入 raw little-endian f32 BHWC；
- 逐帧按原版语义转成 `rgb24`：
  `(value * 255.0).clamp(0.0, 255.0) as u8`（截断，不四舍五入）；
- 通过 stdin pipe 喂给 ffmpeg：
  `rawvideo/rgb24 → libx264 → yuv420p`，`crf=16`，颜色参数与 Python 参考完全一致；
- ffmpeg 参数：
  `-color_range pc -colorspace rgb -color_primaries bt709 -color_trc iec61966-2-1`
  输入，`-vf scale=out_color_matrix=bt709`，`-color_range tv -colorspace bt709`
  输出；
- 可选 `--audio-source`：作为第二个输入直接与视频一起编码和封装，不再生成
  silent MP4，也不再复制整段视频流；
- 整链使用 `AsyncEncoder`：独立编码线程通过 2 帧有界队列消费 RGB24，
  与上一阶段的 GPU 计算重叠；
- stderr 用独立线程收集，避免 ffmpeg 管道死锁；
- 计时包含 ffmpeg 启动、f32→u8 转换、pipe 写入和编码完成。

## 2. 正确性

输入 `py_interp.f32`：1080p、139 帧、120 fps、crf=16。

本次 Python/Rust 单次对比的 MP4 **bit-identical**：

```
size:   1,218,866 bytes
sha256: 01894cc8b71f2351404d0f91d43099df428b64d2cc76f0d8c02522b851943452
```

这说明 f32→u8 的截断语义、rgb24 像素顺序、ffmpeg 参数和编码结果都与原版一致。

注意：x264 默认多线程编码，重复运行同一输入时 MP4 字节不保证完全一致；
两边的 **rgb24 输入帧**是逐字节一致的，MP4 哈希相同是本次调度下的结果，
不能当作每次运行的强保证。整链对比因此使用解码后的视频 PSNR。

## 3. 性能

| 实现 | 中位数 | 主机峰值 RSS | 输出 |
|---|---:|---:|---:|
| Python torch + ffmpeg | 3.890 s | 3803 MB | 1.2 MB |
| Rust + ffmpeg | 3.977 s | 3679 MB | 1.2 MB |

- 速度约 **0.98×**，在共享宿主机噪声范围内；
- 主机峰值 RSS 约 **1.03× 更低**；
- 输出 bit-identical。

**瓶颈是 x264**：两边几乎全部时间都在 ffmpeg 的 libx264 内，Rust 只是去掉了
Python 的逐帧 tensor 运算和 `tobytes()`，但无法缩短编码器本身。该阶段继续换语言
不会带来数量级提升；要提速只能换 preset、硬件编码器（NVENC）或改变编码参数，
这些都会改变输出码流/质量，不能和当前 bit-identical 目标混在一起比较。

## 4. 复现

```sh
RUST_BIN=/tmp/enhance-engine-full ./bench/run_encode_compare.sh comfyui-1 \
  --input-f32 /tmp/vebench/out/py_interp.f32 \
  --width 1920 --height 1080 --frames 139 \
  --fps 120 --crf 16 --repeat 2
```

只跑单边：

```sh
docker exec -e PYTHONPATH=/opt/comfyui -w /opt/comfyui comfyui-1 \
  python /tmp/vebench/encode_ref.py \
    --input-f32 /tmp/vebench/out/py_interp.f32 \
    --width 1920 --height 1080 --frames 139 \
    --fps 120 --crf 16 --output /tmp/vebench/out/py_encode.mp4

LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH \
  /tmp/vebench/enhance-engine-full encode \
    --input-f32 /tmp/vebench/out/py_interp.f32 \
    --width 1920 --height 1080 --frames 139 \
    --fps 120 --crf 16 --output /tmp/vebench/out/rs_encode.mp4
```

## 5. 下一步

- 整链集成时让 encode 直接消费 interp 的 GPU/内存输出，避免再落一份 3.3 GB raw f32；
- 若要 encode 本身更快，评估 NVENC 或更快的 x264 preset，并单独比较画质/码率；
- 音频 mux 已实现，但本次性能对比未启用音频。

结果文件：

- `docs/results/encode-stage/py_encode.json`
- `docs/results/encode-stage/rs_encode.json`
- `docs/results/encode-stage/compare.txt`
