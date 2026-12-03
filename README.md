# twixt

**English** | [简体中文](README.zh-CN.md)

[![CI](https://github.com/TengYangTuoHai/twixt/actions/workflows/ci.yml/badge.svg)](https://github.com/TengYangTuoHai/twixt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.99.1%2B-orange.svg)](https://www.rust-lang.org/)

A video enhancement chain rewritten in Rust. Instead of running the pipeline as a ComfyUI graph of `bl-video-enhance` nodes, `twixt` is a fixed, purpose-built chain: stage outputs are verified against the Python reference, the whole job finishes about 2.6x faster with roughly 5x less host memory, and a single video can be spread across several GPUs.

The chain:

```
decode -> RealESRGAN x2 upscale -> fused resize/blend post
       -> RIFE v4.26 interp -> fps resample -> H.264 encode
```

No Python at runtime; depends on libtorch/cuDNN and FFmpeg.

## Versioning

Releases use `MAJOR.MINOR.PATCH`. The current version is `0.1.3`, matching the Git tag `0.1.3`. The same number tags the image you build locally with `docker compose build`; no prebuilt image is published. Fixes bump the patch number.

When cutting a release, update the package version in `rust/Cargo.toml`, the engine entry in `rust/Cargo.lock`, the image tag in `compose.yaml` and `org.opencontainers.image.version` in the Dockerfile. After verifying `docker compose exec api twixt --version` and `/health` on a GPU host, create an annotated Git tag with the same number on the release commit.

## Layout

| Path | Contents |
|---|---|
| `rust/` | Engine, per-stage implementations, CLI |
| `bench/` | Python reference implementations, comparison harnesses, container scripts |
| `docs/` | Design and comparison notes, archived results |
| `docs/results/` | JSON reports and comparison text for decode / upscale / post / interp / encode / chain |

## Requirements

| Dependency | Version | Purpose |
|---|---|---|
| Rust | 1.99.1 or newer | Builds the engine, matches the toolchain in the Dockerfile |
| NVIDIA driver | CUDA 13.0 capable | GPU inference and NVENC encoding |
| PyTorch / libtorch | 2.13.0 | Inference backend for `upscale` and `interp` |
| FFmpeg | with `ffmpeg` and `ffprobe` | Decoding, probing and muxing as subprocesses |
| Docker + Compose | optional | Container deployment |

Building the default feature set needs neither CUDA, libtorch nor FFmpeg. `build.rs` locates libtorch through the `LIBTORCH` environment variable and falls back to `python -c import torch` when it is unset.

## Model weights

This repository ships no model weights. Running `upscale`, `interp`, `chain` or `serve` requires two exported TorchScript files:

- `real_esrgan_x2.pt`, exported by `bench/export_esrgan_weights.py`
- `rife_v4.26.pt`, exported by `bench/export_rife_weights.py`

Put both into `models/` at the project root. The directory ships with a `models/README.md`, so a fresh clone already has it, and everything else inside is ignored by `.gitignore`. Docker deployments mount it read-only at `/models`, and `compose.yaml` sets `create_host_path: false`, so removing the directory makes startup fail. The weights come from upstream Real-ESRGAN and RIFE and keep their own licences.

## Quick start

Full engine with upscale / interp / encode / chain:

```sh
cargo build --release --manifest-path rust/Cargo.toml \
  --features "resize upscale"
```

Common entry points:

```sh
# single stage
rust/target/release/twixt decode --input video.mp4
rust/target/release/twixt encode \
  --input-f32 frames.f32 --width 1920 --height 1080 --frames 120 \
  --fps 120 --output out.mp4

# whole chain
LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH \
  rust/target/release/twixt chain \
    --input video.mp4 --output out.mp4 \
    --width 1920 --height 1080 --target-fps 120 \
    --upscale-model real_esrgan_x2.pt \
    --interp-model rife_v4.26.pt \
    --warmup --json chain.json
```

`chain` switches to streaming decode for inputs longer than 32 frames and chunks the work at 8 source frames. `--no-stream-decode` turns streaming off; `--chunk-frames 0` turns chunking off.

## HTTP API

### Docker deployment

On an x86-64 Linux host with NVIDIA GPUs, install Docker Compose and the NVIDIA Container Toolkit and use a driver that supports CUDA 13.0. The image bundles the engine, libtorch, the CUDA user-space libraries and FFmpeg. Put the exported `real_esrgan_x2.pt` and `rife_v4.26.pt` into `models/`; both are mounted read-only at `/models`.

```sh
docker compose up -d --build --wait
curl --fail http://127.0.0.1:18080/health

curl --fail -H "Content-Type: video/mp4" --data-binary @input.mp4 \
  "http://127.0.0.1:18080/v1/enhance?width=1920&height=1080&target_fps=60&blend=0.3&crf=20" \
  --output enhanced.mp4
```

Host GPU `0` is used by default and the port is published on `127.0.0.1:18080` only. `GPU_DEVICE`, `MODEL_DIR`, `HTTP_PORT` and `BIND_ADDRESS` can be set in a `.env` file next to `compose.yaml`. Other containers on the same Docker host reach the service at `http://api:8080` after joining the `twixt_default` network. Follow the logs with `docker compose logs -f api`.

### One video across several GPUs

Both `chain` and `serve` accept a comma-separated list of CUDA device ids. Adding `--gpu 1,2` to the command above, for example, processes one video on GPUs 1 and 2. Each card loads its own upscale model and, when interpolation is needed, its own RIFE model. The cards work through consecutive frame blocks in parallel, and neighbouring blocks share the boundary frames that interpolation requires. The engine resamples in timeline order and encodes along the same path, audio included.

The following starts a separate two-GPU instance on port `18081`.

```sh
GPU_DEVICE_1=1 GPU_DEVICE_2=2 HTTP_PORT=18081 \
  docker compose -p twixt-multigpu -f compose.yaml -f compose.multigpu.yaml up -d --build --wait
curl --fail http://127.0.0.1:18081/health
```

The override maps two host GPUs into the container, and the service selects them with `ENHANCE_GPUS=0,1`. `POST /v1/enhance` behaves exactly as in the single-GPU case. `ENHANCE_WORKERS=1` (the default) means one video uses both cards at once; raising it lets several videos share the set, each holding its own share of GPU memory. When running `serve` directly, `--gpu` takes precedence over `ENHANCE_GPUS`.

The two-GPU instance can use NVENC as well: export `ENHANCE_NVENC_CQ=23 NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` before the deployment command and omit `crf` in requests. Measurements for 4K60 on GPUs 1 and 2 are in the [two-GPU NVENC rerun](docs/rust-chain-stage.md#9-gpu-12-的-4k60-复测).

In multi-GPU mode the engine derives how many frames each block must emit from the whole-timeline resampling order. When the RGB24 output budget allows, one card can process several source frames back to back. `--chunk-frames N` further caps the number of source frames per block. `--chunk-frames 0` and `--no-stream-decode` decode all source frames into memory first and then hand out work. `total_seconds` in the JSON report is whole-chain wall clock excluding explicit warm-up; the upscale and interp sections record each card accumulated working time.

Single-video timing and output quality for 1080p60 and 4K60 are in the [two-GPU test notes](docs/rust-chain-stage.md#7-单视频多卡实测2026-12-02).

### Four GPUs and NVENC

On a host with NVENC, the configuration below runs one video across host GPUs 4 to 7 and encodes H.264 with the NVENC engine of the first card. The four-GPU instance requests the `video` driver capability and defaults to quality CQ 23. `ENHANCE_NVENC_CQ` takes an integer from 1 to 51.

```sh
HTTP_PORT=18082 docker compose -p twixt-fourgpu \
  -f compose.yaml -f compose.fourgpu.yaml up -d --build --wait
curl --fail -H "Content-Type: video/mp4" --data-binary @input.mp4 \
  "http://127.0.0.1:18082/v1/enhance?width=3840&height=2160&target_fps=60" \
  --output enhanced-4k.mp4
```

On the command line, append `--gpu 0,1,2,3 --nvenc-cq 23` to the `chain` arguments to reproduce the container configuration. Without `--nvenc-cq` the engine uses x264 CRF 16. An HTTP client that omits `crf` inherits the service setting; an explicit `crf` makes that request use x264. CQ and CRF are quality controls of different encoders, so the same number can produce different quality and file size. See the [four-GPU 4K60 notes](docs/rust-chain-stage.md#8-四卡-4k60-与-nvenc).

### Running locally

On a GPU host that can run `chain`, build with the `server` feature, which pulls in the `upscale` and `resize` features the chain needs. Pass both exported weights at startup and pick the CUDA device with `--gpu`; the default is `0`.

```sh
cargo build --release --manifest-path rust/Cargo.toml --features server
rust/target/release/twixt serve \
  --upscale-model /models/real_esrgan_x2.pt \
  --interp-model /models/rife_v4.26.pt
```

It listens on `127.0.0.1:8080` by default, reachable from programs on the same host. To expose it to other machines on a trusted network, start it with `--bind 0.0.0.0:8080`. The service speaks plain HTTP and has no authentication.

```sh
curl --fail http://127.0.0.1:8080/health

curl --fail --show-error \
  -H "Content-Type: video/mp4" \
  --data-binary @input.mp4 \
  "http://127.0.0.1:8080/v1/enhance?width=1920&height=1080&target_fps=60" \
  --output enhanced.mp4
```

`POST /v1/enhance` takes the raw bytes of an MP4 and accepts `video/mp4` and `application/octet-stream`. A video needs at least two frames, and uploads are capped at 1 GiB. `width` and `height` are required output dimensions, each an even number between 2 and 4096. `target_fps` accepts 1 to 240 and defaults to 120.

| Optional query parameter | Range | Default | Effect |
|---|---|---|---|
| `blend` | 0 to 1, inclusive | `0.5` | Share of the enhanced image in the blend. `0` keeps the plainly rescaled source, `1` uses the enhanced result only. |
| `crf` | integer 0 to 51 | follows the service setting, usually x264 CRF 16 | Sets x264 quality explicitly. Lower values usually mean fewer compression artefacts and larger files. |

Requests are synchronous: a success returns `200` with a `video/mp4` body, and an audio track in the input is encoded as AAC. Several clients can upload concurrently. Once a video passes preflight it waits, in arrival order, for a free GPU worker. The worker is released when enhancement ends, so results can stream back while the next video starts. Client read timeouts must cover queueing plus enhancement. `GET /health` stays available during enhancement and returns `200` with `ok`.

Each instance enhances one video at a time by default and accepts four more requests. Set `ENHANCE_WORKERS` and `ENHANCE_QUEUE_SIZE` in the Compose `.env` and run `docker compose up -d` again to apply. The same environment variables work when running locally. Every worker loads its own models on each selected GPU, so size the parallelism from GPU memory and frame size. The queue length can be `0`.

With `ENHANCE_WORKERS=2` and `ENHANCE_QUEUE_SIZE=4`, up to six requests can be uploading, in preflight, queued, enhancing or waiting to start streaming back. When capacity is exhausted, new requests get `429` and callers can retry later. Results that have started streaming back are counted separately, so at most six can stream at once in this configuration. Callers must keep the connection open while queued.

Errors from the enhancement endpoint look like `{"error":"..."}`: a bad parameter or empty upload returns `400`, 60 seconds without upload data returns `408`, exceeding the upload cap returns `413`, an unsupported Content-Type returns `415`, a failed preflight returns `422`, and an engine failure returns `500`.

## Results

The Python baseline is the original chain executed as a ComfyUI graph with `bl-video-enhance` nodes, not a bare PyTorch kernel benchmark. Measurement method and full data are in [docs/video-enhance-bench.md](docs/video-enhance-bench.md).

- decode: byte-identical to the original PyAV/torch output.
- upscale: byte-identical to PyTorch output, about 2.15x lower host peak RSS.
- post: fused resize + blend, about 25x over the original.
- interp: RIFE native/JIT, 1080p x6, about 2.2 to 2.4x over the original (stage peak).
- encode: single-run comparison produces a bit-identical MP4; x264 with multiple threads is not guaranteed to repeat byte for byte.
- Full chain, 1080p/120, 1 s: Python `15.265 s / 8216 MB` to Rust `5.826 s / 1669 MB` (2.62x faster, 4.92x less host memory, median of 3).
- 10 s streaming: Python `148.6 s / 72.3 GB` to Rust `49.2 s / 1.69 GB`.
- 4K 1 s: Python `42.89 s / 28.3 GB` to Rust `13.38 s / 2.68 GB`, 120 frames out.

## Documentation

Stage-by-stage notes live in `docs/` and are currently written in Chinese:

- `docs/rust-decode-stage.md`
- `docs/rust-upscale-stage.md`
- `docs/rust-post-stage.md`
- `docs/rust-interp-stage.md`
- `docs/rust-encode-stage.md`
- `docs/rust-chain-stage.md`
- `docs/video-enhance-bench.md`

The Python reference harness is described in `bench/README.md`.

## Known limits

- Still depends on libtorch/cuDNN and the FFmpeg C libraries; this is not a pure Rust implementation with zero C/CUDA dependencies.
- x264 is multi-threaded by default, so encodes are not guaranteed to be byte-identical across runs; chain correctness is checked with PSNR on the decoded result.
- Streaming decode needs the total frame count up front (`nb_frames` from probe, or `--limit-frames`).
- A version that overlapped asynchronous decode with chunk computation blocked and was reverted to the stable synchronous streaming path.

## License

Source is released under [MIT](LICENSE). Licences of third-party components (libtorch, CUDA, FFmpeg, x264) and the GPL obligations that apply when redistributing the Docker image are listed in [NOTICE](NOTICE).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development environment, build commands, pre-submit checks and PR conventions. Release history is in [CHANGELOG.md](CHANGELOG.md). Please report security issues privately as described in [SECURITY.md](SECURITY.md), not in a public issue.
