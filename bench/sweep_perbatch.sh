#!/usr/bin/env bash
# per_batch sweep: VRAM vs throughput for the RealESRGAN stage alone.
set -euo pipefail
B=$HOME/dev/code/video-enhance-bench
for pb in 1 2 4 8 16; do
  echo "=== per_batch=$pb"
  "$B/run_bench.sh" comfyui-1 --video /instance/input/bench_1s_lemon.mp4 \
    --resolution 1080p --target-fps 120 --per-batch "$pb" --repeat 1 \
    --stages decode,upscale --label "pb=$pb 1080p upscale only" \
    --json "/tmp/vebench/out/pb_$pb.json" | python3 -c "import json,sys; d=json.load(sys.stdin); r=d['runs'][0]; s=r['stages'][-1]; print(f\"  upscale {s['seconds']}s  peak_alloc {s['gpu_peak_alloc_mb']}MB  reserved {s['gpu_peak_reserved_mb']}MB  rss {s['rss_peak_mb']}MB\")"
done
docker cp comfyui-1:/tmp/vebench/out "$B/out/container" >/dev/null 2>&1 || true
