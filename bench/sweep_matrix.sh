#!/usr/bin/env bash
# Per_batch x precision (upscale only, 1080p target from a 720p source),
# and the interp result placement (cpu-fp32 = current node, cuda-fp16 = streaming).
set -euo pipefail
B=$HOME/dev/code/video-enhance-bench
V=/instance/input/bench_1s_lemon.mp4
row() { python3 -c "
import json,sys
d=json.load(sys.stdin); r=d['runs']
s=[x['stages'][-1] for x in r]
print('  %-34s %s s  gpu_alloc %s MB  rss %s MB' % (sys.argv[1],
  '/'.join('%5.2f'%x['seconds'] for x in s),
  '/'.join('%6.0f'%x['gpu_peak_alloc_mb'] for x in s),
  '/'.join('%6.0f'%x['rss_peak_mb'] for x in s)))" "$1"; }

echo "== upscale only, 720p -> 1080p, per_batch x precision (2 runs each)"
for pb in 1 2 4 8; do for pre in float16 float32; do
  "$B/run_bench.sh" comfyui-1 --video $V --resolution 1080p --target-fps 120 \
    --per-batch $pb --precision $pre --repeat 2 --stages decode,upscale \
    --label "pb$pb/$pre" | row "pb=$pb $pre"
done; done

echo "== interpolation stage, 24 frames -> x6 at 1080p, result placement"
for o in cpu-fp32 cpu-fp16 cuda-fp16; do
  "$B/run_bench.sh" comfyui-1 --video $V --resolution 1080p --target-fps 120 \
    --interp-out $o --repeat 2 --stages decode,lanczos,interp \
    --label "interp $o" | row "$o"
done
