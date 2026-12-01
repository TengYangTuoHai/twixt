#!/usr/bin/env bash
# Compare the original PyTorch RealESRGAN x2 stage with the Rust/tch stage.
# Run on the GPU host. Input must be raw little-endian f32 BHWC frames.
#
# Example:
#   ./run_upscale_compare.sh comfyui-1 --input-f32 /tmp/vebench/out/input.f32 \
#       --width 1280 --height 720 --frames 24 --repeat 3 --dump
set -euo pipefail

CONT=${1:-comfyui-1}
shift || true
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
INPUT=""
W=0
H=0
N=0
PER_BATCH=1
PRECISION=float16
REPEAT=3
NVML=0
OUT=/tmp/vebench/out
HOST_OUT=/tmp/upscale-compare
BIN=${RUST_BIN:-$ROOT/rust/target/release/enhance-engine}
DUMP=0
CUDNN=0
WARMUP=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-f32) INPUT=$2; shift 2 ;;
        --width) W=$2; shift 2 ;;
        --height) H=$2; shift 2 ;;
        --frames) N=$2; shift 2 ;;
        --per-batch) PER_BATCH=$2; shift 2 ;;
        --precision) PRECISION=$2; shift 2 ;;
        --repeat) REPEAT=$2; shift 2 ;;
        --nvml-index) NVML=$2; shift 2 ;;
        --out-dir) OUT=$2; shift 2 ;;
        --host-out) HOST_OUT=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        --dump) DUMP=1; shift ;;
        --cudnn-benchmark) CUDNN=1; shift ;;
        --warmup) WARMUP=1; shift ;;
        -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

[[ -n "$INPUT" && "$W" -gt 0 && "$H" -gt 0 && "$N" -gt 0 ]] || {
    echo "--input-f32 --width --height --frames are required" >&2
    exit 2
}
[[ -x "$BIN" ]] || { echo "Rust binary not found: $BIN" >&2; exit 2; }
case "$PRECISION" in
    float16) RUST_PREC=half ;;
    float32) RUST_PREC=float ;;
    *) echo "Rust upscale currently supports float16/float32" >&2; exit 2 ;;
esac

docker exec "$CONT" mkdir -p "$OUT"
docker cp "$HERE/export_esrgan_weights.py" "$CONT":/tmp/vebench/export_esrgan_weights.py >/dev/null
docker cp "$HERE/upscale_ref.py" "$CONT":/tmp/vebench/upscale_ref.py >/dev/null
docker cp "$HERE/compare_f32.py" "$CONT":/tmp/vebench/compare_f32.py >/dev/null
docker cp "$BIN" "$CONT":/tmp/vebench/enhance-engine-upscale >/dev/null
docker exec "$CONT" chmod +x /tmp/vebench/enhance-engine-upscale

WEIGHTS=$OUT/real_esrgan_x2.pt
echo "== export weights"
docker exec -w /opt/comfyui "$CONT" python /tmp/vebench/export_esrgan_weights.py \
    --out "$WEIGHTS"

echo "== python/torch upscale"
PY_ARGS=(--input-f32 "$INPUT" --width "$W" --height "$H" --frames "$N"
         --per-batch "$PER_BATCH" --precision "$PRECISION" --repeat "$REPEAT"
         --nvml-index "$NVML" --json "$OUT/py_upscale.json")
RS_ARGS=(upscale --input-f32 "$INPUT" --width "$W" --height "$H" --frames "$N"
         --model "$WEIGHTS" --per-batch "$PER_BATCH" --precision "$RUST_PREC"
         --nvml-index "$NVML" --repeat "$REPEAT" --json "$OUT/rs_upscale.json")
if [[ "$DUMP" -eq 1 ]]; then
    PY_ARGS+=(--dump-f32 "$OUT/py_upscale.f32")
    RS_ARGS+=(--dump-f32 "$OUT/rs_upscale.f32")
fi
if [[ "$CUDNN" -eq 1 ]]; then
    PY_ARGS+=(--cudnn-benchmark)
    RS_ARGS+=(--cudnn-benchmark)
fi
if [[ "$WARMUP" -eq 1 ]]; then
    PY_ARGS+=(--warmup)
    RS_ARGS+=(--warmup)
fi
docker exec -w /opt/comfyui "$CONT" python /tmp/vebench/upscale_ref.py \
    "${PY_ARGS[@]}" >/dev/null

echo "== rust/tch upscale"
docker exec -e LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib \
    "$CONT" /tmp/vebench/enhance-engine-upscale "${RS_ARGS[@]}" >/dev/null

mkdir -p "$HOST_OUT"
docker cp "$CONT:$OUT/py_upscale.json" "$HOST_OUT/py_upscale.json" >/dev/null
docker cp "$CONT:$OUT/rs_upscale.json" "$HOST_OUT/rs_upscale.json" >/dev/null
echo
python3 "$HERE/compare_upscale.py" --py "$HOST_OUT/py_upscale.json" \
    --rs "$HOST_OUT/rs_upscale.json"

if [[ "$DUMP" -eq 1 ]]; then
    echo
    echo "== bit-exact check"
    docker exec "$CONT" sha256sum "$OUT/py_upscale.f32" "$OUT/rs_upscale.f32"
    docker exec -w /opt/comfyui "$CONT" python /tmp/vebench/compare_f32.py \
        "$OUT/py_upscale.f32" "$OUT/rs_upscale.f32" \
        --width $((W * 2)) --height $((H * 2)) --frames "$N"
fi
echo
echo "json: $HOST_OUT/py_upscale.json $HOST_OUT/rs_upscale.json"

