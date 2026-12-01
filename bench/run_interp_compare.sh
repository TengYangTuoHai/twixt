#!/usr/bin/env bash
# Compare PyTorch RIFE and Rust RIFE (native weights or TorchScript) in a container.
set -euo pipefail

CONT=${1:-comfyui-1}
shift || true
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
INPUT=""
W=0
H=0
N=0
MULT=2
BATCH=0
JIT=""
WARMUP=0
NO_JIT_FUSE=0
PRECISION=float16
REPEAT=2
NVML=0
OUT=/tmp/vebench/out
HOST_OUT=/tmp/interp-compare
BIN=${RUST_BIN:-$ROOT/rust/target/release/enhance-engine}
DUMP=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-f32) INPUT=$2; shift 2 ;;
        --width) W=$2; shift 2 ;;
        --height) H=$2; shift 2 ;;
        --frames) N=$2; shift 2 ;;
        --multiplier) MULT=$2; shift 2 ;;
        --batch) BATCH=$2; shift 2 ;;
        --jit) JIT=$2; shift 2 ;;
        --warmup) WARMUP=1; shift ;;
        --no-jit-fuse) NO_JIT_FUSE=1; shift ;;
        --precision) PRECISION=$2; shift 2 ;;
        --repeat) REPEAT=$2; shift 2 ;;
        --nvml-index) NVML=$2; shift 2 ;;
        --out-dir) OUT=$2; shift 2 ;;
        --host-out) HOST_OUT=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        --dump) DUMP=1; shift ;;
        -h|--help) sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

[[ -n "$INPUT" && "$W" -gt 0 && "$H" -gt 0 && "$N" -ge 2 && "$MULT" -ge 2 ]] || {
    echo "--input-f32 --width --height --frames --multiplier required" >&2
    exit 2
}
[[ -x "$BIN" ]] || { echo "Rust binary not found: $BIN" >&2; exit 2; }

docker exec "$CONT" mkdir -p "$OUT"
docker cp "$HERE/interp_ref.py" "$CONT":/tmp/vebench/interp_ref.py >/dev/null
docker cp "$HERE/export_rife_weights.py" "$CONT":/tmp/vebench/export_rife_weights.py >/dev/null
docker cp "$HERE/compare_interp.py" "$CONT":/tmp/vebench/compare_interp.py >/dev/null
docker cp "$HERE/compare_f32.py" "$CONT":/tmp/vebench/compare_f32.py >/dev/null
docker cp "$BIN" "$CONT":/tmp/vebench/enhance-engine-interp >/dev/null
docker exec "$CONT" chmod +x /tmp/vebench/enhance-engine-interp

WEIGHTS=$OUT/rife_v4.26.pt
echo "== export weights"
docker exec -w /opt/comfyui "$CONT" python /tmp/vebench/export_rife_weights.py \
    --out "$WEIGHTS"

PY_ARGS=(--input-f32 "$INPUT" --width "$W" --height "$H" --frames "$N"
         --multiplier "$MULT" --precision "$PRECISION" --repeat "$REPEAT"
         --nvml-index "$NVML" --json "$OUT/py_interp.json")
RS_ARGS=(interp --input-f32 "$INPUT" --width "$W" --height "$H" --frames "$N"
         --multiplier "$MULT" --precision "$PRECISION"
         --repeat "$REPEAT" --nvml-index "$NVML" --json "$OUT/rs_interp.json")
if [[ -n "$JIT" ]]; then
    PY_ARGS+=(--script "$JIT")
    RS_ARGS+=(--jit "$JIT")
else
    RS_ARGS+=(--model "$WEIGHTS")
fi
if [[ "$BATCH" -gt 0 ]]; then
    PY_ARGS+=(--batch "$BATCH")
    RS_ARGS+=(--batch "$BATCH")
fi
if [[ "$WARMUP" -eq 1 ]]; then
    PY_ARGS+=(--warmup)
    RS_ARGS+=(--warmup)
fi
if [[ "$NO_JIT_FUSE" -eq 1 ]]; then
    PY_ARGS+=(--no-texpr-fuser)
    RS_ARGS+=(--no-jit-fuse)
fi
if [[ "$DUMP" -eq 1 ]]; then
    PY_ARGS+=(--dump-f32 "$OUT/py_interp.f32")
    RS_ARGS+=(--dump-f32 "$OUT/rs_interp.f32")
fi

echo "== python/torch RIFE"
docker exec -e PYTHONPATH=/opt/comfyui -w /opt/comfyui "$CONT" \
    python /tmp/vebench/interp_ref.py "${PY_ARGS[@]}" >/dev/null
echo "== rust RIFE"
docker exec -e LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib \
    "$CONT" /tmp/vebench/enhance-engine-interp "${RS_ARGS[@]}" >/dev/null

mkdir -p "$HOST_OUT"
docker cp "$CONT:$OUT/py_interp.json" "$HOST_OUT/py_interp.json" >/dev/null
docker cp "$CONT:$OUT/rs_interp.json" "$HOST_OUT/rs_interp.json" >/dev/null
echo
python3 "$HERE/compare_interp.py" --py "$HOST_OUT/py_interp.json" --rs "$HOST_OUT/rs_interp.json"

if [[ "$DUMP" -eq 1 ]]; then
    OUT_FRAMES=$(( (N - 1) * MULT + 1 ))
    echo
    docker exec "$CONT" sha256sum "$OUT/py_interp.f32" "$OUT/rs_interp.f32"
    docker exec -w /opt/comfyui "$CONT" python /tmp/vebench/compare_f32.py \
        "$OUT/py_interp.f32" "$OUT/rs_interp.f32" \
        --width "$W" --height "$H" --frames "$OUT_FRAMES"
fi

