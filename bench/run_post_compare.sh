#!/usr/bin/env bash
# Compare graph-equivalent PIL Lanczos+PIL blend with Rust fused post stage.
set -euo pipefail

CONT=${1:-comfyui-1}
shift || true
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
ORIGINAL=""
ENHANCED=""
SW=0
SH=0
EW=0
EH=0
W=0
H=0
N=0
FACTOR=0.5
REPEAT=3
WORKERS=8
OUT=/tmp/vebench/out
HOST_OUT=/tmp/post-compare
BIN=${RUST_BIN:-$ROOT/rust/target/release/enhance-engine}
DUMP=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --original-f32) ORIGINAL=$2; shift 2 ;;
        --enhanced-f32) ENHANCED=$2; shift 2 ;;
        --src-width) SW=$2; shift 2 ;;
        --src-height) SH=$2; shift 2 ;;
        --enhanced-width) EW=$2; shift 2 ;;
        --enhanced-height) EH=$2; shift 2 ;;
        --width) W=$2; shift 2 ;;
        --height) H=$2; shift 2 ;;
        --frames) N=$2; shift 2 ;;
        --factor) FACTOR=$2; shift 2 ;;
        --repeat) REPEAT=$2; shift 2 ;;
        --workers) WORKERS=$2; shift 2 ;;
        --out-dir) OUT=$2; shift 2 ;;
        --host-out) HOST_OUT=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        --dump) DUMP=1; shift ;;
        -h|--help) sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

[[ -n "$ORIGINAL" && -n "$ENHANCED" && "$SW" -gt 0 && "$SH" -gt 0 && "$EW" -gt 0 && "$EH" -gt 0 && "$W" -gt 0 && "$H" -gt 0 && "$N" -gt 0 ]] || {
    echo "input and dimensions are required" >&2
    exit 2
}
[[ -x "$BIN" ]] || { echo "Rust binary not found: $BIN" >&2; exit 2; }

docker exec "$CONT" mkdir -p "$OUT"
docker cp "$HERE/resize_ref.py" "$CONT":/tmp/vebench/resize_ref.py >/dev/null
docker cp "$HERE/post_ref.py" "$CONT":/tmp/vebench/post_ref.py >/dev/null
docker cp "$HERE/compare_post.py" "$CONT":/tmp/vebench/compare_post.py >/dev/null
docker cp "$HERE/compare_f32.py" "$CONT":/tmp/vebench/compare_f32.py >/dev/null
docker cp "$BIN" "$CONT":/tmp/vebench/enhance-engine-post >/dev/null
docker exec "$CONT" chmod +x /tmp/vebench/enhance-engine-post

PY_ARGS=(--original-f32 "$ORIGINAL" --enhanced-f32 "$ENHANCED"
         --src-width "$SW" --src-height "$SH"
         --enhanced-width "$EW" --enhanced-height "$EH"
         --width "$W" --height "$H" --frames "$N" --factor "$FACTOR"
         --repeat "$REPEAT" --json "$OUT/py_post.json")
RS_ARGS=(post --original-f32 "$ORIGINAL" --enhanced-f32 "$ENHANCED"
         --src-width "$SW" --src-height "$SH"
         --enhanced-width "$EW" --enhanced-height "$EH"
         --width "$W" --height "$H" --frames "$N" --factor "$FACTOR"
         --repeat "$REPEAT" --workers "$WORKERS" --json "$OUT/rs_post.json")
if [[ "$DUMP" -eq 1 ]]; then
    PY_ARGS+=(--dump-f32 "$OUT/py_post.f32")
    RS_ARGS+=(--dump-f32 "$OUT/rs_post.f32")
fi

echo "== python/pil chain"
docker exec -w /opt/comfyui "$CONT" python /tmp/vebench/post_ref.py "${PY_ARGS[@]}" >/dev/null
echo "== rust fused post"
docker exec "$CONT" /tmp/vebench/enhance-engine-post "${RS_ARGS[@]}" >/dev/null

mkdir -p "$HOST_OUT"
docker cp "$CONT:$OUT/py_post.json" "$HOST_OUT/py_post.json" >/dev/null
docker cp "$CONT:$OUT/rs_post.json" "$HOST_OUT/rs_post.json" >/dev/null
echo
python3 "$HERE/compare_post.py" --py "$HOST_OUT/py_post.json" --rs "$HOST_OUT/rs_post.json"
if [[ "$DUMP" -eq 1 ]]; then
    echo
    docker exec "$CONT" sha256sum "$OUT/py_post.f32" "$OUT/rs_post.f32"
    docker exec -w /opt/comfyui "$CONT" python /tmp/vebench/compare_f32.py \
        "$OUT/py_post.f32" "$OUT/rs_post.f32" --width "$W" --height "$H" --frames "$N"
fi

