#!/usr/bin/env bash
# Compare Python and Rust H.264 encode stages in a container.
set -euo pipefail

CONT=${1:-comfyui-1}
shift || true
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
INPUT=""
W=0
H=0
N=0
FPS=0
CRF=16
REPEAT=2
OUT=/tmp/vebench/out
HOST_OUT=/tmp/encode-compare
AUDIO=""
BIN=${RUST_BIN:-$ROOT/rust/target/release/enhance-engine}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-f32) INPUT=$2; shift 2 ;;
        --width) W=$2; shift 2 ;;
        --height) H=$2; shift 2 ;;
        --frames) N=$2; shift 2 ;;
        --fps) FPS=$2; shift 2 ;;
        --crf) CRF=$2; shift 2 ;;
        --repeat) REPEAT=$2; shift 2 ;;
        --audio-source) AUDIO=$2; shift 2 ;;
        --out-dir) OUT=$2; shift 2 ;;
        --host-out) HOST_OUT=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        -h|--help) sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

[[ -n "$INPUT" && "$W" -gt 0 && "$H" -gt 0 && "$N" -gt 0 && "$FPS" != "0" ]] || {
    echo "--input-f32 --width --height --frames --fps required" >&2
    exit 2
}
[[ -x "$BIN" ]] || { echo "Rust binary not found: $BIN" >&2; exit 2; }

docker exec "$CONT" mkdir -p "$OUT"
for f in encode_ref.py bench_enhance.py compare_encode.py; do
    docker cp "$HERE/$f" "$CONT":/tmp/vebench/$f >/dev/null
done
docker cp "$BIN" "$CONT":/tmp/vebench/enhance-engine-encode >/dev/null
docker exec "$CONT" chmod +x /tmp/vebench/enhance-engine-encode

PY_ARGS=(--input-f32 "$INPUT" --width "$W" --height "$H" --frames "$N"
         --fps "$FPS" --crf "$CRF" --output "$OUT/py_encode.mp4"
         --repeat "$REPEAT" --json "$OUT/py_encode.json")
RS_ARGS=(encode --input-f32 "$INPUT" --width "$W" --height "$H" --frames "$N"
         --fps "$FPS" --crf "$CRF" --output "$OUT/rs_encode.mp4"
         --repeat "$REPEAT" --json "$OUT/rs_encode.json")
if [[ -n "$AUDIO" ]]; then
    PY_ARGS+=(--audio-source "$AUDIO")
    RS_ARGS+=(--audio-source "$AUDIO")
fi

echo "== python/torch encode"
docker exec -e PYTHONPATH=/opt/comfyui -w /opt/comfyui "$CONT" \
    python /tmp/vebench/encode_ref.py "${PY_ARGS[@]}" >/dev/null
echo "== rust encode"
docker exec "$CONT" /tmp/vebench/enhance-engine-encode "${RS_ARGS[@]}" >/dev/null

mkdir -p "$HOST_OUT"
for f in py_encode.json rs_encode.json py_encode.mp4 rs_encode.mp4; do
    docker cp "$CONT:$OUT/$f" "$HOST_OUT/$f" >/dev/null
done
echo
python3 "$HERE/compare_encode.py" \
    --py "$HOST_OUT/py_encode.json" --rs "$HOST_OUT/rs_encode.json" \
    --py-mp4 "$HOST_OUT/py_encode.mp4" --rs-mp4 "$HOST_OUT/rs_encode.mp4"
