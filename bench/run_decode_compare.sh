#!/usr/bin/env bash
# Compare the original PyAV decode stage with the Rust decoder on the same clip.
# Run this on the GPU host (the machine with docker), not inside the container.
#
#   ./run_decode_compare.sh comfyui-1 --video /instance/input/s1_12fps.mp4 \
#       --repeat 5 --workers 8 --threads 2
#
# The Rust binary defaults to ../rust/target/release/enhance-engine or
# ../rust-enhance-engine. Override with --bin or RUST_BIN=...
set -euo pipefail

CONT=${1:-comfyui-1}
shift || true

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
VIDEO=""
REPEAT=5
LIMIT=0
WORKERS=8
THREADS=2
MODE=retain
OUT=/tmp/vebench/out
HOST_OUT=/tmp/decode-compare
BIN=${RUST_BIN:-}
DUMP=0

usage() {
    sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --video) VIDEO=$2; shift 2 ;;
        --repeat) REPEAT=$2; shift 2 ;;
        --limit-frames) LIMIT=$2; shift 2 ;;
        --workers) WORKERS=$2; shift 2 ;;
        --threads) THREADS=$2; shift 2 ;;
        --mode) MODE=$2; shift 2 ;;
        --out-dir) OUT=$2; shift 2 ;;
        --host-out) HOST_OUT=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        --dump) DUMP=1; shift ;;
        -h|--help) usage 0 ;;
        *) echo "unknown option: $1" >&2; usage 2 ;;
    esac
done

[[ -n "$VIDEO" ]] || { echo "--video is required" >&2; usage 2; }
[[ "$VIDEO" = /* ]] || { echo "--video must be a path inside the container" >&2; exit 2; }

if [[ -z "$BIN" ]]; then
    for candidate in "$ROOT/rust/target/release/enhance-engine" "$ROOT/rust-enhance-engine"; do
        if [[ -x "$candidate" ]]; then
            BIN=$candidate
            break
        fi
    done
fi
[[ -x "$BIN" ]] || { echo "Rust binary not found; build it and/or pass --bin" >&2; exit 2; }

docker exec "$CONT" mkdir -p "$OUT"
docker cp "$HERE/bench_enhance.py" "$CONT":/tmp/vebench/bench_enhance.py >/dev/null
docker cp "$HERE/decode_ref.py" "$CONT":/tmp/vebench/decode_ref.py >/dev/null
docker cp "$HERE/compare_f32.py" "$CONT":/tmp/vebench/compare_f32.py >/dev/null
docker cp "$BIN" "$CONT":/tmp/vebench/enhance-engine >/dev/null
docker exec "$CONT" chmod +x /tmp/vebench/enhance-engine

echo "== python/PyAV decode (original)"
PY_ARGS=(--video "$VIDEO" --resolution 1080p --stages decode --repeat "$REPEAT"
         --json "$OUT/py_decode.json")
[[ "$LIMIT" -gt 0 ]] && PY_ARGS+=(--limit-frames "$LIMIT")
docker exec -w /opt/comfyui "$CONT" python /tmp/vebench/bench_enhance.py "${PY_ARGS[@]}" >/dev/null

echo "== rust decode (mode=$MODE threads=$THREADS workers=$WORKERS)"
RS_ARGS=(decode --input "$VIDEO" --repeat "$REPEAT" --workers "$WORKERS"
         --threads "$THREADS" --mode "$MODE" --json "$OUT/rs_decode.json")
[[ "$LIMIT" -gt 0 ]] && RS_ARGS+=(--limit-frames "$LIMIT")
docker exec "$CONT" /tmp/vebench/enhance-engine "${RS_ARGS[@]}" >/dev/null

mkdir -p "$HOST_OUT"
docker cp "$CONT:$OUT/py_decode.json" "$HOST_OUT/py_decode.json" >/dev/null
docker cp "$CONT:$OUT/rs_decode.json" "$HOST_OUT/rs_decode.json" >/dev/null

echo
python3 "$HERE/compare_decode.py" --py "$HOST_OUT/py_decode.json" \
    --rs "$HOST_OUT/rs_decode.json"

if [[ "$DUMP" -eq 1 ]]; then
    if [[ "$MODE" != "retain" ]]; then
        echo "--dump requires --mode retain" >&2
        exit 2
    fi
    echo
    echo "== bit-exact check"
    docker exec -w /opt/comfyui "$CONT" python /tmp/vebench/decode_ref.py \
        --video "$VIDEO" --limit-frames "$LIMIT" --repeat 1 \
        --dump-f32 "$OUT/py.f32" >/dev/null
    docker exec "$CONT" /tmp/vebench/enhance-engine decode --input "$VIDEO" \
        --limit-frames "$LIMIT" --repeat 1 --workers "$WORKERS" --threads "$THREADS" \
        --mode retain --dump-f32 "$OUT/rs.f32" >/dev/null
    docker exec "$CONT" sha256sum "$OUT/py.f32" "$OUT/rs.f32"
    read -r W H NF < <(python3 - "$HOST_OUT/rs_decode.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d["runs"][0]
print(d["input"]["width"], d["input"]["height"], r["frames"])
PY
)
    docker exec -w /opt/comfyui "$CONT" python /tmp/vebench/compare_f32.py \
        "$OUT/py.f32" "$OUT/rs.f32" --width "$W" --height "$H" --frames "$NF"
fi

echo
echo "json: $HOST_OUT/py_decode.json $HOST_OUT/rs_decode.json"

