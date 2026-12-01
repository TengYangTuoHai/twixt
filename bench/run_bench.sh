#!/usr/bin/env bash
# Run bench_enhance.py inside a ComfyUI container on the gpu host.
#   ./run_bench.sh [container] [bench args...]
# Everything is copied to /tmp/vebench in the container and nothing else is touched.
set -euo pipefail
CONT=${1:-comfyui-1}
shift || true
HERE=$(cd "$(dirname "$0")" && pwd)
docker exec "$CONT" mkdir -p /tmp/vebench/out
docker cp "$HERE/bench_enhance.py" "$CONT":/tmp/vebench/bench_enhance.py >/dev/null
docker exec -i -w /opt/comfyui -e PYTHONPATH=/opt/comfyui "$CONT" python /tmp/vebench/bench_enhance.py "$@"
