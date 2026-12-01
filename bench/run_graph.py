#!/usr/bin/env python3
"""Time the real VideoEnhance graph through the ComfyUI HTTP API.

This is the reference measurement the standalone bench is validated against: it
submits LoadVideo -> VideoEnhance exactly as the UI would, polls /history for the
prompt, reports wall time plus the execution_start/execution_success stamps, and
downloads the produced MP4 so its frames can be compared with the standalone
harness output.

Runs on the gpu host (needs 127.0.0.1:8188).
"""

import argparse
import json
import subprocess
import threading
import time
import urllib.parse
import urllib.request


def req(url, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        body = f.read()
    return json.loads(body or b"{}")


class GpuSampler(threading.Thread):
    """Peak `nvidia-smi` memory for the given GPU while the prompt runs."""

    def __init__(self, gpu):
        super().__init__(daemon=True)
        self.gpu = gpu
        self.peak = 0
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "-i", str(self.gpu), "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5).stdout.strip()
                self.peak = max(self.peak, int(out))
            except Exception:
                pass
            time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--video", default="bench_1s_lemon.mp4")
    ap.add_argument("--resolution", default="1080p")
    ap.add_argument("--fps", default="120")
    ap.add_argument("--node", default="VideoEnhance")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--out", default="/tmp/vebench/out/graph.mp4")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    prompt = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": args.video}},
        "2": {"class_type": args.node,
              "inputs": {"video": ["1", 0], "resolution": args.resolution, "fps": args.fps}},
    }
    if args.node != "VideoEnhance":
        prompt["2"]["inputs"] = {"video": ["1", 0], "width": 1920, "height": 1080,
                                 "target_fps": float(args.fps), "blend": 0.5, "crf": 16}

    before = req(f"{args.server}/history?max_items=1")
    sampler = GpuSampler(args.gpu)
    sampler.start()
    t0 = time.time()
    res = req(f"{args.server}/prompt", {"prompt": prompt, "client_id": "vebench"})
    pid = res.get("prompt_id")
    if not pid:
        raise SystemExit(f"submit failed: {res}")

    while True:
        hist = req(f"{args.server}/history/{pid}")
        if pid in hist:
            break
        if time.time() - t0 > 3600:
            raise SystemExit("timeout waiting for the prompt")
        time.sleep(0.25)
    wall = time.time() - t0
    sampler.stop.set()
    sampler.join(timeout=6)

    entry = hist[pid]
    msgs = entry.get("status", {}).get("messages", [])
    stamps = {}
    for name, payload in msgs:
        stamps.setdefault(name, payload.get("timestamp"))

    outs = []
    for node_out in entry.get("outputs", {}).values():
        for item in node_out.get("images", []) + node_out.get("gifs", []):
            if item.get("type", "output") == "output":
                outs.append(item)
    outs.sort(key=lambda i: i.get("metadata", {}).get("frame_count", 0), reverse=True)
    saved = None
    if outs:
        q = urllib.parse.urlencode({"filename": outs[0]["filename"],
                                    "subfolder": outs[0].get("subfolder", ""),
                                    "type": outs[0].get("type", "output")})
        with urllib.request.urlopen(f"{args.server}/view?{q}", timeout=120) as f:
            data = f.read()
        with open(args.out, "wb") as fh:
            fh.write(data)
        saved = args.out

    report = dict(
        node=args.node, video=args.video, resolution=args.resolution, fps=args.fps,
        prompt_id=pid, wall_seconds=round(wall, 3),
        exec_seconds=round((stamps.get("execution_success", 0) - stamps.get("execution_start", 0)) / 1000, 3)
        if "execution_start" in stamps and "execution_success" in stamps else None,
        gpu_peak_used_mb=sampler.peak, output=outs[0] if outs else None, saved=saved,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
