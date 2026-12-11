"""Start a four- or eight-GPU fleet, verify streaming inference, then release it."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import subprocess
import time
from urllib.request import ProxyHandler, build_opener

from launch import MODEL, PYTHON, ROOT, WEIGHTS, check_weights

HTTP = build_opener(ProxyHandler({}))


def gpu_state():
    def query(args):
        return subprocess.check_output(["nvidia-smi", args, "--format=csv,noheader,nounits"], text=True).strip()

    return {"gpu": query("--query-gpu=index,uuid,memory.used"),
            "processes": query("--query-compute-apps=gpu_uuid,pid,used_memory")}


def announce(message):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), message, flush=True)


def wait_for_sizes(manifest_path, timeout):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("id", "deepseek-ai/DeepSeek-V4-Flash") != "deepseek-ai/DeepSeek-V4-Flash":
        raise ValueError("Expected Hugging Face metadata for deepseek-ai/DeepSeek-V4-Flash")
    shards = {entry["rfilename"]: entry["size"] for entry in manifest["siblings"]
              if entry["rfilename"].endswith(".safetensors")}
    if len(shards) != 46 or any(not isinstance(size, int) or size <= 0 for size in shards.values()):
        raise ValueError("Expected official metadata with file sizes for all 46 MXFP4 shards")
    until = time.monotonic() + timeout
    while True:
        present = {p.name: p.stat().st_size for p in WEIGHTS.glob("model-*.safetensors")}
        if present == shards:
            return
        if time.monotonic() >= until:
            raise TimeoutError("Timed out waiting for checkpoint file sizes")
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for new acceptance receipts")
    parser.add_argument("--port", type=int, default=18780)
    parser.add_argument("--manifest", type=Path, help="Optional Hugging Face model metadata JSON with file sizes")
    parser.add_argument("--wait-seconds", type=int, default=5400, help="Maximum wait with --manifest")
    args = parser.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    if not 1 <= args.port <= 65466 or args.wait_seconds < 0:
        parser.error("Invalid port or wait duration")
    if args.manifest:
        wait_for_sizes(args.manifest, args.wait_seconds)
    check_weights()
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=True)
    before = gpu_state()
    busy = {line.partition(",")[0].strip() for line in before["processes"].splitlines()}
    free = []
    for line in before["gpu"].splitlines():
        index, uuid, used = map(str.strip, line.split(","))
        if uuid not in busy and int(used) <= 8:
            free.append((index, uuid))
    if len(free) < 4:
        raise RuntimeError(f"Only {len(free)} GPUs free")
    count = 8 if len(free) >= 8 else 4
    selected = free[:count]
    argv = [str(PYTHON), str(ROOT / "launch.py"), "--lmcache", "--port", str(args.port),
            "--gpus", ",".join(index for index, _ in selected)]
    if count == 4:
        argv.append("--smoke")
    files = ["before.json", "after.json", "leader.pid", "requests.json", "service.log"]
    if any((run / name).exists() for name in files):
        raise FileExistsError("Use a new output directory for each run")
    with (run / "service.log").open("x") as log:
        (run / "before.json").write_text(json.dumps(before, indent=2))
        service = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        (run / "leader.pid").write_text(str(service.pid))
        announce(f"Launching {count} GPUs on port {args.port}")
        until = time.monotonic() + 3600
        while True:
            if service.poll() is not None:
                raise RuntimeError(f"Launcher exited with status {service.returncode}; see service.log")
            if f"Serving {MODEL} at" in (run / "service.log").read_text():
                try:
                    with HTTP.open(f"http://127.0.0.1:{args.port}/health", timeout=2) as response:
                        if json.load(response).get("healthy"):
                            break
                except (OSError, ValueError):
                    pass
            if time.monotonic() >= until:
                raise TimeoutError("Fleet timed out")
            time.sleep(3)
        subprocess.run([str(PYTHON), str(ROOT / "verify.py"), "--expect-pairs", str(count // 4),
                        "--port", str(args.port), "--output", str(run / "requests.json")],
                       cwd=ROOT, check=True, timeout=300)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if service.poll() is None:
            service.send_signal(signal.SIGTERM)
            service.wait(timeout=100)
        (run / "after.json").write_text(json.dumps(gpu_state(), indent=2))
        announce("Recorded final GPU state")


if __name__ == "__main__":
    main()
