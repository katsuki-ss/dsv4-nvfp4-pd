"""Run the original quality-study load order with one clean P/D fleet per load."""
import argparse
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from multi_analysis import LOAD_ORDER
from quality_study import MODEL

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = {
    "off": (),
    "on": ("--hadamard-indexer",),
    "moe": ("--hadamard-moe",),
    "out": ("--hadamard-attn-out",),
    "all": ("--hadamard-indexer", "--hadamard-moe", "--hadamard-attn-out"),
}


def commands(args, arm):
    python = sys.executable
    base = f"http://127.0.0.1:{args.port}"
    load = [python, "-u", str(ROOT / "launch.py"), "--port", str(args.port), "--gpus", args.gpus,
            "--triton-decode", "--short-protection", "--prefill-prefix-aware", *FLAGS[arm.rstrip("0123456789")]]
    common = ["--arm", arm, "--base-url", base, "--output"]
    anchor = [python, "-u", str(HERE / "anchor_check.py"), *common, str(args.run / arm / "anchor")]
    holdout = [python, "-u", str(HERE / "large_retrieval.py"), "capture", *common, str(args.run / arm / "quality")]
    return load, anchor, holdout


def run_arm(args, arm, load, clients):
    directory = args.run / arm
    directory.mkdir()
    logfile = directory / "launcher.log"
    with logfile.open("x", encoding="utf-8") as log:
        fleet = subprocess.Popen(load, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            marker = f"Serving {MODEL} at http://127.0.0.1:{args.port}/v1"
            with logfile.open(encoding="utf-8", errors="replace") as reader:
                while True:
                    if fleet.poll() is not None:
                        raise RuntimeError(f"{arm} exited before serving. Inspect {logfile}")
                    if any(line.strip() == marker for line in reader):
                        break
                    time.sleep(2)
            for client in clients:
                subprocess.run(client, cwd=ROOT, check=True)
        finally:
            if fleet.poll() is None:
                fleet.terminate()
            fleet.wait()


def interrupted(*_):
    raise KeyboardInterrupt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schedule", choices=("indexer-abba", "full"), required=True)
    p.add_argument("--run", required=True, type=Path, help="New experiment directory")
    p.add_argument("--port", type=int, default=18780)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Eight physical indices for the P/D fleet")
    p.add_argument("--execute", action="store_true", help="Start the fleet; otherwise only print the plan")
    args = p.parse_args()
    args.run = args.run.resolve()
    order = LOAD_ORDER[:4] if args.schedule == "indexer-abba" else LOAD_ORDER
    analyzer = HERE / ("analyze.py" if args.schedule == "indexer-abba" else "multi_analysis.py")
    analysis = [sys.executable, str(analyzer), "--run", str(args.run)]
    if args.execute:
        args.run.mkdir(parents=True, exist_ok=False)
        signal.signal(signal.SIGTERM, interrupted)
    for arm in order:
        load, *clients = commands(args, arm)
        print(f"== {arm} ==", flush=True)
        for command in (load, *clients):
            print(shlex.join(command), flush=True)
        if args.execute:
            run_arm(args, arm, load, clients)
    print(shlex.join(analysis), flush=True)
    if args.execute:
        subprocess.run(analysis, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
