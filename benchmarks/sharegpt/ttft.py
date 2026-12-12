"""Replay a single independent load, or a counterbalanced series at 8 req/s."""
import argparse
import errno
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import stage

LAYOUT_DIR = stage.PROJECT / "benchmarks/prefill_ep"
LAYOUT = LAYOUT_DIR / "layout.json"
LAYOUT_SHA = "fe39b59ab10af813dfaffe337b7893928ec8d0295756aa13d69562dc6547673e"
# Each row is one pass, not a warmup or a measured round.
SERIES = {
    "main": ((1, 2, 3, 4, 5), (4, 2, 5, 3, 1), (5, 3, 1, 4, 2)),
    "prefill": ((5, 6, 7), (6, 7, 5), (7, 5, 6)),
    "decode": ((8, 7), (7, 8), (8, 7)),
}


def check_available(gpus, port):
    """Allow a previous load's TCP sockets to expire, without reusing live ports."""
    ports = [port + i for i in (0, 1, 2, 3, 4, 66, 67, 68, 69)]
    for attempt in range(41):
        try:
            stage.launch.check_resources(gpus, ports)
            return
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or attempt == 40:
                raise
            time.sleep(2)


class Experiment:
    def __init__(self, number):
        if number not in range(1, 9):
            raise ValueError("Expected a stage from 1 to 8")
        self.number = number
        self.coact = number >= 7
        self.eta = number >= 3
        self.decode_route = "round_robin" if number <= 3 else "least_inflight"

    def build(self, port, gpus, directory):
        if self.coact:
            stage.check_manifest(LAYOUT, LAYOUT_SHA)
        base = "rr" if not self.eta else ("prefix" if self.number <= 4 else "prefix-triton")
        plan, workers, gateway, kernel, flags = stage.build_stage(base, port, gpus, directory)
        budget = 512 if self.number == 1 else 2048
        stage.launch.configure_prefill(plan, budget, self.eta)
        # The replay client creates a fresh gateway on a local ephemeral port.
        # Keep the standalone gateway and the measured one on the same policies.
        route = ["--decode-routing-policy", self.decode_route]
        gateway.argv.extend(route)
        flags.update(rate=8, prefill_budget=budget, eta_prefill_budget=budget if self.eta else 0,
                     decode_route=self.decode_route, prefill_ep=self.number >= 6,
                     decode_ep=self.number == 8, coactivation_layout=self.coact,
                     replay_args=["--rate", "8", "--eta-prefill-budget",
                                  str(budget if self.eta else 0), *route])
        if self.coact:
            flags["layout_sha256"] = LAYOUT_SHA
        for worker in workers:
            prefill = worker.name.startswith("prefill")
            if flags["prefill_ep" if prefill else "decode_ep"]:
                worker.argv.append("--enable-expert-parallel")
            if prefill and self.coact:
                worker.argv.extend(["--worker-extension-cls", "coact_worker.CoactWorker"])
        return plan, workers, gateway, kernel, flags

    def environment(self, worker, env):
        if self.coact and worker.name.startswith("prefill"):
            env.update(DSV4_COACT_LAYOUT=str(LAYOUT), DSV4_COACT_SHA256=LAYOUT_SHA,
                       PYTHONPATH=os.pathsep.join(filter(None, [str(LAYOUT_DIR), env.get("PYTHONPATH")])))

    def verify(self, directory):
        if self.coact:
            for name in ("prefill1", "prefill2"):
                log = (directory / (name + ".log")).read_text(errors="replace")
                ranks = re.findall(r"COACT_READY ep_rank=([01])/2 layers=43 local=128 tensors=33024 "
                                   rf"sha256={LAYOUT_SHA} runtime_rearrangement=disabled", log)
                if sorted(ranks) != ["0", "1"]:
                    raise RuntimeError(f"Missing rank confirmation for {name}")
        salts = set()
        for r in range(3):
            with gzip.open(directory / f"r{r}/repeat-{r}.json.gz", "rt") as f:
                block = json.load(f)
            if (block["rate"] != 8 or block["gateway_config"]["decode_route"] != self.decode_route
                    or (self.eta and block["drain"]["eta_samples"] <= 0)):
                raise RuntimeError(f"Unexpected replay settings for repeat {r}")
            salts.add(block["salt"])
        if len(salts) != 3:
            raise RuntimeError("Each round requires its own cache salt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage", type=int, choices=range(1, 9), help="Run a single independent load")
    group.add_argument("--series", choices=tuple(SERIES), help="Run all three passes in the recorded order")
    p.add_argument("--load", type=int, choices=(1, 2, 3), help="Load number for a single stage (default 1)")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--gpus", type=stage.gpu_ids, default="0,1,2,3,4,5,6,7")
    p.add_argument("--port", type=int, default=25320)
    p.add_argument("--dry-run", action="store_true", help="Inspect plans without opening ports or using GPUs")
    a = p.parse_args()
    ports = [a.port, a.port + 200] if a.series else [a.port]
    if min(ports) < 1 or max(ports) > 65535 - 69 or len(set(map(int, a.gpus))) != 8:
        p.error("Expected 8 distinct GPUs and valid port ranges (series alternate base and base + 200)")
    if a.series and a.load:
        p.error("--load applies only to --stage")
    if not a.dry_run and (not a.manifest or not a.run_dir):
        p.error("To run inference, supply both --manifest and --run-dir")
    if a.manifest:
        stage.check_manifest(a.manifest, stage.TRACE_SHA)
    jobs = [(a.stage, a.load or 1)] if a.stage else [
        (n, i) for i, order in enumerate(SERIES[a.series], 1) for n in order]
    if a.dry_run:
        plans = []
        for n in sorted({n for n, _ in jobs}):
            with tempfile.TemporaryDirectory() as tmp:
                plan, _, _, _, flags = Experiment(n).build(a.port, a.gpus, Path(tmp))
                plans.append(dict(stage=n, flags=flags, services=[vars(s) for s in plan]))
        print(json.dumps(dict(order=jobs, base_ports=ports, plans=plans), indent=2))
        return
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    if a.series:
        # Each load gets a new process and workers. Do not overwrite prior receipts.
        a.run_dir.mkdir(parents=True, exist_ok=False)
        for index, (n, i) in enumerate(jobs):
            port = ports[index % len(ports)]
            check_available(a.gpus, port)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--stage", str(n),
                            "--load", str(i), "--manifest", str(a.manifest.resolve()),
                            "--run-dir", str(a.run_dir.resolve()), "--gpus", ",".join(a.gpus),
                            "--port", str(port)], check=True)
    else:
        n, i = jobs[0]
        stage.run_stage(f"stage-{n}-load-{i}", a.port, a.gpus, a.run_dir.resolve(),
                        a.manifest.resolve(), None, experiment=Experiment(n))


if __name__ == "__main__":
    main()
