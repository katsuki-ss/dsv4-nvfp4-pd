"""Run a single bounded stage of the mixed-load, cumulative gateway experiment."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parents[1]
sys.path.insert(0, str(PROJECT))
import launch
from eplb.frozen_layout import configure_decode, set_frozen_environment
from seq_trace import TRACE_SHA

STAGES = ["rr", "li", "prefix", "protected", "shared", "triton"]
POLICIES = ["rr", "li", "prefix", "combined", "combined", "combined"]
EP_STAGES = ("ep-triton", "ep-fixed-triton", "ep-fixed-triton-lmcache", "ep-fixed-triton-selective")
MX_STAGES = ["rr", "li", "prefix", "prefix-triton", *EP_STAGES]
ALL_STAGES = STAGES + ["prefix-triton", *EP_STAGES]
PY = str(launch.PYTHON)
QUALITY_SHA = "ce8085aaf9477a114608c33d47b8f60b8ab1e14bf44d0adff5a5fa9a95bcad1d"


def stamp(message):
    print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), message, flush=True)


def store(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def gpu(folder, tag):
    commands = ["--query-gpu=index,uuid,name,memory.used", "--query-compute-apps=gpu_uuid,pid,used_memory"]
    store(folder / f"gpu-{tag}.json", [subprocess.check_output(
        ["nvidia-smi", cmd, "--format=csv"], text=True) for cmd in commands])


def build_stage(stage, base, gpus, directory, archived_quality=False):
    selected = stage == "prefix-triton" or stage in EP_STAGES
    if stage in EP_STAGES and archived_quality:
        raise ValueError("The archived quality protocol does not cover the EP stages")
    j = 2 if selected else STAGES.index(stage)
    policy = POLICIES[j]
    shared = stage in ("shared", "triton", "ep-fixed-triton-lmcache", "ep-fixed-triton-selective")
    plan = launch.build_plan(base, gpus, shared, hybrid_kv=True)
    gateway = plan[-1]
    if j < 2:
        gateway.argv.remove("--prefill-prefix-aware")
    if j < 3 and not (selected and archived_quality):
        gateway.argv[gateway.argv.index("--short-protection")] = "--no-short-protection"
    if j == 0:
        gateway.argv[gateway.argv.index("--routing-policy") + 1] = "round_robin"
    kernel = None
    if stage == "triton" or selected:
        from kernels import kernel_stage as kernel
    workers = [s for s in plan if s.gpus]
    for s in workers:
        if kernel and s.name.startswith("decode"):
            kernel.configure(s, directory)
    flags = dict(native_prefix=True, shared_cpu=shared, graph="FULL_DECODE_ONLY",
                 gateway_policy=policy, triton_decode=bool(kernel), hadamard=False,
                 replay_short_protection=j >= 3, service_short_protection="--short-protection" in gateway.argv)
    if stage in EP_STAGES:
        frozen = stage != "ep-triton"
        flags.update(expert_parallel=True, eplb=frozen, fixed_eplb=frozen,
                     num_redundant_experts=2 if frozen else 0)
        if frozen:
            layouts = configure_decode(plan, PROJECT / "eplb/layouts")
            if len(layouts) != 2 or any(x["num_redundant_experts"] != 2 for x in layouts.values()):
                raise ValueError("This experiment requires two 258-slot Decode layouts")
            flags["layouts"] = layouts
        else:
            for worker in workers:
                if worker.name.startswith("decode"):
                    worker.argv.append("--enable-expert-parallel")
        if stage == "ep-fixed-triton-selective":
            launch.configure_selective_lmcache(plan)
            flags["selective_lookup"] = True
    return plan, workers, gateway, kernel, flags


def check_fixed_layouts(directory, layouts):
    for name, layout in layouts.items():
        log = (directory / (name + ".log")).read_text(errors="replace")
        boot, marker, live = log.partition("Graph capturing finished")
        receipts = [line for line in boot.splitlines() if "Frozen EPLB ready " in line]
        if (not marker or len(receipts) != 2 or any(layout["sha256"] not in line for line in receipts)
                or "Rearranged experts" in live
                or any("Rearranged experts" in line and "(profile)" not in line for line in boot.splitlines())):
            raise RuntimeError(f"Could not confirm fixed expert placement for {name}")


def run_stage(stage, base, gpus, root, manifest, quality, *, experiment=None):
    directory = root / stage
    directory.mkdir(parents=True, exist_ok=False)
    if experiment is None:
        plan, workers, gateway, kernel, flags = build_stage(stage, base, gpus, directory, quality is not None)
    else:
        plan, workers, gateway, kernel, flags = experiment.build(base, gpus, directory)
    shared, policy = flags["shared_cpu"], flags["gateway_policy"]
    layouts = flags.get("layouts", {})
    if layouts:
        store(directory / "fixed-proof.json", layouts)
    launch.check_weights()
    ports = [s.port for s in plan] + [s.side_port for s in plan if s.side_port]
    launch.check_resources(gpus, ports + ([base + 10] if shared else []))
    gpu(directory, "before")
    if kernel:
        stamp(f"{stage} validating native versus fused decode on captured tensors")
        kernel.preflight(directory, gpus[0])
        launch.check_resources(gpus, ports + ([base + 10] if shared else []))
    store(directory / "fleet.json", dict(stage=stage, base=base, model=launch.WEIGHTS.resolve(),
        flags=flags,
        thread_env={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")},
        services=[vars(s) for s in plan]))
    children = []

    def stop(*_):
        raise KeyboardInterrupt

    def run_client(command, logfile, timeout):
        launch.monitor(children)
        with (directory / logfile).open("a") as log:
            subprocess.run(command, cwd=PROJECT, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        launch.monitor(children)

    signal.signal(signal.SIGTERM, stop)
    with tempfile.TemporaryDirectory(prefix="seq-") as tmp:
        scratch = Path(tmp)
        try:
            batches = ([[plan[0]]] if shared else []) + [workers, [gateway]]
            for group in batches:
                for s in group:
                    env = launch.child_environment(s, scratch)
                    if experiment is not None:
                        experiment.environment(s, env)
                    if s.name in layouts:
                        set_frozen_environment(env, layouts[s.name])
                    if kernel and s.name.startswith("decode"):
                        kernel.environment(s, directory, env)
                    with (directory / (s.name + ".log")).open("x") as log:
                        child = subprocess.Popen(s.argv, cwd=PROJECT, env=env, stdout=log,
                                                 stderr=subprocess.STDOUT, start_new_session=True)
                    children.append((s.name, child))
                pending = list(group)
                deadline = time.monotonic() + 1500
                while pending:
                    launch.monitor(children)
                    for s in pending[:]:
                        if launch.ready(s):
                            pending.remove(s)
                            stamp(f"{stage} ready {s.name}")
                    if time.monotonic() >= deadline:
                        raise TimeoutError([s.name for s in pending])
                    if pending:
                        time.sleep(1)
            for repeat in (0,1,2):
                name = f"r{repeat}"
                stamp(f"{stage} {name} started")
                run_client([PY, "-u", str(CODE/"seq_replay.py"), "--manifest", str(manifest),
                    "--arm", policy, "--base-port", str(base), "--output", str(directory/name),
                    "--repeat", str(repeat),
                    *flags.get("replay_args", []),
                    *(["--selective-lmcache"] if flags.get("selective_lookup") else [])], name + ".log", 420)
            if quality and stage in ("protected","shared","triton","prefix-triton"):
                stamp(f"{stage} quality check")
                run_client([PY, "-u", str(CODE/"aux_quality.py"), "capture", "--manifest", str(quality),
                    "--base-url", f"http://127.0.0.1:{base}", "--score-base-url", f"http://127.0.0.1:{base+1}",
                    "--arm", stage, "--output", str(directory/"quality")], "quality.log", 480)
            if kernel:
                kernel.verify(workers, directory)
            check_fixed_layouts(directory, layouts)
            if experiment is not None:
                experiment.verify(directory)
            (directory / "DONE").touch()
            stamp(f"{stage} receipts complete")
        finally:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            launch.stop_children(children)
            gpu(directory, "after")
            stamp(f"{stage} fleet released")


def gpu_ids(value):
    devices = value.split(",")
    if len(devices) != 8 or len(set(devices)) != 8 or any(not x.isdecimal() for x in devices):
        raise argparse.ArgumentTypeError("expected eight distinct comma-separated GPU indices")
    return devices


def check_manifest(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected frozen manifest checksum: {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=ALL_STAGES)
    p.add_argument("--port", type=int, default=25320)
    p.add_argument("--gpus", type=gpu_ids, default="0,1,2,3,4,5,6,7")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--quality-manifest", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Print the fleet plan without reserving GPUs or ports.")
    a = p.parse_args()
    if not 1 <= a.port <= 65535 - 69:
        p.error("port must leave room for all worker, LMCache and NIXL side ports")
    if a.manifest:
        check_manifest(a.manifest, TRACE_SHA)
    if a.quality_manifest:
        check_manifest(a.quality_manifest, QUALITY_SHA)
    if a.dry_run:
        with tempfile.TemporaryDirectory(prefix="seq-plan-") as tmp:
            plan, _, _, _, flags = build_stage(a.stage, a.port, a.gpus, Path(tmp), a.quality_manifest is not None)
            print(json.dumps(dict(stage=a.stage, flags=flags, services=[vars(s) for s in plan]), indent=2))
    else:
        if a.run_dir is None or a.manifest is None:
            p.error("--run-dir and --manifest are required for a measured run")
        run_stage(a.stage, a.port, a.gpus, a.run_dir.resolve(), a.manifest.resolve(), a.quality_manifest.resolve() if a.quality_manifest else None)
