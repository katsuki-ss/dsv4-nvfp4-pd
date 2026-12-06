"""Attach the archived DeepSeek sparse decode path exclusively to Decode replicas."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

KERNEL = Path(__file__).resolve().parent


def configure(service, directory):
    if not service.name.startswith("decode") or "--worker-cls" in service.argv:
        raise ValueError(f"Unexpected worker override on {service.name}")
    (directory / (service.name + "-kernel-hits")).mkdir()
    service.argv.extend(["--worker-cls", "sequence_worker.SequenceWorker"])


def environment(service, directory, env):
    if not service.name.startswith("decode"):
        raise ValueError(service.name)
    dest = directory / (service.name + "-kernel-hits")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(KERNEL), env.get("PYTHONPATH"))))
    env.update(OPT_KERNEL_HITS=str(dest), V2_KERNEL_HITS=str(dest))


def preflight(directory, gpu="0"):
    import launch

    gpu = str(gpu)
    launch.check_resources([gpu], [])
    target = directory / "kernel-numerical.json"
    with tempfile.TemporaryDirectory(prefix="seqv2-") as tmp:
        fake_service = launch.Service("numeric-check", [], gpu, 0, "")
        env = launch.child_environment(fake_service, Path(tmp))
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        env["PYTHONPATH"] = os.pathsep.join((str(KERNEL), env["PYTHONPATH"]))
        with (directory / "kernel-numerical.log").open("x") as stream:
            subprocess.run([str(launch.PYTHON), "-u", str(KERNEL / "check_kernel.py"), "--output", str(target)],
                           cwd=launch.ROOT, check=True, timeout=300, env=env, stdout=stream, stderr=subprocess.STDOUT)
    result = json.loads(target.read_text())
    if not result["passed"] or len(result["rows"]) != 6:
        raise RuntimeError("The attention numerical gate did not complete")


def verify(workers, directory):
    import launch

    dests = [directory / (s.name + "-kernel-hits") for s in workers if s.name.startswith("decode")]
    if not dests:
        raise ValueError("Expected a Decode replica")
    subprocess.run([str(launch.PYTHON), str(KERNEL / "check_hits.py"), *map(str, dests),
                    "--output", str(directory / "kernel-capture.json")], check=True, timeout=30)
    for path in directory.glob("prefill*-kernel-hits"):
        raise ValueError(f"Unexpected Prefill kernel dispatch receipts: {path}")
