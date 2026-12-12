"""Run the MXFP4 eight-stage comparison or the historical seven-stage protocol."""

import argparse
import os
from pathlib import Path
import subprocess

from stage import ALL_STAGES, CODE, EP_STAGES, MX_STAGES, PROJECT, PY, QUALITY_SHA, STAGES, TRACE_SHA, check_manifest, gpu_ids


def main(args):
    stages = MX_STAGES if args.mxfp4 else args.stages
    if len(set(stages)) != len(stages):
        raise ValueError("Duplicate stage requested")
    check_manifest(args.manifest, TRACE_SHA)
    if args.quality_manifest:
        if set(stages).intersection(EP_STAGES):
            raise ValueError("--quality-manifest is only supported for the historical protocol")
        check_manifest(args.quality_manifest, QUALITY_SHA)
    run = args.run_dir.resolve()
    run.mkdir(exist_ok=True, parents=True)
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for stage in stages:
        folder = run / stage
        command = [PY, "-u", str(CODE / "stage.py"), stage, "--run-dir", str(run),
                   "--manifest", str(args.manifest.resolve()), "--port", str(args.port),
                   "--gpus", ",".join(args.gpus)]
        if args.quality_manifest:
            command.extend(["--quality-manifest", str(args.quality_manifest.resolve())])
        if folder.exists():
            if args.resume and (folder / "DONE").is_file() and (folder / "gpu-after.json").is_file():
                if args.quality_manifest and stage in ("protected", "shared", "triton", "prefix-triton") and not (folder / "quality").is_dir():
                    raise ValueError(f"Existing stage {stage} was measured without the requested quality checks")
                continue
            raise FileExistsError(f"Earlier stage directory exists: {folder}. Use a fresh output directory for a retry.")
        print(f"Starting {stage}; detailed log: {run / (stage + '-stage.log')}", flush=True)
        with (run / f"{stage}-stage.log").open("a") as stream:
            subprocess.run(["timeout", "--kill-after=90s", "42m", *command], cwd=PROJECT,
                           stdout=stream, stderr=subprocess.STDOUT, env=environment, check=True)
        if not ((folder / "DONE").is_file() and (folder / "gpu-after.json").is_file()):
            raise RuntimeError(f"Stage {stage} did not finish and release its fleet")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--quality-manifest", type=Path)
    p.add_argument("--gpus", type=gpu_ids, default="0,1,2,3,4,5,6,7")
    p.add_argument("--port", type=int, default=25320)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--stages", nargs="+", choices=ALL_STAGES, default=STAGES + ["prefix-triton"])
    selection.add_argument("--mxfp4", action="store_true", help="Replay the eight stages in results/MXFP4.md")
    p.add_argument("--resume", action="store_true", help="Skip completed and released stages in this run.")
    main(p.parse_args())
