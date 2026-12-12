"""Run the actual Triton, native FlashMLA and FP64 checks on one SM90 GPU."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

import torch

import opt_bench
import v2_bench
from synthetic_fixtures import DEFAULT_BATCHES, write_cases


def real_cases(archive_path, directory):
    paths = []
    with ZipFile(archive_path) as archive:
        for item in sorted(archive.infolist(), key=lambda e: e.filename):
            name = Path(item.filename).name
            if item.is_dir():
                continue
            path = directory / name
            if path.suffix != ".pt" or path.exists():
                raise ValueError(f"Unexpected fixture member: {name}")
            path.write_bytes(archive.read(item))
            paths.append(path)
    return paths


def passing(obj):
    if isinstance(obj, dict):
        if obj.get("passed") is False:
            return False
        return all(passing(v) for v in obj.values())
    return True


def main(output, fixtures=None, batches=DEFAULT_BATCHES):
    batches = tuple(batches)
    if (not batches or len(set(batches)) != len(batches)
            or any(type(b) is not int or not 1 <= b <= 32 for b in batches)):
        raise ValueError("Expected distinct batch sizes between 1 and 32")
    expected = {(b, r) for b in batches for r in (1, 4, 128)}
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("Expose exactly one available SM90 GPU with CUDA_VISIBLE_DEVICES")
    # GPU timing is measured by opt_bench/v2_bench; this gate checks outputs and graph replay.
    opt_bench.timing = v2_bench.timing = lambda _: None
    rows = []
    with tempfile.TemporaryDirectory(prefix="dsv4-kernel-") as temp:
        directory = Path(temp)
        paths = real_cases(fixtures, directory) if fixtures else write_cases(directory, batches)
        combos = set()
        for path in paths:
            row = v2_bench.run(path) if path.name.endswith("-c4.pt") else opt_bench.fixture(path, True)
            ratio = 4 if path.name.endswith("-c4.pt") else row["ratio"]
            combos.add((row["batch"], ratio))
            if not fixtures:
                row["native_vs_fp64_bf16"] = row.pop("native_vs_capture")
            row.pop("timing")
            rows.append(row)
    if len(rows) != len(expected) or combos != expected:
        raise ValueError(f"Expected one SWA, C4 and C128 fixture at each batch size {batches}")
    result = dict(fixtures="captured FP8 KV" if fixtures else "synthetic FP8 KV with CPU reference",
                  gpu=torch.cuda.get_device_name(), passed=all(passing(row) for row in rows), rows=rows)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("fixtures", len(rows), "passed", result["passed"], flush=True)
    return result["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--fixtures", type=Path, default=os.environ.get("DSV4_KERNEL_FIXTURES"),
                   help="Optional trusted fixture ZIP (default: generate deterministic synthetic fixtures)")
    p.add_argument("--batches", nargs="+", type=int, default=DEFAULT_BATCHES, metavar="B",
                   help="Distinct batch sizes from 1 to 32 (default: 1 4)")
    args = p.parse_args()
    if not main(args.output, args.fixtures, args.batches):
        raise SystemExit("Numerical comparison failed")
