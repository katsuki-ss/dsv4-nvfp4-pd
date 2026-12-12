"""Audit the per-layer graph-capture receipts for one or two TP=2 Decode replicas."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launch import DECODE_CAPTURE_SIZES, DECODE_MAX_NUM_SEQS


def summarize(directories, output, batches=None):
    if len(directories) not in (1, 2) or len({p.resolve() for p in directories}) != len(directories):
        raise ValueError("Supply a distinct capture directory for each of one or two Decode replicas")
    expected = None if batches is None else tuple(sorted(batches))
    if expected is not None and (not expected or len(set(expected)) != len(expected)
                                 or any(type(b) is not int or not 1 <= b <= 32 for b in expected)):
        raise ValueError("Expected distinct batch sizes in [1, 32]")
    reference_layers = None
    result = {}
    for directory in directories:
        receipts = list(directory.glob("capture-layers-r*-*.jsonl"))
        if len(receipts) != 2:
            raise ValueError(f"Expected two worker receipt files under {directory}, got {receipts}")
        ranks = {}
        for path in receipts:
            records = [json.loads(line) for line in path.read_text().splitlines()]
            rank_ids = {r["rank"] for r in records}
            if len(rank_ids) != 1 or next(iter(rank_ids)) in ranks:
                raise ValueError(f"Missing or duplicated rank at {path}")
            rank = next(iter(rank_ids))
            if type(rank) is not int or not path.name.startswith(f"capture-layers-r{rank}-"):
                raise ValueError(f"Wrong worker rank at {path}")
            groups = defaultdict(list)
            for row in records:
                n = row["batch"]
                if type(n) is not int or not 1 <= n <= 32:
                    raise ValueError(f"{path}: invalid batch {n}")
                ratio = row["ratio"]
                backend = "fused-c4" if ratio == 4 else "split-swa-c128"
                if ratio not in (1, 4, 128) or row["backend"] not in ("native", backend):
                    raise ValueError(f"{path}: invalid backend or compression ratio at batch {n}")
                groups[n].append(row)
            if expected is None:
                limit = max(groups)
                if limit not in DECODE_MAX_NUM_SEQS:
                    raise ValueError(f"{path}: incomplete capture plan ending at batch {limit}")
                expected = tuple(n for n in DECODE_CAPTURE_SIZES if n <= limit)
            if tuple(sorted(groups)) != expected:
                raise ValueError(f"{path}: captured batches {sorted(groups)}, expected {expected}")
            ranks[rank] = {}
            for n in expected:
                rows = groups[n]
                layers = {r["layer"]: r["ratio"] for r in rows}
                if len(layers) != len(rows) or len(layers) != 43:
                    raise ValueError(f"{path}: captured {len(layers)} distinct layers at batch {n}")
                if reference_layers is None:
                    reference_layers = layers
                if layers != reference_layers:
                    raise ValueError(f"{path}: inconsistent layer names or ratios at batch {n}")
                ranks[rank][n] = dict(backend_counts=dict(Counter(r["backend"] for r in rows)),
                                      ratios=dict(Counter(r["ratio"] for r in rows)))
        if set(ranks) != {0, 1}:
            raise ValueError(f"Unexpected tensor-parallel ranks {ranks.keys()}")
        result[str(directory)] = ranks
    sampled = [b["backend_counts"] for ranks in result.values() for batches in ranks.values() for b in batches.values()]
    fallbacks = sum(x.get("native", 0) for x in sampled)
    report = {"replicas": result, "capture_sizes": expected,
              "captured_layer_batch_rank_combinations": sum(sum(x.values()) for x in sampled),
              "native_fallbacks": fallbacks, "all_captured_shapes_used_candidate": fallbacks == 0}
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f'{report["captured_layer_batch_rank_combinations"]} layer/batch/rank combinations, {fallbacks} fallbacks')
    if fallbacks:
        raise ValueError(f"Detected {fallbacks} native fallbacks in captured Decode graphs")
    if not all(x.get("fused-c4") and x.get("split-swa-c128") for x in sampled):
        raise ValueError("The captured kernels did not cover both custom implementations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("decode_dirs", type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--batches", type=int, nargs="+", help="Require the exact planned CUDA Graph sizes")
    args = p.parse_args()
    summarize(args.decode_dirs, args.output, args.batches)
