"""Audit the per-layer graph-capture receipts for one or two TP=2 Decode replicas."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(directories, output):
    if len(directories) not in (1, 2) or len({p.resolve() for p in directories}) != len(directories):
        raise ValueError("Supply a distinct capture directory for each of one or two Decode replicas")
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
            batches = {}
            for n in range(1, 5):
                rows = [r for r in records if r["batch"] == n]
                names = [r["layer"] for r in rows]
                if len(set(names)) != len(names) or len(names) != 43:
                    raise ValueError(f"{path}: captured {len(set(names))} distinct layers at batch {n}")
                batches[n] = dict(backend_counts=dict(Counter(r["backend"] for r in rows)),
                                  ratios=dict(Counter(r["ratio"] for r in rows)))
            rank = next(iter(rank_ids))
            ranks[rank] = batches
        if set(ranks) != {0, 1}:
            raise ValueError(f"Unexpected tensor-parallel ranks {ranks.keys()}")
        result[str(directory)] = ranks
    sampled = [b["backend_counts"] for ranks in result.values() for batches in ranks.values() for b in batches.values()]
    fallbacks = sum(x.get("native", 0) for x in sampled)
    report = {"replicas": result, "captured_layer_batch_rank_combinations": sum(sum(x.values()) for x in sampled),
              "native_fallbacks": fallbacks, "all_captured_shapes_used_candidate": fallbacks == 0}
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f'{report["captured_layer_batch_rank_combinations"]} layer/batch/rank combinations, {fallbacks} fallbacks')
    if not any(x.get("fused-c4") and x.get("split-swa-c128") for x in sampled):
        raise ValueError("The captured kernels did not cover both custom implementations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("decode_dirs", type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    summarize(args.decode_dirs, args.output)
