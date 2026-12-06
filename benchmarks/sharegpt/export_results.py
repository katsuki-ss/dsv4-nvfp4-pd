"""Publish aggregate metrics and receipt digests from the two audited stage comparisons."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def load(path):
    blob = path.read_bytes()
    return json.loads(blob), sha256(blob).hexdigest()


def metrics(block):
    fields = ("arrivals", "success", "slo_met", "duration_s", "goodput_rps", "completed_rps",
              "output_tps", "e2e_p95_ms", "request_tpot_p95_ms")
    return {**{k: block[k] for k in fields},
            "short_ttft_p95_ms": block["by_class"]["short"]["ttft_p95_ms"],
            "long_input_e2e_p95_ms": block["by_class"]["long_input"]["e2e_p95_ms"],
            "long_output_e2e_p95_ms": block["by_class"]["long_output"]["e2e_p95_ms"],
            "session_reuse": block["session"]["all_turns"]}


def main(args):
    chain, chain_hash = load(args.summary)
    branch, branch_hash = load(args.candidate)
    common = ("model", "manifest_sha256", "distinct_requests", "rate", "slo_ms")
    if any(chain[k] != branch[k] for k in common):
        raise ValueError("The stage comparisons use different inputs, model or SLOs")
    if chain["stage_order"] != ["rr", "li", "prefix", "protected", "shared", "triton"] or branch["stage_order"] != ["rr", "prefix", "prefix-triton"]:
        raise ValueError("Unexpected stage order")
    receipts = dict(chain["source_sha256"])
    for name, digest in branch["source_sha256"].items():
        if name in receipts and receipts[name] != digest:
            raise ValueError(f"Common stage receipt changed: {name}")
        receipts[name] = digest
    out = {**{k: chain[k] for k in common}, "model_revision": args.model_revision,
           "vllm_revision": args.vllm_revision, "gpu": args.gpu, "topology": "2P+2D, TP=2",
           "cumulative_order": chain["stage_order"], "candidate_order": branch["stage_order"],
           "stages": {}, "matched_first_switch_protected_to_shared": chain["paired_first_switch"]["protected_to_shared"],
           "audited_summaries_sha256": {"summary.json": chain_hash, "candidate.json": branch_hash},
           "receipts_sha256": receipts}
    for stage in [*chain["stage_order"], "prefix-triton"]:
        data = (branch if stage == "prefix-triton" else chain)["stages"][stage]
        out["stages"][stage] = {group: metrics(data[group]) for group in ("pooled", "repeat1", "repeat2")}
    with args.output.open("x") as stream:
        json.dump(out, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--vllm-revision", required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
