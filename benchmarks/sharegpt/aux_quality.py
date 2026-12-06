"""Archived 54-question retrieval and 24-document teacher-forcing checks."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import time
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "retrieval"))
from quality_study import MODEL, THRESHOLD, chat, check_service, encode, load, request, require, retrieval_case, save, sha

SOURCE_SHA = "f1687079ee805e2166e7a2ef380ec57de4962c29b11fcefd4a27a884221945a2"
PROTOCOL = "had-quality-v1"
TAIL = 64


def manifest(args):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer))
    sources = args.source_manifest.read_bytes()
    require(sha(sources) == SOURCE_SHA, "ShareGPT source changed")
    blocks = json.loads(gzip.decompress(sources))["blocks"]
    items = [retrieval_case(tok, length, depth, trial) for length in (2500, 3000, 3800)
             for depth in (10, 50, 90) for trial in range(6)]
    require(len({row["answer"] for row in items}) == 54, "Non-unique retrieval answer")
    seen = {r["prompt_hash"] for seed in ("1201101", "1201102") for r in blocks[seed]}
    for seed in ("1201103", "1201104"):
        for kind in ("short", "long"):
            count = 0
            for row in blocks[seed]:
                ids = row["ids"]
                valid = 128 <= len(ids) <= 512 if kind == "short" else len(ids) >= THRESHOLD + TAIL + 1
                if not valid or row["prompt_hash"] in seen:
                    continue
                seen.add(row["prompt_hash"])
                items.append({"id": f"n-{seed}-{kind}-{count}", "kind": "nll", "length_class": kind,
                              "input_ids": ids, "input_sha256": sha(encode(ids)), "tokens": len(ids),
                              "source_seed": int(seed), "source_id": row["source_id"], "source_row": row["source_row"],
                              "source_prompt_hash": row["prompt_hash"]})
                count += 1
                if count == 6:
                    break
            require(count == 6, f"Missing {seed} {kind} samples: {count}")
    require(len({row["input_sha256"] for row in items}) == 78, "Duplicate inputs")
    data = {"protocol": PROTOCOL, "source_file_sha256": SOURCE_SHA,
            "tokenizer_sha256": sha(args.tokenizer.read_bytes()), "nll_tail": TAIL, "cases": items}
    return data


def nll(base, model, row, rid, salt):
    ids = row["input_ids"]
    body = {"model": model, "prompt": ids, "temperature": 0, "seed": 0, "max_tokens": 1, "return_token_ids": True,
            "prompt_logprobs": 1, "stream": False, "cache_salt": salt}
    with request(base + "/v1/completions", body, rid) as response:
        result = json.load(response)
    require(result.get("model") == model, "Completion model mismatch")
    choice = result["choices"][0]
    scores = choice["prompt_logprobs"]
    require(ids == choice["prompt_token_ids"] and len(ids) == len(scores) == result["usage"]["prompt_tokens"],
            "NLL prompt IDs mismatch")
    start = len(ids) - TAIL
    require(start >= 1 and (row["length_class"] == "short" or start >= THRESHOLD), "Invalid NLL suffix")
    tail = []
    for i in range(start, len(ids)):
        candidates = scores[i]
        true_lp = float(candidates[str(ids[i])]["logprob"])
        ranked = [int(t) for t, val in candidates.items() if val.get("rank") == 1]
        best = ranked[0] if ranked else int(max(candidates, key=lambda t: candidates[t]["logprob"]))
        require(math.isfinite(true_lp) and true_lp <= 1e-5, "Invalid target logprob")
        tail.append({"i": i, "target": ids[i], "logp": true_lp, "top1": best})
    return {"prompt_tokens_sha256": sha(encode(ids)), "prompt_tokens": len(ids), "scores": tail}


def capture(args):
    bank = load(args.manifest)
    require(bank["protocol"] == PROTOCOL, "Manifest protocol mismatch")
    url, scorer = args.base_url.rstrip("/"), (args.score_base_url or args.base_url).rstrip("/")
    for base in dict.fromkeys([url, scorer]):
        check_service(base, args.model)
    meta = {"arm": args.arm, "protocol": PROTOCOL, "model": args.model, "manifest_sha256": sha(args.manifest.read_bytes())}
    root = args.output
    meta_path = root / "metadata.json"
    if meta_path.exists():
        require(meta == load(meta_path), "Arm metadata changed on resume")
    else:
        save(meta_path, meta)
    for i, row in enumerate(bank["cases"]):
        path = root / (row["id"] + ".json")
        identity = {**meta, "case": row["id"], "kind": row["kind"], "input_sha256": row["input_sha256"]}
        if path.exists():
            require(all(load(path).get(k) == v for k, v in identity.items()), "Stale receipt")
            continue
        for attempt in range(2):
            rid, salt = "quality-" + uuid4().hex, uuid4().hex
            try:
                result = chat(url, args.model, row, rid, salt) if row["kind"] == "retrieval" else nll(scorer, args.model, row, rid, salt)
                save(path, {**identity, "request_id": rid, "cache_salt": salt, **result})
                break
            except Exception as exc:
                save(root / "errors" / f"{row['id']}-{rid}.json", {**identity, "error": repr(exc), "request_id": rid})
                if attempt == 1:
                    raise
                time.sleep(1)
        if (i + 1) % 6 == 0:
            print(f"{args.arm}: {i + 1}/{len(bank['cases'])}", flush=True)
    correct = sum(load(root / (r["id"] + ".json"))["correct"] for r in bank["cases"] if r["kind"] == "retrieval")
    save(root / "complete.json", {**meta, "retrieval_correct": correct, "retrieval": 54, "nll_documents": 24,
                                  "nll_target_tokens": 24 * TAIL})


def compare(args):
    bank = load(args.manifest)
    identities = [load(root / "complete.json") for root in (args.baseline, args.candidate)]
    for meta in identities:
        require(meta["protocol"] == bank["protocol"] == PROTOCOL and
                meta["manifest_sha256"] == sha(args.manifest.read_bytes()), "Arm or manifest mismatch")
    require(identities[0]["model"] == identities[1]["model"], "Models differ")
    retr, nlls = defaultdict(list), defaultdict(list)
    out = {"protocol": PROTOCOL, "manifest_sha256": identities[0]["manifest_sha256"],
           "baseline": identities[0]["arm"], "candidate": identities[1]["arm"], "model": identities[0]["model"]}
    for row in bank["cases"]:
        pair = [load(root / (row["id"] + ".json")) for root in (args.baseline, args.candidate)]
        for receipt, meta in zip(pair, identities):
            require(receipt["arm"] == meta["arm"] and receipt["manifest_sha256"] == meta["manifest_sha256"]
                    and receipt["case"] == row["id"] and receipt["input_sha256"] == row["input_sha256"],
                    "Receipt identity mismatch")
        a, b = pair
        require(a["prompt_tokens_sha256"] == b["prompt_tokens_sha256"], "Rendered prompt IDs differ")
        if row["kind"] == "retrieval":
            for group in ("all", f"length_{row['target_length']}", f"depth_{row['depth']}", f"{row['target_length']}_{row['depth']}"):
                retr[group].append((row["id"], a["correct"], b["correct"]))
        else:
            tail = list(zip(a["scores"], b["scores"], strict=True))
            require(len(tail) == TAIL and all((x["i"], x["target"]) == (y["i"], y["target"]) for x, y in tail),
                    "Scored targets differ")
            for group in ("all", row["length_class"]):
                nlls[group].extend(tail)
    out["retrieval"] = {group: {"n": len(v), "correct_baseline": sum(x for _, x, _ in v),
                               "correct_candidate": sum(y for _, _, y in v), "acc_baseline": fmean(x for _, x, _ in v),
                               "acc_candidate": fmean(y for _, _, y in v), "lost": [i for i, x, y in v if x and not y],
                               "gained": [i for i, x, y in v if not x and y]} for group, v in retr.items()}
    out["nll"] = {group: {"tokens": len(v), "documents": len(v) // TAIL,
                          "baseline_nll": -fmean(x["logp"] for x, _ in v), "candidate_nll": -fmean(y["logp"] for _, y in v),
                          "delta_nll": fmean(x["logp"] - y["logp"] for x, y in v),
                          "top1_agreement": fmean(x["top1"] == y["top1"] for x, y in v)} for group, v in nlls.items()}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--tokenizer", type=Path, required=True)
    prep.add_argument("--source-manifest", type=Path, required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--manifest", type=Path, required=True)
    cap.add_argument("--base-url", required=True)
    cap.add_argument("--score-base-url")
    cap.add_argument("--model", default=MODEL)
    cap.add_argument("--arm", required=True)
    cmp = sub.add_parser("compare")
    cmp.add_argument("--manifest", type=Path, required=True)
    cmp.add_argument("--baseline", type=Path, required=True)
    cmp.add_argument("--candidate", type=Path, required=True)
    for p in (prep, cap, cmp):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "capture":
        capture(args)
    else:
        data = manifest(args) if args.cmd == "prepare" else compare(args)
        if args.output.exists():
            require(load(args.output) == data, "Existing output differs")
        else:
            save(args.output, data)
        print(json.dumps({k: v for k, v in data.items() if k != "cases"}))


if __name__ == "__main__":
    main()
