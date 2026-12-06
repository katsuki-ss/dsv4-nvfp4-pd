"""Validate and compare eleven serving loads on a frozen 540-question holdout and 54 original anchors."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

import analyze as audit540


LOAD_ORDER = ("off1", "on1", "on2", "off2", "moe1", "out1", "all1", "all2", "out2", "moe2", "off3")
PAIRS = {
    "indexer": (("off1", "on1"), ("off2", "on2")),
    "moe": (("off2", "moe1"), ("off3", "moe2")),
    "out": (("off2", "out1"), ("off3", "out2")),
    "all": (("off2", "all1"), ("off3", "all2")),
}
CONTROL_PAIRS = (("off1", "off2"), ("off2", "off3"), ("off1", "off3"))


def anchor_audit(run, original):
    raw = original.read_bytes()
    sha = audit540.digest(raw)
    audit540.require(sha in (audit540.ANCHOR_SHA, audit540.ORIGINAL_SHA), "Original-54 manifest digest differs")
    cases = [c for c in json.loads(raw)["cases"] if c["kind"] == "retrieval"]
    strata = Counter((c["target_length"],c["depth"]) for c in cases)
    audit540.require(strata == {(l,d):6 for l in audit540.LENGTHS for d in audit540.DEPTHS},
                    "Original-54 strata mismatch")
    rows, parsed = {}, {}
    for c in cases:
        key = c["id"]
        audit540.require(key not in rows and c["input_sha256"] == audit540.digest(audit540.compact(c["prompt"])),
                        f"Original subset has a duplicate ID or changed prompt: {key}")
        rows[key] = {"id":key, "target_length":c["target_length"], "depth":c["depth"],
                     "answer":c["answer"], "loads":{}}
        parsed[key] = audit540.parse_item(c)
    prompt_digests, ids, salts, retries = {}, set(), set(), {}
    for arm in LOAD_ORDER:
        directory = run / arm / "anchor"
        paths = {p.stem for p in directory.glob("*.json")}
        audit540.require(paths == rows.keys() | {"complete","metadata"}, f"{arm}: incomplete anchor inventory")
        marker = audit540.load(directory / "complete.json")
        metadata = {"arm":arm, "protocol":"expanded-original-54", "model":audit540.MODEL, "manifest_sha256":sha}
        audit540.require(metadata == audit540.load(directory / "metadata.json") and
                        all(marker[k] == v for k,v in metadata.items()), f"{arm}: unexpected anchor metadata")
        correct = 0
        for c in cases:
            key = c["id"]
            r = audit540.load(directory / f"{key}.json")
            expected = {**metadata, "case":key, "kind":"retrieval", "input_sha256":c["input_sha256"]}
            audit540.require(all(r[k] == v for k,v in expected.items()), f"{arm}/{key}: anchor receipt mismatch")
            rid, salt = r["request_id"], r["cache_salt"]
            audit540.require(rid and rid not in ids and salt and salt not in salts, f"{arm}/{key}: duplicate anchor")
            ids.add(rid)
            salts.add(salt)
            n, h = r["usage"]["prompt_tokens"], r["prompt_tokens_sha256"]
            audit540.require(re.fullmatch(r"[0-9a-f]{64}",h) and (n,h) == prompt_digests.setdefault(key,(n,h)) and
                            abs(n - c["target_length"]) <= 150 and n >= 2052, f"{arm}/{key}: anchor tokens differ")
            audit540.require(r["finish"] in {"stop","length"} and
                            1 <= len(r["output_ids"]) == r["usage"]["completion_tokens"] <= 32,
                            f"{arm}/{key}: incomplete anchor response")
            response = r["response"].strip()
            exact = response == c["answer"]
            audit540.require(isinstance(r["correct"],bool) and r["correct"] == exact, f"{arm}/{key}: anchor scoring")
            correct += int(exact)
            target, codes = parsed[key]
            rows[key]["loads"][arm] = {"correct":exact, "response":response,
                                       "response_type":audit540.classify(response,target,codes,exact)}
        audit540.require(correct == marker["retrieval_correct"] and marker["retrieval"] == 54,
                        f"{arm}: anchor scoreboard mismatch")
        retries[arm] = len(list((directory / "errors").glob("*.json")))
    return list(rows.values()), {"unique_questions":len(rows), "completed_requests":len(ids),
                                "manifest_sha256":sha, "failed_attempts_by_load":retries}


def bootstrap(rows, pairs, nboot, family=False):
    strata = defaultdict(list)
    for r in rows:
        delta = sum(audit540.score(r,b) - audit540.score(r,a) for a,b in pairs)
        strata[r["target_length"],r["depth"]].append(delta)
    rng = random.Random(audit540.BOOT_SEED)
    draws = sorted(100/(len(rows)*len(pairs)) * sum(sum(rng.choices(xs,k=len(xs))) for xs in strata.values())
                   for _ in range(nboot))
    def interval(alpha):
        return [audit540.percentile(draws,alpha/2), audit540.percentile(draws,1-alpha/2)]
    intervals = {"ci95_pp":interval(.05)}
    if family:
        intervals["family95_bonferroni_pp"] = interval(.05/len(PAIRS))
    return intervals


def scopes(rows):
    groups = {"all":rows}
    for length in audit540.LENGTHS:
        groups[f"length_{length}"] = [r for r in rows if r["target_length"] == length]
    for depth in audit540.DEPTHS:
        groups[f"depth_{depth}"] = [r for r in rows if r["depth"] == depth]
    for length in audit540.LENGTHS:
        for depth in audit540.DEPTHS:
            groups[f"length_{length}_depth_{depth}"] = [r for r in groups[f"length_{length}"] if r["depth"] == depth]
    return groups


def treatment(groups, pairs, nboot, fresh):
    out = {}
    for label,subset in groups.items():
        n = len(subset)
        correct = {arm:sum(audit540.score(r,arm) for r in subset) for pair in pairs for arm in pair}
        off = sum(correct[a] for a,b in pairs)
        on = sum(correct[b] for a,b in pairs)
        den = n*len(pairs)
        detail = {f"{b}_minus_{a}":audit540.paired(subset,a,b)[0] for a,b in pairs}
        out[label] = {"n":n, "correct_by_load":correct, "pooled_off_accuracy":off/den, "pooled_on_accuracy":on/den,
                      "delta_pp":100*(on-off)/den, **bootstrap(subset,pairs,nboot,fresh and label=="all"),
                      "pairs":detail}
    rows = groups["all"]
    flips = {f"{b}_minus_{a}":audit540.paired(rows,a,b)[1] for a,b in pairs}
    first, second = flips.values()
    common = {k+"_both_pairs": sorted(set(first[k]) & set(second[k])) for k in ("gained","lost")}
    a,b = [effect for ctrl,effect in pairs]
    return {"pairs":pairs, "groups":out, "flips":flips, "stable_changes":common,
            "same_config_restart":audit540.paired(rows,a,b)[0]}


def analyze_set(rows, audit, nboot, fresh):
    groups = scopes(rows)
    control = {f"{b}_minus_{a}":audit540.paired(rows,a,b)[0] for a,b in CONTROL_PAIRS}
    return {"audit":audit, "correct_by_load":{a:sum(audit540.score(r,a) for r in rows) for a in LOAD_ORDER},
            "comparisons":{t:treatment(groups,pairs,nboot,fresh) for t,pairs in PAIRS.items()},
            "baseline_pairs":control, "wrong_response_types_by_load":{
                a:dict(Counter(r["loads"][a]["response_type"] for r in rows if not audit540.score(r,a)))
                for a in LOAD_ORDER}, "question_results":rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--anchors", type=Path, default=audit540.DATA / "anchors.json")
    p.add_argument("--bootstrap", type=int, default=10000)
    args = p.parse_args()
    audit540.require(args.bootstrap >= 100, "Need at least 100 bootstrap samples")
    original = args.anchors
    fresh_rows, fresh_audit = audit540.audit(args.run, original, order=LOAD_ORDER)
    # Control conditions common to the H128 comparison and the three further contrasts must remain aligned.
    fresh = analyze_set(fresh_rows, fresh_audit, args.bootstrap, fresh=True)
    prior_path = args.run / "comparison.json"
    if prior_path.is_file():
        prior = audit540.load(prior_path)
        a = fresh["comparisons"]["indexer"]["groups"]["all"]
        b = prior["groups"]["all"]
        audit540.require(all(a[k] == b[k] for k in ("correct_by_load","delta_pp","pooled_off_accuracy","pooled_on_accuracy"))
                        and prior["audit"]["manifest_sha256"] == fresh_audit["manifest_sha256"],
                        "Fresh H128 counts/manifest differ from prior four-load analysis")
    anchor_rows, anchor_audit_info = anchor_audit(args.run, original)
    anchor = analyze_set(anchor_rows, anchor_audit_info, args.bootstrap, fresh=False)
    pine, = [r for r in anchor_rows if r["id"] == "r-3000-90-0"]
    anchor["pine_case"] = pine
    result = {"order":LOAD_ORDER, "families":list(PAIRS), "bootstrap_trials":args.bootstrap,
              "bootstrap_seed":audit540.BOOT_SEED, "fresh":fresh, "anchor":anchor,
              "method":"Different independent service loads per configuration, with paired prompts. For each of four "
                       "treatments average the two within-period (on minus off) changes per prompt. Percentile "
                       "bootstrap resamples complete questions within the nine length/position strata conditional "
                       "on these eleven loads. Each fresh overall contrast additionally has a nominal 98.75% CI "
                       "(Bonferroni adjustment across the four primary contrasts); pointwise intervals and per-period "
                       "exact McNemar p-values otherwise lack multiplicity adjustment. The earlier indexer experiment "
                       "uses off1 and off2, all other treatment comparisons use off2 and off3. The outer off loads "
                       "bracket the inner loads. Only the 540 unseen questions enter the primary comparison. The "
                       "original 54 are a separate in-template replication. No inference on total capacity or general accuracy."}
    output = args.output or args.run / "multi-comparison.json"
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"fresh":fresh["correct_by_load"],"anchor":anchor["correct_by_load"]}))


if __name__ == "__main__":
    main()
