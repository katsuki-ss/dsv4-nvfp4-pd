"""Audit a serial, four-load ABBA retrieval experiment and compare paired exact-match scores."""
from large_retrieval import ANCHOR_SHA, DATA, HOLDOUT_SHA
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import comb, floor
from pathlib import Path
import random
import re


ORDER = ("off1", "on1", "on2", "off2")
PAIRS = (("off1", "on1"), ("off2", "on2"), ("off1", "off2"), ("on1", "on2"))
LENGTHS = (2500, 3000, 3800)
DEPTHS = (10, 50, 90)
ORIGINAL_SHA = "ce8085aaf9477a114608c33d47b8f60b8ab1e14bf44d0adff5a5fa9a95bcad1d"
PROTOCOL = "large-h128-retrieval-v1"
MODEL = "deepseek-v4-flash-nvfp4"
BOOT_SEED = 20261205540
LINE = re.compile(r"^Asset (\S+) \| revision (\d+) \| release code (\d{9})$", re.MULTILINE)
QUESTION = re.compile(r"For asset (\S+) at revision (\d+), what is the release code\?")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def parse_item(case):
    prompt = case["prompt"]
    records = LINE.findall(prompt)
    targets = QUESTION.findall(prompt)
    require(len(targets) == 1 and len(records) == case["records"], f"{case['id']}: bad source lines")
    target = targets[0]
    answers = [code for asset, revision, code in records if (asset, revision) == target]
    codes = {code: (asset, revision) for asset, revision, code in records}
    require(answers == [case["answer"]] and len(codes) == len(records), f"{case['id']}: ambiguous answer")
    return target, codes


def classify(answer, target, codes, correct):
    if correct:
        return "correct"
    if answer not in codes:
        return "unlisted_nine_digits" if re.fullmatch(r"\d{9}", answer) else "non_nine_digit_response"
    asset, revision = codes[answer]
    if asset == target[0]:
        return "target_asset_other_revision"
    if asset == target[0] + "A" and revision == target[1]:
        return "designed_similar_asset_same_revision"
    return "other_listed_record"


def audit(run, original, order=ORDER):
    old_raw = original.read_bytes()
    require(digest(old_raw) in (ANCHOR_SHA, ORIGINAL_SHA), "Wrong original manifest; expected the frozen 54 retrieval questions")
    old_questions = [c for c in json.loads(old_raw)["cases"] if c["kind"] == "retrieval"]
    old_hashes = {digest(compact(c["prompt"])) for c in old_questions}
    require(len(old_hashes) == len(old_questions) == 54, "Wrong anchor question count")
    manifest = run / "large-manifest.json"
    if not manifest.exists():
        manifest = DATA / "large-manifest.json"
    manifest_raw = manifest.read_bytes()
    require(digest(manifest_raw) == HOLDOUT_SHA, "Frozen holdout digest differs")
    bank = json.loads(manifest_raw)
    cases = bank["cases"]
    require(bank["protocol"] == PROTOCOL and bank["original_manifest_sha256"] == ORIGINAL_SHA, "Wrong protocol")
    strata = Counter((c["target_length"], c["depth"]) for c in cases)
    require(strata == {(l, d): 60 for l in LENGTHS for d in DEPTHS}, "Wrong fresh strata")
    require(len({c["input_sha256"] for c in cases}) == len({c["id"] for c in cases}) == 540, "Duplicate question")
    require(old_hashes.isdisjoint(c["input_sha256"] for c in cases), "Original question in fresh sample")
    require(len({c["draw_seed"] for c in cases}) == 540, "Duplicate document seed")
    keys = {c["id"] for c in cases}
    parsed = {}
    for i, c in enumerate(cases):
        require(c["kind"] == "retrieval" and c["order"] == i and digest(compact(c["prompt"])) == c["input_sha256"],
                f"{c['id']}: input hash/order/kind mismatch")
        require(abs(c["text_tokens"] - c["target_length"]) <= 48 and
                abs(c["target_start_approx"] / c["text_tokens"] - c["depth"] / 100) < .04,
                f"{c['id']}: input stratum mismatch")
        parsed[c["id"]] = parse_item(c)
    manifest_sha = digest(manifest_raw)
    salts, request_ids, prompt_hashes = set(), set(), {}
    question_results = {c["id"]: {"id":c["id"], "target_length":c["target_length"], "depth":c["depth"],
                                  "answer":c["answer"], "loads":{}} for c in cases}
    windows, retry_counts, earlier_end = {}, {}, 0
    for arm in order:
        group = run / arm / "quality"
        require(keys == {p.stem for p in group.glob("*.json") if p.stem not in {"metadata", "complete"}},
                f"{arm}: receipt inventory differs from manifest")
        meta = {"arm":arm, "protocol":PROTOCOL, "manifest_sha256":manifest_sha, "model":MODEL,
                "workers":1, "temperature":0, "seed":0, "thinking":False, "max_tokens":32, "wave_stagger_ms":0}
        marker = load(group / "complete.json")
        metadata = load(group / "metadata.json")
        require(all(meta[k] == metadata[k] == marker[k] for k in meta) and marker["workers"] == 1,
                f"{arm}: quality metadata mismatch")
        correct_count, retries = 0, 0
        for c in cases:
            key = c["id"]
            r = load(group / f"{key}.json")
            check = {**meta, "case":key, "kind":"retrieval", "input_sha256":c["input_sha256"],
                     "order":c["order"], "wave":c["order"], "slot":0, "workers":1}
            require(all(r[k] == v for k,v in check.items()), f"{arm}/{key}: receipt identity/schedule mismatch")
            require(r["request_id"] and r["request_id"] not in request_ids and
                    r["cache_salt"] and r["cache_salt"] not in salts, f"{arm}/{key}: ID/cache salt reused")
            request_ids.add(r["request_id"])
            salts.add(r["cache_salt"])
            h = r["prompt_tokens_sha256"]
            n = r["usage"]["prompt_tokens"]
            require(re.fullmatch(r"[0-9a-f]{64}", h) and (h, n) == prompt_hashes.setdefault(key, (h, n)) and
                    abs(n - c["target_length"]) <= 150 and n >= 2052, f"{arm}/{key}: input tokens mismatch")
            require(r["finish"] in {"stop","length"} and 1 <= len(r["output_ids"]) == r["usage"]["completion_tokens"] <= 32,
                    f"{arm}/{key}: output tokens invalid")
            require(earlier_end <= r["start_wall_ns"] <= r["end_wall_ns"], f"{arm}/{key}: wrong ABBA/serial order")
            if c["order"] == 0:
                windows[arm] = {"start_wall_ns":r["start_wall_ns"]}
            earlier_end = r["end_wall_ns"]
            response = r["response"].strip()
            correct = response == c["answer"]
            require(correct == r["correct"] and isinstance(r["correct"], bool), f"{arm}/{key}: score mismatch")
            require(r["attempt"] in {1, 2}, f"{arm}/{key}: unexpected attempt")
            retries += int(r["attempt"] > 1)
            correct_count += int(correct)
            target, codes = parsed[key]
            question_results[key]["loads"][arm] = {"correct":correct, "response":response,
                                                   "response_type":classify(response, target, codes, correct)}
        require(marker["retrieval"] == 540 and marker["retrieval_correct"] == correct_count
                and marker["requests_retried"] == retries, f"{arm}: counts differ from completion marker")
        windows[arm]["end_wall_ns"] = earlier_end
        retry_counts[arm] = retries
    return list(question_results.values()), {"protocol":PROTOCOL, "model":MODEL, "manifest_sha256":manifest_sha,
        "original_manifest_sha256":ORIGINAL_SHA, "old_retrieval_prompts_checked":len(old_hashes),
        "unique_fresh_prompts":len(prompt_hashes), "completed_requests":len(request_ids),
        "served_prompt_tokens_min":min(n for h,n in prompt_hashes.values()),
        "served_prompt_tokens_max":max(n for h,n in prompt_hashes.values()),
        "request_windows":windows, "requests_retried_by_load":retry_counts}


def exact_mcnemar(gained, lost):
    n = gained + lost
    numerator = 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1))
    return min(1.0, numerator / (2 ** n))


def score(row, arm):
    return int(row["loads"][arm]["correct"])


def paired(rows, a, b):
    discordant = {"gained":[], "lost":[]}
    table = Counter((score(r,a), score(r,b)) for r in rows)
    for r in rows:
        if score(r,a) != score(r,b):
            label = "gained" if score(r,b) else "lost"
            discordant[label].append(r["id"])
    gain, loss = table[0,1], table[1,0]
    return {"both_correct":table[1,1], "both_wrong":table[0,0], "gained":gain, "lost":loss,
            "delta_pp":100*(gain-loss)/len(rows), "mcnemar_exact_p":exact_mcnemar(gain, loss)}, discordant


def percentile(sorted_values, q):
    i = (len(sorted_values)-1)*q
    lo = floor(i)
    if lo == len(sorted_values)-1:
        return sorted_values[lo]
    return sorted_values[lo] + (i-lo) * (sorted_values[lo+1]-sorted_values[lo])


def paired_ci(rows, trials):
    # One bootstrap record per distinct prompt keeps its two period contrasts together.
    strata = defaultdict(list)
    for r in rows:
        double_delta = score(r,"on1") + score(r,"on2") - score(r,"off1") - score(r,"off2")
        strata[r["target_length"],r["depth"]].append(double_delta)
    rng = random.Random(BOOT_SEED)
    draws = sorted(50/len(rows) * sum(sum(rng.choices(xs, k=len(xs))) for xs in strata.values())
                   for _ in range(trials))
    return [percentile(draws, q) for q in (.025, .975)]


def summarize(rows, trials):
    counts = {arm:sum(score(r,arm) for r in rows) for arm in ORDER}
    n = len(rows)
    before = (counts["off1"] + counts["off2"]) / (2*n)
    after = (counts["on1"] + counts["on2"]) / (2*n)
    pairs = {f"{b}_minus_{a}":paired(rows,a,b)[0] for a,b in PAIRS}
    return {"n":n, "correct_by_load":counts, "pooled_off_accuracy":before, "pooled_on_accuracy":after,
            "delta_pp":50*(counts["on1"] + counts["on2"] - counts["off1"] - counts["off2"])/n,
            "ci95_pp":paired_ci(rows,trials), "pairs":pairs}


def compare(rows, trials):
    groups = {"all":rows}
    for target in LENGTHS:
        groups[f"length_{target}"] = [r for r in rows if r["target_length"] == target]
    for depth in DEPTHS:
        groups[f"depth_{depth}"] = [r for r in rows if r["depth"] == depth]
    for target in LENGTHS:
        for depth in DEPTHS:
            groups[f"length_{target}_depth_{depth}"] = [r for r in groups[f"length_{target}"] if r["depth"] == depth]
    flip_ids = {f"{b}_minus_{a}":paired(rows,a,b)[1] for a,b in PAIRS}
    first, second = (flip_ids[f"on{i}_minus_off{i}"] for i in (1,2))
    common = {k+"_both_pairs":sorted(set(first[k]) & set(second[k])) for k in ("gained","lost")}
    type_counts = {arm:dict(Counter(r["loads"][arm]["response_type"] for r in rows if not score(r,arm))) for arm in ORDER}
    return {"groups":{label:summarize(items,trials) for label,items in groups.items()}, "flips":flip_ids,
            "stable_changes":common, "wrong_response_types_by_load":type_counts, "question_results":rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--original", type=Path, help="path to the frozen retrieval anchor set")
    p.add_argument("--output", type=Path)
    p.add_argument("--bootstrap", type=int, default=10000)
    args = p.parse_args()
    require(args.bootstrap >= 100, "At least 100 bootstrap samples required")
    rows, audit_info = audit(args.run, args.original or DATA / "anchors.json")
    result = {"audit":audit_info, "order":ORDER, "bootstrap_trials":args.bootstrap, "bootstrap_seed":BOOT_SEED,
              "method":"60 fresh unique prompts per target length/depth cell; 540 prompts reused in each of 4 "
                       "independent loads. Exact match after stripping outer whitespace. Pooled point estimate "
                       "first averages two period contrasts per prompt. Percentile 95% CI resamples whole prompts "
                       "within length and position strata and conditions on these four loads. Subgroup CIs and "
                       "two-sided exact paired McNemar p-values are unadjusted. Distinct generated register tasks "
                       "share a template; they do not constitute a general long-context benchmark.",
              **compare(rows, args.bootstrap)}
    output = args.output or args.run / "comparison.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(result["groups"]["all"]))


if __name__ == "__main__":
    main()
