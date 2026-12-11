"""Rescore the published long-QA answer sheet or completed format_client.py captures."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import quantiles

from format_client import ANCHOR_SHA, HOLDOUT_SHA, PROTOCOL, frozen, require

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmarks/retrieval/data"
COLUMNS = ("ttft_ms", "tpot_ms", "e2e_ms")


def capture_rows(directory):
    meta = json.loads((directory / "metadata.json").read_bytes())
    marker = json.loads((directory / "complete.json").read_bytes())
    require(meta["protocol"] == PROTOCOL and meta["manifest_sha256"] == HOLDOUT_SHA
            and meta["anchor_sha256"] == ANCHOR_SHA and meta["concurrency"] == 1
            and meta["temperature"] == meta["seed"] == 0 and meta["thinking"] is False
            and meta["max_tokens"] == 32 and meta["selected_cases"] == 540,
            f"{directory}: unexpected test conditions")
    warmups = [json.loads(s)["case"] for s in (directory / "warmup.jsonl").read_bytes().splitlines()]
    require(warmups == meta["warmup_cases"] == ["r-2500-50-0", "r-3000-50-0", "r-3800-50-0"],
            f"{directory}: different warmup")
    rows = [json.loads(s) for s in (directory / "rows.jsonl").read_bytes().splitlines()]
    require(len(rows) == marker["requests"] == 540 and meta["arm"] == marker["arm"]
            and all(r["arm"] == meta["arm"] for r in rows), f"{directory}: incomplete capture")
    return rows


def report(groups, cases):
    answers = {}
    token_sequence = None
    print("arm\tcorrect/540\tTTFT p95 ms\tTPOT p95 ms\tE2E p95 ms")
    for arm, rows in groups.items():
        require(len(rows) == len(cases) == 540, f"{arm}: need 540 rows")
        prompts = []
        correct = set()
        timings = {key: [] for key in COLUMNS}
        for row, case in zip(rows, cases, strict=True):
            require(row["case"] == case["id"], f"{arm}: wrong question or order")
            digest = row["prompt_tokens_sha256"]
            require(len(bytes.fromhex(digest)) == 32, f"{arm}: invalid token hash")
            prompts.append((digest, int(row["prompt_tokens"])))
            if row["response"].strip() == case["answer"]:
                correct.add(case["id"])
            for key in COLUMNS:
                if key == "tpot_ms" and int(row["output_tokens"]) == 1:
                    continue
                value = float(row[key])
                require(math.isfinite(value) and value >= 0, f"{arm}: invalid {key}")
                timings[key].append(value)
        if token_sequence is None:
            token_sequence = prompts
        require(prompts == token_sequence, f"{arm}: actual tokenized prompts differ")
        answers[arm] = correct
        p95 = [f"{quantiles(v, n=100, method='inclusive')[94]:.2f}" if len(v) > 1
               else (f"{v[0]:.2f}" if v else "n/a") for v in timings.values()]
        print("\t".join([arm, f"{len(correct)}/540", *p95]))
    for before, after in (("mx", "mxh16"), ("nv", "h16")):
        if before in answers and after in answers:
            gained = sorted(answers[after] - answers[before])
            lost = sorted(answers[before] - answers[after])
            print(f"{before} -> {after}: {len(gained)} wrong to right, {len(lost)} right to wrong")
            print("  gained:", ", ".join(gained))
            print("  lost:", ", ".join(lost))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", nargs="+", type=Path, help="Completed format_client.py output directories")
    args = parser.parse_args()
    cases = frozen(DATA / "large-manifest.json", HOLDOUT_SHA)
    groups = {}
    if args.captures:
        for path in args.captures:
            rows = capture_rows(path)
            arm = rows[0]["arm"]
            require(arm not in groups, f"{arm}: duplicate arm")
            groups[arm] = rows
    else:
        with gzip.open(ROOT / "results/longqa-four.csv.gz", "rt", encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                groups.setdefault(row["arm"], []).append(row)
        require(set(groups) == {"mx", "mxh16", "nv", "h16"}, "Missing archived arm")
    report(groups, cases)
