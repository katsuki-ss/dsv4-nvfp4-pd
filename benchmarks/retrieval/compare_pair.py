"""Compare two completed captures of the same ordered subset of the frozen 540 questions."""
import argparse
from pathlib import Path

from analyze import exact_mcnemar
from large_retrieval import DATA, HOLDOUT_SHA, PROTOCOL
from quality_study import MODEL, load, require, save, sha


def read_capture(directory, bank):
    metadata = load(directory / "metadata.json")
    complete = load(directory / "complete.json")
    keys = ["model", "protocol", "manifest_sha256", "workers", "temperature", "seed", "thinking", "max_tokens"]
    expected = dict(model=MODEL, protocol=PROTOCOL, manifest_sha256=HOLDOUT_SHA,
                    seed=0, temperature=0, thinking=False, max_tokens=32)
    require(all(metadata[k] == v for k, v in expected.items()), f"{directory}: capture protocol changed")
    require(all(complete[k] == metadata[k] for k in keys), f"{directory}: metadata mismatch")
    n = complete["retrieval"]
    require(1 <= n <= len(bank) and metadata.get("selected_cases", len(bank)) == n,
            f"{directory}: partial capture")
    cases = bank[:n]
    inventory = {p.name for p in directory.glob("*.json")}
    require(inventory == {"metadata.json", "complete.json"} | {r["id"] + ".json" for r in cases},
            f"{directory}: capture inventory differs")
    rows = []
    for row in cases:
        r = load(directory / (row["id"] + ".json"))
        expected = dict(case=row["id"], kind="retrieval", input_sha256=row["input_sha256"], order=row["order"])
        require(all(r[k] == v for k,v in expected.items()) and all(r[k] == metadata[k] for k in keys + ["arm"]),
                f"{directory}/{row['id']}: unexpected receipt identity")
        exact = r["response"].strip() == row["answer"]
        require(isinstance(r["correct"], bool) and r["correct"] == exact and r["finish"] in {"stop","length"},
                f"{directory}/{row['id']}: invalid exact-match receipt")
        rows.append((row["id"], r["prompt_tokens_sha256"], exact))
    require(sum(r[2] for r in rows) == complete["retrieval_correct"], "Incorrect completion marker")
    return metadata, rows


def compare(baseline, candidate):
    frozen = DATA / "large-manifest.json"
    require(sha(frozen.read_bytes()) == HOLDOUT_SHA, "Frozen manifest changed")
    bank = load(frozen)["cases"]
    a, left = read_capture(baseline, bank)
    b, right = read_capture(candidate, bank)
    require(a["arm"] != b["arm"] and a["workers"] == b["workers"], "Use different arm labels and the same concurrency")
    require([r[:2] for r in left] == [r[:2] for r in right], "Compared prompts or rendered token IDs differ")
    gained = [x[0] for x, y in zip(left, right) if y[2] and not x[2]]
    lost = [x[0] for x, y in zip(left, right) if x[2] and not y[2]]
    return dict(manifest_sha256=HOLDOUT_SHA, questions=len(left), baseline=a["arm"], candidate=b["arm"],
                correct_baseline=sum(r[2] for r in left), correct_candidate=sum(r[2] for r in right),
                difference_percentage_points=100 * (len(gained) - len(lost)) / len(left),
                gained=gained, lost=lost, mcnemar_exact_p=exact_mcnemar(len(gained), len(lost)))


if __name__ == "__main__":
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--candidate", required=True, type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = compare(args.baseline, args.candidate)
    if args.output:
        save(args.output, result)
    print(json.dumps(result, indent=2))
