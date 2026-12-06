"""Build and run a disjoint, stratified expansion of the frozen H128 retrieval test."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import re
import time
from uuid import uuid4

from quality_study import MODEL, chat, check_service, encode, load, require, retrieval_case, save, sha


PROTOCOL = "large-h128-retrieval-v1"
DATA = Path(__file__).resolve().parent / "data"
ANCHOR_SHA = "73377af0464ae6e348b470f07c808600ceabad3e546376cf352864855da2398d"
HOLDOUT_SHA = "8f9a60e1f2c9183f7d0257e8927a5e99b9af7e718400ff9cd598fed5a9335294"
# Historical digest in the original holdout header. The synthetic-only anchor
# release uses a separate checksum and contains no private ShareGPT samples.
OLD_SHA = "ce8085aaf9477a114608c33d47b8f60b8ab1e14bf44d0adff5a5fa9a95bcad1d"
LENGTHS = (2500, 3000, 3800)
DEPTHS = (10, 50, 90)
PER_CELL = 60
FIRST_TRIAL = 600_000
ORDER_SEED = 20261206
STAGGER_S = 0.05
QUESTION = re.compile(r"For asset ([A-Z]+-\d+) at revision (\d+), what is the release code\? Reply with only the nine digits\.")
RECORD = re.compile(r"Asset ([A-Z]+-\d+A?) \| revision (\d+) \| release code (\d{9})")


def validate_prompt(row):
    lines = row["prompt"].splitlines()
    ask = QUESTION.fullmatch(lines[-1])
    records = [RECORD.fullmatch(line) for line in lines[1:-1]]
    require(lines[0] == "Use the following release register to answer the question."
            and ask and len(records) == row["records"] and all(records), f"Invalid register {row['id']}")
    key, revision = ask.groups()
    entries = [m.groups() for m in records]
    matches = [(i, value) for i, (name, ver, value) in enumerate(entries) if (key, revision) == (name, ver)]
    require(matches == [(round((len(entries) - 1) * row["depth"] / 100), row["answer"])],
            f"Unexpected target position, multiplicity or value in {row['id']}")
    require(len({v for _, _, v in entries}) == len(entries)
            and sum(name == key and ver != revision for name, ver, _ in entries) >= 3
            and sum(name == key + "A" and ver == revision for name, ver, _ in entries) >= 2,
            f"Wrong distractors or duplicate release codes in {row['id']}")
    require(sha(encode(row["prompt"])) == row["input_sha256"], f"Wrong prompt hash in {row['id']}")


def build(args):
    from tokenizers import Tokenizer
    original = load(args.original)
    require(sha(args.original.read_bytes()) == ANCHOR_SHA, "Unexpected original manifest")
    old_rows = [row for row in original["cases"] if row["kind"] == "retrieval"]
    require(len(old_rows) == 54, "Expected the original 54 retrieval questions")
    tokfile = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    tok_digest = sha(tokfile.read_bytes())
    require(tok_digest == original["tokenizer_sha256"], "Tokenizer differs from original")
    tok = Tokenizer.from_file(str(tokfile))
    cases = []
    seeds = set()
    inputs = {r["input_sha256"] for r in old_rows}
    answers = {r["answer"] for r in old_rows}
    for row in old_rows:
        trial = int(row["id"].rsplit("-", 1)[1])
        seeds.add(row["target_length"] * 10_000 + row["depth"] * 10 + trial)
    for length in LENGTHS:
        for depth in DEPTHS:
            for idx in range(PER_CELL):
                trial = FIRST_TRIAL + idx
                seed = length * 10_000 + depth * 10 + trial
                row = retrieval_case(tok, length, depth, trial)
                validate_prompt(row)
                require(seed not in seeds and row["input_sha256"] not in inputs and row["answer"] not in answers,
                        f"Duplicate seed, prompt or answer {row['id']}")
                seeds.add(seed)
                inputs.add(row["input_sha256"])
                answers.add(row["answer"])
                cases.append(dict(row, draw_seed=seed))
    random.Random(ORDER_SEED).shuffle(cases)
    for i, row in enumerate(cases):
        row["order"] = i
    data = {"protocol": PROTOCOL, "original_manifest_sha256": OLD_SHA, "tokenizer_sha256": tok_digest,
            "source_generator": "quality_study.retrieval_case", "order_seed": ORDER_SEED,
            "first_trial": FIRST_TRIAL, "per_cell": PER_CELL, "lengths": LENGTHS, "depths": DEPTHS,
            "cases": cases}
    if args.output.exists():
        require(encode(load(args.output)) == encode(data), "Existing frozen manifest differs")
    else:
        save(args.output, data)
    print(f"Frozen {len(cases)} fresh questions; sha256={sha(args.output.read_bytes())}", flush=True)


def capture(args):
    require(1 <= args.workers <= 4, "Expected between one and four workers")
    bank = load(args.manifest)
    cases = bank["cases"]
    require(bank["protocol"] == PROTOCOL and bank["original_manifest_sha256"] == OLD_SHA
            and [r["order"] for r in cases] == list(range(540))
            and len({r["input_sha256"] for r in cases}) == len({r["draw_seed"] for r in cases}) == 540
            and Counter((r["target_length"], r["depth"]) for r in cases) == {
                (length, depth): PER_CELL for length in LENGTHS for depth in DEPTHS}, "Invalid manifest")
    require(sha(args.manifest.read_bytes()) == HOLDOUT_SHA, "Frozen holdout digest differs")
    for row in cases:
        validate_prompt(row)
    if args.limit is not None:
        require(1 <= args.limit <= len(cases), "--limit must be between 1 and 540")
        cases = cases[:args.limit]
    base = args.base_url.rstrip("/")
    check_service(base, MODEL)
    meta = {"arm": args.arm, "model": MODEL, "protocol": PROTOCOL, "manifest_sha256": sha(args.manifest.read_bytes()),
            "workers": args.workers, "temperature": 0, "seed": 0, "thinking": False, "max_tokens": 32,
            "wave_stagger_ms": 0 if args.workers == 1 else STAGGER_S * 1000, "base_url": base}
    meta["selected_cases"] = len(cases)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "metadata.json", meta)

    def one(row, origin):
        order = row["order"]
        wave, slot = divmod(order, args.workers)
        wait = origin + STAGGER_S * slot - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        identity = {**meta, "case": row["id"], "input_sha256": row["input_sha256"], "kind": "retrieval",
                    "order": order, "wave": wave, "slot": slot}
        for attempt in (1, 2):
            rid, salt = "expanded-" + uuid4().hex, uuid4().hex
            start = time.time_ns()
            try:
                result = chat(base, MODEL, row, rid, salt)
            except Exception as exc:
                save(args.output / "errors" / f"{row['id']}-{rid}.json", {
                    **identity, "request_id": rid, "cache_salt": salt, "attempt": attempt, "start_wall_ns": start,
                    "end_wall_ns": time.time_ns(), "error": repr(exc)})
                if attempt == 2:
                    raise
                time.sleep(1)
                continue
            save(args.output / (row["id"] + ".json"), {**identity, "request_id": rid, "cache_salt": salt,
                "attempt": attempt, "start_wall_ns": start, "end_wall_ns": time.time_ns(), **result})
            return int(result["correct"]), int(attempt > 1)

    correct = retried = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i in range(0, len(cases), args.workers):
            rows = cases[i:i + args.workers]
            origin = time.monotonic()
            futures = [pool.submit(one, row, origin) for row in rows]
            for future in futures:
                exact, retry = future.result()
                correct += exact
                retried += retry
            completed = i + len(rows)
            if completed % 12 == 0 or completed == len(cases):
                print(f"{args.arm}: {completed}/{len(cases)}; exact={correct}; retried={retried}", flush=True)
    save(args.output / "complete.json", {**meta, "retrieval": len(cases), "retrieval_correct": correct,
                                         "requests_retried": retried})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--original", type=Path, default=DATA / "anchors.json")
    b.add_argument("--tokenizer", type=Path, required=True)
    c = sub.add_parser("capture")
    c.add_argument("--manifest", type=Path, default=DATA / "large-manifest.json")
    c.add_argument("--limit", type=int, help="Only replay the first N questions for a smoke check")
    c.add_argument("--base-url", required=True)
    c.add_argument("--arm", required=True)
    c.add_argument("--workers", type=int, default=1)
    for s in (b, c):
        s.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    (build if args.cmd == "build" else capture)(args)


if __name__ == "__main__":
    main()
