"""Recompute the published 8 req/s comparisons. Python 3.10+, standard library only."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERIES = {"main": (1, 2, 3, 4, 5), "prefill": (5, 6, 7), "decode": (7, 8)}
SLO_MS = {"short": 300, "long_input": 4500, "long_output": 12000}
SCHEDULE_SHA256 = "410e60b4518de32247f6bd1ab4fc506cf6ef67a05c2a3542bce101947fddba5c"
INPUT_SHA256 = {
    "timings.csv.gz": "4705891f6133b61653015f67eae41e17853537f9f6feaecb989639aa3be9b110",
    "holdout.csv.gz": "8e700b9c5e7021e39ab51f12d9ea82f34fb2523ef7d47bf15d4b9a71f646fe0c",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def archived(name):
    path = HERE / name
    check(hashlib.sha256(path.read_bytes()).hexdigest() == INPUT_SHA256[name], name)
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        yield from csv.DictReader(stream)


def schedule():
    # The 8 req/s replay reused scenario A in arrival order at 75% of the offsets.
    path = HERE.parent / "mxfp4" / "workloads.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["scenario"] == "A"]
    check(len(rows) == 300, "scenario A must have 300 entries")
    sessions = defaultdict(list)
    mix = Counter()
    for i, r in enumerate(rows):
        n, m = int(r["prompt_tokens"]), int(r["output_tokens"])
        kind = "long_input" if n >= 1024 else "long_output" if m >= 64 else "short"
        check(int(r["index"]) == i and kind == r["kind"], f"scenario A slot {i}")
        r.update(n=n, m=m, planned=float(r["offset_s"]) * 0.75)
        mix[kind, bool(r["session_no"])] += 1
        if r["session_no"]:
            sessions[r["session_no"]].append(int(r["turn_zero_based"]))
    offsets = json.dumps([r["planned"] for r in rows], separators=(",", ":")).encode()
    check(hashlib.sha256(offsets).hexdigest() == SCHEDULE_SHA256, "scheduled arrivals")
    check(len(sessions) == 20 and all(t == [0, 1, 2, 3] for t in sessions.values()), "turns")
    check([sum(r[k] for r in rows) for k in ("n", "m")] == [159492, 18590], "token totals")
    for kind in SLO_MS:
        subset = [r for r in rows if r["kind"] == kind]
        n, m = [r["n"] for r in subset], [r["m"] for r in subset]
        print(f"{kind}: {mix[kind, False]} + {mix[kind, True]}, "
              f"input {min(n)}-{max(n)}, output {min(m)}-{max(m)}")
    share = sum(r["n"] for r in rows if r["kind"] == "long_input") / sum(r["n"] for r in rows)
    print(f"Long inputs account for {100 * share:.1f}% of input tokens")
    return rows


def timings(trace):
    groups = defaultdict(list)
    for r in archived("timings.csv.gz"):
        for k in ("stage", "load", "round", "slot", "uncached_tokens", "both_busy", "decode_inflight"):
            r[k] = int(r[k])
        for k in ("actual_s", "prefill_ms", "decode_queue_ms", "ttft_ms", "tpot_ms", "e2e_ms"):
            r[k] = float(r[k])
            check(math.isfinite(r[k]) and r[k] >= 0, k)
        spec = trace[r["slot"]]
        check(0 <= r["uncached_tokens"] <= spec["n"], "cache count")
        check(-0.005 <= r["actual_s"] - spec["planned"] <= 0.250, "dispatch lag")
        check(r["prefill_ms"] <= r["ttft_ms"] <= r["e2e_ms"], "timing order")
        check(r["both_busy"] in (0, 1) and r["decode_inflight"] >= 0, "gateway counters")
        r["kind"] = spec["kind"]
        elapsed = r["ttft_ms"] if r["kind"] == "short" else r["e2e_ms"]
        r["met"] = elapsed <= SLO_MS[r["kind"]]
        groups[r["series"], r["stage"], r["load"]].append(r)
    keys = [(name, s, t) for name in SERIES for s in SERIES[name] for t in (1, 2, 3)]
    check(list(groups) == keys, "missing or unexpected configuration")
    return groups


def p95(rows, field):
    return stats.quantiles((r[field] for r in rows), n=100, method="inclusive")[94]


def measure(key, rows, output_tokens):
    series, stage, trial = key
    expected = [(rep, slot) for rep in (1, 2) for slot in range(300)]
    check([(r["round"], r["slot"]) for r in rows] == expected, key)
    short, long_in, long_out = [[r for r in rows if r["kind"] == kind] for kind in SLO_MS]
    misses = [r for r in short if not r["met"]]
    late = [r for r in misses if r["prefill_ms"] <= 300]
    budget = 512 if stage == 1 else 2048
    over = [r for r in long_in if r["uncached_tokens"] > budget]
    # Include drain time once per round, then pool both rounds before dividing.
    seconds = 0
    for rep in (1, 2):
        last = max(r["actual_s"] + r["e2e_ms"] / 1000 for r in rows if r["round"] == rep)
        seconds += max(300 / 8, last)
        if series == "main" and stage in (1, 2):
            check(sum(r["round"] == rep for r in over) == (55 if stage == 1 else 12), key)
    met = sum(r["met"] for r in rows)
    return dict(
        series=series, stage=stage, load=trial,
        short_met=len(short) - len(misses),
        long_input_met=sum(r["met"] for r in long_in),
        long_output_met=sum(r["met"] for r in long_out),
        met=met, short_prefill_over_300=len(misses) - len(late),
        short_both_busy_missed=sum(r["both_busy"] for r in misses),
        short_late_after_prefill=len(late),
        short_late_after_prefill_full=sum(r["decode_inflight"] >= 4 for r in late),
        long_input_over_budget=len(over),
        short_met_pct=100 * (len(short) - len(misses)) / len(short),
        met_pct=100 * met / len(rows),
        short_ttft_p95_ms=p95(short, "ttft_ms"),
        short_prefill_p95_ms=p95(short, "prefill_ms"),
        short_decode_queue_p95_ms=p95(short, "decode_queue_ms"),
        long_input_e2e_p95_ms=p95(long_in, "e2e_ms"),
        long_output_e2e_p95_ms=p95(long_out, "e2e_ms"),
        ttft_p95_ms=p95(rows, "ttft_ms"), tpot_p95_ms=p95(rows, "tpot_ms"),
        e2e_p95_ms=p95(rows, "e2e_ms"), completion_rps=len(rows) / seconds,
        goodput_rps=met / seconds, output_tps=2 * output_tokens / seconds,
    )


def summarize(loads):
    for series, stages in SERIES.items():
        for stage in stages:
            group = [r for r in loads if (r["series"], r["stage"]) == (series, stage)]
            agg = dict(series=series, stage=stage)
            for k in group[0]:
                if k in ("series", "stage", "load"):
                    continue
                values = [r[k] for r in group]
                if isinstance(values[0], int):
                    agg[k] = sum(values)
                else:
                    agg[k] = stats.mean(values)
                    agg[k + "_sd"] = stats.stdev(values)
            yield agg

def holdout():
    rows = [{k: int(v) for k, v in r.items()} for r in archived("holdout.csv.gz")]
    expected = [(i, layer) for i in range(48) for layer in range(43)]
    check([(r["sample"], r["layer"]) for r in rows] == expected, "holdout coverage")
    check(sum(r["tokens"] for r in rows) == 25499 * 43, "holdout token count")
    for layout in ("linear", "coact"):
        metrics = {"layout": layout}
        for unit in ("pairs", "blocks"):
            shares = []
            for r in rows:
                a, b = (r[f"{layout}_rank{i}_{unit}"] for i in (0, 1))
                check(a >= 0 and b >= 0 and a + b > 0, "assignment counts")
                if unit == "pairs":
                    check(a + b == r["tokens"] * 6, "six routed experts per token")
                shares.append(100 * abs(a - b) / (a + b))
            metrics[unit + "_skew_pct"] = stats.mean(shares)
        yield metrics


def compare(name, rows, write):
    csv_rows = [{k: f"{v:.6f}" if isinstance(v, float) else str(v)
                 for k, v in r.items()} for r in rows]
    path = HERE / name
    if write:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(csv_rows)
    with path.open(encoding="utf-8", newline="") as stream:
        check(list(csv.DictReader(stream)) == csv_rows, f"mismatch: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the three output CSVs")
    args = parser.parse_args()
    trace = schedule()
    output_tokens = sum(r["m"] for r in trace)
    loads = [measure(k, r, output_tokens) for k, r in timings(trace).items()]
    stages = list(summarize(loads))
    layouts = list(holdout())
    compare("loads.csv", loads, args.write)
    compare("summary.csv", stages, args.write)
    compare("layouts.csv", layouts, args.write)
    print("\nseries   stage   short   TTFT95  TPOT95   long-in  long-out  done/s  good/s")
    for r in stages:
        print("{series:8} {stage:3}  {short_met:4}/954 {short_ttft_p95_ms:7.1f} "
              "{tpot_p95_ms:7.3f}  {long_input_e2e_p95_ms:8.1f} {long_output_e2e_p95_ms:8.1f} "
              "{completion_rps:7.3f} {goodput_rps:7.3f}".format(**r))
    for r in layouts:
        print("{layout}: assignment skew {pairs_skew_pct:.2f}%, "
              "estimated block skew {blocks_skew_pct:.2f}%".format(**r))
    print("OK: 18,000 timed requests, 30 loads, 2,064 holdout sample-layer pairs")


if __name__ == "__main__":
    main()
