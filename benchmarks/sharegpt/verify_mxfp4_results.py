"""Recalculate the published MXFP4 tables from anonymized measurements.

Run with Python 3.9+ and no dependencies. The input contains measured requests
only. A6 is common to the routing and cache experiments and is counted once.
The hashes detect changes to this export, not the identity of any model or GPU.
"""

import csv
import gzip
import hashlib
import io
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[2] / "results" / "mxfp4"
FILES = {
    "rounds.csv": "a3c2bc361f9844bb01b00c0487735f4b631e20f64cac36bbc9463bbf5d0e7fca",
    "workloads.csv": "de46f0950c176adb5067be57e58727f49a0e925dfaecbd8a3cf5addcbcba11f5",
    "timings.csv.gz": "a2db10bceef049fb8b410ff85eecc594b1840673991902a15402cf92c32f1cb4",
}
SLO = {"short": ("ttft_ms", 300), "long_input": ("e2e_ms", 4500), "long_output": ("e2e_ms", 12000)}
GROUPS = [(s, n) for s in "ABCD" for n in range(1 if s == "A" else 6, 9)]
INDICES = range(300)
REPEATS = (1, 2)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name, keys):
    raw = (ROOT / name).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == FILES[name], f"Checksum mismatch: {name}")
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    rows = {}
    for row in csv.DictReader(io.StringIO(raw.decode("ascii"))):
        key = tuple(row[k] if k == "scenario" else int(row[k]) for k in keys)
        check(key not in rows, f"Duplicate key in {name}: {key}")
        rows[key] = row
    return rows


def check_workloads(workloads):
    check(len(workloads) == 1200, "Expected 300 request descriptions per scenario")
    print("Scenario  Sessions  Short/long-in/long-out  Input tokens  Output tokens")
    for s in "ABCD":
        sessions = Counter()
        rows = [workloads[s, i] for i in INDICES]
        for i, w in enumerate(rows):
            session = w["session_no"]
            if session:
                check(int(w["turn_zero_based"]) == sessions[session], f"Turn order: {s}/{i}")
                sessions[session] += 1
            a, b, c = [workloads[other, i] for other in "ABC"]
            for k in ("offset_s", "output_tokens"):
                check(w[k] == a[k], f"Unmatched {k}: {s}/{i}")
            if s in "CD":
                for k in ("session_no", "turn_zero_based"):
                    check(w[k] == b[k], f"Unmatched {k}: {s}/{i}")
                check(int(w["prompt_tokens"]) == int(b["prompt_tokens"]) + 2048, f"Prefix: {s}/{i}")
                check(w["kind"] == c["kind"] == "long_input", f"Request class: {s}/{i}")
        count, turns = (20, 4) if s == "A" else (30, 10)
        check(len(sessions) == count and set(sessions.values()) == {turns}, f"Sessions: {s}")
        kinds = Counter(w["kind"] for w in rows)
        counts = "/".join(str(kinds[k]) for k in SLO)
        prompts = [int(w["prompt_tokens"]) for w in rows]
        outputs = [int(w["output_tokens"]) for w in rows]
        print(f"{s:8}  {count:2} x {turns:<3}  {counts:21}  {min(prompts):4}-{max(prompts):<8} {min(outputs)}-{max(outputs)}")


def check_round(key, summary, timings, workloads):
    s, stage, repeat = key
    last_replica = {}
    switched = set()
    check(float(summary["round_duration_s"]) >= 50, f"Duration: {key}")
    rows = []
    for i in INDICES:
        t = timings[s, stage, repeat, i]
        w = workloads[s, i]
        metric, limit = SLO[w["kind"]]
        met = float(t[metric]) <= limit
        check(met == int(t["met_slo"]), f"SLO: {key}/{i}")
        check(0 <= int(t["cached_tokens"]) <= int(w["prompt_tokens"]), f"Cache: {key}/{i}")
        check(0 < float(t["ttft_ms"]) <= float(t["e2e_ms"]), f"Latency: {key}/{i}")
        session = w["session_no"]
        if stage >= 6 and session:
            replica = int(t["prefill_replica"])
            changed = session in last_replica and last_replica[session] != replica
            first = changed and session not in switched
            check(replica in (1, 2), f"Replica: {key}/{i}")
            check(int(t["switched"]) == changed and int(t["first_switch"]) == first, f"Switch: {key}/{i}")
            if s == "D":
                check(changed == (session in last_replica), f"Forced alternation: {key}/{i}")
            if changed:
                switched.add(session)
            last_replica[session] = replica
        rows.append({**w, **t})
    if stage >= 6:
        cached = int(summary["local_tokens"]) + int(summary["external_tokens"])
        check(sum(int(t["cached_tokens"]) for t in rows) == cached, f"Cache counters: {key}")
    return rows


def p95(rows, field, digits=2):
    data = sorted(float(r[field]) for r in rows if r[field])
    if not data:
        return "-"
    position = 0.95 * (len(data) - 1)
    lo = math.floor(position)
    value = data[lo] + (data[math.ceil(position)] - data[lo]) * (position - lo)
    return f"{value:.{digits}f}"


def main():
    keys = ("scenario", "stage", "repeat")
    workloads = read("workloads.csv", ("scenario", "index"))
    rounds = read("rounds.csv", keys)
    timings = read("timings.csv.gz", (*keys, "index"))
    check_workloads(workloads)
    check(len(rounds) == len(GROUPS) * len(REPEATS), "Unexpected number of rounds")
    check(len(timings) == len(rounds) * len(INDICES), "Unexpected number of timings")
    groups = defaultdict(list)
    print("\nGroup  Met  Goodput  Short TTFT     TTFT  Prefill    TPOT      E2E  Output/s  Goodput r1/r2")
    print("       /600   req/s      P95 ms   P95 ms   P95 ms  P95 ms   P95 ms  tokens/s")
    for s, stage in GROUPS:
        rows = groups[s, stage]
        duration = 0.0
        rates = []
        for repeat in REPEATS:
            key = (s, stage, repeat)
            batch = check_round(key, rounds[key], timings, workloads)
            seconds = float(rounds[key]["round_duration_s"])
            rates.append(sum(int(r["met_slo"]) for r in batch) / seconds)
            duration += seconds
            rows.extend(batch)
        met = sum(int(r["met_slo"]) for r in rows)
        output = sum(int(r["output_tokens"]) for r in rows)
        short = [r for r in rows if r["kind"] == "short"]
        print(f"{s}{stage}     {met:3}  {met / duration:7.3f}  {p95(short, 'ttft_ms'):>10}"
              f"  {p95(rows, 'ttft_ms'):>7}  {p95(rows, 'prefill_ms'):>7}"
              f"  {p95(rows, 'tpot_ms', 3):>6}  {p95(rows, 'e2e_ms'):>7}"
              f"  {output / duration:8.2f}  {rates[0]:.3f}/{rates[1]:.3f}")

    print("\nGroup  Session reuse  First switch hits  Queries  Lookup s   Local tok  External tok  Paired TTFT vs 6 (median ms)")
    for (s, stage), rows in groups.items():
        if stage < 6:
            continue
        sessions = [r for r in rows if r["session_no"]]
        reuse = sum(int(r["cached_tokens"]) for r in sessions) / sum(int(r["prompt_tokens"]) for r in sessions)
        first = [r for r in sessions if int(r["first_switch"])]
        hits = sum(int(r["cached_tokens"]) > 0 for r in first)
        paired = median(float(r["ttft_ms"]) - float(base["ttft_ms"]) for r, base in zip(rows, groups[s, 6]))
        counters = [rounds[s, stage, repeat] for repeat in REPEATS]
        queries = sum(int(r["lookup_count"]) for r in counters)
        seconds = sum(float(r["lookup_seconds"]) for r in counters)
        local = sum(int(r["local_tokens"]) for r in counters)
        external = sum(int(r["external_tokens"]) for r in counters)
        print(f"{s}{stage}     {reuse:12.2%}             {hits:2}/{len(first):<2}  {queries:7}  {seconds:8.3f}"
              f"  {local:10}  {external:12}  {paired:+.2f}")
    print(f"Verified {len(timings):,} timings in {len(rounds)} rounds.")


if __name__ == "__main__":
    main()
