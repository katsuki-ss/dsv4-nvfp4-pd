"""Export anonymized latency durations, or verify the published table with Python's standard library."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STAGES = ("rr", "li", "prefix", "protected", "shared", "triton", "prefix-triton")
SLO = {"short": 300, "long_input": 4500, "long_output": 12000}
COUNTS = {"short": 159, "long_input": 71, "long_output": 70}
COLUMNS = ["kind", "success", "ttft_ms", "e2e_ms", "tpot_ms"]


def export(args, expected):
    blocks = []
    for stage in STAGES:
        for repeat in (1, 2):
            name = f"{stage}/r{repeat}/repeat-{repeat}.json.gz"
            blob = (args.run_dir / name).read_bytes()
            if sha256(blob).hexdigest() != expected["receipts_sha256"][name]:
                raise ValueError(f"Receipt checksum differs: {name}")
            source = json.loads(gzip.decompress(blob))
            if source["repeat"] != repeat or source["phase"] != "measured":
                raise ValueError(f"Unexpected measurement: {name}")
            rows = []
            for r in source["requests"]:
                ok = r["http"] == 200 and not r["error"]
                if not ok or r["output_tokens"] <= 1:
                    raise ValueError("This export format is for the all-success, multi-token historical run")
                times = r["token_events"]
                tpot = (times[-1][0] - times[0][0]) / (r["output_tokens"] - 1)
                rows.append([r["kind"], ok, r["ttft_ms"], r["e2e_ms"], tpot])
            # Sorting by the published values avoids disclosing request identities and arrival order.
            blocks.append(dict(stage=stage, repeat=repeat, duration_s=source["end_to_drain_s"], rows=sorted(rows)))
    data = dict(format="dsv4-latency-durations-v1", columns=COLUMNS, blocks=blocks)
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(raw, compresslevel=9, mtime=0))


def p95(values):
    ordered = sorted(values)
    at = (len(values) - 1) * 0.95
    low = math.floor(at)
    return ordered[low] + (ordered[math.ceil(at)] - ordered[low]) * (at - low)


def calculate(rows, duration):
    short = [row for row in rows if row[0] == "short"]
    met = sum(ok and (ttft if kind == "short" else e2e) <= SLO[kind] for kind, ok, ttft, e2e, _ in rows)
    return dict(arrivals=len(rows), success=sum(row[1] for row in rows), slo_met=met, duration_s=duration,
                goodput_rps=met/duration, short_ttft_p95_ms=p95([row[2] for row in short]),
                request_tpot_p95_ms=p95([row[4] for row in rows]), e2e_p95_ms=p95([row[3] for row in rows]),
                long_input_e2e_p95_ms=p95([row[3] for row in rows if row[0] == "long_input"]),
                long_output_e2e_p95_ms=p95([row[3] for row in rows if row[0] == "long_output"]))


def compare(actual, expected, label):
    for name, value in actual.items():
        if not math.isclose(value, expected[name], rel_tol=1e-14, abs_tol=1e-12):
            raise ValueError(f"{label}: {name} differs ({value} vs {expected[name]})")


def check(args, expected):
    data = json.loads(gzip.decompress(args.input.read_bytes()))
    if data["format"] != "dsv4-latency-durations-v1" or data["columns"] != COLUMNS:
        raise ValueError("Unexpected public timing schema")
    if expected["slo_ms"] != SLO or expected["distinct_requests"] != sum(COUNTS.values()):
        raise ValueError("Unexpected workload conditions in the published summary")
    blocks = defaultdict(dict)
    for block in data["blocks"]:
        stage, repeat, duration, rows = (block[k] for k in ("stage", "repeat", "duration_s", "rows"))
        if stage not in STAGES or repeat not in (1, 2) or repeat in blocks[stage]:
            raise ValueError("Duplicate or unexpected measurement block")
        if not math.isfinite(duration) or duration < 50 or Counter(r[0] for r in rows) != COUNTS:
            raise ValueError("Invalid effective duration or workload mix")
        for _, ok, ttft, e2e, tpot in rows:
            if ok is not True or not all(math.isfinite(x) and x >= 0 for x in (ttft, e2e, tpot)) or ttft > e2e:
                raise ValueError("Invalid archived timing row")
        compare(calculate(rows, duration), expected["stages"][stage][f"repeat{repeat}"], f"{stage}/{repeat}")
        blocks[stage][repeat] = (duration, rows)

    markdown = {}
    for line in args.report.read_text(encoding="utf-8").splitlines():
        cells = [x.strip() for x in line.strip("|").split("|")]
        if line.startswith("|") and cells[0] in STAGES:
            if cells[0] in markdown:
                raise ValueError(f"Duplicate report row: {cells[0]}")
            markdown[cells[0]] = cells[2:]
    print("stage            SLO   goodput/s   short TTFT P95 ms   TPOT P95 ms   E2E P95 ms")
    for stage in STAGES:
        if set(blocks[stage]) != {1, 2}:
            raise ValueError(f"Incomplete stage: {stage}")
        durations, rows = zip(*(blocks[stage][i] for i in (1, 2)))
        pooled = calculate(rows[0] + rows[1], sum(durations))
        compare(pooled, expected["stages"][stage]["pooled"], stage)
        cells = [str(pooled["slo_met"]), f"{pooled['goodput_rps']:.3f}", f"{pooled['short_ttft_p95_ms']:.1f}",
                 f"{pooled['request_tpot_p95_ms']:.3f}", f"{pooled['e2e_p95_ms']:,.1f}"]
        if cells != markdown.get(stage):
            raise ValueError(f"Published Markdown row differs: {stage}")
        print(f"{stage:<15} " + "   ".join(cells))
    print("Verified 14 measured blocks, 4,200 request durations and 7 published table rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("export")
    make.add_argument("--run-dir", required=True, type=Path)
    make.add_argument("--output", required=True, type=Path)
    audit = sub.add_parser("check")
    audit.add_argument("--input", type=Path, default=ROOT / "results/request-timings.json.gz")
    audit.add_argument("--report", type=Path, default=ROOT / "results/PERFORMANCE.md")
    for p in (make, audit):
        p.add_argument("--summary", type=Path, default=ROOT / "results/performance.json")
    args = parser.parse_args()
    expected = json.loads(args.summary.read_text(encoding="utf-8"))
    (export if args.command == "export" else check)(args, expected)
