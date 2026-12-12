"""Audit complete ttft.py replays and print Markdown tables. Python 3.10+, standard library."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics as stats

from public_timings import calculate, COUNTS, p95, SLO
from replay_bench import TRANSFER
from seq_summary import read, require
from seq_trace import compact, PROTOCOL, TRACE_SHA


SCHEDULE_SHA = "410e60b4518de32247f6bd1ab4fc506cf6ef67a05c2a3542bce101947fddba5c"
# Calculated from selection.json and scenario A prompt lengths. The CPU test
# reconstructs this identity without requiring the original ShareGPT corpus.
FIELDS = ("index", "kind", "prompt_hash", "prompt_tokens", "planned_output",
          "offset_s", "source_row", "session", "turn")
ROWS_SHA = "d6e6c289bbf804047174aeb50346997a9f1464640900ba0890c06243dd2e139f"
CODE = {"seq_replay.py", "pd_gateway.py", "prefix_index.py", "prefill_eta.py", "probe.py", "replay_bench.py"}


def fleet_config(folder, stage):
    require((folder / "DONE").is_file(), f"{folder}: missing DONE")
    fleet = read(folder / "fleet.json")
    flags = fleet["flags"]
    expected = dict(rate=8, prefill_budget=512 if stage == 1 else 2048,
                    eta_prefill_budget=2048 if stage >= 3 else 0, triton_decode=stage >= 5,
                    prefill_ep=stage >= 6, decode_ep=stage == 8, coactivation_layout=stage >= 7,
                    decode_route="least_inflight" if stage >= 4 else "round_robin")
    if stage >= 7:
        layout = Path(__file__).resolve().parents[1] / "prefill_ep/layout.json"
        expected["layout_sha256"] = sha256(layout.read_bytes()).hexdigest()
    require(fleet["stage"] == folder.name and all(flags[k] == v for k, v in expected.items()),
            f"{folder}: unexpected experiment flags")
    ports = {"prefill": set(), "decode": set()}
    workers = {s["name"]: s for s in fleet["services"] if s["name"] != "gateway"}
    require(len(fleet["services"]) == 5 and set(workers) == {f"{role}{i}" for role in ports for i in (1, 2)},
            f"{folder}: expected 2P+2D")
    for name, worker in workers.items():
        role = name[:-1]
        ports[role].add(str(worker["port"]))
        prefill = role == "prefill"
        argv = worker["argv"]

        def value(option):
            return argv[argv.index(option) + 1] if option in argv else None

        budget = flags["prefill_budget"] if prefill else 512
        graph = json.loads(value("--compilation-config"))
        require(value("--max-num-batched-tokens") == str(budget)
                and graph["cudagraph_mode"] == "FULL_DECODE_ONLY" and graph["cudagraph_capture_sizes"] == [1, 2, 3, 4]
                and json.loads(value("--kv-transfer-config"))["kv_connector"] == "NixlConnector"
                and "--enable-chunked-prefill" in argv and "--enable-prefix-caching" in argv
                and value("--moe-backend") == "marlin" and value("--block-size") == "256"
                and value("--tensor-parallel-size") == "2" and value("--max-num-seqs") == "4"
                and value("--kv-cache-dtype") == "fp8" and "--enable-eplb" not in argv
                and ("--enable-expert-parallel" in argv) == (stage >= (6 if prefill else 8))
                and value("--worker-extension-cls") == ("coact_worker.CoactWorker" if prefill and stage >= 7 else None)
                and value("--worker-cls") == ("sequence_worker.SequenceWorker" if not prefill and stage >= 5 else None),
                f"{folder}/{name}: unexpected worker options")
    require(len(ports["prefill"] | ports["decode"]) == 4, f"{folder}: duplicate service port")
    return flags, ports


def check_round(b, repeat, flags, ports, salts):
    require(b["manifest_sha256"] == TRACE_SHA and b["schedule_sha256"] == SCHEDULE_SHA
            and b["protocol"] == PROTOCOL and b["model"] == "deepseek-v4-flash-mxfp4"
            and b["source_rate"] == 6 and b["rate"] == 8 and b["slo_ms"] == SLO
            and b["repeat"] == repeat and b["phase"] == ("warmup" if repeat == 0 else "measured"),
            "wrong manifest, model, schedule, SLO or round")
    rows = b["requests"]
    require(len(rows) == b["count"] == b["lag_samples"] == 300
            and sha256(compact([[r[k] for k in FIELDS] for r in rows])).hexdigest() == ROWS_SHA,
            "request order, identities, token budgets or offsets changed")
    require(b["valid_generator"] and b["transfer_ok"] and b["drain"]["active"] == 0,
            "failed generator, NIXL or drain check")
    for port in ports["decode"]:
        counters = b["kv_counters"][port]
        require(counters[TRANSFER[0]] > 0 and all(counters[k] == 0 for k in TRANSFER[1:]),
                "missing or failed NIXL transfer")
    eta = flags["eta_prefill_budget"]
    policy = "least_inflight" if eta else "round_robin"
    cfg = b["gateway_config"]
    require(b["arm"] == ("prefix" if eta else "rr") and b["policy"] == cfg["routing_policy"] == policy
            and cfg["decode_route"] == flags["decode_route"] and cfg["eta_prefill_budget"] == eta
            and cfg["prefill_prefix_aware"] == bool(eta) and not cfg["selective_lmcache"]
            and not cfg["protect_short_prefill"] and (not eta or b["drain"]["eta_samples"] > 0),
            "unexpected live gateway policy")
    # The client derives each request ID from the first 16 characters and slot.
    prefix = b["salt"][:16]
    require(len(prefix) == 16 and prefix not in salts, "missing or repeated cache salt / request IDs")
    salts.add(prefix)
    lag = []
    for r in rows:
        tag = f"request {r['index']}"
        h = r["route"]
        require(r["http"] == 200 and r["error"] is None and r["received_done"]
                and r["finish"] == "length" and r["request_id"] == h["x-request-id"] == f"ab-{prefix}-{r['index']:03d}"
                and h["x-routing-policy"] == policy and h["x-decode-policy"] == flags["decode_route"]
                and h["x-prefill-replica"] in ports["prefill"] and h["x-decode-replica"] in ports["decode"]
                and int(h["x-kv-blocks"]) > 0, f"{tag}: incomplete stream, routing or transfer")
        events = r["token_events"]
        require(events and r["usage"]["prompt_tokens"] == r["prompt_tokens"]
                and r["usage"]["completion_tokens"] == r["output_tokens"] == r["planned_output"]
                and all(type(n) is int and n > 0 and math.isfinite(t) and t >= 0 for t, n in events)
                and sum(n for _, n in events) == r["output_tokens"]
                and all(x[0] <= y[0] for x, y in zip(events, events[1:]))
                and events[0][0] == r["first_token_ms"] and events[-1][0] <= r["e2e_ms"],
                f"{tag}: invalid token stream")
        require(0 <= r["ttft_ms"] <= r["e2e_ms"] < math.inf
                and 0 <= r["server_metrics"]["queue_time_ms"] < math.inf
                and math.isclose(r["e2e_ms"], 1000 * (r["done"] - r["sent"]), abs_tol=1e-4)
                and math.isclose(r["actual_offset_s"], r["sent"] - b["epoch"], abs_tol=1e-6),
                f"{tag}: inconsistent timestamps")
        lag.append((r["actual_offset_s"] - r["offset_s"]) * 1000)
    require(all(-5 <= t <= 250 for t in lag) and math.isclose(max(lag), b["lag_max_ms"], abs_tol=1e-4),
            "invalid arrival times")
    span = max(300 / 8, max(r["done"] for r in rows) - b["epoch"])
    require(math.isclose(span, b["end_to_drain_s"], abs_tol=1e-6), "invalid drain time")
    return span


def load_metrics(folder, stage, salts, code):
    flags, ports = fleet_config(folder, stage)
    elapsed, rows = 0.0, []
    for repeat in range(3):
        path = folder / f"r{repeat}" / f"repeat-{repeat}.json.gz"
        b = read(path)
        try:
            hashes = b["code_sha256"]
            require(set(hashes) == CODE and all(len(v) == 64 and int(v, 16) >= 0 for v in hashes.values()),
                    "missing source checksums")
            if not code:
                code.update(hashes)
            require(code == hashes, "client or gateway code changed between rounds")
            span = check_round(b, repeat, flags, ports, salts)
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if repeat:
            elapsed += span
            rows.extend(b["requests"])

    timings = []
    met = {kind: 0 for kind in SLO}
    for r in rows:
        events = r["token_events"]
        tpot = (events[-1][0] - events[0][0]) / (r["output_tokens"] - 1)
        kind = r["kind"]
        timings.append((kind, True, r["ttft_ms"], r["e2e_ms"], tpot))
        met[kind] += (r["ttft_ms"] if kind == "short" else r["e2e_ms"]) <= SLO[kind]
    result = calculate(timings, elapsed)
    result.update(met=met, completion_rps=len(rows) / elapsed, short_pct=100 * met["short"] / (2 * COUNTS["short"]),
                  ttft_p95_ms=p95([r["ttft_ms"] for r in rows]),
                  queue_p95_ms=p95([r["server_metrics"]["queue_time_ms"] for r in rows if r["kind"] == "short"]))
    return result


COLUMNS = [
    ("短达标率 %", "short_pct", 2), ("短 TTFT", "short_ttft_p95_ms", 1),
    ("短 Decode 排队", "queue_p95_ms", 1), ("全体 TTFT", "ttft_p95_ms", 1),
    ("全体 TPOT", "request_tpot_p95_ms", 3), ("全体 E2E", "e2e_p95_ms", 1),
    ("长输入 E2E", "long_input_e2e_p95_ms", 1), ("长输出 E2E", "long_output_e2e_p95_ms", 1),
    ("完成 req/s", "completion_rps", 3), ("达标 req/s", "goodput_rps", 3),
]


def line(label, values):
    cells = [label]
    for kind in ("short", "long_input", "long_output"):
        count = sum(row["met"][kind] for row in values)
        cells.append(f"{count}/{2 * len(values) * COUNTS[kind]}")
    for _, key, places in COLUMNS:
        samples = [row[key] for row in values]
        text = f"{stats.mean(samples):.{places}f}"
        if len(samples) > 1:
            text += f" ± {stats.stdev(samples):.{places}f}"
        cells.append(text)
    return "| " + " | ".join(cells) + " |"


def report(root, stages, loads):
    require(len(set(stages)) == len(stages), "duplicate stage")
    salts, code = set(), {}
    results = {s: [load_metrics(root / f"stage-{s}-load-{i}", s, salts, code)
                   for i in range(1, loads + 1)] for s in stages}
    header = ["阶段", "短达标", "长输入达标", "长输出达标", *(name for name, _, _ in COLUMNS)]
    headings = ["| " + " | ".join(header) + " |", "| --- |" + " ---: |" * (len(header) - 1)]
    lines = ["# MXFP4 · 8 req/s · ShareGPT V3",
             "", f"每阶段独立加载 {loads} 次。每次先预热一轮，再合并两轮正式回放，各轮 300 条。",
             "达标数累加。延迟均为 P95（ms），吞吐含每轮尾部排空时间。多次加载时报告均值 ± 样本标准差。",
             "", "## 阶段汇总", "", *headings]
    lines.extend(line(str(s), values) for s, values in results.items())
    lines.extend(["", "## 各次加载", "", *headings])
    for s, values in results.items():
        lines.extend(line(f"{s} / 第 {i} 次", [v]) for i, v in enumerate(values, 1))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--stages", type=int, nargs="+", choices=range(1, 9), default=[1, 2, 3, 4, 5])
    parser.add_argument("--loads", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    try:
        print(report(args.run_dir, args.stages, args.loads))
    except (ValueError, KeyError, TypeError, IndexError, OSError, EOFError) as exc:
        parser.error(str(exc))
