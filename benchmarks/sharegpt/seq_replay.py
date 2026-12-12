"""Run one frozen 300-request block against an already-started four-worker fleet."""
import argparse
import asyncio
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
import secrets
import sys

import aiohttp

from seq_trace import PROTOCOL, TRACE_SHA

PROJECT = Path(__file__).resolve().parents[2]
HELPERS = Path(__file__).resolve().parent
MODEL = "deepseek-v4-flash-mxfp4"
SCHEDULE_8_SHA = "410e60b4518de32247f6bd1ab4fc506cf6ef67a05c2a3542bce101947fddba5c"


def replay_schedule(bank, rate):
    """Scale only the planned arrivals of the checksum-verified 6 req/s trace."""
    rows = bank["rows"]
    if bank["protocol"] != PROTOCOL or len(rows) != 300 or bank["rate"] != 6:
        raise RuntimeError("Unexpected workload protocol, size or rate")
    if rate not in (6, 8):
        raise ValueError("Expected 6 or 8 requests per second")
    if rate == 8:
        rows = [dict(row, offset_s=row["offset_s"] * 0.75) for row in rows]
    offsets = json.dumps([r["offset_s"] for r in rows], separators=(",", ":"), allow_nan=False)
    schedule = sha256(offsets.encode()).hexdigest()
    if rate == 8 and schedule != SCHEDULE_8_SHA:
        raise ValueError(f"Unexpected 8 req/s schedule SHA-256: {schedule}")
    return rows, schedule


async def extra_metrics(http, ports):
    names = ("vllm:prefix_cache_", "vllm:external_prefix_cache_", "vllm:lmcache_mp_")
    async def read(port):
        async with http.get(f"http://127.0.0.1:{port}/metrics", timeout=10) as reply:
            reply.raise_for_status()
            raw = await reply.text()
        values = {}
        for line in raw.splitlines():
            if not line.startswith(names):
                continue
            key, value = line.rsplit(None, 1)
            name = key.partition("{")[0]
            if name.endswith(("_count", "_sum", "_total")):
                val = float(value)
                if math.isfinite(val):
                    values[name] = values.get(name, 0) + val
        return str(port), values
    return dict(await asyncio.gather(*(read(p) for p in ports)))


def record_session_routes(requests, inputs):
    def common_count(a, b):
        return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    sessions, preceding = {}, []
    for r, src in zip(requests, inputs, strict=True):
        r.update({k: src[k] for k in ("session", "turn", "trace_source", "source_turn", "source_kind")})
        r.update(session_previous_prefill=None, session_switched_prefill=False,
                 session_first_visit_on_peer=False, session_first_switch=False,
                 previous_turn_complete_at_send=None, prior_local_prompt_prefix_upper_bound=None)
        peer = r["route"].get("x-prefill-replica")
        if not peer or r["error"] or r["http"] != 200:
            continue
        if r["session"] is not None:
            history = sessions.setdefault(r["session"], [])
            prior = history[-1] if history else None
            if prior and len(history) == r["turn"] and prior["turn"] == r["turn"] - 1:
                previous_peer = prior["route"]["x-prefill-replica"]
                r["session_previous_prefill"] = previous_peer
                r["session_switched_prefill"] = previous_peer != peer
                r["session_first_visit_on_peer"] = all(h["route"]["x-prefill-replica"] != peer for h in history)
                r["session_first_switch"] = r["session_switched_prefill"] and not any(h["session_switched_prefill"] for h in history)
                r["previous_turn_complete_at_send"] = prior["done"] <= r["sent"]
                # Other sessions' independent prompts can in principle share
                # blocks. Include every preceding arrival on the same peer,
                # even if it had not completed, to conservatively bound reuse.
                r["prior_local_prompt_prefix_upper_bound"] = max(
                    (common_count(src["ids"], prev_ids) for prev_peer, prev_ids in preceding if prev_peer == peer),
                    default=0)
            history.append(r)
        preceding.append((peer, src["ids"]))


async def run(args):
    sys.path[:0] = [str(args.source_dir), str(args.project), str(args.probe_dir)]
    import replay_bench as bench
    from pd_gateway import running_gateway
    from probe import Stream, mark_body_sent
    archive = args.manifest.read_bytes()
    digest = sha256(archive).hexdigest()
    if digest != TRACE_SHA:
        raise ValueError(f"Unexpected frozen ShareGPT archive SHA-256: {digest}")
    bank = json.loads(gzip.decompress(archive))
    rate = getattr(args, "rate", 6)
    rows, schedule = replay_schedule(bank, rate)
    target = args.output / f"repeat-{args.repeat}.json.gz"
    if target.exists():
        raise FileExistsError(f"Receipt already exists: {target}")
    workers = tuple(args.base_port + i for i in (1, 2, 3, 4))
    policy, prefix, protect = bench.POLICIES[args.arm]
    decode_policy = getattr(args, "decode_routing_policy", None)
    if decode_policy is None:
        decode_policy = policy
    eta_budget = getattr(args, "eta_prefill_budget", 0)
    if eta_budget and not prefix:
        raise ValueError("ETA needs a prefix-aware replay arm")
    trace = aiohttp.TraceConfig()
    trace.on_request_headers_sent.append(mark_body_sent)
    capture = bench.make_capture(Stream)
    started = datetime.now(timezone.utc).isoformat()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), trust_env=False,
                                     timeout=aiohttp.ClientTimeout(total=200), trace_configs=[trace]) as http:
        for p in workers:
            info = await bench.get_json(http, f"http://127.0.0.1:{p}/v1/models")
            if args.model not in {m["id"] for m in info["data"]}:
                raise RuntimeError(f"Unexpected model on port {p}")
        async with running_gateway("pd", port=0, prefill_ports=workers[:2], decode_ports=workers[2:],
                                   aggregate_ports=(), model=args.model, routing_policy=policy,
                                   decode_routing_policy=decode_policy,
                                   prefill_prefix_aware=prefix, protect_short_prefill=protect,
                                   selective_lmcache=args.selective_lmcache,
                                   eta_prefill_budget=eta_budget) as url:
            health = await bench.get_json(http, url + "/health")
            cfg, before = await bench.drain(http, url, workers)
            if cfg["eta_prefill_budget"] != eta_budget:
                raise RuntimeError(f"Unexpected Prefill budget: {cfg}")
            if cfg["decode_route"] != decode_policy:
                raise RuntimeError(f"Unexpected Decode policy: {cfg}")
            if not health["healthy"] or cfg["selective_lmcache"] != args.selective_lmcache or (
                    cfg["routing_policy"], cfg["prefill_prefix_aware"],
                    cfg["protect_short_prefill"]) != (policy, prefix, protect):
                raise RuntimeError(f"Unexpected routing policy: {cfg}")
            salt = secrets.token_hex(16)
            extra_before = await extra_metrics(http, workers)
            epoch = perf_counter() + .2
            captured = await asyncio.gather(*(bench.submit(http, capture, url, args.model,
                args.arm, workers, r, epoch, salt) for r in rows))
            last = max(r["done"] for r in captured) - epoch
            final, after = await bench.drain(http, url, workers)
            deadline = perf_counter() + 16
            while any(after[str(p)].get(bench.TRANSFER[0], 0) <= before[str(p)].get(bench.TRANSFER[0], 0)
                      for p in workers[2:]) and perf_counter() < deadline:
                await asyncio.sleep(1)
                after = await bench.metrics(http, workers)
            extra_after = await extra_metrics(http, workers)
    for row in captured:
        if not row["error"] and row["route"].get("x-decode-policy") != decode_policy:
            row["error"] = "Missing or unexpected Decode policy on response"
    record_session_routes(captured, rows)
    lag = [(r["actual_offset_s"] - r["offset_s"]) * 1000 for r in captured if r["actual_offset_s"] is not None]
    counters = {p: {key: v.get(key, 0) - before[p].get(key, 0) for key in bench.TRANSFER} for p, v in after.items()}
    transfer_ok = all(counters[str(p)][bench.TRANSFER[0]] > 0 and
                      all(counters[str(p)][k] == 0 for k in bench.TRANSFER[1:]) for p in workers[2:])
    valid = len(lag) == len(rows) and min(lag) >= -5 and max(lag) <= 250
    source_paths = [Path(__file__), args.project/"pd_gateway.py", args.project/"prefix_index.py",
                    args.project/"prefill_eta.py",
                    args.probe_dir/"probe.py", args.source_dir/"replay_bench.py"]
    block = dict(protocol=PROTOCOL, model=args.model, arm=args.arm, policy=policy, repeat=args.repeat,
                 source_rate=bank["rate"], schedule_sha256=schedule,
                 seed=args.repeat, phase="warmup" if args.repeat == 0 else "measured", rate=rate, count=len(rows),
                 started_utc=started, epoch=epoch, manifest_sha256=digest, salt=salt, slo_ms=bank["slo_ms"],
                 lag_samples=len(lag), lag_max_ms=max(lag, default=None), valid_generator=valid,
                 end_to_drain_s=max(last, len(rows) / rate), gateway_config=cfg, drain=final,
                 metrics_before=before, metrics_after=after, kv_counters=counters, transfer_ok=transfer_ok,
                 extra_metrics_before=extra_before, extra_metrics_after=extra_after,
                 code_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in source_paths}, requests=captured)
    bench.save(target, block)
    good = sum(r["error"] is None and r["http"] == 200 for r in captured)
    print(json.dumps(dict(arm=args.arm, repeat=args.repeat, filename=str(target), success=good,
                          generator=valid, lag_max_ms=max(lag, default=None), transfer_ok=transfer_ok,
                          drained_s=block["end_to_drain_s"])), flush=True)
    if not (transfer_ok and valid and good == len(rows)):
        raise RuntimeError(f"Failed run integrity: {target}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--arm", choices=("rr", "li", "prefix", "combined"), required=True)
    p.add_argument("--rate", choices=(6, 8), type=int, default=6,
                   help="Replay the original schedule at 6 req/s or compress its arrival offsets for 8 req/s")
    p.add_argument("--decode-routing-policy", choices=("round_robin", "least_inflight"),
                   help="Override the Decode pool policy without changing Prefill (default: follow --arm)")
    p.add_argument("--selective-lmcache", action="store_true")
    p.add_argument("--eta-prefill-budget", type=int, choices=(0, 512, 768, 1024, 2048), default=0,
                   help="Enable ETA routing with the matching Prefill budget (0 for the original router)")
    p.add_argument("--repeat", choices=(0, 1, 2), type=int, required=True)
    p.add_argument("--base-port", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--project", type=Path, default=PROJECT)
    p.add_argument("--probe-dir", type=Path, default=HELPERS)
    p.add_argument("--source-dir", type=Path, default=HELPERS)
    return p.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
