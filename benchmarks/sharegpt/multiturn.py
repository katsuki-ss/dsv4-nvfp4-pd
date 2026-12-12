"""Rebuild the paired ShareGPT B/C/D traces or replay one round on an idle 2P+2D fleet."""
import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

from seq_trace import PROTOCOL, TRACE_SHA, compact, kind, read_source

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SEED = 20261212
LONG_SHA = "2fa78c2d137cf98ac1c65ffa79c9bacc009927575f4c398a19ea1bfda22b90aa"
ARCHIVES = {
    "B": "21c2c699a0b849b441d64152ff0119086215976748d78696c1a469d99965d433",
    "C": LONG_SHA,
    "D": LONG_SHA,
}


def select_sources(corpus, original, tokenizer):
    from from_sharegpt import token_ids

    used, roots, first_blocks = set(), set(), set()
    for row in original["rows"]:
        conversation = corpus[row["source_row"]]
        if conversation["id"] != row["source_id"] or token_ids(tokenizer, conversation, row) != row["ids"]:
            raise ValueError(f"Cannot reconstruct trace A at request {row['index']}")
        used.add(row["source_row"])

    candidates = list(range(len(corpus)))
    random.Random(SEED).shuffle(candidates)
    sessions, contexts = [], []
    for i in candidates:
        if i in used:
            continue
        conversation = corpus[i]
        messages = conversation["conversations"]
        key = conversation["id"].split("_")[0]
        if len(messages) < 20 or key in roots:
            continue
        if any(m.get("from") != ("gpt" if j % 2 else "human") or
               not isinstance(m.get("value"), str) or not m["value"].strip()
               for j, m in enumerate(messages[:20])):
            continue
        terminal = token_ids(tokenizer, conversation, dict(trace_source="multi", source_turn=9))
        if not 1152 <= len(terminal) <= 1919 or tuple(terminal[:256]) in first_blocks:
            continue
        history = [token_ids(tokenizer, conversation, dict(trace_source="multi", source_turn=t))
                   for t in range(9)] + [terminal]
        if not all(y[:len(x)] == x for x, y in zip(history, history[1:])):
            continue
        sessions.append((i, history))
        first_blocks.add(tuple(terminal[:256]))
        roots.add(key)
        used.add(i)
        if len(sessions) == 30:
            break

    # One unrelated passage per session. Its first 255 tokens follow the BOS token.
    for i in candidates:
        if i in used:
            continue
        conversation = corpus[i]
        key = conversation["id"].split("_")[0]
        messages = conversation["conversations"]
        if not messages or key in roots or messages[0].get("from") != "human":
            continue
        text = messages[0].get("value")
        if not isinstance(text, str) or len(text) < 2048:
            continue
        context = tokenizer.encode(text, add_special_tokens=False).ids
        if len(context) < 2048 or tuple(context[:255]) in first_blocks:
            continue
        contexts.append((i, context[:2048]))
        first_blocks.add(tuple(context[:255]))
        roots.add(key)
        if len(contexts) == 30:
            break
    if len(sessions) != 30 or len(contexts) != 30:
        raise ValueError("Expected 30 ten-turn conversations and 30 distinct passages")
    return sessions, contexts


def build_trace(original, corpus, sessions, contexts, *, long_prefix):
    rows = []
    for index, ref in enumerate(original["rows"]):
        wave, slot = divmod(index, 150)
        turn, offset = divmod(slot, 15)
        sid = wave * 15 + offset
        source, history = sessions[sid]
        passage, context = contexts[sid]
        prompt = history[turn]
        if long_prefix:
            prompt = prompt[:1] + context + prompt[1:]
        row = dict(index=index, ids=prompt, output=ref["output"], offset_s=ref["offset_s"],
                   prompt_hash=sha256(compact(prompt)).hexdigest(), source_row=source,
                   source_id=corpus[source]["id"], source_turn=turn, turn=turn, session=str(sid),
                   context_source_row=passage if long_prefix else None,
                   trace_source="multi", source_kind="multi")
        row["kind"] = kind(row)
        rows.append(row)
    return dict(protocol=PROTOCOL, rows=rows, rate=original["rate"], slo_ms=original["slo_ms"],
                source_sha256=original["source_sha256"], original_sha256=TRACE_SHA,
                sessions=30, turns=10, active_sessions=15, recurrent_turns=270,
                context_extra=2048 if long_prefix else 0, counts=dict(Counter(r["kind"] for r in rows)),
                session_history="Frozen ShareGPT history. Generated outputs are not appended.",
                input_tokens=sum(len(r["ids"]) for r in rows), output_budget=sum(r["output"] for r in rows))


def freeze(args):
    original = read_source(args.original, TRACE_SHA)
    from from_sharegpt import TOKENIZER_SHA, verify_file
    from tokenizers import Tokenizer

    verify_file(args.corpus, original["source_sha256"])
    verify_file(args.tokenizer, TOKENIZER_SHA)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    with args.corpus.open(encoding="utf-8") as stream:
        corpus = json.load(stream)
    sessions, contexts = select_sources(corpus, original, tokenizer)
    archives = {}
    for key in "BC":
        bank = build_trace(original, corpus, sessions, contexts, long_prefix=key == "C")
        data = bytearray(gzip.compress(compact(bank), compresslevel=6, mtime=0))
        data[9] = 3  # Historical Unix gzip header, as in from_sharegpt.py.
        if sha256(data).hexdigest() != ARCHIVES[key]:
            raise ValueError(f"Generated {key} differs from the measured workload")
        archives[key] = data
    archives["D"] = archives["C"]
    args.output.mkdir(parents=True, exist_ok=True)
    for key, data in archives.items():
        path = args.output / f"{key}.json.gz"
        if path.exists():
            verify_file(path, ARCHIVES[key])
        else:
            with path.open("xb") as stream:
                stream.write(data)
        print(f"{key}  {ARCHIVES[key]}  {path}")


def prefill_index(row):
    return (int(row["session"]) + row["turn"]) % 2


@contextmanager
def alternate_prefill(rows):
    """Force turn-by-turn switches only inside this replay's temporary gateway."""
    import pd_gateway as gateway

    selected = ContextVar("target_prefill")
    handle = gateway.Gateway.handle
    reserve = gateway.PrefillPool.reserve_prefill

    async def handle_by_turn(self, request):
        index = int(request.headers["X-Request-Id"].rsplit("-", 1)[1])
        token = selected.set(prefill_index(rows[index]))
        try:
            return await handle(self, request)
        finally:
            selected.reset(token)

    def restrict_prefill(self, input_tokens, blocks, exclude=None):
        if exclude is not None or len(self.peers) != 2:
            raise RuntimeError("D needs two Prefill replicas with short-request protection disabled")
        return reserve(self, input_tokens, blocks, exclude=self.peers[1 - selected.get()])

    with patch.object(gateway.Gateway, "handle", handle_by_turn), \
            patch.object(gateway.PrefillPool, "reserve_prefill", restrict_prefill):
        yield


async def replay(args):
    path = args.manifest_dir / f"{args.workload}.json.gz"
    expected = ARCHIVES[args.workload]
    bank = read_source(path, expected)
    sys.path.insert(0, str(PROJECT))
    import aiohttp
    import seq_replay
    from replay_bench import get_json

    async with aiohttp.ClientSession(trust_env=False) as http:
        status = await get_json(http, f"http://127.0.0.1:{args.base_port}/status")
    if status["mode"] != "pd" or status["selective_lmcache"] != args.selective_lmcache:
        raise ValueError("Check gateway mode and --selective-lmcache on both launch and replay")
    out = args.output / args.workload / f"r{args.repeat}"
    run = argparse.Namespace(model=seq_replay.MODEL, project=PROJECT, probe_dir=HERE, source_dir=HERE,
                             repeat=args.repeat, base_port=args.base_port, arm="prefix",
                             selective_lmcache=args.selective_lmcache, manifest=path, output=out)
    forced = args.workload == "D"
    routing = alternate_prefill(bank["rows"]) if forced else nullcontext()
    # seq_replay normally checks the hash for A. Bind the published B/C/D hash for this round.
    with patch.object(seq_replay, "TRACE_SHA", expected), routing:
        await seq_replay.run(run)
    receipt = json.loads(gzip.decompress((out / f"repeat-{args.repeat}.json.gz").read_bytes()))
    rows = receipt["requests"]
    switched = sum(r["session_switched_prefill"] for r in rows)
    if forced:
        for row, ref in zip(rows, bank["rows"], strict=True):
            port = args.base_port + 1 + prefill_index(ref)
            if int(row["route"]["x-prefill-replica"]) != port or row["session_switched_prefill"] != (ref["turn"] > 0):
                raise RuntimeError(f"D routing mismatch at request {ref['index']}")
        if switched != 270:
            raise RuntimeError(f"Expected 270 Prefill switches, got {switched}")
    met = sum(r["ttft_ms" if r["kind"] == "short" else "e2e_ms"] <= bank["slo_ms"][r["kind"]] for r in rows)
    print(json.dumps(dict(workload=args.workload, repeat=args.repeat, switched=switched, slo_met=met,
                          goodput_rps=met / receipt["end_to_drain_s"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("freeze", help="Reconstruct B/C/D without a GPU")
    setup.add_argument("--corpus", type=Path, required=True)
    setup.add_argument("--original", type=Path, required=True, help="Verified 300-request A manifest")
    setup.add_argument("--tokenizer", type=Path, required=True)
    setup.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("replay", help="Run one 300-request round")
    run.add_argument("--workload", choices=tuple(ARCHIVES), required=True)
    run.add_argument("--manifest-dir", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--base-port", type=int, required=True)
    run.add_argument("--repeat", type=int, choices=(0, 1, 2), required=True, help="0 warms up, 1 and 2 measure")
    run.add_argument("--selective-lmcache", action="store_true")
    options = parser.parse_args()
    if options.command == "freeze":
        freeze(options)
    else:
        asyncio.run(replay(options))
