"""Freeze one trace using archived ShareGPT conversations and independent requests."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

SINGLE_SHA = "f1687079ee805e2166e7a2ef380ec57de4962c29b11fcefd4a27a884221945a2"
SESSION_SHA = "932d92f544f00ed6ddfec6166323ad962db068f2a57a4ddca53e9ed09dbee46b"
TRACE_SHA = "dbbe6d5aba2fa23afc5958d1f8367604e3a4734ddb306e7cfb156c6177ef56d3"
RATE = 6
PROTOCOL = "dsv4-sequential-mixed-v1"


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def read_source(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected frozen source: {path}")
    return json.loads(gzip.decompress(data))


def kind(row):
    if len(row["ids"]) >= 1024:
        return "long_input"
    return "long_output" if row["output"] >= 64 else "short"


def main(args):
    single = read_source(args.single_manifest, SINGLE_SHA)
    multi = read_source(args.session_manifest, SESSION_SHA)
    if single["source_sha256"] != multi["source_sha256"]:
        raise ValueError("ShareGPT source versions differ")
    holdout = []
    for seed in multi["seeds"]:
        for r in multi["blocks"][str(seed)]:
            sess = None if r["session"] is None else f"{seed}/{r['session']}"
            holdout.append({**r, "session": sess, "trace_source": "holdout", "source_seed": seed,
                            "source_index": r["index"]})
    groups = defaultdict(list)
    for r in holdout:
        if r["session"] is not None:
            groups[r["session"]].append(r)
    if len(groups) != 20 or len(holdout) != 160:
        raise ValueError("Expected original 20-session holdout")
    reused = []
    for history in groups.values():
        if [r["turn"] for r in history] != [0, 1, 2, 3]:
            raise ValueError("Invalid conversation turn order")
        for a, b in zip(history, history[1:]):
            common = next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y),
                          min(len(a["ids"]), len(b["ids"])))
            if common < 256:
                raise ValueError(f"Less than one full 256-token cached block shared at {b['session']}")
            reused.append(common)
    # Keep the old jittered 6 req/s arrival times and a deterministic, stratified
    # independent subset. Source-row deduplication also excludes later session turns.
    original = []
    arrivals = []
    for block, seed in enumerate(single["seeds"][:2]):
        for r in single["blocks"][str(seed)]:
            arrivals.append(block * 25.0 + r["offset_s"] * single["nominal_rate"] / RATE)
            original.append({**r, "session": None, "turn": None, "source_turn": None,
                             "trace_source": "single", "source_seed": seed, "source_index": r["index"]})
    remaining = {"short": 80, "long_input": 30, "long_output": 30}
    seen = {r["source_row"] for r in holdout}
    independent = []
    for r in original:
        k = kind(r)
        if remaining[k] and r["source_row"] not in seen:
            independent.append(r)
            seen.add(r["source_row"])
            remaining[k] -= 1
    if any(remaining.values()) or len(arrivals) != 300:
        raise ValueError("Insufficient distinct independent prompts or invalid arrival count")
    rows = []
    for i, at in enumerate(arrivals):
        # Evenly interleave the two ordered traces without changing session order.
        h = (i * len(holdout)) // len(arrivals)
        if ((i + 1) * len(holdout)) // len(arrivals) > h:
            r = holdout[h]
        else:
            r = independent[i - h]
        if len(r["ids"]) + r["output"] > 4096 or sha256(compact(r["ids"])).hexdigest() != r["prompt_hash"]:
            raise ValueError(f"Context or hash mismatch at request {i}")
        rows.append({**r, "index": i, "offset_s": at, "source_kind": r["kind"], "kind": kind(r)})
    if len({r["prompt_hash"] for r in rows}) != 300 or arrivals != sorted(arrivals):
        raise ValueError("Duplicated prompts or nonmonotonic arrivals")
    manifest = dict(protocol=PROTOCOL, rows=rows, rate=RATE, slo_ms=single["slo_ms"],
                    source_sha256=single["source_sha256"], single_manifest_sha256=SINGLE_SHA,
                    session_manifest_sha256=SESSION_SHA, counts=dict(Counter(r["kind"] for r in rows)),
                    sessions=len(groups), recurrent_turns=len(reused),
                    common_prefix_tokens_range=[min(reused), max(reused)],
                    input_tokens=sum(len(r["ids"]) for r in rows), output_budget=sum(r["output"] for r in rows),
                    arrivals="300 fixed offsets from 2 original 150-request ShareGPT blocks at 6 req/s",
                    session_history="Fixed recorded user/assistant histories; generated text is not fed into later turns")
    data = bytearray(gzip.compress(compact(manifest), compresslevel=6, mtime=0))
    data[9] = 3  # Match the Unix OS header of the historical .gz across Python versions.
    if sha256(data).hexdigest() != TRACE_SHA:
        raise ValueError("Generated archive differs from the recorded trace")
    if args.output.exists():
        if sha256(args.output.read_bytes()).hexdigest() != TRACE_SHA:
            raise ValueError(f"Existing manifest differs: {args.output}")
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("xb") as f:
            f.write(data)
    print(json.dumps({k: v for k, v in manifest.items() if k != "rows"}))
    print(sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-manifest", type=Path, required=True)
    parser.add_argument("--session-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
