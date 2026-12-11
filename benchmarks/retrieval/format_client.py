"""Serial, streaming long-document exact-match benchmark for an OpenAI-style vLLM endpoint."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


HOLDOUT_SHA = "8f9a60e1f2c9183f7d0257e8927a5e99b9af7e718400ff9cd598fed5a9335294"
ANCHOR_SHA = "73377af0464ae6e348b470f07c808600ceabad3e546376cf352864855da2398d"
PROTOCOL = "paired-format-longqa-v1"
HTTP = build_opener(ProxyHandler({}))


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f"Unexpected frozen dataset at {path}")
    return json.loads(data)["cases"]


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(encode(value) + b"\n")
    tmp.replace(path)


def append(path, value):
    with path.open("ab") as f:
        f.write(encode(value) + b"\n")
        f.flush()
        os.fsync(f.fileno())


def read_journal(path):
    if not path.exists():
        return []
    records = []
    with path.open("r+b") as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                return records
            if not line.endswith(b"\n"):
                # Only a final interrupted append may be discarded on resume.
                f.truncate(start)
                return records
            records.append(json.loads(line))


@contextmanager
def output_lock(path):
    import fcntl

    with (path / "client.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def fetch(base, model, arm, row, order, attempt):
    rid = "paired-" + uuid4().hex
    salt = uuid4().hex
    body = {"model": model, "messages": [{"role": "user", "content": row["prompt"]}],
            "temperature": 0, "seed": 0, "max_tokens": 32, "chat_template_kwargs": {"thinking": False},
            "return_token_ids": True, "stream": True, "stream_options": {"include_usage": True},
            "cache_salt": salt}
    request = Request(base + "/v1/chat/completions", data=encode(body),
                      headers={"Content-Type": "application/json", "X-Request-Id": rid})
    pieces, tokens, events = [], [], []
    prompts = usage = finish = first_visible_ns = end_ns = None
    start_wall_ns = time.time_ns()
    start_ns = time.perf_counter_ns()
    with HTTP.open(request, timeout=180) as response:
        require(response.headers.get_content_type() == "text/event-stream", "Expected an SSE stream")
        route = {k.lower(): v for k, v in response.headers.items() if k.lower().startswith("x-")}
        for line in response:
            arrival_ns = time.perf_counter_ns()
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                end_ns = arrival_ns
                break
            event = json.loads(value)
            require("error" not in event and event.get("model") == model, f"Invalid SSE event: {event.get('error')}")
            prompts = event.get("prompt_token_ids") or prompts
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                require(choice.get("index", 0) == 0, "Unexpected additional choice")
                content = choice["delta"].get("content") or ""
                pieces.append(content)
                if content.strip() and first_visible_ns is None:
                    first_visible_ns = arrival_ns
                ids = choice.get("token_ids") or []
                if ids:
                    tokens.extend(ids)
                    events.append([arrival_ns - start_ns, len(ids)])
                finish = choice.get("finish_reason") or finish
    require(end_ns is not None and finish in ("stop", "length"), "Incomplete stream")
    require(tokens and usage and len(tokens) == usage.get("completion_tokens"), "Output token receipt mismatch")
    require(prompts and len(prompts) == usage.get("prompt_tokens") and len(prompts) >= 2052
            and abs(len(prompts) - row["target_length"]) <= 150, "Input token receipt mismatch")
    text = "".join(pieces).strip()
    return {"arm": arm, "case": row["id"], "order": order, "target_length": row["target_length"],
            "depth": row["depth"], "input_sha256": row["input_sha256"], "prompt_tokens_sha256": digest(encode(prompts)),
            "prompt_tokens": len(prompts), "output_tokens": len(tokens), "output_ids": tokens,
            "correct": text == row["answer"], "expected": row["answer"], "response": text,
            "finish": finish, "usage": usage, "route": route, "attempt": attempt, "request_id": rid, "cache_salt": salt,
            "start_wall_ns": start_wall_ns, "token_events_ns": events, "ttft_ms": events[0][0] / 1e6,
            "visible_ttft_ms": None if first_visible_ns is None else (first_visible_ns - start_ns) / 1e6,
            "tpot_ms": (events[-1][0] - events[0][0]) / (1e6 * (len(tokens) - 1)) if len(tokens) > 1 else None,
            "e2e_ms": (end_ns - start_ns) / 1e6}


def capture(args):
    root = args.output
    cases = frozen(args.manifest, HOLDOUT_SHA)
    anchors = frozen(args.anchors, ANCHOR_SHA)
    warmups = [next(r for r in anchors if r["target_length"] == size and r["depth"] == 50)
               for size in (2500, 3000, 3800)]
    require(len(cases) == 540 and [r["order"] for r in cases] == list(range(540)), "Invalid order")
    require(Counter((r["target_length"], r["depth"]) for r in cases)
            == {(s, d): 60 for s in (2500, 3000, 3800) for d in (10, 50, 90)}, "Invalid strata")
    cases = cases[:args.limit]
    base = args.base_url.rstrip("/")
    meta = dict(protocol=PROTOCOL, arm=args.arm, model=args.model, manifest_sha256=HOLDOUT_SHA,
                anchor_sha256=ANCHOR_SHA, selected_cases=len(cases), concurrency=1,
                temperature=0, seed=0, thinking=False, max_tokens=32, warmup_cases=[r["id"] for r in warmups],
                base_url=base, client_sha256=digest(Path(__file__).read_bytes()))
    with HTTP.open(base + "/v1/models", timeout=15) as response:
        require(args.model in {m["id"] for m in json.load(response)["data"]}, "Expected model alias missing")
    root.mkdir(parents=True, exist_ok=args.resume)
    with output_lock(root):
        metadata = root / "metadata.json"
        if metadata.exists():
            require(args.resume and json.loads(metadata.read_bytes()) == meta, "Run metadata changed")
        else:
            require(not any(p.name != "client.lock" for p in root.iterdir()), "Expected fresh output")
            write_json(metadata, meta)
        rows = read_journal(root / "rows.jsonl")
        require([r["case"] for r in rows] == [r["id"] for r in cases[:len(rows)]], "Unexpected receipt order")
        if (root / "complete.json").exists():
            require(len(rows) == len(cases), "Incomplete receipt file")
            return
        segments = read_journal(root / "segments.jsonl")
        resumed = bool(segments)
        append(root / "segments.jsonl", dict(resume_at=len(rows), start_wall_ns=time.time_ns()))
        errors = root / "errors.jsonl"
        previous = Counter(e["case"] for e in read_journal(errors) if e["phase"] == "measured")

        def one(row, order, phase):
            start_attempt = previous[row["id"]] + 1 if phase == "measured" else 1
            for offset in range(args.retries + 1):
                attempt = start_attempt + offset
                try:
                    return fetch(base, args.model, args.arm, row, order, attempt)
                except Exception as exc:
                    detail = exc.read(1200).decode(errors="replace") if isinstance(exc, HTTPError) else repr(exc)
                    append(errors, dict(arm=args.arm, case=row["id"], phase=phase, attempt=attempt,
                                        error=detail, time_ns=time.time_ns()))
                    if offset == args.retries:
                        raise
                    time.sleep(1)

        for i, row in enumerate(warmups):
            append(root / "warmup.jsonl", one(row, i, "warmup"))
        begin = time.perf_counter()
        for i in range(len(rows), len(cases)):
            row = one(cases[i], i, "measured")
            append(root / "rows.jsonl", row)
            rows.append(row)
            if len(rows) % 30 == 0 or len(rows) == len(cases):
                print(f"{args.arm} {len(rows)}/{len(cases)}, exact={sum(r['correct'] for r in rows)}", flush=True)
        wall = time.perf_counter() - begin
        complete = dict(arm=args.arm, requests=len(rows), correct=sum(r["correct"] for r in rows),
                        sum_e2e_s=sum(r["e2e_ms"] for r in rows)/1000,
                        total_prompt_tokens=sum(r["prompt_tokens"] for r in rows),
                        total_output_tokens=sum(r["output_tokens"] for r in rows),
                        measurement_wall_s=None if resumed else wall, resumed=resumed,
                        attempt_errors=sum(e["phase"] == "measured" for e in read_journal(errors)))
        write_json(root / "complete.json", complete)
        print(json.dumps(complete), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=540)
    parser.add_argument("--retries", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 540:
        parser.error("--limit must be 1 through 540")
    capture(args)
