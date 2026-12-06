"""Capture paired streaming and teacher-forced receipts from a running vLLM service."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


MODEL = "deepseek-v4-flash-nvfp4"
HTTP = build_opener(ProxyHandler({}))
PROTOCOL = "hadamard-tp2-v1"
# The C4 indexer can retain 512 compressed positions. Below this length it
# can return every eligible position without scoring a genuine top-k subset.
INDEX_THRESHOLD = 4 * 513


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def post(base, path, body):
    request = Request(base.rstrip("/") + path, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json",
                               "X-Request-Id": "had-" + uuid4().hex})
    try:
        return HTTP.open(request, timeout=240)
    except HTTPError as exc:
        raise ValueError(f"{path} HTTP {exc.code}: {exc.read(1200).decode(errors='replace')}") from exc


def ledger():
    rows = [f"Entry {i:03}: the blue cabinet was checked and the spare parts were counted."
            for i in range(1, 173)]
    for number, code in ((12, "AMBER-3185"), (34, "VIOLET-7042"), (152, "JADE-6019")):
        rows[number - 1] = f"Entry {number:03}: the approval code is {code}."
    return "\n".join(rows)


def chat(base, model, question, expected, long_context):
    body = {"model": model, "messages": [{"role": "user", "content": question}],
            "temperature": 0, "seed": 0, "max_tokens": 64, "chat_template_kwargs": {"thinking": False},
            "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True,
            "cache_salt": uuid4().hex}
    text, tokens, prompt_ids, usage, finish, done = [], [], [], {}, None, False
    with post(base, "/v1/chat/completions", body) as response:
        require(response.headers.get_content_type() == "text/event-stream", "Expected SSE response")
        routes = {name: response.headers.get(name) for name in ("x-prefill-replica", "x-decode-replica")}
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            require("error" not in event and event.get("model") == model, f"Unexpected event: {event}")
            if event.get("prompt_token_ids"):
                prompt_ids = event["prompt_token_ids"]
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                text.append(choice["delta"].get("content") or "")
                tokens.extend(choice.get("token_ids") or [])
                finish = choice.get("finish_reason") or finish
    require(done and finish in ("stop", "length"), "Incomplete stream")
    require(tokens and len(tokens) == usage.get("completion_tokens"), "Generated token count mismatch")
    require(prompt_ids and len(prompt_ids) == usage.get("prompt_tokens"), "Prompt token count mismatch")
    if long_context:
        require(len(prompt_ids) >= INDEX_THRESHOLD, "Retrieval prompt is below sparse selection threshold")
    answer = "".join(text)
    correct = bool(re.fullmatch(expected, answer.strip().strip("`* \"'"), re.I))
    return {"prompt_sha256": digest(question), "prompt_tokens_sha256": digest(prompt_ids),
            "output_ids": tokens, "answer": answer, "correct": correct, "finish": finish,
            "usage": usage, "routes": routes}


def score(base, model, prompt, tail):
    # Teacher forcing keeps token i's context identical even if greedy decoding
    # would have chosen a different token at some earlier position.
    body = {"model": model, "prompt": prompt, "temperature": 0, "seed": 0, "max_tokens": 1,
            "stream": False, "return_token_ids": True, "prompt_logprobs": 1, "cache_salt": uuid4().hex}
    with post(base, "/v1/completions", body) as response:
        result = json.load(response)
    require(result.get("model") == model, "Unexpected model in completion")
    choice = result["choices"][0]
    ids, rows = choice["prompt_token_ids"], choice["prompt_logprobs"]
    require(len(ids) == len(rows) == result["usage"]["prompt_tokens"], "Missing prompt scores")
    start = max(1, len(ids) - tail)
    if len(prompt) > 2000:
        require(start >= INDEX_THRESHOLD, "Scored suffix is below the sparse selection threshold")
    scores = []
    for i in range(start, len(ids)):
        candidates = rows[i]
        true_score = candidates[str(ids[i])]["logprob"]
        require(math.isfinite(true_score), f"Non-finite score at {i}")
        best = max(candidates, key=lambda token: candidates[token]["logprob"])
        scores.append({"i": i, "target": ids[i], "logp": true_score, "top1": int(best)})
    require(scores, "Empty score window")
    return {"prompt_sha256": digest(prompt), "prompt_tokens_sha256": digest(ids),
            "prompt_tokens": len(ids), "scores": scores}


def capture(args):
    book = ledger()
    cases = {
        "add": ("What is 8 + 7? Reply with just the number.", r"15[.]?"),
        "copy": ("Repeat exactly this word: COBALT", r"COBALT[.!]?"),
        "retrieval": (book + "\nWhat approval code appears in Entry 034? Reply with just the code.",
                      r"(?:the approval code is\s+)?VIOLET[-\s]7042[.]?"),
    }
    report = {"protocol": PROTOCOL, "model": args.model, "chat": {}, "teacher_forced": {}}
    for name, (question, expected) in cases.items():
        row = chat(args.base_url, args.model, question, expected, name == "retrieval")
        report["chat"][name] = row
        print(f"{name}: {row['answer']!r}, {row['usage']['prompt_tokens']} input tokens", flush=True)
    fixed = {
        "short": ("Robust comparisons replay identical inputs in the same order. "
                  "The reader checked the notebook, unlocked the cabinet and counted the spare parts. "
                  "On the final page the auditor recorded seventeen green bolts and seven blue clips. "
                  "The result was written down before the next item was examined.", 96),
        "long_suffix": (book + "\nAudit summary: the approval code in Entry 034 is VIOLET-7042. "
                        "Entry 012 contains AMBER-3185. The code in Entry 152 is JADE-6019.", 32),
    }
    for name, (prompt, tail) in fixed.items():
        report["teacher_forced"][name] = score(args.score_base_url or args.base_url, args.model, prompt, tail)
    report["correct"] = all(row["correct"] for row in report["chat"].values())
    return report


def compare(args):
    base, exp = (json.loads(p.read_text(encoding="utf-8")) for p in (args.baseline, args.candidate))
    require(base["protocol"] == exp["protocol"] == PROTOCOL, "Harness protocol mismatch")
    out = {"protocol": PROTOCOL, "chat": {}, "teacher_forced": {}}
    for group in ("chat", "teacher_forced"):
        require(base[group].keys() == exp[group].keys(), "Receipt case mismatch")
        for name, a in base[group].items():
            b = exp[group][name]
            require(a["prompt_sha256"] == b["prompt_sha256"] and
                    a["prompt_tokens_sha256"] == b["prompt_tokens_sha256"], "Inputs differ")
            if group == "chat":
                x, y = a["output_ids"], b["output_ids"]
                common = next((i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), min(len(x), len(y)))
                out[group][name] = {"correct": [a["correct"], b["correct"]], "token_ids_equal": x == y,
                                    "common_prefix_tokens": common, "output_lengths": [len(x), len(y)]}
            else:
                pairs = list(zip(a["scores"], b["scores"], strict=True))
                require(pairs and all(x["i"] == y["i"] and x["target"] == y["target"] for x, y in pairs),
                        "Scored token identities differ")
                delta = [y["logp"] - x["logp"] for x, y in pairs]
                out[group][name] = {"tokens": len(pairs), "mean_abs_delta_logp": fmean(map(abs, delta)),
                                    "max_abs_delta_logp": max(map(abs, delta)), "mean_nll_delta": -fmean(delta),
                                    "top1_agreement": fmean(x["top1"] == y["top1"] for x, y in pairs)}
    out["correct"] = base["correct"] and exp["correct"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--base-url", required=True, help="OpenAI server root URL without /v1")
    cap.add_argument("--score-base-url", help="Optional direct prefill worker for prompt logprobs")
    cap.add_argument("--model", default=MODEL)
    cmp = sub.add_parser("compare")
    cmp.add_argument("baseline", type=Path)
    cmp.add_argument("candidate", type=Path)
    for cmd in (cap, cmp):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = capture(args) if args.action == "capture" else compare(args)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result if args.action == "compare" else {"correct": result["correct"]}, ensure_ascii=False))
    if not result["correct"]:
        raise SystemExit("One or more expected answers were incorrect; see the receipt")


if __name__ == "__main__":
    main()
