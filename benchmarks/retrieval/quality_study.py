"""Shared generator, HTTP/SSE gateway client and exact-match scoring for synthetic registers."""
import hashlib
import json
import random
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

MODEL = "deepseek-v4-flash-nvfp4"
THRESHOLD = 4 * 513
HTTP = build_opener(ProxyHandler({}))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_bytes(encode(value) + b"\n")
    tmp.replace(path)


def retrieval_case(tok, target, depth, trial):
    rng = random.Random(target * 10000 + depth * 10 + trial)
    names = ("CEDAR", "MAPLE", "ASPEN", "BIRCH", "PINE", "ALDER", "ELM", "OAK")
    codes = rng.sample(range(100_000_000, 999_999_999), 320)
    keys = [(f"{rng.choice(names)}-{rng.randrange(100, 1000)}", rng.randrange(1, 10)) for _ in codes]
    find_key, find_ver = keys[0]
    answer = str(codes[0])

    def render(n):
        rows = list(zip(keys[1:n + 1], codes[1:n + 1]))
        # Ensure exactly one target and multiple near matches, even near the ends.
        for i, ((key, ver), code) in enumerate(rows):
            if key == find_key and ver == find_ver:
                rows[i] = ((find_key, find_ver % 9 + 1), code)
        dest = round((n - 1) * depth / 100)
        for step in (3, 11, 19):
            i = (dest + step) % n
            rows[i] = ((find_key, (find_ver + step) % 9 + 1), rows[i][1])
        for step in (7, 17):
            i = (dest - step) % n
            rows[i] = ((find_key + "A", find_ver), rows[i][1])
        rows[dest] = ((find_key, find_ver), codes[0])
        records = [f"Asset {key} | revision {ver} | release code {code}" for (key, ver), code in rows]
        header = "Use the following release register to answer the question.\n"
        question = f"\nFor asset {find_key} at revision {find_ver}, what is the release code? Reply with only the nine digits."
        prefix = header + "\n".join(records[:dest])
        prompt = header + "\n".join(records) + question
        return prompt, prefix, n

    def length(text):
        return len(tok.encode(text, add_special_tokens=False).ids)

    lo, hi = 28, len(codes) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if length(render(mid)[0]) < target:
            lo = mid + 1
        else:
            hi = mid
    prompt, prefix, n = min((render(lo), render(lo - 1)), key=lambda r: abs(length(r[0]) - target))
    size = length(prompt)
    position = length(prefix)
    require(abs(size - target) <= 48 and abs(position / size - depth / 100) < 0.04, "Retrieval construction drift")
    return {"id": f"r-{target}-{depth:02}-{trial}", "kind": "retrieval", "prompt": prompt,
            "input_sha256": sha(encode(prompt)), "answer": answer, "target_length": target, "depth": depth,
            "text_tokens": size, "target_start_approx": position, "records": n}


def request(url, body=None, rid=None):
    headers = {"Content-Type": "application/json"}
    if rid:
        headers["X-Request-Id"] = rid
    req = Request(url, data=encode(body) if body is not None else None, headers=headers)
    try:
        return HTTP.open(req, timeout=180)
    except HTTPError as exc:
        raise ValueError(f"{url} HTTP {exc.code}: {exc.read(2000).decode(errors='replace')}") from exc


def check_service(base, model):
    with request(base + "/health") as response:
        require(response.status == 200, f"{base} unhealthy")
    with request(base + "/v1/models") as response:
        require(model in [r["id"] for r in json.load(response)["data"]], f"Missing model {model} on {base}")


def chat(base, model, row, rid, salt):
    body = {"model": model, "messages": [{"role": "user", "content": row["prompt"]}], "temperature": 0,
            "seed": 0, "max_tokens": 32, "chat_template_kwargs": {"thinking": False}, "return_token_ids": True,
            "stream": True, "stream_options": {"include_usage": True}, "cache_salt": salt}
    pieces, tokens, prompts, usage, done, finish = [], [], [], {}, False, None
    with request(base + "/v1/chat/completions", body, rid) as response:
        require(response.headers.get_content_type() == "text/event-stream", "Missing SSE response")
        route = {k: v for k, v in response.headers.items() if k.lower().startswith("x-")}
        for line in response:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                done = True
                break
            event = json.loads(value)
            require("error" not in event and event.get("model") == model, f"Unexpected stream event {event}")
            prompts = event.get("prompt_token_ids") or prompts
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                pieces.append(choice["delta"].get("content") or "")
                tokens.extend(choice.get("token_ids") or [])
                finish = choice.get("finish_reason") or finish
    require(done and finish in ("stop", "length"), "Incomplete stream")
    require(tokens and len(tokens) == usage.get("completion_tokens"), "Completion token mismatch")
    require(len(prompts) == usage.get("prompt_tokens") and len(prompts) >= THRESHOLD
            and abs(len(prompts) - row["target_length"]) <= 150, "Unexpected retrieval prompt length")
    text = "".join(pieces).strip()
    return {"response": text, "correct": text == row["answer"], "contains_answer": row["answer"] in text,
            "prompt_tokens_sha256": sha(encode(prompts)), "usage": usage, "finish": finish,
            "output_ids": tokens, "route": route}
