"""Verify real streaming inference through an already-running NVFP4 P/D gateway."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request
from uuid import uuid4

MODEL = "deepseek-v4-flash-nvfp4"
HTTP = build_opener(ProxyHandler({}))
NIXL_BYTES = "vllm:nixl_bytes_transferred_sum"
NIXL_FAILURES = ("vllm:nixl_num_failed_transfers_total", "vllm:nixl_num_failed_notifications_total")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def get_json(base, path):
    with HTTP.open(base + path, timeout=10) as response:
        return json.load(response)


def decode_counters(ports):
    totals = {}
    for port in ports:
        metrics = {}
        with HTTP.open(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
            for line in response:
                parts = line.decode().strip().split()
                if len(parts) < 2 or line.startswith(b"#"):
                    continue
                key = parts[0].partition("{")[0]
                if key in (NIXL_BYTES, *NIXL_FAILURES):
                    metrics[key] = metrics.get(key, 0) + float(parts[1])
        totals[port] = metrics
    return totals


def stream(base, request):
    body = {"model": MODEL, "messages": [{"role": "user", "content": request["prompt"]}],
            "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": 96, "temperature": 0, "chat_template_kwargs": {"thinking": False}}
    req = Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json", "X-Request-Id": request["id"]})
    with HTTP.open(req, timeout=180) as response:
        request["http"] = response.status
        request["headers"] = {k.lower(): v for k, v in response.headers.items()
                              if k.lower().startswith("x-") or k.lower() == "content-type"}
        require(response.headers.get_content_type() == "text/event-stream", "Response is not SSE")
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                request["done"] = True
                break
            event = json.loads(data)
            request["events"].append(event)
            require("error" not in event, f"Upstream error: {event.get('error')}")
            require(event.get("model") == MODEL, "Unexpected streamed model ID")
            if event.get("usage"):
                request["usage"] = event["usage"]
            for choice in event.get("choices", []):
                request["answer"] += choice.get("delta", {}).get("content") or ""
                if choice.get("finish_reason"):
                    request["finish"] = choice["finish_reason"]
    h = request["headers"]
    require(h.get("x-request-id") == request["id"] and h.get("x-pd-mode") == "pd",
            "Gateway did not acknowledge this request in P/D mode")
    require(int(h.get("x-kv-blocks", 0)) > 0, "Missing P/D KV block descriptor")
    require(request["done"] and request.get("finish") in ("stop", "length"),
            "Stream did not finish normally")
    require(re.search(request["expected"], request["answer"], re.IGNORECASE),
            f"Unexpected answer: {request['answer']!r}")
    n = request.get("usage", {}).get("prompt_tokens", 0)
    require(n > 0 and ((n > 256) == (request["case"] == "long")),
            f"Unexpected input length for {request['case']}: {n}")


def verify(base, report, expected_pairs):
    health = report["health"] = get_json(base, "/health")
    require(health.get("healthy") and health.get("mode") == "pd", "Unhealthy P/D deployment")
    status = report["status"] = get_json(base, "/status")
    pools = {role: {int(p["port"]) for p in status[role]} for role in ("prefill", "decode")}
    p, d = pools["prefill"], pools["decode"]
    require(len(p) in (1, 2) and len(d) == len(p) and not p & d, "Unexpected P/D topology")
    require(expected_pairs is None or len(p) == expected_pairs, "Unexpected number of P/D pairs")
    require({int(k) for k, v in health["workers"].items() if v} == p | d, "Worker health mismatch")
    report["models"] = get_json(base, "/v1/models")
    require(MODEL in {m["id"] for m in report["models"]["data"]}, "NVFP4 model alias missing")
    before = report["nixl_before"] = decode_counters(d)

    lines = [f"Entry {i:03}: the blue cabinet was checked and the spare parts were counted."
             for i in range(1, 81)]
    lines[33] = "Entry 034: the approval code is VIOLET-7042."
    cases = [("short_math", "What is 8 + 7? Reply with just the number.", r"(?<!\d)15(?!\d)"),
             ("short_copy", "Repeat exactly this word: COBALT", r"\bCOBALT\b"),
             ("long", "\n".join(lines) + "\nWhat approval code appears in Entry 034? Reply with just the code.",
              r"\bVIOLET[-\s]7042\b")]
    for case, prompt, expected in cases:
        item = {"case": case, "id": "nvfp4-" + uuid4().hex, "prompt": prompt, "expected": expected,
                "answer": "", "events": [], "done": False}
        report["requests"].append(item)
        stream(base, item)
        print(f"{case}: {item['answer'].strip()} | input {item['usage']['prompt_tokens']} tokens | "
              f"P {item['headers'].get('x-prefill-replica')} → D {item['headers'].get('x-decode-replica')}", flush=True)
    for role, ports in pools.items():
        seen = {int(item["headers"][f"x-{role}-replica"]) for item in report["requests"]}
        require(seen == ports, f"Coverage mismatch for {role}: saw {sorted(seen)}, expected {sorted(ports)}")

    # vLLM updates the NIXL counters on a periodic engine statistics tick.
    deadline = time.monotonic() + 30
    while True:
        after = report["nixl_after"] = decode_counters(d)
        delta = report["nixl_decode_bytes"] = {
            port: after[port].get(NIXL_BYTES, 0) - before[port].get(NIXL_BYTES, 0) for port in d}
        for port in d:
            for key in NIXL_FAILURES:
                require(after[port].get(key, 0) == before[port].get(key, 0),
                        f"NIXL failure counter changed on {port}: {key}")
        if all(v > 0 for v in delta.values()):
            break
        require(time.monotonic() < deadline, f"No measured KV transfer on every Decode worker: {delta}")
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18780)
    parser.add_argument("--expect-pairs", type=int, choices=(1, 2), help="Require 1P+1D or 2P+2D")
    parser.add_argument("--output", type=Path, help="New JSON receipt; default is under project runs/")
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc)
    path = args.output or (Path(__file__).resolve().parent / "runs" /
                           f"verify-{timestamp:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"model": MODEL, "started_utc": timestamp.isoformat(), "requests": [], "passed": False}
    with path.open("x", encoding="utf-8") as output:
        try:
            verify(f"http://127.0.0.1:{args.port}", report, args.expect_pairs)
            report["passed"] = True
        except HTTPError as exc:
            report["error"] = f"HTTP {exc.code} on {exc.url}: {exc.read(2048).decode(errors='replace')}"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            report["error"] = str(exc)
        finally:
            report["finished_utc"] = datetime.now(timezone.utc).isoformat()
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
    print(f"{'PASS' if report['passed'] else 'FAIL'} {path.resolve()}", flush=True)
    if not report["passed"]:
        raise SystemExit(report.get("error", "Interrupted"))


if __name__ == "__main__":
    main()
