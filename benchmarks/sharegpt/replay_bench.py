"""Request capture, routing checks, queue and KV transfer counters."""
import asyncio
from collections import Counter
from contextlib import asynccontextmanager
import gzip
import hashlib
import json
import math
from time import perf_counter


POLICIES = {
    "rr": ("round_robin", False, False),
    "li": ("least_inflight", False, False),
    "prefix": ("least_inflight", True, False),
    "combined": ("least_inflight", True, True),
}
QUEUE = ("vllm:num_requests_running", "vllm:num_requests_waiting")
TRANSFER = ("vllm:nixl_bytes_transferred_sum", "vllm:nixl_num_failed_transfers_total",
            "vllm:nixl_num_failed_notifications_total")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    blob = gzip.compress(blob, compresslevel=4, mtime=0) if path.suffix == ".gz" else blob + b"\n"
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as handle:
        handle.write(blob)
    tmp.replace(path)


class SaltedClient:
    def __init__(self, session, salt, rid):
        self.session, self.salt, self.rid = session, salt, rid
        self.status, self.headers = None, {}

    @asynccontextmanager
    async def post(self, *args, **kwargs):
        kwargs["json"]["cache_salt"] = self.salt
        kwargs["headers"] = {"X-Request-Id": self.rid}
        async with self.session.post(*args, **kwargs) as response:
            self.status = response.status
            self.headers = {k.lower(): v for k, v in response.headers.items() if k.lower().startswith("x-")}
            yield response


def make_capture(stream_class):
    class Capture(stream_class):
        def __init__(self, spec):
            super().__init__("gateway", spec["ids"], spec["output"])
            self.ids = []
            self.visible = None

        def handle(self, obj, now):
            super().handle(obj, now)
            for choice in obj.get("choices", []):
                self.ids.extend(choice.get("token_ids") or [])
                if self.visible is None and (choice.get("text") or "").strip():
                    self.visible = now
    return Capture


async def submit(session, capture, url, model, arm, workers, row, epoch, salt):
    await asyncio.sleep(max(0, epoch + row["offset_s"] - perf_counter()))
    rid = f"ab-{salt[:16]}-{row['index']:03d}"
    client = SaltedClient(session, salt, rid)
    stream = capture(row)
    await stream.run(client, url, model)
    done = stream.done or perf_counter()
    def elapsed(timestamp):
        return 1000 * (timestamp - stream.sent) if timestamp is not None and stream.sent is not None else None
    route, error = client.headers, stream.error
    if not error and not (
        route.get("x-request-id") == rid and route.get("x-pd-mode") == "pd"
        and route.get("x-routing-policy") == POLICIES[arm][0]
        and route.get("x-prefill-replica") in {str(p) for p in workers[:2]}
        and route.get("x-decode-replica") in {str(p) for p in workers[2:]}
        and route.get("x-kv-blocks", "").isdigit() and int(route["x-kv-blocks"]) > 0
        and stream.visible is not None and stream.first_token is not None
        and stream.finish_reason == "length" and len(stream.ids) == row["output"]
    ):
        error = "incomplete route, KV descriptor, visible text, or token receipt"
    events = [[elapsed(t), n] for t, n in stream.token_events] if stream.sent is not None else []
    gaps = [b[0] - a[0] for a, b in zip(events, events[1:])]
    return {
        **{k: row[k] for k in ("index", "kind", "source_id", "source_row", "prompt_hash", "offset_s")},
        "prompt_tokens": len(row["ids"]), "planned_output": row["output"], "request_id": rid,
        "sent": stream.sent, "sent_wall_ns": stream.sent_wall_ns, "done": done,
        "received_done": stream.done is not None, "actual_offset_s": stream.sent - epoch if stream.sent else None,
        "http": client.status, "error": error, "route": route, "output_tokens": len(stream.ids),
        "usage": stream.usage, "finish": stream.finish_reason, "server_metrics": stream.metrics,
        "output_sha256": hashlib.sha256(json.dumps(stream.ids, separators=(",", ":")).encode()).hexdigest(),
        "token_events": events, "ttft_ms": elapsed(stream.visible), "first_token_ms": elapsed(stream.first_token),
        "e2e_ms": elapsed(done), "max_stall_ms": max(gaps, default=None),
    }


async def get_json(session, url):
    async with session.get(url, timeout=10) as response:
        response.raise_for_status()
        return await response.json()


async def metrics(session, workers):
    async def one(port):
        async with session.get(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
            response.raise_for_status()
            raw = await response.text()
        result = Counter()
        for line in raw.splitlines():
            if not line.startswith(QUEUE + TRANSFER):
                continue
            key, value = line.rsplit(maxsplit=1)
            key = key.partition("{")[0]
            if key in QUEUE + TRANSFER and math.isfinite(float(value)):
                result[key] += float(value)
        if not all(key in result for key in QUEUE):
            raise RuntimeError(f"missing engine queue gauges on {port}")
        return str(port), dict(result)
    return dict(await asyncio.gather(*(one(p) for p in workers)))


async def drain(session, url, workers):
    deadline = perf_counter() + 50
    while True:
        status, snapshot = await asyncio.gather(get_json(session, url + "/status"), metrics(session, workers))
        if status["active"] == 0 and all(m[k] == 0 for m in snapshot.values() for k in QUEUE):
            return status, snapshot
        if perf_counter() >= deadline:
            raise RuntimeError(f"undepleted queues: {status}, {snapshot}")
        await asyncio.sleep(.5)
