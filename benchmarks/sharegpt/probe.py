"""Streaming token and response timing used by the replay client."""
import asyncio
from dataclasses import dataclass, field
import hashlib
import json
from time import perf_counter, time_ns

import aiohttp


def prompt_hash(prompt):
    return hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()


@dataclass
class Stream:
    side: str
    prompt: list
    budget: int
    threshold: int = 0
    request_call: float | None = None
    sent: float | None = None
    sent_wall_ns: int | None = None
    request_id: str | None = None
    first: float | None = None
    done: float | None = None
    first_token: float | None = None
    token_events: list = field(default_factory=list)
    token_count: int = 0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    metrics: dict | None = None
    usage: dict | None = None
    error: str | None = None
    sent_gate: asyncio.Event = field(default_factory=asyncio.Event)
    progress_gate: asyncio.Event = field(default_factory=asyncio.Event)

    def record(self):
        return {
            "side": self.side, "prompt_hash": prompt_hash(self.prompt),
            "input_length": len(self.prompt), "max_tokens": self.budget,
            "request_call": self.request_call, "sent": self.sent, "sent_wall_ns": self.sent_wall_ns,
            "request_id": self.request_id, "first": self.first, "first_token": self.first_token,
            "done": self.done, "token_events": self.token_events,
            "ttft_ms": (self.first - self.sent) * 1000 if self.first and self.sent else None,
            "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
            "finish_reason": self.finish_reason, "metrics": self.metrics, "usage": self.usage,
            "error": self.error,
        }

    def handle(self, obj, now):
        if "error" in obj:
            raise ValueError(str(obj["error"])[:300])
        if obj.get("id") is not None:
            self.request_id = obj["id"]
        if obj.get("metrics") is not None:
            self.metrics = obj["metrics"]
        usage = obj.get("usage")
        if usage is not None:
            self.usage = usage
            self.prompt_tokens = usage.get("prompt_tokens")
            self.output_tokens = usage.get("completion_tokens")
        for choice in obj.get("choices", []):
            if choice.get("text") and self.first is None:
                self.first = now
            delta = choice.get("token_ids") or []
            if delta:
                if self.first_token is None:
                    self.first_token = now
                self.token_events.append([now, len(delta)])
                self.token_count += len(delta)
                if self.token_count >= self.threshold:
                    self.progress_gate.set()
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]

    async def run(self, http, url, model):
        payload = {
            "model": model, "prompt": self.prompt, "max_tokens": self.budget,
            "ignore_eos": True, "temperature": 0, "return_token_ids": True,
            "stream": True, "stream_options": {"include_usage": True},
        }
        try:
            self.request_call = perf_counter()
            async with http.post(url + "/v1/completions", json=payload, trace_request_ctx=self) as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}: {(await response.text())[:300]}")
                async for raw in response.content:
                    now = perf_counter()
                    if not raw.startswith(b"data:"):
                        continue
                    data = raw[5:].strip()
                    if data == b"[DONE]":
                        self.done = now
                        break
                    self.handle(json.loads(data), now)
            if self.sent is None or self.first is None or self.done is None:
                raise ValueError("missing body-send, first nonempty text, or [DONE]")
            if self.prompt_tokens != len(self.prompt) or self.output_tokens != self.budget:
                raise ValueError(f"unexpected usage: {self.prompt_tokens} prompt / {self.output_tokens} output")
            if self.finish_reason != "length" or self.token_count != self.output_tokens:
                raise ValueError(f"unexpected finish ({self.finish_reason}) or token ID count ({self.token_count})")
        except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.sent_gate.set()
            self.progress_gate.set()


async def mark_body_sent(session, ctx, params):
    stream = ctx.trace_request_ctx
    if stream is not None and stream.sent is None:
        stream.sent = perf_counter()
        stream.sent_wall_ns = time_ns()
        stream.sent_gate.set()
