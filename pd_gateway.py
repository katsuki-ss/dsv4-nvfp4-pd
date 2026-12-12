"""Loopback benchmark router for matched vLLM aggregate and NIXL pull modes."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import asdict, dataclass
import logging
import re
from time import perf_counter
from uuid import uuid4

import aiohttp
from aiohttp import web

from prefix_index import PrefixIndex, fingerprint_blocks
from prefill_eta import Prediction, PrefillETA

LOGGER = logging.getLogger(__name__)
REQUEST_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
PREFILL_PORTS = (18781, 18782)
DECODE_PORTS = (18783, 18784)
AGGREGATE_PORTS = PREFILL_PORTS + DECODE_PORTS
MODEL = "deepseek-v4-flash-mxfp4"
ROUTING_POLICIES = ("least_inflight", "round_robin")
LONG_PREFILL_TOKENS = 1024
PREFILL_PREFIX_BLOCK_SIZE = 256
PREFILL_HOT_INPUT_TOKENS = 6000
KV_INIT = {
    "do_remote_decode": True,
    "do_remote_prefill": False,
    "remote_engine_id": None,
    "remote_block_ids": None,
    "remote_host": None,
    "remote_port": None,
}


@dataclass
class Peer:
    port: int
    inflight: int = 0
    assigned: int = 0
    pending_input_tokens: int = 0

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"


class Pool:
    def __init__(self, ports: Sequence[int], routing_policy: str):
        self.peers = [Peer(port) for port in ports]
        self.routing_policy = routing_policy
        self.cursor = 0

    @contextmanager
    def reserve(
        self, *, input_tokens: int | None = None, exclude: Peer | None = None,
        cached_tokens: dict[int, int] | None = None,
        predictions: dict[int, Prediction] | None = None,
    ) -> Iterator[Peer]:
        count = len(self.peers)
        order = ((self.cursor + i) % count for i in range(count))
        eligible = [i for i in order if self.peers[i] is not exclude]

        def pending(i):
            return self.peers[i].pending_input_tokens

        def inflight(i):
            return self.peers[i].inflight

        if self.routing_policy == "round_robin":
            idx = eligible[0]
        elif predictions:
            idx = min(eligible, key=lambda i: (
                predictions[self.peers[i].port].total_ms, inflight(i), pending(i),
            ))
        elif cached_tokens and any(cached_tokens[self.peers[i].port] for i in eligible):
            cool = [i for i in eligible if pending(i) < PREFILL_HOT_INPUT_TOKENS]
            # A GPU's pending input competes with the uncached work this request adds.
            idx = min(cool or eligible, key=lambda i: (
                pending(i) - cached_tokens[self.peers[i].port], pending(i), inflight(i),
            ))
        elif input_tokens is not None:
            idx = min(eligible, key=lambda i: (pending(i), inflight(i)))
        else:
            idx = min(eligible, key=inflight)
        self.cursor = (idx + 1) % count
        peer = self.peers[idx]
        token_budget = input_tokens or 0
        peer.pending_input_tokens += token_budget
        peer.inflight += 1
        peer.assigned += 1
        try:
            yield peer
        finally:
            peer.inflight -= 1
            peer.pending_input_tokens -= token_budget


class PrefillPool(Pool):
    def __init__(self, ports: Sequence[int], routing_policy: str, *, prefix_aware: bool,
                 eta_prefill_budget: int = 0):
        super().__init__(ports, routing_policy)
        self.long_slot = asyncio.Lock()
        self.long_peer: Peer | None = None
        self.queued_long = 0
        self.index = PrefixIndex(ports, PREFILL_PREFIX_BLOCK_SIZE) if prefix_aware else None
        if eta_prefill_budget and (not prefix_aware or len(ports) < 2 or routing_policy != "least_inflight"):
            raise ValueError("ETA routing requires two or more prefix-aware Prefill replicas and least_inflight")
        self.eta = PrefillETA(ports, eta_prefill_budget) if eta_prefill_budget else None
        self.engine_ids: dict[int, str] = {}

    def remember(self, port: int, engine_id: str, blocks: tuple[bytes, ...]) -> None:
        if self.index is None:
            return
        if self.engine_ids.get(port) != engine_id:
            self.index.reset(port)
            self.engine_ids[port] = engine_id
        self.index.remember(port, self.index.generations[port], blocks, perf_counter())

    @contextmanager
    def reserve_prefill(
        self, input_tokens: int | None, blocks: tuple[bytes, ...], exclude: Peer | None = None,
    ) -> Iterator[tuple[Peer, int, Prediction | None]]:
        now = perf_counter()
        estimates = self.index.estimate(blocks, input_tokens, now) if self.index and blocks else {}
        predictions = {}
        if self.eta and input_tokens:
            predictions = {p.port: self.eta.predict(p.port, input_tokens, estimates.get(p.port, 0), now)
                           for p in self.peers if p is not exclude}
        with self.reserve(input_tokens=input_tokens, exclude=exclude, cached_tokens=estimates,
                          predictions=predictions) as peer:
            prediction = predictions.get(peer.port)
            with self.eta.track(prediction, now) if prediction else nullcontext():
                yield peer, estimates.get(peer.port, 0), prediction

    @asynccontextmanager
    async def reserve_input(
        self, input_tokens: int | None, *, protect_short: bool, blocks: tuple[bytes, ...],
    ) -> AsyncIterator[tuple[Peer, float, int, Prediction | None]]:
        if not protect_short or input_tokens is None or input_tokens < LONG_PREFILL_TOKENS:
            with self.reserve_prefill(input_tokens, blocks, self.long_peer) as (peer, hit, prediction):
                yield peer, 0.0, hit, prediction
            return

        enqueued = perf_counter()
        self.queued_long += 1
        try:
            # asyncio.Lock admits queued long requests in arrival order.
            await self.long_slot.acquire()
        finally:
            self.queued_long -= 1
        try:
            with self.reserve_prefill(input_tokens, blocks) as (peer, hit, prediction):
                self.long_peer = peer
                try:
                    yield peer, (perf_counter() - enqueued) * 1000, hit, prediction
                finally:
                    self.long_peer = None
        finally:
            self.long_slot.release()


def error_response(status: int, message: str, request_id: str) -> web.Response:
    return web.json_response(
        {"error": {"message": message, "type": "gateway_error"}},
        status=status,
        headers={"X-Request-Id": request_id},
    )


def prefill_request(body: dict) -> dict:
    """Use the upstream NIXL toy proxy contract for the P hop."""
    prefill = {**body, "stream": False, "max_tokens": 1, "kv_transfer_params": dict(KV_INIT)}
    if "max_completion_tokens" in prefill:
        prefill["max_completion_tokens"] = 1
    for key in ("stream_options", "min_tokens", "min_completion_tokens"):
        prefill.pop(key, None)
    return prefill


def kv_block_count(params: object) -> int:
    if (
        not isinstance(params, dict)
        or params.get("do_remote_prefill") is not True
        or params.get("do_remote_decode") is True
        or not params.get("remote_engine_id")
        or not params.get("remote_request_id")
        or not params.get("remote_host")
        or not isinstance(params.get("remote_port"), int)
        or not 0 < params["remote_port"] < 65536
    ):
        return 0
    groups = params.get("remote_block_ids")
    if not isinstance(groups, list) or not groups:
        return 0
    if all(type(value) is int for value in groups):
        return len(groups)  # Compatibility with flat, single-cache-group descriptors.
    if all(isinstance(group, list) and all(type(block) is int for block in group) for group in groups):
        return sum(map(len, groups))
    return 0


class Gateway:
    def __init__(
        self,
        mode: str,
        prefill_ports: Sequence[int],
        decode_ports: Sequence[int],
        aggregate_ports: Sequence[int],
        model: str,
        protect_short_prefill: bool,
        prefill_prefix_aware: bool,
        routing_policy: str,
        selective_lmcache: bool = False,
        eta_prefill_budget: int = 0,
        decode_routing_policy: str | None = None,
    ):
        if routing_policy not in ROUTING_POLICIES:
            raise ValueError(f"Unknown routing policy {routing_policy!r}")
        if decode_routing_policy is None:
            decode_routing_policy = routing_policy
        elif decode_routing_policy not in ROUTING_POLICIES:
            raise ValueError(f"Unknown Decode routing policy {decode_routing_policy!r}")
        elif mode != "pd":
            raise ValueError("An independent Decode routing policy requires P/D mode")
        if routing_policy == "round_robin" and prefill_prefix_aware:
            raise ValueError("Prefill prefix affinity requires least_inflight")
        if mode not in ("pd", "aggregate"):
            raise ValueError("Mode must be pd or aggregate")
        shape = {
            "prefill": tuple(prefill_ports) if mode == "pd" else (),
            "decode": tuple(decode_ports) if mode == "pd" else (),
            "aggregate": tuple(aggregate_ports) if mode == "aggregate" else (),
        }
        ports = [port for group in shape.values() for port in group]
        if not all(shape[key] for key in (("prefill", "decode") if mode == "pd" else ("aggregate",))):
            raise ValueError("Every active pool must contain a worker")
        if len(ports) != len(set(ports)) or not all(0 < p < 65536 for p in ports):
            raise ValueError("Worker ports must be distinct valid TCP ports")
        self.mode = mode
        self.routing_policy = routing_policy
        self.prefill = PrefillPool(
            shape["prefill"], routing_policy,
            prefix_aware=prefill_prefix_aware and len(shape["prefill"]) >= 2,
            eta_prefill_budget=eta_prefill_budget,
        )
        if selective_lmcache and self.prefill.index is None:
            raise ValueError("Selective LMCache needs a prefix index across Prefill replicas")
        self.selective_lmcache = selective_lmcache
        self.pools = {
            "prefill": self.prefill,
            "decode": Pool(shape["decode"], decode_routing_policy),
            "aggregate": Pool(shape["aggregate"], routing_policy),
        }
        self.protect_short_prefill = (
            protect_short_prefill and routing_policy == "least_inflight" and len(self.prefill.peers) >= 2
        )
        self.model = model
        self.active = 0
        self.requests = 0

    @property
    def peers(self):
        return (peer for pool in self.pools.values() for peer in pool.peers)

    async def http_context(self, app: web.Application) -> AsyncIterator[None]:
        # Reuse the connection pool on both benchmark arms.
        async with aiohttp.ClientSession(
            # Retire idle upstream sockets before vLLM's default 5-second HTTP keep-alive.
            connector=aiohttp.TCPConnector(limit=1024, keepalive_timeout=2),
            timeout=aiohttp.ClientTimeout(total=180, sock_read=150),
            trust_env=False,
        ) as self.http:
            yield

    def app(self) -> web.Application:
        app = web.Application()
        app.cleanup_ctx.append(self.http_context)
        app.router.add_get("/status", self.status)
        app.router.add_get("/health", self.health)
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/completions", self.handle)
        app.router.add_post("/v1/chat/completions", self.handle)
        return app

    async def status(self, request: web.Request) -> web.Response:
        return web.json_response({
            "mode": self.mode,
            "active": self.active,
            "requests": self.requests,
            "protect_short_prefill": self.protect_short_prefill,
            "routing_policy": self.routing_policy,
            "decode_route": self.pools["decode"].routing_policy,
            "prefill_prefix_aware": self.prefill.index is not None,
            "selective_lmcache": self.selective_lmcache,
            "eta_prefill_budget": self.prefill.eta.budget if self.prefill.eta else 0,
            "eta_samples": self.prefill.eta.samples if self.prefill.eta else 0,
            "prefill_queued_long": self.prefill.queued_long,
            "prefill_long_replica": self.prefill.long_peer.port if self.prefill.long_peer else None,
            **{role: [asdict(peer) for peer in pool.peers] for role, pool in self.pools.items()},
        })

    async def health(self, request: web.Request) -> web.Response:
        async def healthy(peer: Peer) -> bool:
            try:
                async with self.http.get(peer.url("/health"), timeout=2) as response:
                    return response.status == 200
            except (aiohttp.ClientError, TimeoutError):
                return False

        peers = list(self.peers)
        states = await asyncio.gather(*(healthy(peer) for peer in peers))
        ok = all(states)
        if self.prefill.index is not None:
            for peer, healthy in zip(peers, states, strict=True):
                if not healthy and peer.port in self.prefill.index.blocks:
                    self.prefill.index.reset(peer.port)
        return web.json_response({
            "healthy": ok,
            "mode": self.mode,
            "workers": {str(peer.port): state for peer, state in zip(peers, states, strict=True)},
        }, status=200 if ok else 503)

    async def models(self, request: web.Request) -> web.Response:
        return web.json_response({
            "object": "list",
            "data": [{"id": self.model, "object": "model"}],
        })

    async def tokenize_prompt(self, payload: dict) -> tuple[int, list[int] | None]:
        peer = min(self.prefill.peers, key=lambda replica: replica.inflight)
        try:
            async with self.http.post(
                peer.url("/tokenize"), json={"model": self.model, **payload},
                timeout=aiohttp.ClientTimeout(total=8),
            ) as response:
                if response.status == 200:
                    reply = await response.json()
                    count = reply.get("count") if isinstance(reply, dict) else None
                    if type(count) is int and count >= 0:
                        ids = reply.get("tokens")
                        if not isinstance(ids, list) or len(ids) != count:
                            ids = None
                        return count, ids
        except (aiohttp.ClientError, TimeoutError, ValueError):
            LOGGER.warning("Could not classify prompt through /tokenize")
        return LONG_PREFILL_TOKENS, None

    async def input_shape(self, path: str, body: dict) -> tuple[int, list[int] | None]:
        if path == "/v1/chat/completions":
            keys = (
                "messages", "tools", "add_generation_prompt", "continue_final_message",
                "add_special_tokens", "chat_template", "chat_template_kwargs",
                "media_io_kwargs", "mm_processor_kwargs",
            )
            count, ids = await self.tokenize_prompt({key: body[key] for key in keys if key in body})
            messages = body.get("messages")
            if not isinstance(messages, list) or any(
                not isinstance(m, dict) or not isinstance(m.get("content"), str) for m in messages
            ):
                ids = None
            return count, ids

        prompt = body.get("prompt")
        if isinstance(prompt, list) and all(type(token) is int for token in prompt):
            return len(prompt), prompt
        tokenize_opts = {"add_special_tokens": body.get("add_special_tokens", True)}
        if isinstance(prompt, str):
            return await self.tokenize_prompt({"prompt": prompt, **tokenize_opts})
        prompts = prompt if isinstance(prompt, list) else []
        tokens = 0
        for item in prompts:
            if isinstance(item, str):
                count, _ = await self.tokenize_prompt({"prompt": item, **tokenize_opts})
                tokens += count
            elif isinstance(item, list) and all(type(token) is int for token in item):
                tokens += len(item)
            else:
                return LONG_PREFILL_TOKENS, None
        return tokens or LONG_PREFILL_TOKENS, None

    async def relay(
        self, request: web.Request, pool: Pool, body: dict, headers: dict[str, str],
    ) -> web.StreamResponse:
        with pool.reserve() as peer:
            dispatched = perf_counter()
            request_id = headers["X-Request-Id"]
            headers["X-Decode-Policy"] = pool.routing_policy
            headers["X-Decode-Inflight-At-Dispatch"] = str(peer.inflight - 1)
            headers["X-Decode-Idle-Alternatives"] = str(sum(p is not peer and p.inflight == 0 for p in pool.peers))
            async with self.http.post(
                peer.url(request.path), json=body, headers={"X-Request-Id": request_id},
            ) as upstream:
                headers.update({
                    "X-Replica": str(peer.port),
                    "X-Decode-Replica": str(peer.port),
                    "X-Decode-Headers-Ms": f"{1000 * (perf_counter() - dispatched):.3f}",
                    "Content-Type": upstream.headers.get("Content-Type", "application/json"),
                })
                if not body.get("stream") or upstream.status != 200:
                    return web.Response(
                        body=await upstream.read(), status=upstream.status, headers=headers,
                    )

                result = web.StreamResponse(status=upstream.status, headers=headers)
                await result.prepare(request)
                try:
                    async for data in upstream.content.iter_any():
                        await result.write(data)
                    await result.write_eof()
                except (aiohttp.ClientError, ConnectionError, TimeoutError):
                    # A partial SSE stream is invalid. Never close it as a normal response.
                    transport = request.transport
                    if transport is not None:
                        transport.close()
                    raise
                return result

    async def handle(self, request: web.Request) -> web.StreamResponse:
        request_id = request.headers.get("X-Request-Id", uuid4().hex)
        if not REQUEST_ID.fullmatch(request_id):
            return error_response(400, "Invalid X-Request-Id", uuid4().hex)
        try:
            body = await request.json()
        except (ValueError, TypeError):
            return error_response(400, "Expected a JSON object", request_id)
        if not isinstance(body, dict):
            return error_response(400, "Expected a JSON object", request_id)
        if "kv_transfer_params" in body:
            return error_response(400, "The router manages kv_transfer_params", request_id)
        if body.get("n", 1) != 1:
            return error_response(400, "This benchmark requires n=1", request_id)
        if body.get("model") != self.model:
            return error_response(404, "Unknown model", request_id)

        self.active += 1
        self.requests += 1
        headers = {
            "X-Request-Id": request_id, "X-PD-Mode": self.mode,
            "X-Routing-Policy": self.routing_policy,
        }
        try:
            if self.mode == "aggregate":
                return await self.relay(request, self.pools["aggregate"], body, headers)

            input_tokens, ids, prefixes = None, None, ()
            if self.protect_short_prefill or self.prefill.index is not None:
                input_tokens, ids = await self.input_shape(request.path, body)
            hint = None
            if self.prefill.index is not None and ids and not any(
                body.get(key) is not None for key in ("truncate_prompt_tokens", "prompt_embeds")
            ) and not body.get("skip_reading_prefix_cache"):
                prefixes = fingerprint_blocks(
                    ids, model=self.model, cache_salt=body.get("cache_salt"),
                    block_size=PREFILL_PREFIX_BLOCK_SIZE,
                )
                if self.selective_lmcache and len(ids) < PREFILL_PREFIX_BLOCK_SIZE:
                    hint = 0

            async with self.prefill.reserve_input(
                input_tokens, protect_short=self.protect_short_prefill, blocks=prefixes,
            ) as (peer, queue_ms, estimated, prediction):
                dispatched = perf_counter()
                if prediction:
                    headers["X-Prefill-Eta-Ms"] = f"{prediction.total_ms:.3f}"
                    headers["X-Prefill-Eta-Wait-Ms"] = f"{prediction.wait_ms:.3f}"
                headers["X-Prefill-Inflight-At-Dispatch"] = str(peer.inflight - 1)
                headers["X-Prefill-Idle-Alternatives"] = str(sum(
                    p is not peer and p.inflight == 0 for p in self.prefill.peers
                ))
                prefill_body = prefill_request(body)
                if prefixes:
                    prefill_body["return_token_ids"] = True
                    if self.selective_lmcache:
                        # The scheduler compares this cross-replica estimate to the
                        # actual local APC hit, which may differ from our estimate.
                        hint = max(self.prefill.index.estimate(prefixes, input_tokens, dispatched).values())
                if hint is not None:
                    prefill_body["kv_transfer_params"]["dsv4_prefix_tokens"] = hint
                    headers["X-LMCache-Prefix-Tokens"] = str(hint)
                async with self.http.post(
                    peer.url(request.path), json=prefill_body,
                    headers={"X-Request-Id": request_id},
                ) as prefill:
                    if prefill.status != 200:
                        LOGGER.warning("Prefill HTTP %s for request %s", prefill.status, request_id)
                        return error_response(
                            prefill.status, "Prefill rejected the request", request_id,
                        )
                    reply = await prefill.json()
                params = reply.get("kv_transfer_params") if isinstance(reply, dict) else None
                blocks = kv_block_count(params)
                if blocks == 0:
                    LOGGER.warning("Prefill returned no usable KV for request %s", request_id)
                    return error_response(
                        502, "Prefill returned no usable KV transfer descriptor", request_id,
                    )
                prefill_ms = 1000 * (perf_counter() - dispatched)
                headers.update({
                    "X-Prefill-Replica": str(peer.port),
                    "X-Prefill-Ms": f"{prefill_ms:.3f}",
                    "X-KV-Blocks": str(blocks),
                })
                if self.protect_short_prefill:
                    headers["X-Prefill-Class"] = "long" if input_tokens >= LONG_PREFILL_TOKENS else "short"
                    headers["X-Prefill-Queue-Ms"] = f"{queue_ms:.3f}"
                usage = reply.get("usage") or {}
                details = usage.get("prompt_tokens_details") or {}
                actual = details.get("cached_tokens")
                if prediction:
                    self.prefill.eta.observe(prediction, input_tokens, actual, prefill_ms)
                if type(actual) is int and actual >= 0:
                    headers["X-Prefill-Cached-Tokens"] = str(actual)
                if self.prefill.index is not None:
                    headers["X-Prefill-Estimated-Cached-Tokens"] = str(estimated)
                    reported_ids = reply.get("prompt_token_ids")
                    choices = reply.get("choices") or []
                    if reported_ids is None and len(choices) == 1:
                        reported_ids = choices[0].get("prompt_token_ids")
                    verified = prefixes if reported_ids == ids else ()
                    self.prefill.remember(peer.port, params["remote_engine_id"], verified)
                if type(params.get("remote_num_tokens")) is int:
                    headers["X-KV-Remote-Tokens"] = str(params["remote_num_tokens"])
            return await self.relay(
                request, self.pools["decode"], {**body, "kv_transfer_params": params}, headers,
            )
        except (aiohttp.ClientError, ConnectionError, TimeoutError, ValueError) as exc:
            LOGGER.warning("Gateway error %s for request %s", type(exc).__name__, request_id)
            return error_response(502, "Upstream transport or response error", request_id)
        finally:
            self.active -= 1


def create_app(
    mode: str, *, prefill_ports: Sequence[int] = PREFILL_PORTS,
    decode_ports: Sequence[int] = DECODE_PORTS,
    aggregate_ports: Sequence[int] = AGGREGATE_PORTS, model: str = MODEL,
    protect_short_prefill: bool = True, prefill_prefix_aware: bool = False,
    routing_policy: str = "least_inflight", selective_lmcache: bool = False,
    eta_prefill_budget: int = 0,
    decode_routing_policy: str | None = None,
) -> web.Application:
    return Gateway(
        mode, prefill_ports, decode_ports, aggregate_ports, model,
        protect_short_prefill, prefill_prefix_aware, routing_policy, selective_lmcache, eta_prefill_budget,
        decode_routing_policy=decode_routing_policy,
    ).app()


@asynccontextmanager
async def running_gateway(
    mode: str, *, port: int = 18780, prefill_ports: Sequence[int] = PREFILL_PORTS,
    decode_ports: Sequence[int] = DECODE_PORTS,
    aggregate_ports: Sequence[int] = AGGREGATE_PORTS, model: str = MODEL,
    protect_short_prefill: bool = True, prefill_prefix_aware: bool = False,
    routing_policy: str = "least_inflight", selective_lmcache: bool = False,
    eta_prefill_budget: int = 0,
    decode_routing_policy: str | None = None,
) -> AsyncIterator[str]:
    runner = web.AppRunner(
        create_app(mode, prefill_ports=prefill_ports, decode_ports=decode_ports,
                   aggregate_ports=aggregate_ports, model=model,
                   protect_short_prefill=protect_short_prefill, prefill_prefix_aware=prefill_prefix_aware,
                   routing_policy=routing_policy, selective_lmcache=selective_lmcache,
                   eta_prefill_budget=eta_prefill_budget, decode_routing_policy=decode_routing_policy),
        access_log=None,
        shutdown_timeout=10,
        handler_cancellation=True,
    )
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", port)
        await site.start()
        addresses = runner.addresses
        if len(addresses) != 1:
            raise RuntimeError(f"Expected one loopback listener, found {len(addresses)}")
        yield f"http://127.0.0.1:{addresses[0][1]}"
    finally:
        await runner.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pd", "aggregate"), required=True)
    parser.add_argument("--port", type=int, default=18780)
    parser.add_argument("--prefill-ports", nargs="+", type=int, default=PREFILL_PORTS)
    parser.add_argument("--decode-ports", nargs="+", type=int, default=DECODE_PORTS)
    parser.add_argument("--aggregate-ports", nargs="+", type=int, default=AGGREGATE_PORTS)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--eta-prefill-budget", type=int, default=0, choices=(0, 512, 768, 1024, 2048),
                        help="Predict Prefill completion using this worker token budget (0 disables ETA)")
    parser.add_argument("--selective-lmcache", action="store_true",
                        help="Attach cross-replica prefix estimates to Prefill requests")
    parser.add_argument(
        "--short-protection", action=argparse.BooleanOptionalAction, default=True,
        help="Allow one long Prefill at a time and route short inputs away from its worker.",
    )
    parser.add_argument(
        "--prefill-prefix-aware", action="store_true",
        help="Use verified cached 256-token blocks and pending input to select a Prefill worker.",
    )
    parser.add_argument(
        "--routing-policy", choices=ROUTING_POLICIES, default="least_inflight",
        help="Default for both pools. Round robin disables short protection.",
    )
    parser.add_argument("--decode-routing-policy", choices=ROUTING_POLICIES,
                        help="Override only the Decode pool in P/D mode (default: follow --routing-policy)")
    args = parser.parse_args()
    if args.decode_routing_policy is not None and args.mode != "pd":
        parser.error("--decode-routing-policy requires --mode pd")
    if args.routing_policy == "round_robin" and args.prefill_prefix_aware:
        parser.error("--prefill-prefix-aware requires --routing-policy least_inflight")
    if args.port in (
        args.aggregate_ports if args.mode == "aggregate" else [*args.prefill_ports, *args.decode_ports]
    ):
        parser.error("Proxy port must not overlap with a worker port")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    web.run_app(
        create_app(
            args.mode, prefill_ports=args.prefill_ports, decode_ports=args.decode_ports,
            aggregate_ports=args.aggregate_ports, model=args.model,
            protect_short_prefill=args.short_protection, prefill_prefix_aware=args.prefill_prefix_aware,
            routing_policy=args.routing_policy, selective_lmcache=args.selective_lmcache,
            eta_prefill_budget=args.eta_prefill_budget,
            decode_routing_policy=args.decode_routing_policy,
        ),
        host="127.0.0.1", port=args.port, access_log=None, shutdown_timeout=10,
        handler_cancellation=True,
    )


if __name__ == "__main__":
    main()
