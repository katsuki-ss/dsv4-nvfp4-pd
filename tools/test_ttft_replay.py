"""CPU checks for 6/8 req/s replay and independent Decode routing. Requires aiohttp."""
from contextlib import asynccontextmanager, redirect_stdout
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/sharegpt"
sys.path[:0] = [str(ROOT), str(BENCH)]
import pd_gateway
import replay_bench
import seq_replay


def metadata():
    """Use the public selection offsets, without prompts or a model checkpoint."""
    recipe = json.loads((BENCH / "selection.json").read_bytes())
    bank = recipe["manifest"]
    for layout, *values in recipe["requests"]:
        keys = (k for k in recipe["layouts"][layout] if k not in ("ids", "source_id"))
        bank["rows"].append(dict(zip(keys, values, strict=True)))
    return bank


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    def test_schedule(self):
        bank = metadata()
        original = json.dumps(bank)
        six, sha6 = seq_replay.replay_schedule(bank, 6)
        eight, sha8 = seq_replay.replay_schedule(bank, 8)
        self.assertEqual(sha6, "df5484d257c117150762ba9f9939b9a9458a311fa88f12cb62381cfb50d06e52")
        self.assertEqual(sha8, "410e60b4518de32247f6bd1ab4fc506cf6ef67a05c2a3542bce101947fddba5c")
        self.assertEqual(eight, [dict(row, offset_s=row["offset_s"] * .75) for row in six])
        self.assertEqual(json.dumps(bank), original)
        bank["rows"][0]["offset_s"] += .01
        with self.assertRaisesRegex(ValueError, "schedule SHA-256"):
            seq_replay.replay_schedule(bank, 8)

    async def test_policy_default_and_override(self):
        @asynccontextmanager
        async def post(*args, **kwargs):
            yield SimpleNamespace(status=200, headers={}, read=AsyncMock(return_value=b"{}"))

        for base, override, selected in (("round_robin", None, 3), ("least_inflight", None, 4),
                                         ("least_inflight", "round_robin", 3)):
            with self.subTest(base=base, override=override):
                use_eta = base == "least_inflight"
                gateway = pd_gateway.Gateway("pd", (1, 2), (3, 4), (), "model", False, use_eta, base,
                                             eta_prefill_budget=2048 if use_eta else 0,
                                             decode_routing_policy=override)
                gateway.http = SimpleNamespace(post=post)
                pool = gateway.pools["decode"]
                pool.peers[0].inflight = 1
                response = await gateway.relay(SimpleNamespace(path="/v1/completions"), pool, {},
                                               {"X-Request-Id": "test"})
                self.assertEqual(response.headers["X-Decode-Policy"], override or base)
                self.assertEqual(response.headers["X-Decode-Replica"], str(selected))
                cfg = json.loads((await gateway.status(None)).body)
                self.assertEqual(cfg["decode_route"], override or base)
                self.assertEqual(cfg["routing_policy"], base)
                self.assertEqual(cfg["eta_prefill_budget"], 2048 if use_eta else 0)
        with self.assertRaises(ValueError):
            pd_gateway.create_app("pd", decode_routing_policy="unsupported")

    async def test_replay_receipt(self):
        for opts, rate, policy in (([], 6, "least_inflight"),
                                   (["--rate", "8", "--decode-routing-policy", "round_robin"], 8, "round_robin")):
            with self.subTest(rate=rate):
                receipt = await self.simulate(opts)
                self.assertEqual((receipt["source_rate"], receipt["rate"]), (6, rate))
                self.assertEqual(receipt["end_to_drain_s"], 300 / rate)
                self.assertEqual(receipt["gateway_config"]["decode_route"], policy)
                offsets = [r["offset_s"] for r in receipt["requests"]]
                self.assertEqual(receipt["schedule_sha256"],
                                 sha256(json.dumps(offsets, separators=(",", ":")).encode()).hexdigest())
        with self.assertRaisesRegex(RuntimeError, "Failed run integrity"):
            await self.simulate(["--rate", "8"], bad_header=True)

    async def simulate(self, opts, bad_header=False):
        # Exercise the CLI settings and real receipt builder without sockets or file writes.
        args = seq_replay.parse_args(["--manifest", "unused", "--output", "unused", "--arm", "prefix",
                                      "--eta-prefill-budget", "2048", "--base-port", "25320", "--repeat", "1",
                                      *opts])
        archive = gzip.compress(json.dumps(metadata()).encode())
        cfg = {}

        @asynccontextmanager
        async def gateway(mode, **kwargs):
            cfg.update(routing_policy=kwargs["routing_policy"], decode_route=kwargs["decode_routing_policy"],
                       eta_prefill_budget=kwargs["eta_prefill_budget"], prefill_prefix_aware=True,
                       protect_short_prefill=False, selective_lmcache=False)
            yield "mock"

        async def submit(http, capture, url, model, arm, workers, row, epoch, salt):
            route = {} if bad_header else {"x-decode-policy": cfg["decode_route"]}
            return dict(route=route, offset_s=row["offset_s"], actual_offset_s=row["offset_s"],
                        done=epoch + row["offset_s"], error=None, http=200)

        def counters(count):
            return {str(port): {replay_bench.TRANSFER[0]: count} for port in (25323, 25324)}

        info = {"healthy": True, "data": [{"id": args.model}]}
        args.manifest = SimpleNamespace(read_bytes=lambda: archive)
        with (patch.object(sys, "path", sys.path.copy()), redirect_stdout(io.StringIO()),
              patch.object(seq_replay, "TRACE_SHA", sha256(archive).hexdigest()),
              patch.object(pd_gateway, "running_gateway", gateway),
              patch.object(replay_bench, "get_json", return_value=info),
              patch.object(replay_bench, "drain", side_effect=[(cfg, counters(0)), (cfg, counters(1))]),
              patch.object(replay_bench, "submit", submit), patch.object(seq_replay, "extra_metrics", return_value={}),
              patch.object(replay_bench, "save") as save):
            await seq_replay.run(args)
        return save.call_args.args[1]


if __name__ == "__main__":
    unittest.main()
