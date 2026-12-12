"""CPU-only tests. Run with the gateway's Python and aiohttp dependency."""
import asyncio
from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pd_gateway import PrefillPool
from prefill_eta import PrefillETA


class PredictorTests(unittest.TestCase):
    def test_chunks_and_reusable_blocks(self):
        eta = PrefillETA((1, 2), 512)
        cost = lambda tokens, cached: eta.predict(1, tokens, cached, 0).service_ms
        self.assertGreater(cost(513, 0) - cost(512, 0), 149)
        self.assertEqual(cost(768, 256), cost(512, 0))
        self.assertGreater(cost(256, 256), 0)
        self.assertEqual(eta.predict(2, 512, 0, 1).wait_ms, 0)

    def test_stale_predictions_and_reordered_completions(self):
        eta = PrefillETA((1,), 1024)
        a, b = ExitStack(), ExitStack()
        first = eta.predict(1, 160, 0, 0)
        a.enter_context(eta.track(first, 0))
        second = eta.predict(1, 32, 0, .02)
        self.assertAlmostEqual(second.wait_ms, first.service_ms - 20)
        b.enter_context(eta.track(second, .02))
        self.assertGreater(eta.predict(1, 32, 0, .03).wait_ms, second.wait_ms)
        b.close()
        self.assertAlmostEqual(eta.predict(1, 32, 0, .03).wait_ms, first.service_ms - 30)
        self.assertGreater(eta.predict(1, 32, 0, 60).wait_ms, 0)
        a.close()
        self.assertFalse(eta.queues[1])

    def test_tail_cancellation_preserves_older_reservations_after_overrun(self):
        eta = PrefillETA((1,), 512)
        with patch("prefill_eta.perf_counter", return_value=.501), ExitStack() as older:
            for now in (0, .5):
                job = eta.predict(1, 64, 0, now)
                older.enter_context(eta.track(job, now))
            before = eta.predict(1, 64, 0, .501)
            with eta.track(before, .501):
                self.assertGreater(eta.predict(1, 64, 0, .501).wait_ms, before.wait_ms)
            self.assertAlmostEqual(eta.predict(1, 64, 0, .501).wait_ms, before.wait_ms)

    def test_only_idle_usable_observations_train_model(self):
        eta = PrefillETA((1,), 1024)
        first = eta.predict(1, 768, 0, 0)
        with eta.track(first, 0):
            second = eta.predict(1, 768, 0, .01)
            eta.observe(second, 768, 0, 300)
            for cached in (None, -1, 768, True):
                eta.observe(first, 768, cached, 300)
            self.assertEqual(eta.samples, 0)
            eta.observe(first, 768, 256, 150)
            self.assertEqual(eta.samples, 1)
            self.assertLess(eta.predict(1, 768, 0, 0).service_ms, first.service_ms)


class PoolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pool = PrefillPool((1, 2), "least_inflight", prefix_aware=True, eta_prefill_budget=512)

    async def test_cancel_and_retry(self):
        pool = self.pool
        with self.assertRaises(asyncio.CancelledError):
            async with pool.reserve_input(64, protect_short=False, blocks=()) as (peer, _, _, estimate):
                self.assertEqual(estimate.port, peer.port)
                raise asyncio.CancelledError
        self.assertTrue(all(not q for q in pool.eta.queues.values()))
        self.assertTrue(all(p.inflight == p.pending_input_tokens == 0 for p in pool.peers))

    async def test_cache_affinity_and_elapsed_time(self):
        pool = self.pool
        with patch("pd_gateway.perf_counter", return_value=0.0) as clock:
            pool.remember(2, "worker2", (b"x", b"y"))
            with pool.reserve_prefill(900, (b"x", b"y")) as (chosen, hit, pred):
                self.assertEqual((chosen.port, hit), (2, 512))
                clock.return_value = .14
                with pool.reserve_prefill(768, (b"x", b"y")) as (target, _, next_pred):
                    self.assertEqual(target.port, 2)
                    self.assertAlmostEqual(next_pred.wait_ms, pred.service_ms - 140)
                with pool.reserve_prefill(128, ()) as (other, _, _):
                    self.assertEqual(other.port, 1)

    async def test_long_gate_and_rollback(self):
        pool = self.pool
        async with pool.reserve_input(2048, protect_short=True, blocks=()) as (long, _, _, _):
            async with pool.reserve_input(192, protect_short=True, blocks=()) as (short, _, _, _):
                self.assertIsNot(short, long)
        self.assertFalse(pool.long_slot.locked())
        self.assertTrue(all(not q for q in pool.eta.queues.values()))

    async def test_default_and_invalid_configs(self):
        pool = PrefillPool((1, 2), "least_inflight", prefix_aware=True)
        with pool.reserve_prefill(320, ()) as (p1, _, prediction):
            self.assertIsNone(prediction)
            with pool.reserve_prefill(320, ()) as (p2, _, _):
                self.assertIsNot(p1, p2)
        for ports, policy, prefix in [((1,), "least_inflight", True),
                                       ((1, 2), "round_robin", True),
                                       ((1, 2), "least_inflight", False)]:
            with self.assertRaises(ValueError):
                PrefillPool(ports, policy, prefix_aware=prefix, eta_prefill_budget=512)


if __name__ == "__main__":
    unittest.main()
