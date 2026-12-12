"""Online estimates of Prefill response times for a homogeneous P/D fleet.

Only completed zero-backlog requests train the shared service-time model.
The virtual queue models serialized work, not the scheduler's internal GPU
timeline. In particular, co-batched requests can finish sooner than predicted.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math
from time import perf_counter


@dataclass(frozen=True, eq=False)
class Prediction:
    port: int
    wait_ms: float
    service_ms: float
    inflight: int

    @property
    def total_ms(self):
        return self.wait_ms + self.service_ms


class PrefillETA:
    """One predictor per gateway. All methods run on its asyncio event loop."""

    def __init__(self, ports, budget):
        if type(budget) is not int or budget <= 0:
            raise ValueError("A positive Prefill token budget is required")
        self.budget = budget
        # H20 starting estimates in ms. Both coefficients adapt online.
        self.step_ms = 150.0
        self.per_ktok_ms = 55.0
        self.samples = 0
        self.queues = {port: {} for port in ports}

    def _features(self, tokens, cached):
        remaining = max(1, tokens - max(0, cached))
        chunks = (remaining + self.budget - 1) // self.budget
        return chunks, remaining / 1024.0

    def predict(self, port, tokens, cached, now):
        chunks, ktok = self._features(tokens, cached)
        service = self.step_ms * chunks + self.per_ktok_ms * ktok
        queue = self.queues[port]
        wait = 0.0
        if queue:
            # A late request is still in flight. Give it a small residual
            # rather than treating that replica as idle.
            end = next(reversed(queue.values()))
            wait = max(0.2 * self.step_ms, (end - now) * 1000.0)
        return Prediction(port, wait, service, len(queue))

    @contextmanager
    def track(self, prediction, now):
        queue = self.queues[prediction.port]
        queue[prediction] = now + prediction.total_ms / 1000.0
        try:
            yield
        finally:
            # The next reservation can start immediately once the head has
            # left. Out-of-order completion must not delay the older jobs.
            jobs = list(queue)
            index = jobs.index(prediction)
            del queue[prediction]
            if index + 1 < len(jobs):
                finish = perf_counter()
                if index:
                    finish = max(finish, queue[jobs[index - 1]])
                for job in jobs[index + 1:]:
                    finish += job.service_ms / 1000.0
                    queue[job] = finish

    def observe(self, prediction, tokens, cached, elapsed_ms):
        if (prediction.inflight or type(cached) is not int or not 0 <= cached < tokens
                or not math.isfinite(elapsed_ms) or elapsed_ms <= 0):
            return
        chunks, ktok = self._features(tokens, cached)
        # Normalized least-mean-squares update with a bounded error to limit
        # sensitivity to pauses. Require a nonnegative cost per extra token.
        estimate = self.step_ms * chunks + self.per_ktok_ms * ktok
        error = max(-estimate * 0.5, min(elapsed_ms - estimate, estimate * 0.5))
        gain = 0.12 * error / (chunks ** 2 + ktok ** 2)
        self.step_ms = max(1.0, self.step_ms + gain * chunks)
        self.per_ktok_ms = max(0.0, self.per_ktok_ms + gain * ktok)
        self.samples += 1
