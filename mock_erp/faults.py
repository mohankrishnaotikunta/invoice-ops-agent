"""Fault injection: makes the mock ERP behave like a flaky real one.

With probability `failure_rate`, a request is faulty, in one of two ways (50/50):
- "error": answer 503 immediately. Nothing was done; a retry is safe.
- "slow":  do the work, then wait `slow_seconds` before answering. With a 3 s client timeout,
           the caller gives up even though the payment WAS posted. That is the case
           idempotency keys exist for: the retry must get the original payment back.
The RNG is seeded, so a test can replay the exact same sequence of faults.
"""

import random
from typing import Literal

Fault = Literal["ok", "error", "slow"]


class FaultInjector:
    def __init__(self, failure_rate: float, seed: int | None = None) -> None:
        if not 0.0 <= failure_rate <= 1.0:
            raise ValueError(f"failure_rate must be between 0 and 1, got {failure_rate}")
        self.failure_rate = failure_rate
        self._rng = random.Random(seed)

    def next_fault(self) -> Fault:
        if self._rng.random() >= self.failure_rate:
            return "ok"
        return "error" if self._rng.random() < 0.5 else "slow"
