from collections import Counter

import pytest

from mock_erp.faults import FaultInjector


def sequence(rate: float, seed: int, n: int = 500) -> list[str]:
    injector = FaultInjector(rate, seed)
    return [injector.next_fault() for _ in range(n)]


def test_rate_zero_never_fails() -> None:
    assert set(sequence(0.0, seed=1)) == {"ok"}


def test_rate_one_always_fails_both_ways() -> None:
    assert set(sequence(1.0, seed=1)) == {"error", "slow"}


def test_rate_is_roughly_respected() -> None:
    counts = Counter(sequence(0.3, seed=42, n=5000))
    assert 0.27 < (counts["error"] + counts["slow"]) / 5000 < 0.33
    assert 0.4 < counts["error"] / (counts["error"] + counts["slow"]) < 0.6


def test_same_seed_replays_the_same_faults() -> None:
    assert sequence(0.5, seed=7) == sequence(0.5, seed=7)
    assert sequence(0.5, seed=7) != sequence(0.5, seed=8)


@pytest.mark.parametrize("rate", [-0.1, 1.5])
def test_invalid_rate_rejected(rate: float) -> None:
    with pytest.raises(ValueError):
        FaultInjector(rate)
