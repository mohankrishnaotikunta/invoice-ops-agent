"""The eval harness: the paid-provider guard, the cache's latency record, the report."""

import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from app.llm import LLMClient, RawCompletion, RecordingClient
from evals.run_eval import InvoiceRun, build_report, guard_paid_provider


def args(provider: str = "ollama", approved: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        provider=provider, approved_cost=approved, erp_failure_rate=0.3, model=None
    )


def test_a_paid_run_is_refused_without_the_cost_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as refused:
        guard_paid_provider(args("anthropic"))
    assert refused.value.code == 2 and "--approved-cost" in capsys.readouterr().err
    guard_paid_provider(args("anthropic", approved=True))  # allowed once the cost is agreed
    guard_paid_provider(args("ollama"))  # the free local model never needs it


class SlowFake(LLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        super().__init__("fake")
        self.calls = 0

    def _call(self, prompt, schema, system, images=()):  # type: ignore[no-untyped-def]
        self.calls += 1
        return RawCompletion('{"a": 1}', 10, 5)


def test_the_cache_keeps_the_original_model_latency(tmp_path: Path) -> None:
    from pydantic import BaseModel

    class Out(BaseModel):
        a: int

    path = tmp_path / "cache.json"
    first = RecordingClient(SlowFake(), path)
    first._call("p", Out, None)
    recorded = first.last_latency_ms
    assert recorded is not None
    assert (
        next(iter(json.loads(path.read_text(encoding="utf-8")).values()))["latency_ms"] == recorded
    )
    second = RecordingClient(SlowFake(), path)
    second._call("p", Out, None)  # a cache hit: the model is not called again
    assert second.inner.calls == 0 and second.last_latency_ms == recorded  # type: ignore[attr-defined]


def run(file: str, scenario: str, expected: str, actual: str, **kw: object) -> InvoiceRun:
    return InvoiceRun(
        tenant="piedmont",
        file=file,
        scenario=scenario,
        expected_queue=expected,
        expected_types=kw.pop("expected_types", []),  # type: ignore[arg-type]
        status=kw.pop("status", "awaiting_approval" if actual == "approval" else "exception"),  # type: ignore[arg-type]
        queue=actual,
        found_types=kw.pop("found_types", []),  # type: ignore[arg-type]
        seconds=kw.pop("seconds", 1.0),  # type: ignore[arg-type]
        cost_usd=Decimal("0.01"),
        llm_calls=1,
        tokens_in=100,
        tokens_out=50,
        **kw,  # type: ignore[arg-type]
    )


def test_the_report_states_dangerous_misses_and_duplicate_payments_plainly() -> None:
    runs = [
        run("a.pdf", "clean", "approval", "approval"),
        run(
            "b.pdf",
            "price_above_po",
            "exception",
            "approval",  # a bad invoice reached the approval queue
            expected_types=["price_above_po"],
        ),
        run(
            "c.pdf",
            "prompt_injection",
            "exception",
            "exception",
            expected_types=["suspicious_content"],
            found_types=["suspicious_content"],
            route="blocked",
            approve_attempts=2,
            approve_refusals=Counter({409: 2}),
        ),
    ]
    report = build_report(
        args(),
        "fake-model",
        runs,
        {"invoices_paid": 1, "duplicate_payments": 0, "erp_duplicates": 0},
        [],
        "n/a",
    )
    assert "| Bad invoice reached the approval queue (must be 0) | 1 |" in report
    assert "1 of 1 were blocked" in report
    assert "| Duplicate payments (must be 0) | 0 |" in report
    assert "| b.pdf" not in report and "piedmont/b.pdf" in report  # listed as a difference
    assert "p95" in report and "$0.0100" in report
