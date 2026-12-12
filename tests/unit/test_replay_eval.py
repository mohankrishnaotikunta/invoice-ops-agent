"""The replayed extraction eval that CI runs: no model, no API key, a hard accuracy floor."""

from pathlib import Path

import pytest

from app.config import Settings
from evals import replay_eval

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"


def test_the_threshold_is_configurable_and_sane() -> None:
    assert 0.5 <= Settings(_env_file=None).eval_min_extraction_accuracy <= 1.0
    assert (
        Settings(_env_file=None, eval_min_extraction_accuracy=0.8).eval_min_extraction_accuracy
        == 0.8
    )


@pytest.mark.parametrize(("correct", "expected_exit"), [(560, 0), (539, 1)])
def test_exit_code_follows_the_threshold(monkeypatch, correct, expected_exit) -> None:  # type: ignore[no-untyped-def]
    fields = {name: (1, 1) for name in replay_eval.FIELDS}
    monkeypatch.setattr(replay_eval, "score", lambda: (correct, 600, fields))
    monkeypatch.setattr("sys.argv", ["replay_eval", "--min-accuracy", "0.9"])
    assert replay_eval.main() == expected_exit


def test_a_missing_recorded_answer_is_reported_not_scored(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.llm import LLMError

    def boom():  # type: ignore[no-untyped-def]
        raise LLMError("no recorded response for this request")

    monkeypatch.setattr(replay_eval, "score", boom)
    monkeypatch.setattr("sys.argv", ["replay_eval"])
    assert replay_eval.main() == 2


def test_the_recorded_answers_cover_every_synthetic_invoice() -> None:
    invoices = ROOT / "data" / "invoices"
    if not list(invoices.glob("inv_*.pdf")):
        pytest.skip("no generated invoices: run `tasks.py seed` (CI generates them)")
    correct, total, _ = replay_eval.score()  # raises LLMError if the prompt changed
    assert total == 600 and correct / total >= Settings(_env_file=None).eval_min_extraction_accuracy


def test_ci_never_uses_a_paid_api() -> None:
    if not CI.exists():
        pytest.skip("no workflow file")
    text = CI.read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY" not in text and "LLM_PROVIDER: ollama" in text
    assert "REQUIRE_DB" in text and "evals/replay_eval.py" in text
