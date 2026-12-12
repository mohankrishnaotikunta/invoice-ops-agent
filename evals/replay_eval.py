"""Replayed extraction eval, for CI: no model, no API key, no cost.

    uv run python evals/replay_eval.py [--min-accuracy 0.9]

Extracts the 60 synthetic invoices (data/invoices/, made by `tasks.py seed`) with the recorded
model answers in tests/fixtures/llm/synthetic_extraction.json and compares them with the answer
keys in data/golden/. Exits 1 when the share of (invoice, field) pairs extracted correctly is
below EVAL_MIN_EXTRACTION_ACCURACY (config, default 0.90), and 2 when a recorded answer is
missing: the prompt or schema changed, so re-record with scripts/record_eval_fixture.py.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.extract import extract_document  # noqa: E402
from app.llm import LLMError, ReplayClient  # noqa: E402
from app.log import configure_logging  # noqa: E402
from app.ocr import read_document  # noqa: E402
from evals.metrics import field_accuracy  # noqa: E402
from scripts.extraction_accuracy import FIELDS, field_matches  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "llm" / "synthetic_extraction.json"


MODEL = "qwen2.5:7b"  # the model that gave the recorded answers


def score(
    invoices: Path = ROOT / "data" / "invoices", golden: Path = ROOT / "data" / "golden"
) -> tuple[int, int, dict[str, tuple[int, int]]]:
    """(pairs correct, pairs scored, per-field counts) over every golden invoice."""
    settings = get_settings()
    llm = ReplayClient(FIXTURE, MODEL)
    rows = []
    for key_file in sorted(golden.glob("inv_*.json")):
        key = json.loads(key_file.read_text(encoding="utf-8"))
        pdf = invoices / key["file"]
        result = extract_document(
            read_document(pdf.read_bytes()), llm, None, settings.ocr_min_confidence
        )
        rows.append(field_matches(result.invoice, key["expected_fields"]))
    per_field = field_accuracy(rows)
    return (
        sum(c for c, _ in per_field.values()),
        sum(n for _, n in per_field.values()),
        per_field,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--min-accuracy", type=float, default=get_settings().eval_min_extraction_accuracy
    )
    args = parser.parse_args()
    configure_logging("WARNING")
    try:
        correct, total, per_field = score()
    except LLMError as exc:
        print(f"Replay fixture out of date: {exc}. Run scripts/record_eval_fixture.py.")
        return 2
    accuracy = correct / total if total else 0.0
    for name in FIELDS:
        c, n = per_field[name]
        print(f"  {name:<22}{100 * c / n:5.1f}% ({c}/{n})")
    print(
        f"extraction accuracy {100 * accuracy:.1f}% ({correct}/{total}); "
        f"minimum {100 * args.min_accuracy:.1f}%"
    )
    if accuracy < args.min_accuracy:
        print("FAIL: extraction accuracy dropped below the threshold")
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
