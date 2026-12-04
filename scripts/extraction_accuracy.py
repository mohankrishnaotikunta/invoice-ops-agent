"""Per-field extraction accuracy against the golden answer keys.

    uv run python scripts/extraction_accuracy.py            (Ollama by default; free)
    uv run python scripts/extraction_accuracy.py --limit 10
    uv run python scripts/extraction_accuracy.py --no-cache

Runs the real extraction pipeline (`extract_invoice`) on every invoice that has an answer key in
data/golden/, and prints, for each field, the share of invoices where it was extracted exactly
right. An invoice that ends in `needs_review` counts as wrong on every field: routing to a
human is the safe outcome, but it is not a correct extraction.

Comparison rules: vendor name ignores case and spacing; money compares as Decimal (1284.5 ==
1284.50); everything else must match exactly, including null for "not printed".

LLM responses are cached in data/cache/ (keyed by model + exact prompt), so re-runs are instant
and a prompt change re-queries automatically.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.extract import InvoiceDraft, extract_invoice, read_pdf_text  # noqa: E402
from app.llm import LLMClient, RecordingClient, get_llm_client  # noqa: E402
from app.log import configure_logging  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "data" / "golden"
INVOICE_DIR = ROOT / "data" / "invoices"
CACHE_DIR = ROOT / "data" / "cache"

FIELDS = [
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "po_number",
    "subtotal",
    "tax",
    "total",
    "remit_to_bank_last4",
    "line_count",
    "lines_exact",
]


def _squash(text: str | None) -> str | None:
    return None if text is None else re.sub(r"\s+", " ", text).strip().lower()


def _money(value: Any) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def field_matches(got: InvoiceDraft | None, expected: dict[str, Any]) -> dict[str, bool]:
    """Which fields were extracted exactly right. All False when there is no extraction."""
    if got is None:
        return dict.fromkeys(FIELDS, False)
    exp_lines = expected["lines"]
    lines_exact = len(got.lines) == len(exp_lines) and all(
        g.sku == e["sku"]
        and g.quantity == e["quantity"]
        and g.unit_price == _money(e["unit_price"])
        and g.line_total == _money(e["line_total"])
        for g, e in zip(got.lines, exp_lines, strict=False)
    )
    return {
        "vendor_name": _squash(got.vendor_name) == _squash(expected["vendor_name"]),
        "invoice_number": got.invoice_number.strip() == expected["invoice_number"],
        "invoice_date": got.invoice_date.isoformat() == expected["invoice_date"],
        "po_number": got.po_number == expected["po_number"],
        "subtotal": got.subtotal == _money(expected["subtotal"]),
        "tax": got.tax == _money(expected["tax"]),
        "total": got.total == _money(expected["total"]),
        "remit_to_bank_last4": got.remit_to_bank_last4 == expected["remit_to_bank_last4"],
        "line_count": len(got.lines) == len(exp_lines),
        "lines_exact": lines_exact,
    }


def evaluate(llm: LLMClient, limit: int | None) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(GOLDEN_DIR.glob("inv_*.json"))[:limit]:
        golden = json.loads(path.read_text(encoding="utf-8"))
        text = read_pdf_text((INVOICE_DIR / golden["file"]).read_bytes())
        result = extract_invoice(text, llm)
        matches = field_matches(result.invoice, golden["expected_fields"])
        rows.append(
            {
                "file": golden["file"],
                "layout": golden["layout"],
                "scenario": golden["scenario"],
                "status": result.status,
                "attempts": result.attempts,
                "matches": matches,
                "wrong": [f for f, ok in matches.items() if not ok],
            }
        )
        print(f"  {golden['file']}  {result.status:<12} wrong: {rows[-1]['wrong'] or '-'}")
    return rows


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:5.1f}%" if d else "  n/a"


def report(rows: list[dict[str, Any]], model: str) -> None:
    n = len(rows)
    print(f"\nExtraction accuracy: synthetic PDFs, model {model}, {n} invoices")
    statuses = Counter(r["status"] for r in rows)
    print(
        f"  status: {dict(statuses)}   first-attempt: "
        f"{sum(r['attempts'] == 1 and r['status'] == 'extracted' for r in rows)}/{n}"
    )
    by_layout: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_layout[r["layout"]].append(r)
    layouts = sorted(by_layout)
    header = f"  {'field':<22}{'all':>8}" + "".join(f"{'layout ' + lay:>11}" for lay in layouts)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for field in FIELDS:
        cells = [pct(sum(r["matches"][field] for r in rows), n)]
        cells += [
            pct(sum(r["matches"][field] for r in by_layout[lay]), len(by_layout[lay]))
            for lay in layouts
        ]
        print(f"  {field:<22}{cells[0]:>8}" + "".join(f"{c:>11}" for c in cells[1:]))
    all_right = sum(not r["wrong"] for r in rows)
    print(f"  {'every field right':<22}{pct(all_right, n):>8}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--json", type=Path, help="also write per-invoice results here")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING")
    if settings.llm_provider == "anthropic":
        print("This script defaults to the free local model. Run evals with Claude in Phase 10.")
        return 2
    llm: LLMClient = get_llm_client(settings)
    if not args.no_cache:
        cache = CACHE_DIR / f"llm_{settings.model_name.replace(':', '_')}.json"
        llm = RecordingClient(llm, cache)

    rows = evaluate(llm, args.limit)
    report(rows, settings.model_name)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
