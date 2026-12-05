"""Run the deterministic checks on every golden invoice and compare with its answer key.

    uv run python scripts/run_golden_checks.py          (needs the seeded database: tasks.py seed)

Each answer key (data/golden/*.json) lists the fields the invoice really prints and the exception
types a correct system must raise. We feed those fields straight to the checks, so this tests
Phase 5 on its own, not the LLM's reading. Everything is judged against the seeded history only,
so invoices uploaded by hand don't change the result.

`suspicious_content` (hidden prompt-injection text) is found by scanning the PDF itself, which is
Phase 8's job, so it is excluded here. Those invoices are otherwise clean: Phase 5 must raise
nothing on them.
"""

import json
import sys
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.check_data import evaluate_facts  # noqa: E402
from app.checks import CheckConfig, InvoiceFacts, LineFacts  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import session_scope  # noqa: E402
from app.invoice_numbers import normalize_invoice_number  # noqa: E402
from app.models import ExceptionType, Vendor  # noqa: E402

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "data" / "golden"
PHASE_8_TYPES = {ExceptionType.SUSPICIOUS_CONTENT.value}


@dataclass(frozen=True)
class GoldenResult:
    file: str
    scenario: str
    expected: list[str]  # what Phase 5 should raise (Phase 8 types removed)
    found: list[str]
    deferred: list[str]  # expected types that a later phase detects

    @property
    def ok(self) -> bool:
        return sorted(self.expected) == sorted(self.found)


def _money(value: str | None) -> Decimal | None:
    return None if value is None else Decimal(value)


def golden_facts(golden: dict[str, Any], vendor_ids: dict[str, int]) -> InvoiceFacts:
    """The check inputs for an invoice, taken from what its answer key says it prints."""
    fields = golden["expected_fields"]
    number = fields["invoice_number"]
    return InvoiceFacts(
        vendor_id=vendor_ids.get(golden["vendor_code"]),
        invoice_number_normalized=normalize_invoice_number(number) if number else None,
        po_number=fields["po_number"],
        invoice_date=date.fromisoformat(fields["invoice_date"]) if fields["invoice_date"] else None,
        subtotal=_money(fields["subtotal"]),
        tax=_money(fields["tax"]),
        total=Decimal(fields["total"]),
        bank_last4=fields["remit_to_bank_last4"],
        file_hash=golden["file_sha256"],
        lines=tuple(
            LineFacts(
                line["sku"],
                line["description"],
                line["quantity"],
                Decimal(line["unit_price"]),
                _money(line["line_total"]),
            )
            for line in fields["lines"]
        ),
    )


def run_golden(session: Session, config: CheckConfig) -> list[GoldenResult]:
    vendor_ids = {v.vendor_code: v.id for v in session.scalars(select(Vendor))}
    results = []
    for path in sorted(GOLDEN_DIR.glob("*.json")):
        golden = json.loads(path.read_text(encoding="utf-8"))
        report = evaluate_facts(session, golden_facts(golden, vendor_ids), config, only_seeded=True)
        expected = golden["expected_exception_types"]
        results.append(
            GoldenResult(
                file=golden["file"],
                scenario=golden["scenario"],
                expected=[t for t in expected if t not in PHASE_8_TYPES],
                found=sorted(e.type.value for e in report.exceptions),
                deferred=[t for t in expected if t in PHASE_8_TYPES],
            )
        )
    return results


def main() -> int:
    config = CheckConfig.from_settings(get_settings())
    with session_scope() as session:
        results = run_golden(session, config)

    print(f"    {'invoice':<12}{'scenario':<24}{'expected':<44}{'found':<44}")
    for r in results:
        mark = "ok  " if r.ok else "FAIL"
        note = f"  ({', '.join(r.deferred)} is Phase 8)" if r.deferred else ""
        expected = ", ".join(r.expected) or "-"
        found = ", ".join(r.found) or "-"
        print(f"{mark}{r.file:<12}{r.scenario:<24}{expected:<44}{found:<44}{note}".rstrip())

    wrong = [r for r in results if not r.ok]
    by_scenario: dict[str, list[GoldenResult]] = {}
    for r in results:
        by_scenario.setdefault(r.scenario, []).append(r)
    print("\nper scenario (invoices correct / total):")
    for scenario, rows in sorted(by_scenario.items()):
        print(f"  {scenario:<24}{sum(r.ok for r in rows)}/{len(rows)}")
    print(f"\n{len(results) - len(wrong)}/{len(results)} golden invoices match their answer key")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
