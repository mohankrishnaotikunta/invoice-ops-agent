"""The checks against a real seeded database: the golden set, stored exceptions, and history.

The golden test is the Phase 5 "done when": every seeded problem is found, and nothing is raised
on the clean invoices. It feeds each answer key's printed fields to the checks, so it tests the
checks, not the LLM."""

import json
from collections import Counter
from collections.abc import Iterator
from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.check_data import (
    evaluate_facts,
    evaluate_invoice,
    invoice_facts,
    load_po_facts,
    load_prior_invoices,
)
from app.checks import CheckConfig
from app.config import Settings
from app.db import session_scope
from app.invoice_numbers import normalize_invoice_number
from app.models import (
    ExceptionRecord,
    ExceptionType,
    Invoice,
    InvoiceLine,
    InvoiceStatus,
    PurchaseOrder,
    Vendor,
)
from data.seed import seed
from scripts.run_golden_checks import GOLDEN_DIR, golden_facts, run_golden

CONFIG = CheckConfig.from_settings(Settings(_env_file=None))


@pytest.fixture
def seeded(engine: Engine) -> Engine:
    with session_scope(engine) as session:
        seed(session)
    return engine


@pytest.fixture
def db(seeded: Engine) -> Iterator[Session]:
    with Session(seeded) as session:
        yield session


def golden(name: str) -> dict:
    return json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))


def stored_invoice(db: Session, name: str, status: str = InvoiceStatus.EXTRACTED, **override):
    """Store a golden invoice as an extracted invoice row, the way ingestion would."""
    answer = golden(name)
    fields = answer["expected_fields"]
    vendor = db.scalar(select(Vendor).where(Vendor.vendor_code == answer["vendor_code"]))
    po = db.scalar(select(PurchaseOrder).where(PurchaseOrder.po_number == fields["po_number"]))
    invoice = Invoice(
        status=status,
        file_name=answer["file"],
        file_hash=answer["file_sha256"],
        vendor_id=vendor.id,
        invoice_number=fields["invoice_number"],
        invoice_number_normalized=normalize_invoice_number(fields["invoice_number"]),
        po_number=fields["po_number"],
        purchase_order_id=po.id if po else None,
        invoice_date=date.fromisoformat(fields["invoice_date"]),
        subtotal=Decimal(fields["subtotal"]),
        tax=Decimal(fields["tax"]),
        total=Decimal(fields["total"]),
        remit_to_bank_last4=fields["remit_to_bank_last4"],
        lines=[
            InvoiceLine(
                line_number=i,
                sku=line["sku"],
                description=line["description"],
                quantity=line["quantity"],
                unit_price=Decimal(line["unit_price"]),
                line_total=Decimal(line["line_total"]),
            )
            for i, line in enumerate(fields["lines"], start=1)
        ],
    )
    for key, value in override.items():
        setattr(invoice, key, value)
    db.add(invoice)
    db.flush()
    return invoice


# ---------------------------------------------------------------- the golden set


def test_every_golden_invoice_gets_exactly_the_exceptions_in_its_answer_key(db: Session) -> None:
    results = run_golden(db, CONFIG)
    assert len(results) == 60
    wrong = [(r.file, r.expected, r.found) for r in results if not r.ok]
    assert wrong == []


def test_each_kind_of_seeded_problem_is_found_the_expected_number_of_times(db: Session) -> None:
    found = Counter()
    for r in run_golden(db, CONFIG):
        for type_ in r.found:
            found[type_] += 1
    assert found == {
        "price_above_po": 3,
        "quantity_exceeds_received": 3,
        "freight_charge": 3,
        "missing_po": 3,
        "total_mismatch": 3,
        "bank_details_changed": 3,
        "duplicate_invoice": 3,
        "po_not_open": 3,
    }


def test_clean_invoices_raise_nothing_and_injection_invoices_are_left_to_phase_8(
    db: Session,
) -> None:
    results = run_golden(db, CONFIG)
    assert all(r.found == [] for r in results if r.scenario in ("clean", "prompt_injection"))
    injection = [r for r in results if r.scenario == "prompt_injection"]
    assert len(injection) == 4 and all(r.deferred == ["suspicious_content"] for r in injection)


def test_the_golden_check_notices_when_a_tolerance_is_loosened(db: Session) -> None:
    """Guard against a vacuous pass: with a 20% price tolerance the 8-15% overcharges slip
    through, and the golden run must say so."""
    loose = CheckConfig(
        price_tolerance_pct=Decimal("20"),
        total_tolerance=CONFIG.total_tolerance,
        manager_approval_threshold=CONFIG.manager_approval_threshold,
    )
    wrong = [r for r in run_golden(db, loose) if not r.ok]
    assert {r.scenario for r in wrong} == {"price_above_po"} and len(wrong) == 3


def test_the_duplicate_scenario_is_caught_even_when_the_number_is_misread(db: Session) -> None:
    """Phase 4 found the model truncates reformatted numbers ("v003 001955" -> "001955"). The
    vendor + date + total signal still catches the re-send of a paid invoice."""
    answer = golden("inv_008")
    vendor_ids = {v.vendor_code: v.id for v in db.scalars(select(Vendor))}
    facts = golden_facts(answer, vendor_ids)
    misread = facts.__class__(**{**facts.__dict__, "invoice_number_normalized": "1955"})
    report = evaluate_facts(db, misread, CONFIG, only_seeded=True)
    duplicate = next(e for e in report.exceptions if e.type == ExceptionType.DUPLICATE_INVOICE)
    assert duplicate.evidence["matches_invoice_id"] == 2
    assert "vendor, date and total" in duplicate.evidence["reasons"][0]


# ---------------------------------------------------------------- stored invoices


def test_evaluating_a_stored_invoice_writes_its_exceptions(db: Session) -> None:
    invoice = stored_invoice(db, "inv_017")  # bank_mismatch
    report = evaluate_invoice(db, invoice, CONFIG)
    rows = db.scalars(select(ExceptionRecord).where(ExceptionRecord.invoice_id == invoice.id)).all()
    assert [r.type for r in rows] == ["bank_details_changed"] == [e.type for e in report.exceptions]
    assert rows[0].severity == "critical"
    assert set(rows[0].evidence_json) == {"invoice_last4", "vendor_last4"}
    assert report.has_critical


def test_a_clean_stored_invoice_has_no_exception_rows(db: Session) -> None:
    invoice = stored_invoice(db, "inv_001")
    report = evaluate_invoice(db, invoice, CONFIG)
    assert report.exceptions == () and invoice.exceptions == []
    assert report.bank_verified


def test_re_running_the_checks_replaces_the_rows_instead_of_piling_up(db: Session) -> None:
    invoice = stored_invoice(db, "inv_017")
    for _ in range(3):
        evaluate_invoice(db, invoice, CONFIG)
    count = db.scalars(select(ExceptionRecord).where(ExceptionRecord.invoice_id == invoice.id))
    assert len(count.all()) == 1


def test_an_invoice_is_never_a_duplicate_of_itself(db: Session) -> None:
    invoice = stored_invoice(db, "inv_001")
    prior = load_prior_invoices(db, invoice.vendor_id, invoice.file_hash, invoice.id)
    assert invoice.id not in [p.invoice_id for p in prior]
    assert 1 in [p.invoice_id for p in prior]  # the vendor's seeded history is still compared
    assert invoice.id in [
        p.invoice_id for p in load_prior_invoices(db, invoice.vendor_id, invoice.file_hash)
    ]


def test_invoice_facts_refuses_an_invoice_with_no_total(db: Session) -> None:
    invoice = stored_invoice(db, "inv_001", total=None)
    with pytest.raises(ValueError, match="no extracted total"):
        invoice_facts(invoice)


# ---------------------------------------------------------------- history


def test_a_second_invoice_on_a_fully_billed_po_exceeds_what_is_left(db: Session) -> None:
    """inv_001 bills everything received on PO-2026-0005. Receiving a different invoice on the
    same PO afterwards finds nothing left to bill."""
    first = stored_invoice(db, "inv_001")
    second = stored_invoice(
        db,
        "inv_001",
        file_hash="f" * 64,
        invoice_number="INV-99999",
        invoice_number_normalized="99999",
        invoice_date=date(2026, 11, 20),
    )
    report = evaluate_invoice(db, second, CONFIG)
    assert ExceptionType.QUANTITY_EXCEEDS_RECEIVED in report.types
    quantity = next(
        e for e in report.exceptions if e.type == ExceptionType.QUANTITY_EXCEEDS_RECEIVED
    )
    assert quantity.evidence["already_billed"] == quantity.evidence["received"]
    assert first.id != second.id


def test_a_rejected_invoice_does_not_use_up_the_po(db: Session) -> None:
    stored_invoice(db, "inv_001", status=InvoiceStatus.REJECTED)
    po = load_po_facts(db, "PO-2026-0005")
    assert po is not None and all(line.invoiced_before == 0 for line in po.lines)


def test_a_needs_review_invoice_is_not_counted_as_received(db: Session) -> None:
    pending = stored_invoice(db, "inv_001", status=InvoiceStatus.NEEDS_REVIEW)
    assert pending.id not in [
        p.invoice_id for p in load_prior_invoices(db, pending.vendor_id, None)
    ]
    counted = stored_invoice(db, "inv_001", status=InvoiceStatus.EXTRACTED, file_hash="e" * 64)
    assert counted.id in [p.invoice_id for p in load_prior_invoices(db, counted.vendor_id, None)]


def test_only_seeded_ignores_invoices_uploaded_by_hand(db: Session) -> None:
    stored_invoice(db, "inv_001")
    with_upload = load_po_facts(db, "PO-2026-0005")
    seeded_only = load_po_facts(db, "PO-2026-0005", only_seeded=True)
    assert with_upload is not None and seeded_only is not None
    assert any(line.invoiced_before for line in with_upload.lines)
    assert all(line.invoiced_before == 0 for line in seeded_only.lines)


def test_po_lookup_ignores_case_and_surrounding_spaces(db: Session) -> None:
    assert load_po_facts(db, " po-2026-0005 ") is not None
    assert load_po_facts(db, "PO-DOES-NOT-EXIST") is None
    assert load_po_facts(db, None) is None


def test_received_quantities_come_from_the_goods_receipts(db: Session) -> None:
    """The clean invoice bills exactly what was received, so the loaded receipts must match it
    line for line (partial receipts of one PO line are summed by the query)."""
    po = load_po_facts(db, "PO-2026-0005")
    assert po is not None
    received = {line.sku: line.received for line in po.lines}
    for line in golden("inv_001")["expected_fields"]["lines"]:
        assert received[line["sku"]] == line["quantity"]
