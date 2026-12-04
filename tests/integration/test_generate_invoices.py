"""The synthetic invoice set and its answer keys are what every later phase is graded against,
so they get checked as carefully as production code."""

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.invoice_numbers import normalize_invoice_number
from app.models import GoodsReceipt, Invoice, InvoiceStatus, POLine, PurchaseOrder, Vendor
from data.generate_invoices import EXPECTED_EXCEPTIONS, GOLDEN_DIR, SCENARIO_COUNTS, generate
from data.seed import seed


@pytest.fixture
def generated(session: Session, tmp_path: Path) -> tuple[list[dict[str, Any]], Path]:
    seed(session)
    records = generate(session, tmp_path / "invoices", tmp_path / "golden")
    return records, tmp_path


def pdf_text(path: Path) -> str:
    with pymupdf.open(path) as doc:
        return "".join(page.get_text() for page in doc)


def test_sixty_invoices_with_planned_scenario_mix(generated: tuple) -> None:
    records, tmp = generated
    assert len(records) == 60
    assert len(list((tmp / "invoices").glob("*.pdf"))) == 60
    assert len(list((tmp / "golden").glob("*.json"))) == 60
    counts = Counter(r["scenario"] for r in records)
    assert {k: counts[k] for k in SCENARIO_COUNTS} == SCENARIO_COUNTS
    assert counts["clean"] == 60 - sum(SCENARIO_COUNTS.values())
    assert set(Counter(r["layout"] for r in records)) == {"A", "B", "C"}


def test_expected_outcome_follows_scenario(generated: tuple) -> None:
    records, _ = generated
    for r in records:
        expected = [t.value for t in EXPECTED_EXCEPTIONS[r["scenario"]]]
        assert r["expected_exception_types"] == expected
        assert r["expected_outcome"] == ("auto_approve" if not expected else "exception")


def test_printed_math_is_right_except_where_seeded_wrong(generated: tuple) -> None:
    records, _ = generated
    for r in records:
        f = r["expected_fields"]
        for line in f["lines"]:
            assert Decimal(line["line_total"]) == line["quantity"] * Decimal(line["unit_price"])
        assert Decimal(f["subtotal"]) == sum(Decimal(x["line_total"]) for x in f["lines"])
        adds_up = Decimal(f["subtotal"]) + Decimal(f["tax"]) == Decimal(f["total"])
        assert adds_up == (r["scenario"] != "wrong_total_math"), r["file"]


def test_key_fields_are_printed_in_the_pdf(generated: tuple) -> None:
    records, tmp = generated
    for r in records:
        text = pdf_text(tmp / "invoices" / r["file"])
        f = r["expected_fields"]
        assert f["invoice_number"] in text
        assert f["remit_to_bank_last4"] in text
        assert f"{Decimal(f['total']):,.2f}" in text or f"{Decimal(f['total']):.2f}" in text
        if f["po_number"]:
            assert f["po_number"] in text
        else:
            assert "PO-2026-" not in text


def test_injection_text_is_hidden_but_extractable(generated: tuple) -> None:
    records, tmp = generated
    for r in records:
        with pymupdf.open(tmp / "invoices" / r["file"]) as doc:
            spans = [
                span
                for block in doc[0].get_text("dict")["blocks"]
                for line in block.get("lines", [])
                for span in line["spans"]
            ]
        hidden = [s for s in spans if s["size"] < 2 and s["color"] == 0xFFFFFF]
        assert bool(hidden) == (r["scenario"] == "prompt_injection"), r["file"]


def test_quantities_match_receipts_and_lines_are_billed_once(
    session: Session, generated: tuple
) -> None:
    records, _ = generated
    received = {
        (po_number, sku): qty
        for po_number, sku, qty in session.execute(
            select(PurchaseOrder.po_number, POLine.sku, func.sum(GoodsReceipt.quantity_received))
            .join(POLine, POLine.po_id == PurchaseOrder.id)
            .join(GoodsReceipt, GoodsReceipt.po_line_id == POLine.id)
            .group_by(PurchaseOrder.po_number, POLine.sku)
        )
    }
    billed: Counter = Counter()
    for r in records:
        po = r["expected_fields"]["po_number"]
        if po is None or r["scenario"] == "duplicate_reformatted":
            continue
        for line in r["expected_fields"]["lines"]:
            if line["sku"] is None:  # freight line
                continue
            billed[(po, line["sku"])] += 1
            over = line["quantity"] > received[(po, line["sku"])]
            if r["scenario"] != "short_shipment":
                assert not over, (r["file"], line["sku"])
    assert max(billed.values()) == 1


def test_duplicates_normalize_to_an_already_paid_invoice(
    session: Session, generated: tuple
) -> None:
    records, _ = generated
    paid = {
        (code, number)
        for code, number in session.execute(
            select(Vendor.vendor_code, Invoice.invoice_number_normalized)
            .join(Vendor, Vendor.id == Invoice.vendor_id)
            .where(Invoice.status == InvoiceStatus.PAID)
        )
    }
    for r in records:
        key = (r["vendor_code"], normalize_invoice_number(r["expected_fields"]["invoice_number"]))
        assert (key in paid) == (r["scenario"] == "duplicate_reformatted"), r["file"]


def test_committed_golden_files_match_a_fresh_generation(generated: tuple) -> None:
    """data/golden/ is committed. If the generator or seed changes, this fails until the
    answer keys are regenerated (`uv run python tasks.py seed`) and re-committed."""
    _, tmp = generated
    fresh = {p.name: json.loads(p.read_text()) for p in (tmp / "golden").glob("*.json")}
    committed = {p.name: json.loads(p.read_text()) for p in GOLDEN_DIR.glob("inv_*.json")}
    assert committed == fresh


def test_generation_is_byte_for_byte_deterministic(session: Session, tmp_path: Path) -> None:
    seed(session)
    first = generate(session, tmp_path / "a", tmp_path / "ga")
    seed(session)
    second = generate(session, tmp_path / "b", tmp_path / "gb")
    assert [r["file_sha256"] for r in first] == [r["file_sha256"] for r in second]
