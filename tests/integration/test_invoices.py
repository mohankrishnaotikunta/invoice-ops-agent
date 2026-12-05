from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.db import session_scope
from app.invoices import DuplicateFileError, ingest, match_vendor
from app.models import Invoice, InvoiceStatus, PurchaseOrder, Vendor
from data.generate_invoices import InvoiceDoc, Line, VendorInfo, render
from data.seed import seed
from tests.fakes import ScriptedLLM


def make_pdf(tmp_path: Path, number: str = "INV-04242", total_note: str = "") -> bytes:
    doc = InvoiceDoc(
        vendor=VendorInfo(
            "V001",
            "Blue Ridge Surgical Supply",
            "1 Main St\nX, NC",
            "(000) 555-0000",
            "ar@x.example",
            "A",
            0,
        ),
        invoice_number=number,
        invoice_date=date(2026, 11, 12),
        po_number="PO-2026-0002",
        terms_days=30,
        lines=[Line("GLV-NIT-M", "Nitrile exam gloves", 100, Decimal("8.40"))],
        remit_last4="1234",
        hidden_text=total_note or None,
    )
    path = tmp_path / f"{number}.pdf"
    render(doc, path)
    return path.read_bytes()


def reply(number: str = "INV-04242") -> dict:
    return {
        "vendor_name": "BLUE RIDGE  surgical supply",  # case and spacing differ on purpose
        "invoice_number": number,
        "invoice_date": "2026-11-12",
        "po_number": "po-2026-0002",
        "lines": [
            {
                "sku": "GLV-NIT-M",
                "description": "Nitrile exam gloves",
                "quantity": 100,
                "unit_price": 8.40,
                "line_total": 840.00,
            }
        ],
        "subtotal": 840.00,
        "taxes": [0.00],
        "total": 840.00,
        "remit_to_bank_last4": "1234",
    }


@pytest.fixture
def seeded(engine: Engine) -> Engine:
    with session_scope(engine) as session:
        seed(session)
    return engine


def test_ingest_stores_extracted_fields(seeded: Engine, tmp_path: Path) -> None:
    with Session(seeded) as session:
        invoice = ingest(session, "a.pdf", make_pdf(tmp_path), ScriptedLLM(reply()))
        assert invoice.status == InvoiceStatus.EXTRACTED
        vendor_id = session.scalar(select(Vendor.id).where(Vendor.vendor_code == "V001"))
        po_id = session.scalar(
            select(PurchaseOrder.id).where(PurchaseOrder.po_number == "PO-2026-0002")
        )
        assert invoice.vendor_id == vendor_id
        assert invoice.purchase_order_id == po_id
        assert invoice.invoice_number_normalized == "4242"
        assert invoice.total == Decimal("840.00")
        assert [line.sku for line in invoice.lines] == ["GLV-NIT-M"]
        assert invoice.extracted_json is not None and Decimal(
            invoice.extracted_json["total"]
        ) == Decimal("840.00")
        assert invoice.extraction_meta is not None and invoice.extraction_meta["attempts"] == 1
        assert "Nitrile exam gloves" in (invoice.raw_text or "")
        assert len(invoice.file_hash or "") == 64


def test_exact_reupload_is_rejected(seeded: Engine, tmp_path: Path) -> None:
    data = make_pdf(tmp_path)
    with Session(seeded) as session:
        first = ingest(session, "a.pdf", data, ScriptedLLM(reply()))
        with pytest.raises(DuplicateFileError) as exc_info:
            ingest(session, "renamed.pdf", data, ScriptedLLM(reply()))
        assert exc_info.value.invoice_id == first.id
        assert session.scalar(select(Invoice.id).where(Invoice.file_name == "renamed.pdf")) is None


def test_failed_extraction_is_needs_review_with_no_fields(seeded: Engine, tmp_path: Path) -> None:
    with Session(seeded) as session:
        invoice = ingest(session, "a.pdf", make_pdf(tmp_path), ScriptedLLM("nope", "still nope"))
        assert invoice.status == InvoiceStatus.NEEDS_REVIEW
        assert invoice.total is None and invoice.vendor_id is None and invoice.lines == []
        assert invoice.extraction_meta is not None
        assert len(invoice.extraction_meta["attempt_errors"]) == 2


def test_vendor_match_is_exact_not_fuzzy(seeded: Engine) -> None:
    with Session(seeded) as session:
        assert match_vendor(session, "  blue ridge SURGICAL supply ") is not None
        assert match_vendor(session, "Blue Ridge Surgical Supplies") is None


def test_invoice_id_is_on_processing_logs_and_does_not_leak(seeded: Engine, tmp_path: Path) -> None:
    import structlog
    from structlog.contextvars import get_contextvars, merge_contextvars
    from structlog.testing import LogCapture

    from app.log import configure_logging

    capture = LogCapture()
    structlog.configure(processors=[merge_contextvars, capture])  # keep contextvars merging
    try:
        with Session(seeded) as session:
            invoice = ingest(session, "a.pdf", make_pdf(tmp_path), ScriptedLLM(reply()))
    finally:
        configure_logging()
    processing = [e for e in capture.entries if e["event"] in ("llm_call", "invoice_extracted")]
    assert processing and all(e.get("invoice_id") == invoice.id for e in processing)
    assert "invoice_id" not in get_contextvars()  # nothing left behind for the next invoice
