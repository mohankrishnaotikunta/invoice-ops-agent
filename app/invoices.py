"""Receive an invoice file, extract it, and store the result."""

import re

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.extract import ExtractionResult, extract_document, file_sha256, line_amount
from app.invoice_numbers import normalize_invoice_number
from app.llm import LLMClient
from app.log import bound_contextvars, get_logger
from app.models import Invoice, InvoiceLine, InvoiceStatus, PurchaseOrder, Vendor
from app.ocr import read_document

log = get_logger(__name__)


class DuplicateFileError(Exception):
    """This exact file (same SHA-256) was already received."""

    def __init__(self, invoice_id: int) -> None:
        super().__init__(f"file already received as invoice {invoice_id}")
        self.invoice_id = invoice_id


def _squash(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().lower()


def match_vendor(session: Session, vendor_name: str | None) -> int | None:
    """Exact match on the name, ignoring case and spacing. No fuzzy matching: a near-miss
    vendor name stays unmatched and is caught by the checks, rather than paying the wrong
    vendor."""
    if not vendor_name:
        return None
    wanted = _squash(vendor_name)
    for vendor_id, name in session.execute(select(Vendor.id, Vendor.name)):
        if _squash(name) == wanted:
            return vendor_id
    return None


def receive_file(session: Session, file_name: str, data: bytes) -> Invoice:
    """Record that the file arrived, by name and hash. Commits, so the receipt is recorded even
    if reading or extraction later fails. Raises DuplicateFileError for an exact re-upload.
    The duplicate check runs first, so a re-sent scan is refused before any slow OCR."""
    digest = file_sha256(data)
    existing = session.scalar(select(Invoice.id).where(Invoice.file_hash == digest))
    if existing is not None:
        raise DuplicateFileError(existing)

    invoice = Invoice(
        status=InvoiceStatus.RECEIVED,
        file_name=file_name,
        file_hash=digest,
    )
    session.add(invoice)
    try:
        session.commit()
    except IntegrityError:  # the same file uploaded twice at the same moment
        session.rollback()
        winner = session.scalar(select(Invoice.id).where(Invoice.file_hash == digest))
        if winner is None:
            raise
        raise DuplicateFileError(winner) from None
    log.info("invoice_received", invoice_id=invoice.id, file_name=file_name, file_hash=digest)
    return invoice


def apply_extraction(session: Session, invoice: Invoice, result: ExtractionResult) -> None:
    invoice.extraction_meta = result.meta()
    if result.status == "needs_review" or result.invoice is None:
        invoice.status = InvoiceStatus.NEEDS_REVIEW
        return

    draft = result.invoice
    invoice.status = InvoiceStatus.EXTRACTED
    invoice.extracted_json = draft.model_dump(mode="json")
    invoice.vendor_id = match_vendor(session, draft.vendor_name)
    invoice.invoice_number = draft.invoice_number
    invoice.invoice_number_normalized = normalize_invoice_number(draft.invoice_number)
    invoice.po_number = draft.po_number
    invoice.purchase_order_id = (
        session.scalar(
            select(PurchaseOrder.id).where(
                func.upper(PurchaseOrder.po_number) == draft.po_number.strip().upper()
            )
        )
        if draft.po_number
        else None
    )
    invoice.invoice_date = draft.invoice_date
    invoice.subtotal = draft.subtotal
    invoice.tax = draft.tax
    invoice.total = draft.total
    invoice.remit_to_bank_last4 = draft.remit_to_bank_last4
    invoice.lines = [
        InvoiceLine(
            line_number=i,
            sku=line.sku,
            description=line.description,
            quantity=line.quantity,
            unit_price=line.unit_price,
            # Unprinted line amount: quantity x unit price, computed here in code.
            line_total=line_amount(line),
        )
        for i, line in enumerate(draft.lines, start=1)
    ]


def ingest(
    session: Session,
    file_name: str,
    data: bytes,
    llm: LLMClient,
    vision_llm: LLMClient | None = None,
    min_ocr_confidence: float = 60.0,
) -> Invoice:
    """Receive, read (text layer or OCR), extract, store.
    Returns the invoice with status `extracted` or `needs_review`."""
    invoice = receive_file(session, file_name, data)
    # Every log line while this invoice is processed carries its id, and only those lines.
    with bound_contextvars(invoice_id=invoice.id):
        doc = read_document(data)
        invoice.raw_text = doc.text
        result = extract_document(doc, llm, vision_llm, min_ocr_confidence)
        apply_extraction(session, invoice, result)
        session.commit()
        log.info("invoice_extracted", status=invoice.status, meta=invoice.extraction_meta)
    return invoice
