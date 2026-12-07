"""Gather the facts the checks need from the database, run them, and store the exceptions.

`app/checks.py` is pure; this is its database side. The PO, goods receipts and vendor bank account
are what the ERP owns. Here they come from our copy of the ERP data (the seeded tables); the
Phase 7 workflow will fill the same `POFacts` from mock-ERP calls instead. What other invoices we
have already received (for duplicates and for "already billed") always comes from our own tables.
"""

from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import Session

from app.checks import (
    CheckConfig,
    ChecksReport,
    InvoiceFacts,
    LineFacts,
    POFacts,
    POLineFacts,
    PriorInvoice,
    run_checks,
)
from app.models import (
    DEFAULT_TENANT,
    ExceptionRecord,
    GoodsReceipt,
    Invoice,
    InvoiceStatus,
    POLine,
    PurchaseOrder,
    Vendor,
)
from app.models import InvoiceLine as InvoiceLineRow

# Invoices that count as "received" for duplicates and for quantities already billed. A rejected
# invoice was refused, and one still awaiting extraction has no fields to compare.
COUNTED_STATUSES = (
    InvoiceStatus.EXTRACTED,
    InvoiceStatus.EXCEPTION,
    InvoiceStatus.AWAITING_APPROVAL,
    InvoiceStatus.APPROVED,
    InvoiceStatus.PAID,
    InvoiceStatus.ERP_UNAVAILABLE,
)


def invoice_facts(invoice: Invoice) -> InvoiceFacts:
    """The check inputs for a stored (extracted) invoice."""
    if invoice.total is None:
        raise ValueError(f"invoice {invoice.id} has no extracted total; it cannot be checked")
    return InvoiceFacts(
        vendor_id=invoice.vendor_id,
        invoice_number_normalized=invoice.invoice_number_normalized,
        po_number=invoice.po_number,
        invoice_date=invoice.invoice_date,
        subtotal=invoice.subtotal,
        tax=invoice.tax,
        total=invoice.total,
        bank_last4=invoice.remit_to_bank_last4,
        file_hash=invoice.file_hash,
        lines=tuple(
            LineFacts(line.sku, line.description, line.quantity, line.unit_price, line.line_total)
            for line in invoice.lines
        ),
    )


def _counted(only_seeded: bool, tenant_id: str = DEFAULT_TENANT) -> list[ColumnElement[bool]]:
    """Conditions selecting the earlier invoices to compare against. `only_seeded` keeps just the
    history that came with the seed data (no file hash), so a check run for demonstration is not
    thrown off by invoices someone uploaded by hand."""
    conditions = [
        Invoice.tenant_id == tenant_id,
        Invoice.status.in_([s.value for s in COUNTED_STATUSES]),
    ]
    if only_seeded:
        conditions.append(Invoice.file_hash.is_(None))
    return conditions


def billed_by_sku(
    session: Session,
    po_number: str,
    exclude_invoice_id: int | None = None,
    only_seeded: bool = False,
    tenant_id: str = DEFAULT_TENANT,
) -> dict[str, int]:
    """Quantity per SKU already billed on this PO by earlier invoices of this tenant."""
    query = (
        select(InvoiceLineRow.sku, func.sum(InvoiceLineRow.quantity))
        .join(Invoice, Invoice.id == InvoiceLineRow.invoice_id)
        .where(
            func.upper(Invoice.po_number) == po_number.strip().upper(),
            InvoiceLineRow.sku.is_not(None),
        )
        .where(*_counted(only_seeded, tenant_id))
        .group_by(InvoiceLineRow.sku)
    )
    if exclude_invoice_id is not None:
        query = query.where(Invoice.id != exclude_invoice_id)
    return {sku.casefold().strip(): int(total) for sku, total in session.execute(query)}


def load_po_facts(
    session: Session,
    po_number: str | None,
    exclude_invoice_id: int | None = None,
    only_seeded: bool = False,
    tenant_id: str = DEFAULT_TENANT,
) -> POFacts | None:
    """The PO with received quantities per line, and what earlier invoices already billed."""
    if not po_number:
        return None
    po = session.scalar(
        select(PurchaseOrder).where(
            PurchaseOrder.tenant_id == tenant_id,
            func.upper(PurchaseOrder.po_number) == po_number.strip().upper(),
        )
    )
    if po is None:
        return None
    received = dict(
        session.execute(
            select(GoodsReceipt.po_line_id, func.sum(GoodsReceipt.quantity_received))
            .where(GoodsReceipt.po_id == po.id)
            .group_by(GoodsReceipt.po_line_id)
        ).all()
    )
    billed = billed_by_sku(session, po.po_number, exclude_invoice_id, only_seeded, tenant_id)
    lines = session.scalars(
        select(POLine).where(POLine.po_id == po.id).order_by(POLine.line_number)
    )
    return POFacts(
        po_number=po.po_number,
        vendor_id=po.vendor_id,
        status=po.status,
        lines=tuple(
            POLineFacts(
                sku=line.sku,
                description=line.description,
                quantity=line.quantity,
                unit_price=line.unit_price,
                received=int(received.get(line.id, 0)),
                invoiced_before=billed.get(line.sku.casefold().strip(), 0),
            )
            for line in lines
        ),
    )


def load_prior_invoices(
    session: Session,
    vendor_id: int | None,
    file_hash: str | None,
    exclude_invoice_id: int | None = None,
    only_seeded: bool = False,
    tenant_id: str = DEFAULT_TENANT,
) -> list[PriorInvoice]:
    """Earlier invoices that could be the same one: this vendor's, plus any with the same file."""
    match = []
    if vendor_id is not None:
        match.append(Invoice.vendor_id == vendor_id)
    if file_hash:
        match.append(Invoice.file_hash == file_hash)
    if not match:
        return []
    query = select(Invoice).where(*_counted(only_seeded, tenant_id))
    query = query.where(match[0] if len(match) == 1 else match[0] | match[1])
    if exclude_invoice_id is not None:
        query = query.where(Invoice.id != exclude_invoice_id)
    return [
        PriorInvoice(
            invoice_id=row.id,
            vendor_id=row.vendor_id,
            invoice_number_normalized=row.invoice_number_normalized,
            invoice_date=row.invoice_date,
            total=row.total,
            file_hash=row.file_hash,
        )
        for row in session.scalars(query.order_by(Invoice.id))
    ]


def vendor_bank_last4(
    session: Session, vendor_id: int | None, tenant_id: str = DEFAULT_TENANT
) -> str | None:
    if vendor_id is None:
        return None
    vendor = session.get(Vendor, vendor_id)
    return vendor.bank_account_last4 if vendor and vendor.tenant_id == tenant_id else None


def evaluate_facts(
    session: Session,
    facts: InvoiceFacts,
    config: CheckConfig,
    exclude_invoice_id: int | None = None,
    only_seeded: bool = False,
    tenant_id: str = DEFAULT_TENANT,
) -> ChecksReport:
    """Run every check on `facts`; the PO, receipts, vendor and history come from the database."""
    return run_checks(
        facts,
        load_po_facts(session, facts.po_number, exclude_invoice_id, only_seeded, tenant_id),
        vendor_bank_last4(session, facts.vendor_id, tenant_id),
        load_prior_invoices(
            session, facts.vendor_id, facts.file_hash, exclude_invoice_id, only_seeded, tenant_id
        ),
        config,
    )


def evaluate_invoice(session: Session, invoice: Invoice, config: CheckConfig) -> ChecksReport:
    """Run the checks on a stored invoice and replace its exception rows with the result.
    Re-running is safe: the previous rows are removed first, so exceptions never pile up."""
    report = evaluate_facts(
        session,
        invoice_facts(invoice),
        config,
        exclude_invoice_id=invoice.id,
        tenant_id=invoice.tenant_id,
    )
    store_exceptions(session, invoice, report)
    return report


def store_exceptions(session: Session, invoice: Invoice, report: ChecksReport) -> None:
    for old in list(invoice.exceptions):
        invoice.exceptions.remove(old)
    session.flush()
    invoice.exceptions.extend(
        ExceptionRecord(
            type=e.type.value,
            severity=e.severity.value,
            explanation=e.explanation,
            evidence_json=e.evidence,
        )
        for e in report.exceptions
    )
    session.flush()
