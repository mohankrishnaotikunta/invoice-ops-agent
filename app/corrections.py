"""Reviewer corrections (an audit trail) and the dashboard numbers.

A correction is recorded, never applied: the invoice row, the checks and the approval tier keep
using the figures as extracted. That keeps the rule that code, not a typed-in edit, decides money.
"""

from decimal import Decimal

from sqlalchemy import Numeric, cast, func, select
from sqlalchemy.orm import Session

from app.models import (
    Correction,
    ExceptionRecord,
    Invoice,
    InvoiceStatus,
    Payment,
    Role,
)
from app.schemas import DashboardOut

CORRECTABLE_FIELDS = (
    "invoice_number",
    "po_number",
    "invoice_date",
    "subtotal",
    "tax",
    "total",
)
OPEN_STATUSES = (
    InvoiceStatus.EXCEPTION,
    InvoiceStatus.AWAITING_APPROVAL,
    InvoiceStatus.NEEDS_REVIEW,
)


class CorrectionError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def record_correction(
    session: Session,
    invoice_id: int,
    tenant_id: str,
    field: str,
    new_value: str,
    reason: str | None,
    user: str,
    role: Role,
) -> Correction:
    invoice = session.get(Invoice, invoice_id)
    if invoice is None or invoice.tenant_id != tenant_id:
        raise CorrectionError(404, f"invoice {invoice_id} not found")
    if field not in CORRECTABLE_FIELDS:
        raise CorrectionError(422, f"field must be one of {', '.join(CORRECTABLE_FIELDS)}")
    if invoice.status not in OPEN_STATUSES:
        raise CorrectionError(
            409, f"an invoice that is {invoice.status} can no longer be corrected"
        )
    new_value = new_value.strip()
    if not new_value:
        raise CorrectionError(422, "new_value must not be empty")
    current = getattr(invoice, field)
    old_value = None if current is None else str(current)
    if old_value == new_value:
        raise CorrectionError(422, "that is already the extracted value")
    correction = Correction(
        tenant_id=tenant_id,
        invoice_id=invoice_id,
        field=field,
        old_value=old_value,
        new_value=new_value,
        reason=(reason or "").strip() or None,
        corrected_by=user,
        role=role.value,
    )
    session.add(correction)
    session.commit()
    return correction


def list_corrections(session: Session, invoice_id: int, tenant_id: str) -> list[Correction]:
    return list(
        session.scalars(
            select(Correction)
            .where(Correction.invoice_id == invoice_id, Correction.tenant_id == tenant_id)
            .order_by(Correction.id)
        )
    )


def dashboard(session: Session, tenant_id: str) -> DashboardOut:
    mine = Invoice.tenant_id == tenant_id
    by_status = dict(
        session.execute(
            select(Invoice.status, func.count()).where(mine).group_by(Invoice.status)
        ).all()
    )
    exception_types = dict(
        session.execute(
            select(ExceptionRecord.type, func.count())
            .join(Invoice, Invoice.id == ExceptionRecord.invoice_id)
            .where(mine)
            .group_by(ExceptionRecord.type)
        ).all()
    )
    total = sum(by_status.values())
    # Processing time: from receipt to the last update, for invoices that got past `received`.
    seconds = session.scalar(
        select(func.avg(func.extract("epoch", Invoice.updated_at - Invoice.created_at))).where(
            mine, Invoice.status != InvoiceStatus.RECEIVED
        )
    )
    cost = session.scalar(
        select(
            func.coalesce(
                func.sum(cast(Invoice.extraction_meta["est_cost_usd"].astext, Numeric)), 0
            )
        ).where(mine)
    )
    paid = session.scalar(
        select(func.coalesce(func.sum(Payment.amount), 0)).where(Payment.tenant_id == tenant_id)
    )
    return DashboardOut(
        invoices=total,
        by_status=by_status,
        exception_types=exception_types,
        avg_processing_seconds=None if seconds is None else round(float(seconds), 2),
        cost_per_invoice_usd=(Decimal(cost) / total).quantize(Decimal("0.000001"))
        if total
        else None,
        paid_total=Decimal(paid),
    )
