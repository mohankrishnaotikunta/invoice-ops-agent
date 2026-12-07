"""Posting a payment. The only code in the system that moves money.

Guarantees, each enforced here and tested:
- No payment without approval rows that satisfy the policy (checked in the database, not in the
  workflow state, so a bug upstream cannot skip it).
- A rejected invoice is never paid.
- Idempotent: the key is `invoice-<id>`. `payments.idempotency_key` is UNIQUE, the ERP is sent the
  same key in an `Idempotency-Key` header, and the invoice row is locked while we work. Calling
  this twice, concurrently or after a timeout, pays once.
"""

from dataclasses import dataclass
from typing import Literal

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.approval import ApprovalPolicy, approvals_satisfied, requirement_for
from app.erp import ERPAdapter
from app.log import get_logger
from app.models import (
    Approval,
    ApprovalDecision,
    Invoice,
    InvoiceStatus,
    Payment,
    PaymentStatus,
    Role,
)

log = get_logger(__name__)

PayOutcome = Literal["paid", "already_paid", "rejected", "not_approved"]


@dataclass(frozen=True)
class PayResult:
    outcome: PayOutcome
    payment_ref: str | None = None


def idempotency_key(invoice_id: int) -> str:
    return f"invoice-{invoice_id}"


def pay_invoice(
    session: Session, invoice_id: int, erp: ERPAdapter, policy: ApprovalPolicy
) -> PayResult:
    """Pay `invoice_id` if, and only if, it is approved. Commits. May raise `ErpUnavailable`
    (nothing is recorded as paid; calling again is safe and pays at most once)."""
    invoice = session.scalar(select(Invoice).where(Invoice.id == invoice_id).with_for_update())
    if invoice is None:
        raise LookupError(f"invoice {invoice_id} not found")

    key = idempotency_key(invoice.id)
    if session.scalar(select(Payment.id).where(Payment.idempotency_key == key)) is not None:
        invoice.status = InvoiceStatus.PAID
        session.commit()
        return PayResult("already_paid")

    approvals = list(session.scalars(select(Approval).where(Approval.invoice_id == invoice.id)))
    if any(a.decision == ApprovalDecision.REJECTED for a in approvals):
        invoice.status = InvoiceStatus.REJECTED
        session.commit()
        return PayResult("rejected")

    if invoice.total is None or invoice.vendor_id is None:
        return PayResult("not_approved")
    requirement = requirement_for(
        invoice.total, [(e.type, e.severity) for e in invoice.exceptions], policy
    )
    approved = [
        (a.approver, Role(a.role)) for a in approvals if a.decision == ApprovalDecision.APPROVED
    ]
    if not approvals_satisfied(requirement, approved):
        log.warning("payment_refused_not_approved", invoice_id=invoice.id)
        return PayResult("not_approved")

    result = erp.post_payment(key, invoice.id, invoice.vendor_id, invoice.total, invoice.currency)
    session.add(
        Payment(
            tenant_id=invoice.tenant_id,
            invoice_id=invoice.id,
            vendor_id=invoice.vendor_id,
            amount=invoice.total,
            currency=invoice.currency,
            idempotency_key=key,
            erp_payment_id=result.payment_ref,
            status=PaymentStatus.POSTED,
        )
    )
    invoice.status = InvoiceStatus.PAID
    try:
        session.commit()
    except IntegrityError:  # another worker recorded the same payment first: that is fine
        session.rollback()
        return PayResult("already_paid", result.payment_ref)
    log.info("payment_posted", invoice_id=invoice.id, payment_ref=result.payment_ref)
    return PayResult("paid", result.payment_ref)
