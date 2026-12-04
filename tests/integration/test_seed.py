from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.invoice_numbers import normalize_invoice_number
from app.models import (
    GoodsReceipt,
    Invoice,
    InvoiceStatus,
    Payment,
    POLine,
    POStatus,
    PurchaseOrder,
    Vendor,
)
from data.seed import seed


def snapshot(session: Session) -> list[tuple]:
    rows = session.execute(
        select(
            PurchaseOrder.po_number,
            PurchaseOrder.total,
            POLine.sku,
            POLine.quantity,
            POLine.unit_price,
            func.coalesce(func.sum(GoodsReceipt.quantity_received), -1),
        )
        .join(POLine, POLine.po_id == PurchaseOrder.id)
        .outerjoin(GoodsReceipt, GoodsReceipt.po_line_id == POLine.id)
        .group_by(PurchaseOrder.id, POLine.id)
        .order_by(PurchaseOrder.po_number, POLine.line_number)
    )
    vendors = session.execute(select(Vendor.vendor_code, Vendor.bank_account_last4, Vendor.phone))
    return [tuple(r) for r in rows] + [tuple(v) for v in vendors]


def test_seed_is_deterministic(session: Session) -> None:
    seed(session)
    first = snapshot(session)
    seed(session)
    assert snapshot(session) == first


def test_seed_counts_and_scenarios(session: Session) -> None:
    summary = seed(session)

    assert session.scalar(select(func.count()).select_from(Vendor)) == 10
    assert session.scalar(select(func.count()).select_from(PurchaseOrder)) == 40
    assert summary.short_lines >= 3
    assert summary.historical_invoices == 5

    statuses = session.scalars(select(PurchaseOrder.status)).all()
    assert statuses.count(POStatus.CLOSED) == 5
    assert statuses.count(POStatus.CANCELLED) == 1


def test_po_totals_equal_sum_of_lines(session: Session) -> None:
    seed(session)
    for po in session.scalars(select(PurchaseOrder)):
        assert po.total == sum((line.quantity * line.unit_price for line in po.lines), Decimal(0))
        assert isinstance(po.total, Decimal)


def test_receipts_never_exceed_ordered_and_some_pos_have_none(session: Session) -> None:
    seed(session)
    received_by_line = dict(
        session.execute(
            select(GoodsReceipt.po_line_id, func.sum(GoodsReceipt.quantity_received)).group_by(
                GoodsReceipt.po_line_id
            )
        ).all()
    )
    short = 0
    for line in session.scalars(select(POLine)):
        received = received_by_line.get(line.id, 0)
        assert received <= line.quantity
        short += 0 < received < line.quantity
    assert short >= 3

    pos_without_receipts = session.scalars(
        select(PurchaseOrder.po_number).where(
            PurchaseOrder.status == POStatus.OPEN,
            ~PurchaseOrder.id.in_(select(GoodsReceipt.po_id)),
        )
    ).all()
    assert len(pos_without_receipts) == 3


def test_payment_history_links_paid_invoices(session: Session) -> None:
    seed(session)
    payments = session.scalars(select(Payment)).all()
    assert len(payments) == 5
    for payment in payments:
        invoice = session.get(Invoice, payment.invoice_id)
        assert invoice is not None
        assert invoice.status == InvoiceStatus.PAID
        assert payment.amount == invoice.total
        assert payment.idempotency_key == f"invoice-{invoice.id}"
        assert invoice.invoice_number is not None
        assert invoice.invoice_number_normalized == normalize_invoice_number(invoice.invoice_number)
