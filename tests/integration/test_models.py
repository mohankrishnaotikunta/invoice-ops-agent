"""Database-level guarantees: the constraints that protect money hold even if app code is wrong."""

from decimal import Decimal

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import Invoice, Payment, Vendor
from data.seed import seed


@pytest.fixture
def paid(session: Session) -> Payment:
    seed(session)
    payment = session.scalars(select(Payment).order_by(Payment.id)).first()
    assert payment is not None
    return payment


def test_pgvector_extension_installed(session: Session) -> None:
    assert session.scalar(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")) == 1


def test_duplicate_idempotency_key_is_refused(session: Session, paid: Payment) -> None:
    session.add(
        Payment(
            invoice_id=paid.invoice_id,
            vendor_id=paid.vendor_id,
            amount=paid.amount,
            idempotency_key=paid.idempotency_key,
        )
    )
    with pytest.raises(IntegrityError):
        session.flush()


def test_same_file_hash_is_refused(session: Session) -> None:
    session.add(Invoice(file_name="a.pdf", file_hash="f" * 64))
    session.flush()
    session.add(Invoice(file_name="b.pdf", file_hash="f" * 64))
    with pytest.raises(IntegrityError):
        session.flush()


def test_unknown_invoice_status_is_refused(session: Session) -> None:
    session.add(Invoice(status="paid_probably"))
    with pytest.raises(IntegrityError):
        session.flush()


def test_non_positive_payment_is_refused(session: Session, paid: Payment) -> None:
    vendor = session.get(Vendor, paid.vendor_id)
    assert vendor is not None
    session.add(
        Payment(
            invoice_id=paid.invoice_id,
            vendor_id=vendor.id,
            amount=Decimal("0.00"),
            idempotency_key="invoice-zero",
        )
    )
    with pytest.raises(IntegrityError):
        session.flush()


def test_money_round_trips_as_decimal(session: Session, paid: Payment) -> None:
    session.expire_all()
    amount = session.scalar(select(Payment.amount).where(Payment.id == paid.id))
    assert isinstance(amount, Decimal)
