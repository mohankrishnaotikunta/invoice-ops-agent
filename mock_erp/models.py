"""The mock ERP's own payment ledger.

It is deliberately a separate table from the app's `payments`. In real life the ERP is another
company's system with its own database. Keeping a separate ledger means the ERP does its own
idempotency check (by `Idempotency-Key`) independently of ours, as a real ERP would.
"""

from datetime import datetime
from decimal import Decimal

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base
from app.models import MONEY


class ErpPayment(Base):
    __tablename__ = "erp_payments"
    __table_args__ = (CheckConstraint("amount > 0", name="ck_erp_payments_amount_positive"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    payment_ref: Mapped[str | None] = mapped_column(String(30), unique=True)  # "ERP-PAY-000001"
    idempotency_key: Mapped[str] = mapped_column(String(100), unique=True)
    # The caller's invoice id, stored as a reference only: the ERP does not share our tables.
    invoice_ref: Mapped[int] = mapped_column(Integer)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"))
    amount: Mapped[Decimal] = mapped_column(MONEY)
    currency: Mapped[str] = mapped_column(String(3))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


def payment_ref_for(erp_id: int) -> str:
    return f"ERP-PAY-{erp_id:06d}"
