"""SQLAlchemy ORM models: the system of record.

Conventions:
- Money is NUMERIC(14,2) and comes back as Decimal. Quantities are whole units (INTEGER).
- Status-like columns are strings guarded by a CHECK constraint, with the allowed values listed
  once in a Python enum below, so a typo can never be written to the database.
- `payments.idempotency_key` is UNIQUE: the database itself refuses a second payment for the
  same key.
"""

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base

EMBEDDING_DIMS = 384  # all-MiniLM-L6-v2
MONEY = Numeric(14, 2)


class POStatus(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    CANCELLED = "cancelled"


class InvoiceStatus(StrEnum):
    RECEIVED = "received"  # file stored, not yet extracted
    EXTRACTED = "extracted"  # validated JSON stored
    NEEDS_REVIEW = "needs_review"  # extraction failed validation twice
    EXCEPTION = "exception"  # checks found a problem; a human must decide
    AWAITING_APPROVAL = "awaiting_approval"  # clean; waiting for the human approval step
    APPROVED = "approved"
    REJECTED = "rejected"
    PAID = "paid"
    ERP_UNAVAILABLE = "erp_unavailable"  # ERP unreachable after retries


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"  # never auto-approvable


class ExceptionType(StrEnum):
    """Every problem type the checks can raise. The golden answer keys use these exact values."""

    MISSING_PO = "missing_po"  # no PO number on the invoice
    PO_NOT_FOUND = "po_not_found"
    PO_NOT_OPEN = "po_not_open"  # closed or cancelled
    QUANTITY_EXCEEDS_RECEIVED = "quantity_exceeds_received"  # billed more than was delivered
    PRICE_ABOVE_PO = "price_above_po"
    FREIGHT_CHARGE = "freight_charge"  # a charge with no PO line (freight, fuel, handling)
    TOTAL_MISMATCH = "total_mismatch"  # the invoice's own arithmetic does not add up
    DUPLICATE_INVOICE = "duplicate_invoice"
    BANK_DETAILS_CHANGED = "bank_details_changed"
    SUSPICIOUS_CONTENT = "suspicious_content"  # hidden or instruction-like text


class ApprovalDecision(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"


class Role(StrEnum):
    CLERK = "clerk"
    MANAGER = "manager"


class PaymentStatus(StrEnum):
    POSTED = "posted"
    FAILED = "failed"


DEFAULT_TENANT = "piedmont"


def _tenant() -> Mapped[str]:
    """Which client owns the row. Every query for client data filters on it (app/tenants.py)."""
    return mapped_column(
        String(40), default=DEFAULT_TENANT, server_default=DEFAULT_TENANT, index=True
    )


def _check_in(column: str, enum: type[StrEnum], name: str) -> CheckConstraint:
    values = ", ".join(f"'{member.value}'" for member in enum)
    return CheckConstraint(f"{column} IN ({values})", name=name)


def _now() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now())


class Vendor(Base):
    __tablename__ = "vendors"
    __table_args__ = (UniqueConstraint("tenant_id", "vendor_code", name="uq_vendors_tenant_code"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = _tenant()
    vendor_code: Mapped[str] = mapped_column(String(20))
    name: Mapped[str] = mapped_column(String(200))
    tax_id: Mapped[str] = mapped_column(String(20))
    address: Mapped[str] = mapped_column(Text)
    phone: Mapped[str] = mapped_column(String(40))  # the number on file for bank-change callbacks
    email: Mapped[str] = mapped_column(String(200))
    bank_account_last4: Mapped[str] = mapped_column(String(4))
    payment_terms_days: Mapped[int] = mapped_column(Integer, default=30)
    created_at: Mapped[datetime] = _now()

    purchase_orders: Mapped[list["PurchaseOrder"]] = relationship(back_populates="vendor")


class PurchaseOrder(Base):
    __tablename__ = "purchase_orders"
    __table_args__ = (
        _check_in("status", POStatus, "ck_purchase_orders_status"),
        UniqueConstraint("tenant_id", "po_number", name="uq_purchase_orders_tenant_po"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = _tenant()
    po_number: Mapped[str] = mapped_column(String(40))
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), index=True)
    order_date: Mapped[date] = mapped_column(Date)
    status: Mapped[str] = mapped_column(String(20), default=POStatus.OPEN)
    currency: Mapped[str] = mapped_column(String(3), default="USD")
    total: Mapped[Decimal] = mapped_column(MONEY)
    created_at: Mapped[datetime] = _now()

    vendor: Mapped[Vendor] = relationship(back_populates="purchase_orders")
    lines: Mapped[list["POLine"]] = relationship(
        back_populates="purchase_order", order_by="POLine.line_number"
    )


class POLine(Base):
    __tablename__ = "po_lines"
    __table_args__ = (
        UniqueConstraint("po_id", "line_number", name="uq_po_lines_po_line"),
        CheckConstraint("quantity > 0", name="ck_po_lines_quantity_positive"),
        CheckConstraint("unit_price >= 0", name="ck_po_lines_price_nonnegative"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    po_id: Mapped[int] = mapped_column(ForeignKey("purchase_orders.id", ondelete="CASCADE"))
    line_number: Mapped[int] = mapped_column(Integer)
    sku: Mapped[str] = mapped_column(String(40))
    description: Mapped[str] = mapped_column(String(300))
    quantity: Mapped[int] = mapped_column(Integer)
    unit_price: Mapped[Decimal] = mapped_column(MONEY)

    purchase_order: Mapped[PurchaseOrder] = relationship(back_populates="lines")
    receipts: Mapped[list["GoodsReceipt"]] = relationship(back_populates="po_line")


class GoodsReceipt(Base):
    """One delivery of one PO line. A line may have several partial receipts, or none yet."""

    __tablename__ = "goods_receipts"
    __table_args__ = (
        CheckConstraint("quantity_received >= 0", name="ck_goods_receipts_qty_nonnegative"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    receipt_number: Mapped[str] = mapped_column(String(40), unique=True)
    po_id: Mapped[int] = mapped_column(ForeignKey("purchase_orders.id"), index=True)
    po_line_id: Mapped[int] = mapped_column(ForeignKey("po_lines.id"), index=True)
    sku: Mapped[str] = mapped_column(String(40))
    quantity_received: Mapped[int] = mapped_column(Integer)
    received_date: Mapped[date] = mapped_column(Date)
    created_at: Mapped[datetime] = _now()

    po_line: Mapped[POLine] = relationship(back_populates="receipts")


class Invoice(Base):
    __tablename__ = "invoices"
    __table_args__ = (
        _check_in("status", InvoiceStatus, "ck_invoices_status"),
        Index("ix_invoices_vendor_number", "vendor_id", "invoice_number_normalized"),
        UniqueConstraint("tenant_id", "file_hash", name="uq_invoices_tenant_file_hash"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = _tenant()
    status: Mapped[str] = mapped_column(String(30), default=InvoiceStatus.RECEIVED)

    # The file as received. file_hash is UNIQUE so the exact same file can't be ingested twice;
    # it is NULL for historical invoices that predate this system.
    file_name: Mapped[str | None] = mapped_column(String(300))
    file_hash: Mapped[str | None] = mapped_column(String(64))
    raw_text: Mapped[str | None] = mapped_column(Text)
    extracted_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # How extraction went: model, attempts, per-attempt errors, tokens, latency, est. cost.
    extraction_meta: Mapped[dict[str, Any] | None] = mapped_column(JSONB)

    # Fields copied out of extracted_json for querying. All nullable until extraction succeeds.
    vendor_id: Mapped[int | None] = mapped_column(ForeignKey("vendors.id"), index=True)
    invoice_number: Mapped[str | None] = mapped_column(String(60))
    invoice_number_normalized: Mapped[str | None] = mapped_column(String(60))
    po_number: Mapped[str | None] = mapped_column(String(40))  # as printed on the invoice
    purchase_order_id: Mapped[int | None] = mapped_column(ForeignKey("purchase_orders.id"))
    invoice_date: Mapped[date | None] = mapped_column(Date)
    subtotal: Mapped[Decimal | None] = mapped_column(MONEY)
    tax: Mapped[Decimal | None] = mapped_column(MONEY)
    total: Mapped[Decimal | None] = mapped_column(MONEY)
    currency: Mapped[str] = mapped_column(String(3), default="USD")
    remit_to_bank_last4: Mapped[str | None] = mapped_column(String(4))

    # Workflow output (Phase 7). `decision`: what the code decided and why (route, required role,
    # required approvers, blocked reasons). `contract_findings`: the cited-clause judgements for
    # freight/price exceptions. `thread_id`: the LangGraph thread holding this invoice's run.
    decision: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    contract_findings: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    thread_id: Mapped[str | None] = mapped_column(String(80))

    created_at: Mapped[datetime] = _now()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    lines: Mapped[list["InvoiceLine"]] = relationship(
        back_populates="invoice", order_by="InvoiceLine.line_number", cascade="all, delete-orphan"
    )
    exceptions: Mapped[list["ExceptionRecord"]] = relationship(
        back_populates="invoice", cascade="all, delete-orphan"
    )
    approvals: Mapped[list["Approval"]] = relationship(back_populates="invoice")
    payments: Mapped[list["Payment"]] = relationship(back_populates="invoice")


class InvoiceLine(Base):
    __tablename__ = "invoice_lines"

    id: Mapped[int] = mapped_column(primary_key=True)
    invoice_id: Mapped[int] = mapped_column(ForeignKey("invoices.id", ondelete="CASCADE"))
    line_number: Mapped[int] = mapped_column(Integer)
    sku: Mapped[str | None] = mapped_column(String(40))
    description: Mapped[str] = mapped_column(String(300))
    quantity: Mapped[int] = mapped_column(Integer)
    unit_price: Mapped[Decimal] = mapped_column(MONEY)
    line_total: Mapped[Decimal] = mapped_column(MONEY)

    invoice: Mapped[Invoice] = relationship(back_populates="lines")


class ExceptionRecord(Base):
    """A problem found on an invoice by a deterministic check (Phase 5) or safety scan (Phase 8)."""

    __tablename__ = "exceptions"
    __table_args__ = (_check_in("severity", Severity, "ck_exceptions_severity"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    invoice_id: Mapped[int] = mapped_column(
        ForeignKey("invoices.id", ondelete="CASCADE"), index=True
    )
    type: Mapped[str] = mapped_column(String(50))
    severity: Mapped[str] = mapped_column(String(20))
    explanation: Mapped[str] = mapped_column(Text)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = _now()

    invoice: Mapped[Invoice] = relationship(back_populates="exceptions")


class Approval(Base):
    """A human decision. No payment is ever posted without an `approved` row here."""

    __tablename__ = "approvals"
    __table_args__ = (
        _check_in("decision", ApprovalDecision, "ck_approvals_decision"),
        _check_in("role", Role, "ck_approvals_role"),
        UniqueConstraint("invoice_id", "approver", name="uq_approvals_invoice_approver"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    invoice_id: Mapped[int] = mapped_column(ForeignKey("invoices.id"), index=True)
    approver: Mapped[str] = mapped_column(String(100))
    role: Mapped[str] = mapped_column(String(20))
    decision: Mapped[str] = mapped_column(String(20))
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _now()

    invoice: Mapped[Invoice] = relationship(back_populates="approvals")


class Correction(Base):
    """A reviewer's correction to an extracted field, kept as an audit trail.

    It never edits the invoice or re-runs the checks: the figures the checks and the approval tier
    used stay exactly as extracted, so a correction can never quietly change what gets paid."""

    __tablename__ = "corrections"
    __table_args__ = (_check_in("role", Role, "ck_corrections_role"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = _tenant()
    invoice_id: Mapped[int] = mapped_column(ForeignKey("invoices.id"), index=True)
    field: Mapped[str] = mapped_column(String(40))
    old_value: Mapped[str | None] = mapped_column(Text)
    new_value: Mapped[str] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)
    corrected_by: Mapped[str] = mapped_column(String(100))
    role: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = _now()


class Payment(Base):
    __tablename__ = "payments"
    __table_args__ = (
        _check_in("status", PaymentStatus, "ck_payments_status"),
        CheckConstraint("amount > 0", name="ck_payments_amount_positive"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = _tenant()
    invoice_id: Mapped[int] = mapped_column(ForeignKey("invoices.id"), index=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"))
    amount: Mapped[Decimal] = mapped_column(MONEY)
    currency: Mapped[str] = mapped_column(String(3), default="USD")
    idempotency_key: Mapped[str] = mapped_column(String(100), unique=True)
    erp_payment_id: Mapped[str | None] = mapped_column(String(60))
    status: Mapped[str] = mapped_column(String(20), default=PaymentStatus.POSTED)
    created_at: Mapped[datetime] = _now()

    invoice: Mapped[Invoice] = relationship(back_populates="payments")


class ContractChunk(Base):
    """One clause of a vendor contract, embedded for retrieval (Phase 6)."""

    __tablename__ = "contract_chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = _tenant()
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), index=True)
    source: Mapped[str] = mapped_column(String(300))  # file the clause came from
    clause_ref: Mapped[str] = mapped_column(String(100))  # e.g. "4.2" or a section heading
    heading: Mapped[str] = mapped_column(String(300))
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMS))
    created_at: Mapped[datetime] = _now()
