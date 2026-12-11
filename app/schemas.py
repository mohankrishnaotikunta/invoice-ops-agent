"""API response bodies. Money is a Decimal, serialized as a string."""

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict


class InvoiceLineOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    line_number: int
    sku: str | None
    description: str
    quantity: int
    unit_price: Decimal
    line_total: Decimal


class ExceptionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    type: str
    severity: str
    explanation: str
    evidence_json: dict[str, Any]


class PaymentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    amount: Decimal
    currency: str
    idempotency_key: str
    erp_payment_id: str | None
    status: str


class ApprovalOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    approver: str
    role: str
    decision: str
    comment: str | None
    created_at: datetime


class InvoiceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    status: str
    file_name: str | None
    file_hash: str | None
    vendor_id: int | None
    invoice_number: str | None
    invoice_number_normalized: str | None
    po_number: str | None
    purchase_order_id: int | None
    invoice_date: date | None
    subtotal: Decimal | None
    tax: Decimal | None
    total: Decimal | None
    remit_to_bank_last4: str | None
    lines: list[InvoiceLineOut]
    extracted_json: dict[str, Any] | None
    extraction_meta: dict[str, Any] | None
    decision: dict[str, Any] | None = None
    contract_findings: list[dict[str, Any]] | None = None
    exceptions: list[ExceptionOut] = []
    approvals: list[ApprovalOut] = []
    payments: list[PaymentOut] = []
    created_at: datetime


class DecisionIn(BaseModel):
    comment: str | None = None


class DecisionOut(BaseModel):
    invoice_id: int
    status: str
    approvals: int
    approvals_needed: int
    payment: str | None = None
    note: str | None = None


class RetryOut(BaseModel):
    invoice_id: int
    status: str
    retried: bool  # False when the invoice was not waiting on the ERP
    attempts: int  # automatic retries used so far


class CorrectionIn(BaseModel):
    field: str
    new_value: str
    reason: str | None = None


class CorrectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    invoice_id: int
    field: str
    old_value: str | None
    new_value: str
    reason: str | None
    corrected_by: str
    role: str
    created_at: datetime


class DashboardOut(BaseModel):
    invoices: int
    by_status: dict[str, int]
    exception_types: dict[str, int]
    avg_processing_seconds: float | None
    cost_per_invoice_usd: Decimal | None
    paid_total: Decimal
