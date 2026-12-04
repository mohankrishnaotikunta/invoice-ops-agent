"""Request/response bodies of the mock ERP API. Money is a Decimal, serialized as a string."""

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class POLineOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    line_number: int
    sku: str
    description: str
    quantity: int
    unit_price: Decimal


class PurchaseOrderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    po_number: str
    vendor_id: int
    order_date: date
    status: str
    currency: str
    total: Decimal
    lines: list[POLineOut]


class ReceiptOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    receipt_number: str
    sku: str
    quantity_received: int
    received_date: date


class VendorOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    vendor_code: str
    name: str
    address: str
    phone: str
    email: str
    bank_account_last4: str
    payment_terms_days: int


class PaymentIn(BaseModel):
    invoice_id: int = Field(gt=0)
    vendor_id: int = Field(gt=0)
    amount: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    currency: str = Field(default="USD", min_length=3, max_length=3)


class PaymentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    payment_ref: str
    idempotency_key: str
    invoice_id: int = Field(validation_alias="invoice_ref")
    vendor_id: int
    amount: Decimal
    currency: str
    created_at: datetime
