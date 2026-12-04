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
    created_at: datetime
