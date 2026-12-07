"""ERP adapter for a client whose ERP is a folder of CSV exports (configured per client).

It implements the same `ERPAdapter` interface as the mock-ERP adapter, so the workflow is
unchanged. Column headings come from the tenant's YAML (`erp.fields`), so a client with different
headings needs configuration, not code. Payments are appended to a CSV ledger keyed by the
idempotency key: asking twice for the same key returns the first payment.
"""

import csv
import threading
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path

from app.erp import ErpPayment, ErpPOLine, ErpPurchaseOrder, ErpRejected, ErpUnavailable, ErpVendor
from app.tenants import CsvErp

LEDGER_COLUMNS = ["idempotency_key", "payment_ref", "invoice_id", "vendor_id", "amount", "currency"]


class CsvErpAdapter:
    def __init__(self, config: CsvErp, base_dir: Path, vendor_ids: Mapping[str, int]) -> None:
        self._config = config
        self._dir = (base_dir / config.directory).resolve()
        self._vendor_id_by_code = dict(vendor_ids)
        self._code_by_vendor_id = {v: k for k, v in vendor_ids.items()}
        self._lock = threading.Lock()  # payments are appended by one process at a time

    def _rows(self, filename: str) -> list[dict[str, str]]:
        path = self._dir / filename
        try:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                return list(csv.DictReader(handle))
        except OSError as exc:  # missing or unreadable export: the ERP is unavailable
            raise ErpUnavailable(f"cannot read {path}: {exc}") from exc

    def _field(self, row: Mapping[str, str], column: str) -> str:
        try:
            return row[column].strip()
        except KeyError as exc:
            raise ErpUnavailable(f"expected column {column!r} is missing from the export") from exc

    def get_purchase_order(self, po_number: str) -> ErpPurchaseOrder | None:
        f = self._config.fields
        rows = [
            r
            for r in self._rows(self._config.files.purchase_orders)
            if self._field(r, f.po_number).upper() == po_number.strip().upper()
        ]
        if not rows:
            return None
        first = rows[0]
        code = self._field(first, f.po_vendor_code)
        if code not in self._vendor_id_by_code:
            raise ErpUnavailable(f"PO {po_number} names an unknown vendor {code!r}")
        try:
            lines = tuple(
                ErpPOLine(
                    sku=self._field(r, f.po_sku),
                    description=self._field(r, f.po_description),
                    quantity=int(self._field(r, f.po_quantity)),
                    unit_price=Decimal(self._field(r, f.po_unit_price)),
                )
                for r in rows
            )
        except (ValueError, InvalidOperation) as exc:
            raise ErpUnavailable(f"PO {po_number} has a malformed number: {exc}") from exc
        return ErpPurchaseOrder(
            po_number=self._field(first, f.po_number),
            vendor_id=self._vendor_id_by_code[code],
            status=self._field(first, f.po_status).lower(),
            currency=self._field(first, f.po_currency) or "USD",
            lines=lines,
        )

    def get_received_quantities(self, po_number: str) -> dict[str, int]:
        f = self._config.fields
        received: dict[str, int] = {}
        for row in self._rows(self._config.files.receipts):
            if self._field(row, f.receipt_po_number).upper() != po_number.strip().upper():
                continue
            key = self._field(row, f.receipt_sku).casefold()
            try:
                received[key] = received.get(key, 0) + int(self._field(row, f.receipt_quantity))
            except ValueError as exc:
                raise ErpUnavailable(f"a receipt for {po_number} has a malformed quantity") from exc
        return received

    def get_vendor(self, vendor_id: int) -> ErpVendor | None:
        code = self._code_by_vendor_id.get(vendor_id)
        if code is None:
            return None
        f = self._config.fields
        for row in self._rows(self._config.files.vendors):
            if self._field(row, f.vendor_code) == code:
                return ErpVendor(
                    self._field(row, f.vendor_bank_last4) or None,
                    self._field(row, f.vendor_phone) or None,
                )
        return None

    def post_payment(
        self, idempotency_key: str, invoice_id: int, vendor_id: int, amount: Decimal, currency: str
    ) -> ErpPayment:
        path = self._dir / self._config.files.payments
        with self._lock:
            existing: list[dict[str, str]] = []
            if path.exists():
                existing = self._rows(self._config.files.payments)
            for row in existing:
                if row["idempotency_key"] == idempotency_key:
                    same = (
                        row["invoice_id"] == str(invoice_id)
                        and row["vendor_id"] == str(vendor_id)
                        and Decimal(row["amount"]) == amount
                        and row["currency"] == currency
                    )
                    if not same:
                        raise ErpRejected(
                            "the Idempotency-Key was already used for a different payment"
                        )
                    return ErpPayment(row["payment_ref"], replayed=True)
            ref = f"LC-PAY-{len(existing) + 1:06d}"
            new_file = not path.exists()
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS)
                    if new_file:
                        writer.writeheader()
                    writer.writerow(
                        {
                            "idempotency_key": idempotency_key,
                            "payment_ref": ref,
                            "invoice_id": invoice_id,
                            "vendor_id": vendor_id,
                            "amount": amount,
                            "currency": currency,
                        }
                    )
            except OSError as exc:
                raise ErpUnavailable(f"cannot write the payment ledger: {exc}") from exc
        return ErpPayment(ref, replayed=False)
