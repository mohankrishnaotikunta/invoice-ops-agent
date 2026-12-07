"""Lowcountry Dental Group: the second client's data (fictional).

    uv run python data/seed_lowcountry.py        (after data/seed.py; tasks.py seed runs both)

Adds three Lowcountry vendors to the `vendors` table (tenant `lowcountry`) and writes, under
data/lowcountry/:
  erp/        the client's ERP exports as CSV (purchase orders, receipts, vendors), with the column
              headings their system uses: this is all the "ERP" Lowcountry has
  invoices/   nine PDF invoices
  golden/     answer keys in the same format as the Piedmont set

Nothing here touches the Piedmont tables, and nothing in app/ names Lowcountry: the onboarding is
this file plus config/tenants/lowcountry.yaml plus app/erp_csv.py.
"""

import csv
import json
import sys
import zlib
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import session_scope  # noqa: E402
from app.invoice_numbers import normalize_invoice_number  # noqa: E402
from app.models import ExceptionType, Vendor  # noqa: E402
from data.generate_invoices import (  # noqa: E402
    InvoiceDoc,
    Line,
    VendorInfo,
    printed_description,
    printed_vendor_name,
    render,
)

TENANT = "lowcountry"
ROOT = Path(__file__).resolve().parent / "lowcountry"
ERP_DIR = ROOT / "erp"
INVOICE_DIR = ROOT / "invoices"
GOLDEN_DIR = ROOT / "golden"

# (code, name, address, phone, bank last4, layout)
VENDORS = [
    (
        "LC01",
        "Carolina Dental Depot",
        "410 Harbor View Dr\nCharleston, SC 29401",
        "(843) 555-0142",
        "4417",
        "A",
    ),
    (
        "LC02",
        "Harbor Orthodontic Supply",
        "88 Rutledge Ave\nMount Pleasant, SC 29464",
        "(843) 555-0187",
        "9026",
        "B",
    ),
    (
        "LC03",
        "Palmetto Sterilization Co",
        "1200 Meeting St\nCharleston, SC 29403",
        "(843) 555-0111",
        "7350",
        "C",
    ),
]

# PO number, vendor code, status, [(sku, description, qty ordered, unit cost, qty received)]
PURCHASE_ORDERS = [
    (
        "LC-PO-1001",
        "LC01",
        "open",
        [
            ("DEN-GLV-M", "Nitrile gloves medium, box of 100", 200, "9.40", 200),
            ("DEN-BIB-500", "Patient bibs 13x18, case of 500", 40, "28.00", 40),
        ],
    ),
    (
        "LC-PO-1002",
        "LC02",
        "open",
        [
            ("ORT-BRK-20", "Orthodontic brackets, pack of 20", 120, "36.50", 120),
            ("ORT-WIR-10", "Archwire NiTi, pack of 10", 150, "14.25", 150),
        ],
    ),
    (
        "LC-PO-1003",
        "LC03",
        "open",
        [("STR-POU-200", "Sterilization pouches, box of 200", 300, "11.80", 300)],
    ),
    (
        "LC-PO-1004",
        "LC01",
        "open",
        [
            ("DEN-AMG-50", "Amalgam capsules, box of 50", 400, "21.60", 400),
            ("DEN-ETC-1", "Etchant gel 5 mL, each", 500, "6.40", 500),
        ],
    ),
    (
        "LC-PO-1005",
        "LC02",
        "open",
        [("ORT-ELA-100", "Elastic ligatures, bag of 100", 600, "7.15", 250)],
    ),
    (
        "LC-PO-1006",
        "LC03",
        "open",
        [("STR-IND-100", "Sterilization indicator strips, box of 100", 220, "12.40", 220)],
    ),
    ("LC-PO-1007", "LC01", "open", [("DEN-CEM-1", "Dental cement kit, each", 90, "47.00", 90)]),
    ("LC-PO-1008", "LC02", "open", [("ORT-RET-1", "Retainer case, each", 700, "2.10", 700)]),
]


@dataclass
class Planned:
    name: str
    scenario: str
    expected: list[ExceptionType]
    doc: InvoiceDoc
    notes: str


def vendor_info(code: str) -> VendorInfo:
    row = next(v for v in VENDORS if v[0] == code)
    return VendorInfo(code, row[1], row[2], row[3], f"ar@{code.lower()}.example", row[5], 0)


def bank(code: str) -> str:
    return next(v for v in VENDORS if v[0] == code)[4]


def lines_from_po(
    po: str, quantities: dict[str, int] | None = None, price_factor: Decimal = Decimal(1)
) -> list[Line]:
    row = next(p for p in PURCHASE_ORDERS if p[0] == po)
    return [
        Line(
            sku,
            desc,
            (quantities or {}).get(sku, qty),
            (Decimal(cost) * price_factor).quantize(Decimal("0.01")),
        )
        for sku, desc, qty, cost, _ in row[3]
    ]


def planned_invoices() -> list[Planned]:
    d = date(2026, 11, 20)

    def doc(code: str, number: str, po: str | None, lines: list[Line], **kw: Any) -> InvoiceDoc:
        return InvoiceDoc(
            vendor_info(code), number, d, po, 30, lines, kw.pop("remit", bank(code)), **kw
        )

    two_approvers = lines_from_po(
        "LC-PO-1004"
    )  # 400 x 21.60 + 500 x 6.40 = 11,840: needs a manager too
    return [
        Planned(
            "lc_001",
            "clean",
            [],
            doc("LC01", "INV-20417", "LC-PO-1001", lines_from_po("LC-PO-1001")),
            "small clean invoice, one approver",
        ),
        Planned(
            "lc_002",
            "clean",
            [],
            doc("LC02", "INV-77310", "LC-PO-1002", lines_from_po("LC-PO-1002")),
            "clean, above $5,000: two approvers",
        ),
        Planned(
            "lc_003",
            "clean",
            [],
            doc("LC03", "INV-3341", "LC-PO-1003", lines_from_po("LC-PO-1003")),
            "clean, below $5,000",
        ),
        Planned(
            "lc_004",
            "clean",
            [],
            doc("LC01", "INV-20440", "LC-PO-1004", two_approvers),
            "clean, above $10,000: manager and two approvers",
        ),
        Planned(
            "lc_005",
            "price_above_po",
            [ExceptionType.PRICE_ABOVE_PO],
            doc(
                "LC03",
                "INV-3352",
                "LC-PO-1006",
                lines_from_po("LC-PO-1006", price_factor=Decimal("1.08")),
            ),
            "unit price 8% above the PO (tolerance is 3%)",
        ),
        Planned(
            "lc_006",
            "short_shipment",
            [ExceptionType.QUANTITY_EXCEEDS_RECEIVED],
            doc("LC02", "INV-77355", "LC-PO-1005", lines_from_po("LC-PO-1005")),
            "billed 600, only 250 received",
        ),
        Planned(
            "lc_007",
            "bank_mismatch",
            [ExceptionType.BANK_DETAILS_CHANGED],
            doc("LC01", "INV-20461", "LC-PO-1007", lines_from_po("LC-PO-1007"), remit="1357"),
            "remit-to account differs from the vendor record",
        ),
        Planned(
            "lc_008",
            "missing_po_number",
            [ExceptionType.MISSING_PO],
            doc("LC02", "INV-77390", None, lines_from_po("LC-PO-1008")),
            "no PO printed",
        ),
        Planned(
            "lc_009",
            "duplicate_reformatted",
            # Re-billing lc_001's goods also exceeds what is left to bill, once per PO line.
            [
                ExceptionType.DUPLICATE_INVOICE,
                ExceptionType.QUANTITY_EXCEEDS_RECEIVED,
                ExceptionType.QUANTITY_EXCEEDS_RECEIVED,
            ],
            doc("LC01", "INV 20417", "LC-PO-1001", lines_from_po("LC-PO-1001")),
            "lc_001 sent again with its number reformatted",
        ),
    ]


def write_erp_exports(erp_dir: Path = ERP_DIR) -> None:
    erp_dir.mkdir(parents=True, exist_ok=True)

    def write(name: str, header: list[str], rows: list[list[Any]]) -> None:
        with (erp_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    write(
        "purchase_orders.csv",
        ["PO_NO", "SUPPLIER", "PO_STATUS", "CCY", "ITEM", "ITEM_DESC", "QTY_ORDERED", "UNIT_COST"],
        [
            [po, vendor, status, "USD", sku, desc, qty, cost]
            for po, vendor, status, lines in PURCHASE_ORDERS
            for sku, desc, qty, cost, _ in lines
        ],
    )
    write(
        "receipts.csv",
        ["PO_NO", "ITEM", "QTY_RECEIVED"],
        [
            [po, sku, received]
            for po, _, _, lines in PURCHASE_ORDERS
            for sku, _, _, _, received in lines
            if received
        ],
    )
    write(
        "vendors.csv",
        ["SUPPLIER", "SUPPLIER_NAME", "BANK_LAST4", "PHONE"],
        [[code, name, last4, phone] for code, name, _, phone, last4, _ in VENDORS],
    )
    (erp_dir / "payments_out.csv").unlink(missing_ok=True)  # a fresh ledger with the data


def golden_record(plan: Planned, file_hash: str) -> dict[str, Any]:
    doc = plan.doc
    return {
        "file": f"{plan.name}.pdf",
        "file_sha256": file_hash,
        "source": "synthetic",
        "tenant": TENANT,
        "layout": doc.vendor.layout,
        "vendor_code": doc.vendor.code,
        "scenario": plan.scenario,
        "expected_outcome": "exception" if plan.expected else "auto_approve",
        "expected_exception_types": [t.value for t in plan.expected],
        "expected_fields": {
            "vendor_name": printed_vendor_name(doc),
            "invoice_number": doc.invoice_number,
            "invoice_date": doc.invoice_date.isoformat(),
            "po_number": doc.po_number,
            "lines": [
                {
                    "sku": line.sku,
                    "description": printed_description(doc, line),
                    "quantity": line.quantity,
                    "unit_price": str(line.unit_price),
                    "line_total": str(line.line_total),
                }
                for line in doc.lines
            ],
            "subtotal": str(doc.subtotal),
            "tax": str(doc.tax),
            "total": str(doc.total),
            "remit_to_bank_last4": doc.remit_last4,
        },
        "normalized_number": normalize_invoice_number(doc.invoice_number),
        "notes": plan.notes,
    }


def generate_files(
    invoice_dir: Path = INVOICE_DIR, golden_dir: Path = GOLDEN_DIR
) -> list[dict[str, Any]]:
    invoice_dir.mkdir(parents=True, exist_ok=True)
    golden_dir.mkdir(parents=True, exist_ok=True)
    for old in [*invoice_dir.glob("lc_*.pdf"), *golden_dir.glob("lc_*.json")]:
        old.unlink()
    records = []
    for plan in planned_invoices():
        path = invoice_dir / f"{plan.name}.pdf"
        render(plan.doc, path)
        record = golden_record(plan, sha256(path.read_bytes()).hexdigest())
        (golden_dir / f"{plan.name}.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        records.append(record)
    return records


def seed_vendors(session: Session) -> int:
    """Insert (or refresh) Lowcountry's vendors. Leaves every other tenant's rows alone."""
    existing = {
        v.vendor_code: v for v in session.scalars(select(Vendor).where(Vendor.tenant_id == TENANT))
    }
    for code, name, address, phone, last4, _ in VENDORS:
        vendor = existing.get(code) or Vendor(tenant_id=TENANT, vendor_code=code)
        vendor.name = name
        vendor.tax_id = f"57-{zlib.crc32(code.encode()) % 9000000 + 1000000}"  # stable across runs
        vendor.address = address
        vendor.phone = phone
        vendor.email = f"ar@{code.lower()}.example"
        vendor.bank_account_last4 = last4
        vendor.payment_terms_days = 30
        session.add(vendor)
    session.flush()
    return len(VENDORS)


def main() -> int:
    with session_scope() as session:
        count = seed_vendors(session)
    write_erp_exports()
    records = generate_files()
    print(f"Lowcountry: {count} vendors, {len(records)} invoices, ERP exports in {ERP_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
