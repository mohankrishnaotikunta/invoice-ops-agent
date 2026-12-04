"""Seed the database with Piedmont Medical Supply's vendors, POs, receipts and payment history.

    uv run python data/seed.py        (normally via `uv run python tasks.py seed`)

WARNING: this RESETS every table (TRUNCATE ... RESTART IDENTITY) before inserting, so it is for
local/demo databases only. That's also what makes it deterministic: a fixed random seed, fixed
dates and reset ids give byte-identical data on every run, which the golden answer keys
(Phase 2) and the evals depend on.

What gets created (all fictional):
- 10 vendors, each with a bank account last-4 and a phone number on file.
- 50 purchase orders (5 per vendor) with 1-4 lines each. Most are open; 5 are closed and paid;
  1 is cancelled.
- Goods receipts: most lines fully received, ~12% short-shipped, some split into two
  deliveries, and 3 open POs with no receipt yet.
- 5 historical invoices on the closed POs, each with a posted payment. Phase 2 re-sends one of
  these with a reformatted number to test duplicate detection.
"""

import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faker import Faker  # noqa: E402
from sqlalchemy import text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.db import session_scope  # noqa: E402
from app.invoice_numbers import normalize_invoice_number  # noqa: E402
from app.models import (  # noqa: E402
    GoodsReceipt,
    Invoice,
    InvoiceLine,
    InvoiceStatus,
    Payment,
    PaymentStatus,
    POLine,
    POStatus,
    PurchaseOrder,
    Vendor,
)
from mock_erp.models import ErpPayment, payment_ref_for  # noqa: E402

SEED = 20261201
REFERENCE_DATE = date(2026, 11, 20)  # "today" for the seeded world; never the real clock
CENT = Decimal("0.01")

# (sku, description, base unit price in USD)
CATALOG: list[tuple[str, str, str]] = [
    ("GLV-NIT-S", "Nitrile exam gloves, small, box of 100", "8.40"),
    ("GLV-NIT-M", "Nitrile exam gloves, medium, box of 100", "8.40"),
    ("GLV-NIT-L", "Nitrile exam gloves, large, box of 100", "8.65"),
    ("GLV-SUR-7", "Sterile surgical gloves, size 7, pair", "1.35"),
    ("MSK-SUR-50", "Surgical face masks, level 2, box of 50", "11.20"),
    ("MSK-N95-20", "N95 respirators, box of 20", "24.90"),
    ("GWN-ISO-L", "Isolation gown, level 2, large", "2.15"),
    ("GZE-4X4-200", "Gauze sponges 4x4 in, 12-ply, pack of 200", "6.75"),
    ("TPE-SLK-1", "Silk surgical tape 1 in, roll", "0.95"),
    ("BND-ELA-4", "Elastic bandage 4 in, roll", "1.80"),
    ("SYR-3ML-100", "Syringe 3 mL luer lock, box of 100", "14.60"),
    ("SYR-10ML-100", "Syringe 10 mL luer lock, box of 100", "18.30"),
    ("NDL-25G-100", "Hypodermic needle 25G 1 in, box of 100", "7.90"),
    ("IVS-PRI-50", "IV primary administration set, case of 50", "96.00"),
    ("IVC-20G-50", "IV catheter 20G, box of 50", "62.50"),
    ("SAL-FLU-10", "Saline flush syringe 10 mL, box of 30", "12.40"),
    ("ALC-PAD-200", "Alcohol prep pads, box of 200", "3.10"),
    ("CHG-SWB-50", "Chlorhexidine swabsticks, box of 50", "22.80"),
    ("WND-FOM-4", "Foam wound dressing 4x4 in, box of 10", "31.50"),
    ("WND-HYD-4", "Hydrocolloid dressing 4x4 in, box of 10", "27.25"),
    ("CTH-FOL-16", "Foley catheter 16Fr, each", "4.70"),
    ("SHR-CNT-1Q", "Sharps container 1 qt, each", "2.60"),
    ("SHR-CNT-5Q", "Sharps container 5 qt, each", "6.90"),
    ("THR-PRB-500", "Thermometer probe covers, box of 500", "9.80"),
    ("ECG-ELC-600", "ECG electrodes, case of 600", "45.00"),
    ("SPC-CUP-100", "Specimen cups 4 oz, sterile, case of 100", "16.40"),
    ("TUB-OXY-7", "Oxygen tubing 7 ft, each", "1.25"),
    ("CAN-NAS-50", "Nasal cannula adult, case of 50", "28.75"),
    ("UND-PAD-150", "Underpads 23x36 in, case of 150", "38.20"),
    ("BLS-PRS-1", "Blood pressure cuff adult, reusable", "14.90"),
]

VENDORS: list[tuple[str, str]] = [
    ("V001", "Blue Ridge Surgical Supply"),
    ("V002", "Catawba Medical Products"),
    ("V003", "Tidewater Diagnostics"),
    ("V004", "Palmetto Barrier Products"),
    ("V005", "Sandhills Sterile Packaging"),
    ("V006", "Yadkin Valley Clinical Supply"),
    ("V007", "Outer Banks Respiratory"),
    ("V008", "Haw River Lab Supply"),
    ("V009", "Uwharrie Wound Care"),
    ("V010", "Crystal Coast Infusion Products"),
]

# How each vendor writes its invoice numbers (used for the historical invoices; Phase 2 reuses it).
INVOICE_NUMBER_FORMATS = ["INV-{n:05d}", "{n}", "{code}-{n:06d}"]

QUANTITIES = [10, 20, 25, 40, 50, 100, 200, 250, 500]
POS_PER_VENDOR = 5
CLOSED_PO_VENDORS = [0, 2, 4, 6, 8]  # their oldest PO is closed and was paid
CANCELLED_PO = (9, 2)  # (vendor index, PO index)
NO_RECEIPT_POS = [(1, 4), (4, 4), (7, 4)]  # newest POs of these vendors: goods not arrived yet
SHORT_RATE = 0.12
SPLIT_RATE = 0.10

TABLES = [
    "erp_payments",
    "payments",
    "approvals",
    "exceptions",
    "invoice_lines",
    "invoices",
    "goods_receipts",
    "po_lines",
    "purchase_orders",
    "contract_chunks",
    "vendors",
]


@dataclass(frozen=True)
class SeedSummary:
    vendors: int
    purchase_orders: int
    po_lines: int
    goods_receipts: int
    short_lines: int
    pos_without_receipts: int
    historical_invoices: int
    payments: int


def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def invoice_number_for(vendor_index: int, vendor_code: str, n: int) -> str:
    fmt = INVOICE_NUMBER_FORMATS[vendor_index % len(INVOICE_NUMBER_FORMATS)]
    return fmt.format(n=n, code=vendor_code)


def reset(session: Session, tables: Sequence[str] = TABLES) -> None:
    session.execute(text(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE"))
    session.expunge_all()  # forget objects loaded before the truncate; their rows are gone


def make_vendors(session: Session, rng: random.Random, fake: Faker) -> list[Vendor]:
    vendors = []
    for code, name in VENDORS:
        slug = name.lower().replace(" ", "").replace("&", "")
        vendor = Vendor(
            vendor_code=code,
            name=name,
            tax_id=fake.numerify("##-#######"),
            address=f"{fake.street_address()}\n{fake.city()}, NC {fake.numerify('27###')}",
            phone=fake.numerify("(###) 555-####"),
            email=f"ar@{slug}.example",  # .example is reserved: never a real domain
            bank_account_last4=f"{rng.randint(0, 9999):04d}",
            payment_terms_days=rng.choice([30, 30, 45, 60]),
        )
        session.add(vendor)
        vendors.append(vendor)
    session.flush()
    return vendors


def make_purchase_orders(
    session: Session, rng: random.Random, vendors: list[Vendor]
) -> list[tuple[int, int, PurchaseOrder]]:
    """Returns (vendor_index, po_index, po). PO dates get newer as po_index grows."""
    pos = []
    po_seq = 0
    for v_idx, vendor in enumerate(vendors):
        catalog = rng.sample(CATALOG, 7)
        price_factor = Decimal(str(rng.uniform(0.92, 1.08)))
        for p_idx in range(POS_PER_VENDOR):
            po_seq += 1
            age_days = 115 - p_idx * 22 - rng.randint(0, 8)  # 19..115 days before REFERENCE_DATE
            status = POStatus.OPEN
            if p_idx == 0 and v_idx in CLOSED_PO_VENDORS:
                status = POStatus.CLOSED
            if (v_idx, p_idx) == CANCELLED_PO:
                status = POStatus.CANCELLED
            po = PurchaseOrder(
                po_number=f"PO-2026-{po_seq:04d}",
                vendor_id=vendor.id,
                order_date=REFERENCE_DATE - timedelta(days=age_days),
                status=status,
                currency="USD",
                total=Decimal("0"),
            )
            for line_no, (sku, desc, base) in enumerate(
                rng.sample(catalog, rng.randint(1, 4)), start=1
            ):
                po.lines.append(
                    POLine(
                        line_number=line_no,
                        sku=sku,
                        description=desc,
                        quantity=rng.choice(QUANTITIES),
                        unit_price=money(Decimal(base) * price_factor),
                    )
                )
            po.total = sum((line.quantity * line.unit_price for line in po.lines), Decimal("0"))
            session.add(po)
            pos.append((v_idx, p_idx, po))
    session.flush()
    return pos


def make_receipts(
    session: Session, rng: random.Random, pos: list[tuple[int, int, PurchaseOrder]]
) -> tuple[int, int]:
    """Returns (receipt count, short-shipped line count)."""
    receipt_seq = 0
    short_lines = 0
    for v_idx, p_idx, po in pos:
        if po.status == POStatus.CANCELLED or (v_idx, p_idx) in NO_RECEIPT_POS:
            continue
        for line in po.lines:
            roll = rng.random()
            if po.status == POStatus.CLOSED or roll >= SHORT_RATE + SPLIT_RATE:
                deliveries = [line.quantity]
            elif roll < SHORT_RATE:
                deliveries = [max(1, int(line.quantity * rng.uniform(0.5, 0.9)))]
                short_lines += 1
            else:  # delivered in two parts that add up to the full quantity
                first = line.quantity // 2
                deliveries = [first, line.quantity - first]
            received = po.order_date
            for qty in deliveries:
                receipt_seq += 1
                received += timedelta(days=rng.randint(3, 12))
                session.add(
                    GoodsReceipt(
                        receipt_number=f"GR-{receipt_seq:05d}",
                        po_id=po.id,
                        po_line_id=line.id,
                        sku=line.sku,
                        quantity_received=qty,
                        received_date=received,
                    )
                )
    session.flush()
    return receipt_seq, short_lines


def make_payment_history(
    session: Session,
    rng: random.Random,
    vendors: list[Vendor],
    pos: list[tuple[int, int, PurchaseOrder]],
) -> int:
    """Closed POs were invoiced and paid before this system existed."""
    count = 0
    for v_idx, _, po in pos:
        if po.status != POStatus.CLOSED:
            continue
        vendor = vendors[v_idx]
        number = invoice_number_for(v_idx, vendor.vendor_code, rng.randint(100, 9999))
        invoice = Invoice(
            status=InvoiceStatus.PAID,
            vendor_id=vendor.id,
            invoice_number=number,
            invoice_number_normalized=normalize_invoice_number(number),
            po_number=po.po_number,
            purchase_order_id=po.id,
            invoice_date=po.order_date + timedelta(days=14),
            subtotal=po.total,
            tax=Decimal("0.00"),
            total=po.total,
            currency="USD",
            remit_to_bank_last4=vendor.bank_account_last4,
        )
        for line in po.lines:
            invoice.lines.append(
                InvoiceLine(
                    line_number=line.line_number,
                    sku=line.sku,
                    description=line.description,
                    quantity=line.quantity,
                    unit_price=line.unit_price,
                    line_total=money(line.quantity * line.unit_price),
                )
            )
        session.add(invoice)
        session.flush()  # need invoice.id for the idempotency key
        key = f"invoice-{invoice.id}"  # the same key format post_payment uses
        # The ERP recorded the payment in its own ledger, and we recorded its reference.
        erp = ErpPayment(
            idempotency_key=key,
            invoice_ref=invoice.id,
            vendor_id=vendor.id,
            amount=invoice.total,
            currency="USD",
        )
        session.add(erp)
        session.flush()
        erp.payment_ref = payment_ref_for(erp.id)
        session.add(
            Payment(
                invoice_id=invoice.id,
                vendor_id=vendor.id,
                amount=invoice.total,
                currency="USD",
                idempotency_key=key,
                erp_payment_id=erp.payment_ref,
                status=PaymentStatus.POSTED,
            )
        )
        count += 1
    session.flush()
    return count


def seed(session: Session) -> SeedSummary:
    rng = random.Random(SEED)
    fake = Faker("en_US")
    fake.seed_instance(SEED)

    reset(session)
    vendors = make_vendors(session, rng, fake)
    pos = make_purchase_orders(session, rng, vendors)
    receipts, short_lines = make_receipts(session, rng, pos)
    history = make_payment_history(session, rng, vendors, pos)
    return SeedSummary(
        vendors=len(vendors),
        purchase_orders=len(pos),
        po_lines=sum(len(po.lines) for _, _, po in pos),
        goods_receipts=receipts,
        short_lines=short_lines,
        pos_without_receipts=len(NO_RECEIPT_POS),
        historical_invoices=history,
        payments=history,
    )


def main() -> int:
    with session_scope() as session:
        summary = seed(session)
    for field, value in vars(summary).items():
        print(f"{field:>22}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
