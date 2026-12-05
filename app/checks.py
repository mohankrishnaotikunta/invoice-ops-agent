"""Deterministic invoice checks. Plain Python: no database, no LLM, no network.

The LLM reads an invoice; these functions decide whether it is safe to pay. Every function takes
plain facts and returns a list of `InvoiceException`s, so each rule is testable on its own and the
same inputs always give the same answer.

    check_po          no PO number, PO not found, PO closed or cancelled
    check_quantities  billed more than was received (minus what earlier invoices already billed)
    check_prices      a unit price above the PO price by more than the tolerance
    check_unlisted    a charge with no PO line (freight, fuel, handling)
    check_totals      the invoice's own arithmetic does not add up
    check_duplicate   the same invoice was already received
    check_bank        the bank account on the invoice differs from the vendor record

Line-level checks (quantities, prices, unlisted charges) run only when the PO exists and is open:
a missing or closed PO is already an exception, and a human has to settle it before anyone can
say what the lines should have matched.

Tolerances are never constants here. They arrive in a `CheckConfig`, built from settings.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

from app.config import Settings
from app.models import ExceptionType, POStatus, Role, Severity

# ---------------------------------------------------------------- inputs


@dataclass(frozen=True)
class CheckConfig:
    """Every number a check needs to decide. No defaults: they live in Settings (and, from
    Phase 9, in each client's tenant config), so a check can't quietly use a hard-coded one."""

    price_tolerance_pct: Decimal  # unit price may exceed the PO price by this many percent
    total_tolerance: Decimal  # dollars the invoice's own arithmetic may be off
    manager_approval_threshold: Decimal  # totals strictly above this need a manager

    @classmethod
    def from_settings(cls, settings: Settings) -> "CheckConfig":
        return cls(
            price_tolerance_pct=settings.price_tolerance_pct,
            total_tolerance=settings.total_tolerance,
            manager_approval_threshold=settings.manager_approval_threshold,
        )


@dataclass(frozen=True)
class LineFacts:
    sku: str | None
    description: str
    quantity: int
    unit_price: Decimal
    line_total: Decimal | None  # as printed; None when the invoice prints no line amounts


@dataclass(frozen=True)
class InvoiceFacts:
    vendor_id: int | None  # None: the vendor on the invoice is not in our vendor master
    invoice_number_normalized: str | None
    po_number: str | None
    invoice_date: date | None
    subtotal: Decimal | None
    tax: Decimal | None  # None when no tax is printed
    total: Decimal
    bank_last4: str | None
    file_hash: str | None
    lines: tuple[LineFacts, ...]


@dataclass(frozen=True)
class POLineFacts:
    sku: str
    description: str
    quantity: int  # ordered
    unit_price: Decimal
    received: int  # total goods received against this line (0 when there is no receipt)
    invoiced_before: int = 0  # already billed by earlier invoices on this PO


@dataclass(frozen=True)
class POFacts:
    po_number: str
    vendor_id: int
    status: str  # a POStatus value
    lines: tuple[POLineFacts, ...]


@dataclass(frozen=True)
class PriorInvoice:
    """An invoice we received earlier, for the duplicate check."""

    invoice_id: int
    vendor_id: int | None
    invoice_number_normalized: str | None
    invoice_date: date | None
    total: Decimal | None
    file_hash: str | None


# ---------------------------------------------------------------- outputs


@dataclass(frozen=True)
class InvoiceException:
    type: ExceptionType
    severity: Severity
    explanation: str  # plain English, shown to the reviewer
    evidence: dict[str, Any] = field(default_factory=dict)  # JSON-safe numbers behind the claim


@dataclass(frozen=True)
class ChecksReport:
    exceptions: tuple[InvoiceException, ...]
    required_role: Role  # who must approve, by invoice total
    bank_verified: bool  # True only when the invoice's bank account was compared and matched

    @property
    def has_critical(self) -> bool:
        return any(e.severity == Severity.CRITICAL for e in self.exceptions)

    @property
    def types(self) -> set[ExceptionType]:
        return {e.type for e in self.exceptions}


# ---------------------------------------------------------------- helpers


def _usd(value: Decimal) -> str:
    return f"{value:.2f}"


def _squash(text: str) -> str:
    """Lowercase letters and digits only, so 'Gauze Sponges 4x4' == 'GAUZE-SPONGES 4X4'."""
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def line_amount(line: LineFacts) -> Decimal:
    """The printed line amount, or quantity x unit price when none is printed."""
    return line.line_total if line.line_total is not None else line.quantity * line.unit_price


def match_po_line(line: LineFacts, po: POFacts) -> POLineFacts | None:
    """The PO line an invoice line bills, by SKU, or by description when the invoice has no SKU."""
    if line.sku:
        wanted = line.sku.casefold().strip()
        return next((p for p in po.lines if p.sku.casefold().strip() == wanted), None)
    wanted = _squash(line.description)
    return next((p for p in po.lines if _squash(p.description) == wanted), None)


# ---------------------------------------------------------------- the checks


def check_po(invoice: InvoiceFacts, po: POFacts | None) -> list[InvoiceException]:
    if not invoice.po_number or not invoice.po_number.strip():
        return [
            InvoiceException(
                ExceptionType.MISSING_PO,
                Severity.WARNING,
                "The invoice prints no PO number, so it cannot be matched to an order or a "
                "goods receipt.",
            )
        ]
    if po is None:
        return [
            InvoiceException(
                ExceptionType.PO_NOT_FOUND,
                Severity.WARNING,
                f"PO {invoice.po_number} does not exist in the ERP.",
                {"po_number": invoice.po_number},
            )
        ]
    if po.status != POStatus.OPEN:
        return [
            InvoiceException(
                ExceptionType.PO_NOT_OPEN,
                Severity.WARNING,
                f"PO {po.po_number} is {po.status}, not open, so nothing more can be billed "
                "against it.",
                {"po_number": po.po_number, "po_status": po.status},
            )
        ]
    return []


def check_quantities(invoice: InvoiceFacts, po: POFacts) -> list[InvoiceException]:
    """Per SKU: quantity billed must not exceed what was received minus what was already billed.
    No receipt at all means received = 0, so anything billed exceeds it."""
    billed: dict[str, int] = {}
    for line in invoice.lines:
        matched = match_po_line(line, po)
        if matched is not None:
            billed[matched.sku] = billed.get(matched.sku, 0) + line.quantity
    found = []
    for po_line in po.lines:
        quantity = billed.get(po_line.sku)
        if quantity is None:
            continue
        allowed = max(po_line.received - po_line.invoiced_before, 0)
        if quantity <= allowed:
            continue
        reason = (
            "no goods receipt has been recorded"
            if po_line.received == 0
            else f"{po_line.received} received"
        )
        if po_line.invoiced_before:
            reason += f", {po_line.invoiced_before} already billed"
        found.append(
            InvoiceException(
                ExceptionType.QUANTITY_EXCEEDS_RECEIVED,
                Severity.WARNING,
                f"{po_line.sku}: billed {quantity} but only {allowed} can be billed ({reason}).",
                {
                    "sku": po_line.sku,
                    "billed": quantity,
                    "received": po_line.received,
                    "already_billed": po_line.invoiced_before,
                    "allowed": allowed,
                    "ordered": po_line.quantity,
                },
            )
        )
    return found


def check_prices(invoice: InvoiceFacts, po: POFacts, config: CheckConfig) -> list[InvoiceException]:
    """A price above the PO price by more than the tolerance. Exactly at the tolerance passes;
    a price below the PO price is never an exception."""
    found = []
    for line in invoice.lines:
        matched = match_po_line(line, po)
        if matched is None:
            continue
        allowed = matched.unit_price * (1 + config.price_tolerance_pct / 100)
        if line.unit_price <= allowed:
            continue
        over = line.unit_price - matched.unit_price
        percent = None if matched.unit_price == 0 else over / matched.unit_price * 100
        found.append(
            InvoiceException(
                ExceptionType.PRICE_ABOVE_PO,
                Severity.WARNING,
                f"{matched.sku}: invoiced at {_usd(line.unit_price)} but the PO price is "
                f"{_usd(matched.unit_price)}"
                + (f" ({percent:.1f}% over)" if percent is not None else "")
                + f"; the tolerance is {config.price_tolerance_pct}%.",
                {
                    "sku": matched.sku,
                    "invoice_price": _usd(line.unit_price),
                    "po_price": _usd(matched.unit_price),
                    "over_by": _usd(over),
                    "percent_over": None if percent is None else f"{percent:.2f}",
                    "tolerance_pct": str(config.price_tolerance_pct),
                    "quantity": line.quantity,
                },
            )
        )
    return found


def check_unlisted(invoice: InvoiceFacts, po: POFacts) -> list[InvoiceException]:
    """Charges that are not on the PO at all: freight, fuel, handling."""
    return [
        InvoiceException(
            ExceptionType.FREIGHT_CHARGE,
            Severity.WARNING,
            f"'{line.description}' ({_usd(line_amount(line))}) is not a line on PO "
            f"{po.po_number}. Freight and similar charges need a contract basis.",
            {
                "description": line.description,
                "sku": line.sku,
                "quantity": line.quantity,
                "unit_price": _usd(line.unit_price),
                "amount": _usd(line_amount(line)),
                "po_number": po.po_number,
            },
        )
        for line in invoice.lines
        if match_po_line(line, po) is None
    ]


def check_totals(invoice: InvoiceFacts, config: CheckConfig) -> list[InvoiceException]:
    """The invoice's own arithmetic: quantity x price = line amount, lines add up to the subtotal,
    subtotal + tax = total. An unprinted subtotal means the lines are the subtotal; an unprinted
    tax means none was charged."""
    tolerance = config.total_tolerance
    problems = []
    for i, line in enumerate(invoice.lines, start=1):
        if line.line_total is None:
            continue
        expected = line.quantity * line.unit_price
        if abs(expected - line.line_total) > tolerance:
            problems.append(
                f"line {i}: {line.quantity} x {_usd(line.unit_price)} = {_usd(expected)}, "
                f"but the line amount is {_usd(line.line_total)}"
            )
    lines_sum = sum((line_amount(line) for line in invoice.lines), Decimal("0"))
    if invoice.subtotal is not None and abs(lines_sum - invoice.subtotal) > tolerance:
        problems.append(
            f"the lines add up to {_usd(lines_sum)}, but the subtotal is {_usd(invoice.subtotal)}"
        )
    base = invoice.subtotal if invoice.subtotal is not None else lines_sum
    tax = invoice.tax if invoice.tax is not None else Decimal("0")
    if abs(base + tax - invoice.total) > tolerance:
        problems.append(
            f"{_usd(base)} + tax {_usd(tax)} = {_usd(base + tax)}, "
            f"but the total is {_usd(invoice.total)}"
        )
    if not problems:
        return []
    return [
        InvoiceException(
            ExceptionType.TOTAL_MISMATCH,
            Severity.WARNING,
            "The invoice's own numbers do not add up: " + "; ".join(problems) + ".",
            {
                "problems": problems,
                "lines_sum": _usd(lines_sum),
                "subtotal": None if invoice.subtotal is None else _usd(invoice.subtotal),
                "tax": None if invoice.tax is None else _usd(invoice.tax),
                "total": _usd(invoice.total),
                "tolerance": str(tolerance),
            },
        )
    ]


def check_duplicate(invoice: InvoiceFacts, prior: Iterable[PriorInvoice]) -> list[InvoiceException]:
    """The same invoice received before. Three signals, any one is enough:
    - the same file (identical hash);
    - the same vendor and invoice number once cosmetic differences are normalised;
    - the same vendor, total and date. This catches a re-send whose number was misread or
      reformatted ("V003-001955" read as "001955"), which the number comparison can't."""
    found = []
    for other in prior:
        reasons = []
        if invoice.file_hash and invoice.file_hash == other.file_hash:
            reasons.append("the identical file")
        same_vendor = invoice.vendor_id is not None and invoice.vendor_id == other.vendor_id
        if (
            same_vendor
            and invoice.invoice_number_normalized
            and invoice.invoice_number_normalized == other.invoice_number_normalized
        ):
            reasons.append(
                f"the same vendor and invoice number ({other.invoice_number_normalized})"
            )
        if (
            same_vendor
            and invoice.invoice_date is not None
            and invoice.invoice_date == other.invoice_date
            and other.total is not None
            and invoice.total == other.total
        ):
            reasons.append(f"the same vendor, date and total ({_usd(other.total)})")
        if reasons:
            found.append(
                InvoiceException(
                    ExceptionType.DUPLICATE_INVOICE,
                    Severity.CRITICAL,
                    f"Looks like invoice #{other.invoice_id}, already received: "
                    + "; ".join(reasons)
                    + ". Paying it again would be a duplicate payment.",
                    {"matches_invoice_id": other.invoice_id, "reasons": reasons},
                )
            )
    return found


def check_bank(invoice: InvoiceFacts, vendor_bank_last4: str | None) -> list[InvoiceException]:
    """Bank last-4 on the invoice vs the vendor record. A changed account is the classic payment
    fraud, so this is critical. A missing value is not a match (see ChecksReport.bank_verified)."""
    if not invoice.bank_last4 or not vendor_bank_last4 or invoice.bank_last4 == vendor_bank_last4:
        return []
    return [
        InvoiceException(
            ExceptionType.BANK_DETAILS_CHANGED,
            Severity.CRITICAL,
            f"The invoice asks for payment to an account ending {invoice.bank_last4}, but the "
            f"vendor record has {vendor_bank_last4}. Verify with the vendor by the phone number "
            "on file, never the one on the invoice.",
            {"invoice_last4": invoice.bank_last4, "vendor_last4": vendor_bank_last4},
        )
    ]


def required_approval_role(total: Decimal, config: CheckConfig) -> Role:
    """A total strictly above the threshold needs a manager; at the threshold a clerk is enough."""
    return Role.MANAGER if total > config.manager_approval_threshold else Role.CLERK


# ---------------------------------------------------------------- all together


def run_checks(
    invoice: InvoiceFacts,
    po: POFacts | None,
    vendor_bank_last4: str | None,
    prior: Sequence[PriorInvoice],
    config: CheckConfig,
) -> ChecksReport:
    exceptions = check_po(invoice, po)
    if po is not None and po.status == POStatus.OPEN:
        exceptions += check_quantities(invoice, po)
        exceptions += check_prices(invoice, po, config)
        exceptions += check_unlisted(invoice, po)
    exceptions += check_totals(invoice, config)
    exceptions += check_duplicate(invoice, prior)
    exceptions += check_bank(invoice, vendor_bank_last4)
    bank_verified = bool(
        invoice.bank_last4 and vendor_bank_last4 and invoice.bank_last4 == vendor_bank_last4
    )
    return ChecksReport(
        exceptions=tuple(exceptions),
        required_role=required_approval_role(invoice.total, config),
        bank_verified=bank_verified,
    )
