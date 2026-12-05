"""Deterministic checks: every rule, and the edges where a rule flips from pass to fail.

All inputs are plain facts, so these tests need no database, no LLM and no network."""

from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from app.checks import (
    CheckConfig,
    InvoiceFacts,
    LineFacts,
    POFacts,
    POLineFacts,
    PriorInvoice,
    check_bank,
    check_duplicate,
    check_po,
    check_prices,
    check_quantities,
    check_totals,
    check_unlisted,
    required_approval_role,
    run_checks,
)
from app.config import Settings
from app.models import ExceptionType, Role, Severity

D = Decimal
CONFIG = CheckConfig(
    price_tolerance_pct=D("2"), total_tolerance=D("0.01"), manager_approval_threshold=D("10000")
)


def po_line(sku: str = "GLV-1", qty: int = 100, price: str = "10.00", received: int = 100, **kw):
    return POLineFacts(sku, f"{sku} description", qty, D(price), received, **kw)


def make_po(*lines: POLineFacts, status: str = "open") -> POFacts:
    return POFacts("PO-1", vendor_id=1, status=status, lines=lines or (po_line(),))


def inv_line(
    sku: str | None = "GLV-1", qty: int = 100, price: str = "10.00", total: str | None = "1000.00"
) -> LineFacts:
    return LineFacts(sku, f"{sku} description", qty, D(price), None if total is None else D(total))


def make_invoice(*lines: LineFacts, **overrides) -> InvoiceFacts:
    lines = lines or (inv_line(),)
    base = dict(
        vendor_id=1,
        invoice_number_normalized="1001",
        po_number="PO-1",
        invoice_date=date(2026, 9, 1),
        subtotal=sum((line.quantity * line.unit_price for line in lines), D("0")),
        tax=D("0"),
        total=sum((line.quantity * line.unit_price for line in lines), D("0")),
        bank_last4="1234",
        file_hash="abc",
        lines=lines,
    )
    return InvoiceFacts(**{**base, **overrides})


def types(found) -> list[ExceptionType]:
    return [e.type for e in found]


# ---------------------------------------------------------------- a clean invoice


def test_a_clean_invoice_has_no_exceptions_and_a_verified_bank() -> None:
    report = run_checks(make_invoice(), make_po(), "1234", [], CONFIG)
    assert report.exceptions == ()
    assert report.bank_verified
    assert report.required_role == Role.CLERK


# ---------------------------------------------------------------- PO


def test_no_po_number_is_missing_po() -> None:
    for blank in (None, "", "   "):
        found = check_po(make_invoice(po_number=blank), None)
        assert types(found) == [ExceptionType.MISSING_PO]


def test_unknown_po_number_is_po_not_found() -> None:
    found = check_po(make_invoice(po_number="PO-999"), None)
    assert types(found) == [ExceptionType.PO_NOT_FOUND]
    assert found[0].evidence["po_number"] == "PO-999"


@pytest.mark.parametrize("status", ["closed", "cancelled"])
def test_closed_or_cancelled_po_is_not_open(status: str) -> None:
    found = check_po(make_invoice(), make_po(status=status))
    assert types(found) == [ExceptionType.PO_NOT_OPEN]
    assert found[0].evidence["po_status"] == status


def test_open_po_passes() -> None:
    assert check_po(make_invoice(), make_po()) == []


def test_line_checks_are_skipped_when_the_po_is_not_open() -> None:
    """The invoice bills 150 of 100 received at a bad price, but the PO is closed: the human has
    to settle the PO first, so only po_not_open (plus invoice-wide checks) is raised."""
    invoice = make_invoice(inv_line(qty=150, price="99.00", total="14850.00"))
    report = run_checks(invoice, make_po(status="closed"), "1234", [], CONFIG)
    assert [e.type for e in report.exceptions] == [ExceptionType.PO_NOT_OPEN]


def test_no_po_means_only_the_po_exception_for_the_lines() -> None:
    report = run_checks(make_invoice(po_number=None), None, "1234", [], CONFIG)
    assert [e.type for e in report.exceptions] == [ExceptionType.MISSING_PO]


# ---------------------------------------------------------------- quantities


def test_billing_exactly_what_was_received_is_fine() -> None:
    po = make_po(po_line(qty=100, received=60))
    assert check_quantities(make_invoice(inv_line(qty=60, total="600.00")), po) == []


def test_billing_one_more_than_received_is_an_exception() -> None:
    po = make_po(po_line(qty=100, received=60))
    found = check_quantities(make_invoice(inv_line(qty=61, total="610.00")), po)
    assert types(found) == [ExceptionType.QUANTITY_EXCEEDS_RECEIVED]
    assert found[0].evidence == {
        "sku": "GLV-1",
        "billed": 61,
        "received": 60,
        "already_billed": 0,
        "allowed": 60,
        "ordered": 100,
    }


def test_a_missing_receipt_means_nothing_can_be_billed() -> None:
    po = make_po(po_line(qty=100, received=0))
    found = check_quantities(make_invoice(), po)
    assert types(found) == [ExceptionType.QUANTITY_EXCEEDS_RECEIVED]
    assert "no goods receipt" in found[0].explanation


def test_a_fully_consumed_po_line_cannot_be_billed_again() -> None:
    """100 received and all 100 already billed by an earlier invoice: nothing left to bill."""
    po = make_po(po_line(qty=100, received=100, invoiced_before=100))
    found = check_quantities(make_invoice(inv_line(qty=1, total="10.00")), po)
    assert types(found) == [ExceptionType.QUANTITY_EXCEEDS_RECEIVED]
    assert found[0].evidence["allowed"] == 0
    assert "already billed" in found[0].explanation


def test_the_remainder_after_an_earlier_partial_billing_is_allowed() -> None:
    po = make_po(po_line(qty=100, received=100, invoiced_before=40))
    assert check_quantities(make_invoice(inv_line(qty=60, total="600.00")), po) == []
    assert check_quantities(make_invoice(inv_line(qty=61, total="610.00")), po) != []


def test_the_same_sku_on_two_lines_is_added_up() -> None:
    po = make_po(po_line(qty=100, received=100))
    two_lines = make_invoice(inv_line(qty=60, total="600.00"), inv_line(qty=60, total="600.00"))
    found = check_quantities(two_lines, po)
    assert found[0].evidence["billed"] == 120


def test_overbilling_one_sku_does_not_flag_the_others() -> None:
    po = make_po(po_line("A", received=100), po_line("B", received=100))
    invoice = make_invoice(inv_line("A", qty=100), inv_line("B", qty=101, total="1010.00"))
    found = check_quantities(invoice, po)
    assert [e.evidence["sku"] for e in found] == ["B"]


def test_sku_matching_ignores_case_and_spacing() -> None:
    po = make_po(po_line("glv-1", received=10))
    assert check_quantities(make_invoice(inv_line(" GLV-1 ", qty=11)), po) != []


# ---------------------------------------------------------------- prices


def test_a_price_exactly_at_the_tolerance_passes() -> None:
    """2% over 10.00 is 10.20: allowed. One cent more is not."""
    po = make_po(po_line(price="10.00"))
    assert check_prices(make_invoice(inv_line(price="10.20")), po, CONFIG) == []
    found = check_prices(make_invoice(inv_line(price="10.21")), po, CONFIG)
    assert types(found) == [ExceptionType.PRICE_ABOVE_PO]


def test_price_exception_carries_the_numbers() -> None:
    found = check_prices(make_invoice(inv_line(price="11.50")), make_po(), CONFIG)
    assert found[0].evidence == {
        "sku": "GLV-1",
        "invoice_price": "11.50",
        "po_price": "10.00",
        "over_by": "1.50",
        "percent_over": "15.00",
        "tolerance_pct": "2",
        "quantity": 100,
    }


def test_a_lower_price_is_never_an_exception() -> None:
    assert check_prices(make_invoice(inv_line(price="1.00")), make_po(), CONFIG) == []


def test_the_tolerance_comes_from_the_config_not_the_code() -> None:
    po = make_po(po_line(price="10.00"))
    invoice = make_invoice(inv_line(price="10.50"))
    assert check_prices(invoice, po, CONFIG) != []  # 5% over, tolerance 2%
    assert check_prices(invoice, po, replace(CONFIG, price_tolerance_pct=D("5"))) == []
    assert check_prices(invoice, po, replace(CONFIG, price_tolerance_pct=D("0"))) != []


def test_any_positive_price_on_a_free_po_line_is_over() -> None:
    po = make_po(po_line(price="0.00"))
    found = check_prices(make_invoice(inv_line(price="0.01")), po, CONFIG)
    assert found[0].evidence["percent_over"] is None


# ---------------------------------------------------------------- unlisted charges


def test_a_line_that_is_not_on_the_po_is_a_freight_charge() -> None:
    invoice = make_invoice(inv_line(), inv_line("FRT", qty=1, price="85.00", total="85.00"))
    found = check_unlisted(invoice, make_po())
    assert types(found) == [ExceptionType.FREIGHT_CHARGE]
    assert found[0].evidence["amount"] == "85.00"
    assert found[0].evidence["po_number"] == "PO-1"


def test_a_line_with_no_sku_matches_the_po_by_description() -> None:
    line = LineFacts(None, "GLV-1 description", 100, D("10.00"), D("1000.00"))
    assert check_unlisted(make_invoice(line), make_po()) == []


def test_a_line_with_no_sku_and_an_unknown_description_is_unlisted() -> None:
    line = LineFacts(None, "Fuel surcharge", 1, D("12.00"), D("12.00"))
    assert types(check_unlisted(make_invoice(line), make_po())) == [ExceptionType.FREIGHT_CHARGE]


def test_an_unlisted_line_does_not_also_count_as_a_quantity_or_price_problem() -> None:
    invoice = make_invoice(inv_line(), inv_line("FRT", qty=1, price="85.00", total="85.00"))
    report = run_checks(invoice, make_po(), "1234", [], CONFIG)
    assert [e.type for e in report.exceptions] == [ExceptionType.FREIGHT_CHARGE]


# ---------------------------------------------------------------- totals


def test_consistent_numbers_pass() -> None:
    assert check_totals(make_invoice(), CONFIG) == []


def test_a_total_off_by_exactly_the_tolerance_passes() -> None:
    assert check_totals(make_invoice(total=D("1000.01")), CONFIG) == []
    assert types(check_totals(make_invoice(total=D("1000.02")), CONFIG)) == [
        ExceptionType.TOTAL_MISMATCH
    ]


def test_tax_is_added_to_the_subtotal() -> None:
    assert check_totals(make_invoice(tax=D("80.00"), total=D("1080.00")), CONFIG) == []
    assert check_totals(make_invoice(tax=D("80.00")), CONFIG) != []  # tax not in the total


def test_a_wrong_line_amount_is_reported() -> None:
    invoice = make_invoice(inv_line(total="990.00"), subtotal=D("990.00"), total=D("990.00"))
    found = check_totals(invoice, CONFIG)
    assert "line 1: 100 x 10.00 = 1000.00" in found[0].evidence["problems"][0]


def test_lines_that_do_not_add_up_to_the_subtotal_are_reported() -> None:
    found = check_totals(make_invoice(subtotal=D("900.00"), total=D("900.00")), CONFIG)
    assert any("the lines add up to 1000.00" in p for p in found[0].evidence["problems"])


def test_unprinted_subtotal_tax_and_line_amounts_are_not_errors() -> None:
    invoice = make_invoice(inv_line(total=None), subtotal=None, tax=None)
    assert check_totals(invoice, CONFIG) == []


def test_the_total_tolerance_comes_from_the_config() -> None:
    off_by_a_dollar = make_invoice(total=D("1001.00"))
    assert check_totals(off_by_a_dollar, CONFIG) != []
    assert check_totals(off_by_a_dollar, replace(CONFIG, total_tolerance=D("1.00"))) == []


# ---------------------------------------------------------------- duplicates


def prior(**overrides) -> PriorInvoice:
    base = dict(
        invoice_id=7,
        vendor_id=1,
        invoice_number_normalized="1001",
        invoice_date=date(2026, 8, 1),
        total=D("1000.00"),
        file_hash="other",
    )
    return PriorInvoice(**{**base, **overrides})


def test_same_vendor_and_normalised_number_is_a_duplicate() -> None:
    found = check_duplicate(make_invoice(), [prior()])
    assert types(found) == [ExceptionType.DUPLICATE_INVOICE]
    assert found[0].severity == Severity.CRITICAL
    assert found[0].evidence["matches_invoice_id"] == 7
    assert "invoice number" in found[0].evidence["reasons"][0]


def test_the_same_number_from_another_vendor_is_not_a_duplicate() -> None:
    assert check_duplicate(make_invoice(), [prior(vendor_id=2)]) == []


def test_the_same_file_is_a_duplicate_even_with_a_different_vendor() -> None:
    found = check_duplicate(make_invoice(), [prior(vendor_id=2, file_hash="abc")])
    assert found[0].evidence["reasons"] == ["the identical file"]


def test_a_reformatted_number_is_caught_by_vendor_date_and_total() -> None:
    """The invoice number was misread ("V003-001955" as "1955"), so numbers differ; the same
    vendor, date and total still give it away."""
    resend = make_invoice(
        invoice_number_normalized="1955", invoice_date=date(2026, 8, 1), total=D("1000.00")
    )
    found = check_duplicate(resend, [prior(invoice_number_normalized="V003001955")])
    assert "vendor, date and total" in found[0].evidence["reasons"][0]


def test_same_total_on_a_different_date_is_not_a_duplicate() -> None:
    other_day = make_invoice(invoice_number_normalized="2", invoice_date=date(2026, 9, 9))
    assert check_duplicate(other_day, [prior(invoice_number_normalized="1")]) == []


def test_an_unknown_vendor_never_matches_on_number_or_total() -> None:
    assert check_duplicate(make_invoice(vendor_id=None), [prior(vendor_id=None)]) == []


def test_several_signals_for_one_prior_invoice_make_one_exception() -> None:
    same = prior(invoice_date=date(2026, 9, 1), file_hash="abc")
    found = check_duplicate(make_invoice(), [same])
    assert len(found) == 1 and len(found[0].evidence["reasons"]) == 3


def test_no_prior_invoices_means_no_duplicate() -> None:
    assert check_duplicate(make_invoice(), []) == []


# ---------------------------------------------------------------- bank


def test_a_different_bank_account_is_critical() -> None:
    found = check_bank(make_invoice(bank_last4="9999"), "1234")
    assert types(found) == [ExceptionType.BANK_DETAILS_CHANGED]
    assert found[0].severity == Severity.CRITICAL
    assert found[0].evidence == {"invoice_last4": "9999", "vendor_last4": "1234"}
    assert "phone number on file" in found[0].explanation


def test_the_same_bank_account_passes() -> None:
    assert check_bank(make_invoice(), "1234") == []


def test_a_missing_bank_number_is_not_flagged_but_is_not_verified_either() -> None:
    invoice = make_invoice(bank_last4=None)
    assert check_bank(invoice, "1234") == []
    assert not run_checks(invoice, make_po(), "1234", [], CONFIG).bank_verified


def test_an_unknown_vendor_cannot_have_its_bank_verified() -> None:
    report = run_checks(make_invoice(vendor_id=None), make_po(), None, [], CONFIG)
    assert not report.bank_verified and report.exceptions == ()


# ---------------------------------------------------------------- approval tier


def test_a_total_exactly_at_the_threshold_needs_only_a_clerk() -> None:
    assert required_approval_role(D("10000.00"), CONFIG) == Role.CLERK


def test_a_total_one_cent_over_the_threshold_needs_a_manager() -> None:
    assert required_approval_role(D("10000.01"), CONFIG) == Role.MANAGER


def test_the_threshold_comes_from_the_config() -> None:
    strict = replace(CONFIG, manager_approval_threshold=D("5000"))
    assert required_approval_role(D("5000.01"), strict) == Role.MANAGER
    assert required_approval_role(D("5000.01"), CONFIG) == Role.CLERK


def test_the_report_carries_the_required_role() -> None:
    big = make_invoice(inv_line(qty=1100, total="11000.00"))
    report = run_checks(big, make_po(po_line(qty=1100, received=1100)), "1234", [], CONFIG)
    assert report.required_role == Role.MANAGER


# ---------------------------------------------------------------- the whole run


def test_several_problems_are_all_reported_in_a_stable_order() -> None:
    invoice = make_invoice(
        inv_line(qty=150, price="12.00", total="1800.00"),
        bank_last4="9999",
        total=D("1900.00"),
        subtotal=D("1800.00"),
    )
    report = run_checks(invoice, make_po(), "1234", [prior()], CONFIG)
    assert [e.type for e in report.exceptions] == [
        ExceptionType.QUANTITY_EXCEEDS_RECEIVED,
        ExceptionType.PRICE_ABOVE_PO,
        ExceptionType.TOTAL_MISMATCH,
        ExceptionType.DUPLICATE_INVOICE,
        ExceptionType.BANK_DETAILS_CHANGED,
    ]
    assert report.has_critical


def test_the_same_inputs_always_give_the_same_report() -> None:
    args = (make_invoice(bank_last4="9999"), make_po(), "1234", [prior()], CONFIG)
    assert run_checks(*args) == run_checks(*args)


def test_every_exception_has_json_safe_evidence() -> None:
    import json

    invoice = make_invoice(
        inv_line(qty=150, price="12.00", total="1800.00"), bank_last4="9999", total=D("5")
    )
    report = run_checks(invoice, make_po(), "1234", [prior()], CONFIG)
    json.dumps([e.evidence for e in report.exceptions])  # raises on a Decimal or a date


def test_config_is_built_from_settings() -> None:
    settings = Settings(
        price_tolerance_pct=D("3.5"),
        total_tolerance=D("0.05"),
        manager_approval_threshold=D("7500"),
    )
    config = CheckConfig.from_settings(settings)
    assert (config.price_tolerance_pct, config.total_tolerance) == (D("3.5"), D("0.05"))
    assert config.manager_approval_threshold == D("7500")


def test_the_default_settings_match_the_documented_tolerances() -> None:
    config = CheckConfig.from_settings(Settings(_env_file=None))
    assert config.price_tolerance_pct == D("2")
    assert config.total_tolerance == D("0.01")
    assert config.manager_approval_threshold == D("10000")
