"""Answer-key parsers for the public datasets: if these are wrong, the accuracy table lies."""

from datetime import date
from decimal import Decimal

from scripts.external_sources import (
    fatura_expected,
    midd_expected,
    net_recorded_as_total,
    parse_amount,
    parse_date,
    same_invoice_number,
    strip_number_label,
)


def test_amounts_in_every_annotated_style() -> None:
    assert parse_amount("12 973,88") == Decimal("12973.88")  # Kaggle, space + decimal comma
    assert parse_amount("5857,51") == Decimal("5857.51")
    assert parse_amount("1 279.58") == Decimal("1279.58")
    assert parse_amount("1,02,896.00") == Decimal("102896.00")  # MIDD, Indian grouping
    assert parse_amount("TOTAL : 52.97 USD") is not None
    assert parse_amount("") is None and parse_amount(None) is None


def test_invoice_number_labels_are_stripped() -> None:
    assert strip_number_label("INVOICE ID INV/30-53/825") == "INV/30-53/825"
    assert strip_number_label("INVOICE # 8Y3M7d-145") == "8Y3M7d-145"
    assert strip_number_label("Invoice number 3588-922") == "3588-922"
    assert strip_number_label("INVOICE") is None


def test_invoice_numbers_compare_ignoring_case_and_spacing() -> None:
    assert same_invoice_number("TI-291/19-20", "TI-291/19 - 20")
    assert not same_invoice_number("TI-291/19", "TI-291/19 - 20")
    assert not same_invoice_number(None, "1")


def test_fatura_annotation() -> None:
    annotation = {
        "NUMBER": {"text": "INVOICE ID INV/30-53/825"},
        "DATE": {"text": "Invoice Date: 17-Oct-2007"},
        "TOTAL": {"text": "TOTAL : 52.97 USD"},
    }
    expected = fatura_expected(annotation)
    assert expected.invoice_number == "INV/30-53/825"
    assert expected.invoice_date == date(2007, 10, 17)
    assert expected.total == Decimal("52.97")
    assert fatura_expected({"BUYER": {"text": "x"}}).total is None  # not annotated: unscored


def test_midd_tokens() -> None:
    rows = [
        {"Text": "TI-291/19", "Tag": "B-INV_NO"},
        {"Text": "-", "Tag": "I-INV_NO"},
        {"Text": "20", "Tag": "I-INV_NO"},
        {"Text": "25", "Tag": "B-INV_DT"},
        {"Text": "/", "Tag": "I-INV_DT"},
        {"Text": "Feb-20", "Tag": "I-INV_DT"},
        {"Text": "1,02,896.00", "Tag": "B-GT_AMT"},
        {"Text": "Total", "Tag": "B-GT_AMTL"},
    ]
    expected = midd_expected(rows)
    assert expected.invoice_number == "TI-291/19 - 20"
    assert expected.invoice_date == date(2020, 2, 25)
    assert expected.total == Decimal("102896.00")


def test_dates_try_each_format_in_order() -> None:
    assert parse_date("12/08/2013", ("%m/%d/%Y",)) == date(2013, 12, 8)
    assert parse_date("04-Jun-19", ("%d-%m-%Y", "%d-%b-%y")) == date(2019, 6, 4)
    assert parse_date("not a date", ("%d-%m-%Y",)) is None


def _label(total: str, tax: str, *items: str) -> dict[str, object]:
    return {
        "subtotal": {"total": total, "tax": tax},
        "items": [{"total_price": amount} for amount in items],
    }


def test_label_with_net_recorded_as_total_is_detected() -> None:
    # batch1-0167: the one item is 95.22 gross; the label says total 86.56 and tax 8.66.
    assert net_recorded_as_total(_label("86.56", "8.66", "95.22"))


def test_label_with_the_gross_total_is_not_flagged() -> None:
    # batch1-0026: items add up to the labelled total, the tax is already inside it.
    assert not net_recorded_as_total(_label("9256.59", "841.51", "8113.60", "1142.99"))


def test_net_detection_reads_european_and_spaced_amounts() -> None:
    assert net_recorded_as_total(_label("2 667,91", "266,79", "2 934,70"))
    assert not net_recorded_as_total(_label("2 934,70", "266,79", "2 529,96", "261,80", "142,94"))


def test_net_detection_does_not_guess_without_the_numbers() -> None:
    assert not net_recorded_as_total(_label("100.00", "", "100.00"))  # no tax recorded
    assert not net_recorded_as_total(_label("100.00", "10.00"))  # no items
    assert not net_recorded_as_total(_label("100.00", "10.00", ""))  # unreadable item
