"""Answer-key parsers for the public datasets: if these are wrong, the accuracy table lies."""

from datetime import date
from decimal import Decimal

from scripts.external_sources import (
    fatura_expected,
    midd_expected,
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
