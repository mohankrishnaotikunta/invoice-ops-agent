import pytest

from app.invoice_numbers import normalize_invoice_number


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # the same invoice, written differently
        ("INV-00417", "417"),
        ("inv 417", "417"),
        ("INV00417", "417"),
        ("417", "417"),
        ("000417", "417"),
        ("  INV-417  ", "417"),
        ("Invoice No. 00417", "417"),
        ("INVOICE #417", "417"),
        ("Inv. No: 0417", "417"),
        ("INV_04-17", "417"),
        ("417/", "417"),
        # letters inside the number are kept
        ("A-0012", "A0012"),
        ("INV-A0012", "A0012"),
        ("2026-00417", "202600417"),
        # "INV" only counts as a prefix when it is a whole word
        ("INVENTORY-12", "INVENTORY12"),
        ("NOVA-7", "NOVA7"),
        # zeros
        ("INV-0000", "0"),
        ("0", "0"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert normalize_invoice_number(raw) == expected


def test_different_numbers_stay_different() -> None:
    assert normalize_invoice_number("INV-417") != normalize_invoice_number("INV-4170")
    assert normalize_invoice_number("INV-0417") != normalize_invoice_number("INV-1417")


def test_idempotent() -> None:
    once = normalize_invoice_number("Invoice No. 00417-B")
    assert normalize_invoice_number(once) == once
