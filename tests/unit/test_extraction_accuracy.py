"""The accuracy script's comparison rules: if these are wrong, the reported numbers lie."""

from typing import Any

from app.extract import InvoiceDraft
from scripts.extraction_accuracy import FIELDS, field_matches

EXPECTED: dict[str, Any] = {
    "vendor_name": "TIDEWATER DIAGNOSTICS",
    "invoice_number": "V003-004134",
    "invoice_date": "2026-11-08",
    "po_number": None,
    "lines": [
        {
            "sku": "SPC-CUP-100",
            "description": "X",
            "quantity": 100,
            "unit_price": "15.84",
            "line_total": "1584.00",
        }
    ],
    "subtotal": "1584.00",
    "tax": "0.00",
    "total": "1584.00",
    "remit_to_bank_last4": "3164",
}


def draft(**overrides: Any) -> InvoiceDraft:
    base = {
        "vendor_name": "Tidewater  Diagnostics",
        "invoice_number": "V003-004134",
        "invoice_date": "2026-11-08",
        "po_number": None,
        "lines": [
            {
                "sku": "SPC-CUP-100",
                "description": "x",
                "quantity": 100,
                "unit_price": 15.84,
                "line_total": 1584,
            }
        ],
        "subtotal": 1584,
        "tax": 0,
        "total": 1584.0,
        "remit_to_bank_last4": "3164",
    }
    return InvoiceDraft.model_validate({**base, **overrides})


def test_all_right_despite_case_spacing_and_number_format() -> None:
    assert all(field_matches(draft(), EXPECTED).values())


def test_needs_review_counts_as_wrong_everywhere() -> None:
    assert field_matches(None, EXPECTED) == dict.fromkeys(FIELDS, False)


def test_invented_po_number_is_wrong() -> None:
    assert field_matches(draft(po_number="PO-2026-0015"), EXPECTED)["po_number"] is False


def test_missing_bank_last4_is_wrong() -> None:
    assert field_matches(draft(remit_to_bank_last4=None), EXPECTED)["remit_to_bank_last4"] is False


def test_one_wrong_line_breaks_lines_exact_only() -> None:
    lines = [
        {
            "sku": "SPC-CUP-100",
            "description": "x",
            "quantity": 10,
            "unit_price": 15.84,
            "line_total": 1584,
        }
    ]
    result = field_matches(draft(lines=lines), EXPECTED)
    assert result["lines_exact"] is False
    assert result["line_count"] is True and result["total"] is True
