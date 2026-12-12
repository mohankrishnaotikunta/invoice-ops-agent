"""The accuracy script's comparison rules: if these are wrong, the reported numbers lie."""

from typing import Any

from app.extract import InvoiceDraft
from scripts.extraction_accuracy import FIELDS, field_matches, source_table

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
        "taxes": [0],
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


def _row(status: str, total_right: bool | None, flagged: bool = False) -> dict[str, Any]:
    return {
        "source": "FATURA (unseen layouts), clean",
        "status": status,
        "method": "ocr",
        "ocr_confidence": 80.0,
        "common": {"invoice_number": True, "invoice_date": True, "total": total_right},
        "arithmetic_errors": ["subtotal does not add up"] if flagged else [],
    }


def test_source_table_counts_only_unflagged_wrong_totals_as_silent() -> None:
    rows = [
        _row("extracted", True),
        _row("extracted", False),  # silent: wrong and nothing stops it
        _row("extracted", False, flagged=True),  # wrong but flagged for a human
        _row("needs_review", None),
    ]
    table = source_table(rows, skipped={"MIDD (text only, NO OCR)": "no data"})
    fatura = next(line for line in table if line.startswith("| FATURA"))
    assert fatura.endswith("| 1 |")
    assert "| 4 | ocr 4 | 80 | 75.0% | 25.0% |" in fatura
    assert "33.3% (1/3)" in fatura  # needs_review has no total to score
    assert any("skipped: no data" in line for line in table)


def test_kaggle_gets_a_second_row_without_the_net_as_total_labels() -> None:
    def kaggle(name: str, total_right: bool) -> dict[str, Any]:
        return {
            **_row("extracted", total_right),
            "source": "Kaggle invoice images, clean",
            "file": name,
        }

    rows = [kaggle("a.jpg", True), kaggle("b.jpg", False), kaggle("c.jpg", False)]
    table = source_table(rows, skipped={}, net_total_files={"b.jpg"})
    as_is, without = [line for line in table if line.startswith("| Kaggle")]
    assert "| 3 |" in as_is and "33.3% (1/3)" in as_is
    assert "excluding 1 labels with net recorded as total | 2 |" in without
    assert "50.0% (1/2)" in without
    # other sources never get an excluding row
    other = [{**_row("extracted", True), "file": "b.jpg"}]
    assert len(source_table(other, skipped={}, net_total_files={"b.jpg"})) == 3


def test_the_lowcountry_golden_set_is_scored_like_the_synthetic_one() -> None:
    from scripts.extraction_accuracy import (
        LOWCOUNTRY,
        LOWCOUNTRY_DIR,
        SOURCE_KEYS,
        synthetic_samples,
    )

    samples = list(
        synthetic_samples(LOWCOUNTRY_DIR / "golden", LOWCOUNTRY_DIR / "invoices", "lc_*.json")
    )
    assert LOWCOUNTRY in SOURCE_KEYS.values() and len(samples) == 9
    for sample, golden in samples:
        assert sample.name.startswith("lc_") and sample.path is not None  # PDFs: made by seed
        # The answer key has every field the scorer reads.
        assert set(golden["expected_fields"]) >= {"invoice_number", "lines", "total"}
        assert not any(field_matches(None, golden["expected_fields"]).values())  # no extraction
