"""Invoice-number normalization for duplicate detection.

Vendors re-send the same invoice with cosmetic changes: "INV-00417", "inv 417", "417",
"Invoice No. 00417". All of these normalize to "417", so the duplicate check (Phase 5) can compare
(vendor, normalized number) and catch the resubmission.
"""

import re

_SEP = r"[\s#:.\-_/]"
# "INV" / "INVOICE", optionally followed by "NO" / "NUM" / "NUMBER", each only as a whole word
# (a letter may not follow), so "INVENTORY-12" and "NOVA-7" keep their letters.
_PREFIX = re.compile(rf"^(?:INVOICE|INV)(?![A-Z]){_SEP}*(?:(?:NUMBER|NUM|NO)(?![A-Z]){_SEP}*)?")
_SEPARATORS = re.compile(rf"{_SEP}+")


def normalize_invoice_number(raw: str) -> str:
    """Uppercase; drop an INV/INVOICE (No.) prefix, spaces, dashes and other separators; drop
    leading zeros. A number made only of zeros becomes "0"; an empty input stays ""."""
    value = _PREFIX.sub("", raw.strip().upper())
    value = _SEPARATORS.sub("", value)
    stripped = value.lstrip("0")
    if stripped:
        return stripped
    return "0" if value else ""
