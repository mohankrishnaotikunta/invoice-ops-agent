"""Answer keys for the public datasets in data/raw/, in one common shape.

Each dataset annotates different things in a different format. To compare them on one table we
score the three fields every source has: invoice number, invoice date and total. A field a
document's annotation doesn't give is `None` and is left out of that field's score.

    Source                     What we read          Where the answer key comes from
    synthetic PDFs             PDF text layer        data/golden/*.json
    Company Documents          PDF text layer        the template's printed "Order ID",
                                                     "Order Date", "TotalPrice" (no annotation
                                                     file ships; the template has no separate
                                                     invoice number, so Order ID stands in)
    Kaggle invoice images      OCR (image)           annotations CSV (JSON column)
    FATURA                     OCR (image)           Annotations/Original_Format/*.json
    degraded copies            OCR (image)           the original image's annotation
    MIDD                       token text, NO OCR    IOB tags (the Zenodo record has no scans)

The parsers turn each source's annotation text into plain values: "INVOICE ID INV/30-53/825"
-> "INV/30-53/825"; "12 973,88" -> 12973.88; "04-Jun-19" -> 2019-06-04.
"""

import csv
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FATURA_DIR = RAW / "fatura" / "invoices_dataset_final"
KAGGLE_DIR = RAW / "invoice_images_ocr"
COMPANY_DIR = RAW / "company_documents" / "CompanyDocuments" / "invoices"
MIDD_DIR = RAW / "midd" / "IOB"
DEGRADED_MANIFEST = RAW / "degraded" / "MANIFEST.json"


@dataclass(frozen=True)
class Expected:
    invoice_number: str | None
    invoice_date: date | None
    total: Decimal | None


@dataclass(frozen=True)
class Sample:
    name: str
    expected: Expected
    path: Path | None = None  # a file to read (PDF or image)
    text: str | None = None  # or text given directly (MIDD)


# ---------------------------------------------------------------- value parsers


def parse_amount(text: str | None) -> Decimal | None:
    """An amount as annotated: "1,284.50", "12 973,88", "5857,51", "1,02,896.00", "52.97 USD"."""
    if not text:
        return None
    match = re.search(r"\d[\d ,.']*\d|\d", text)
    if not match:
        return None
    token = match.group().replace(" ", "").replace("'", "")
    if re.fullmatch(r"[\d.]*,\d{2}", token):  # decimal comma
        token = token.replace(".", "").replace(",", ".")
    else:
        token = token.replace(",", "")
    try:
        return Decimal(token)
    except InvalidOperation:
        return None


def parse_date(text: str | None, formats: tuple[str, ...]) -> date | None:
    if not text:
        return None
    for fmt in formats:
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    return None


_NUMBER_LABEL = re.compile(
    r"^\s*(?:invoice|inv\.?)?\s*(?:id|#|number|no\.?|num)?\s*[:#.]?\s*", re.IGNORECASE
)


def strip_number_label(text: str | None) -> str | None:
    """'INVOICE ID INV/30-53/825' -> 'INV/30-53/825'. None if no number is left."""
    if not text:
        return None
    value = _NUMBER_LABEL.sub("", text.strip(), count=1).strip()
    return value if re.search(r"\d", value) else None


def same_invoice_number(got: str | None, expected: str) -> bool:
    """Equal ignoring case and whitespace ("TI-291/19 - 20" == "TI-291/19-20")."""
    if got is None:
        return False
    squash = lambda s: re.sub(r"\s+", "", s).casefold()  # noqa: E731
    return squash(got) == squash(expected)


# ---------------------------------------------------------------- one loader per source


def company_documents() -> Iterator[Sample]:
    import pymupdf

    for path in sorted(COMPANY_DIR.glob("*.pdf")):
        with pymupdf.open(path) as doc:
            text = "\n".join(page.get_text() for page in doc)
        number = re.search(r"Order ID:\s*(\d+)", text)
        when = re.search(r"Order Date:\s*(\d{4}-\d{2}-\d{2})", text)
        total = re.search(r"TotalPrice\s+([\d.,]+)", text)
        yield Sample(
            path.name,
            Expected(
                number.group(1) if number else None,
                parse_date(when.group(1), ("%Y-%m-%d",)) if when else None,
                parse_amount(total.group(1)) if total else None,
            ),
            path=path,
        )


def _kaggle_annotations() -> dict[str, Expected]:
    keys = {}
    with (KAGGLE_DIR / "annotations_sample.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            data = json.loads(row["Json Data"])
            invoice = data.get("invoice", {})
            keys[row["File Name"]] = Expected(
                (invoice.get("invoice_number") or "").strip() or None,
                parse_date(invoice.get("invoice_date"), ("%m/%d/%Y",)),
                parse_amount((data.get("subtotal") or {}).get("total")),
            )
    return keys


def net_recorded_as_total(data: dict[str, Any]) -> bool:
    """True when a Kaggle label's "total" is the net amount, not the amount due.

    The item amounts are gross (net plus tax). When the annotated total plus the annotated tax
    equals their sum, but the total alone does not, the total excludes the tax: the page prints a
    larger total than the label records. Scoring against such a label counts a correct reading
    as wrong, so the accuracy report also shows Kaggle without these rows."""
    summary = data.get("subtotal") or {}
    total, tax = parse_amount(summary.get("total")), parse_amount(summary.get("tax"))
    amounts = [parse_amount(item.get("total_price")) for item in data.get("items", [])]
    if total is None or not tax or tax <= 0 or not amounts or None in amounts:
        return False
    gross = sum(amounts, Decimal("0"))
    cent = Decimal("0.01")
    return abs(gross - total) > cent and abs(gross - (total + tax)) <= cent


def kaggle_net_total_files() -> set[str]:
    """File names of Kaggle images whose label records the net amount as the total."""
    with (KAGGLE_DIR / "annotations_sample.csv").open(encoding="utf-8", newline="") as f:
        return {
            row["File Name"]
            for row in csv.DictReader(f)
            if net_recorded_as_total(json.loads(row["Json Data"]))
        }


def kaggle_images() -> Iterator[Sample]:
    keys = _kaggle_annotations()
    for name, expected in sorted(keys.items()):
        path = KAGGLE_DIR / "images" / name
        if path.exists():
            yield Sample(name, expected, path=path)


def _text(annotation: dict[str, Any], key: str) -> str | None:
    value = annotation.get(key)
    return value.get("text") if isinstance(value, dict) else None


def fatura_expected(annotation: dict[str, Any]) -> Expected:
    date_text = _text(annotation, "DATE")
    found = re.search(r"\d{1,2}-[A-Za-z]{3}-\d{4}", date_text or "")
    total_text = _text(annotation, "TOTAL") or _text(annotation, "AMOUNT_DUE")
    return Expected(
        strip_number_label(_text(annotation, "NUMBER")),
        parse_date(found.group(), ("%d-%b-%Y",)) if found else None,
        parse_amount(re.sub(r"^[^\d]*", "", total_text)) if total_text else None,
    )


def _fatura_annotation(image_name: str) -> dict[str, Any]:
    path = FATURA_DIR / "Annotations" / "Original_Format" / f"{Path(image_name).stem}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def fatura() -> Iterator[Sample]:
    for path in sorted((FATURA_DIR / "images").glob("*.jpg")):
        yield Sample(path.name, fatura_expected(_fatura_annotation(path.name)), path=path)


def degraded(source: str) -> Iterator[Sample]:
    """Degraded copies (data/degrade.py), scored against their original's answer key."""
    manifest = json.loads(DEGRADED_MANIFEST.read_text(encoding="utf-8"))
    kaggle = _kaggle_annotations() if source == "invoice_images_ocr" else {}
    for entry in manifest["images"]:
        if entry["source"] != source:
            continue
        original = Path(entry["original"]).name
        expected = (
            kaggle[original]
            if source == "invoice_images_ocr"
            else fatura_expected(_fatura_annotation(original))
        )
        yield Sample(original, expected, path=RAW / entry["degraded"])


def midd_expected(rows: list[dict[str, str]]) -> Expected:
    def tagged(tag: str) -> str:
        return " ".join(r["Text"] for r in rows if r["Tag"] in (f"B-{tag}", f"I-{tag}"))

    formats = ("%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d-%b-%y", "%d-%b-%Y", "%d/%m/%y", "%d/%b-%y")
    return Expected(
        tagged("INV_NO") or None,
        # Dates are split into tokens ("25 / Feb-20"): rejoin them without spaces.
        parse_date(tagged("INV_DT").replace(" ", ""), formats),
        parse_amount(tagged("GT_AMT")),
    )


def midd() -> Iterator[Sample]:
    """MIDD ships tokens, not page images: the text is the tokens joined in reading order."""
    for path in sorted(MIDD_DIR.glob("*/*.csv")):
        with path.open(encoding="utf-8", errors="replace", newline="") as f:
            rows = list(csv.DictReader(f))
        text = " ".join(r["Text"] for r in rows)
        yield Sample(f"{path.parent.name}/{path.name}", midd_expected(rows), text=text)


# Row label -> (loader, needs OCR)
SOURCES: dict[str, tuple[Callable[[], Iterator[Sample]], bool]] = {
    "Company Documents (text PDFs)": (company_documents, False),
    "Kaggle invoice images, clean": (kaggle_images, True),
    "Kaggle invoice images, degraded": (lambda: degraded("invoice_images_ocr"), True),
    "FATURA (unseen layouts), clean": (fatura, True),
    "FATURA (unseen layouts), degraded": (lambda: degraded("fatura"), True),
    "MIDD (text only, NO OCR)": (midd, False),
}
