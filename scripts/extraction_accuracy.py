"""Extraction accuracy: per field on the synthetic set, and one row per data source.

    uv run python tasks.py accuracy                           (in Docker, which has Tesseract)
    uv run python scripts/extraction_accuracy.py              (host; OCR rows need Tesseract)
    uv run python scripts/extraction_accuracy.py --sources synthetic,midd --limit 10

Runs the real pipeline (`read_document` -> `extract_document`) on every document and compares
the result with its answer key. An invoice that ends in `needs_review` counts as wrong on every
field: routing to a human is the safe outcome, but it is not a correct extraction.

1. Synthetic PDFs: every field, overall and per layout, against data/golden/.
2. Every source (see scripts/external_sources.py for where each answer key comes from): the
   three fields all sources annotate (invoice number, date, total), plus how each document was
   read (text layer / OCR / vision) and the mean OCR confidence. MIDD is text only, NO OCR.

Comparison rules: vendor name and invoice number ignore case and spacing; money compares as
Decimal (1284.5 == 1284.50); everything else must match exactly, including null for
"not printed". A field a document's annotation doesn't give is left out of that field's score.

LLM responses are cached in data/cache/ (keyed by model + exact prompt + schema + image), so
re-runs are instant and any prompt change re-queries automatically.
"""

import argparse
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.extract import ExtractionResult, InvoiceDraft, extract_document  # noqa: E402
from app.llm import LLMClient, RecordingClient, get_llm_client, get_vision_client  # noqa: E402
from app.log import configure_logging  # noqa: E402
from app.ocr import DocumentText, PageText, read_document  # noqa: E402
from scripts.external_sources import (  # noqa: E402
    SOURCES,
    Expected,
    Sample,
    kaggle_net_total_files,
    same_invoice_number,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "data" / "golden"
INVOICE_DIR = ROOT / "data" / "invoices"
CACHE_DIR = ROOT / "data" / "cache"
LOWCOUNTRY_DIR = ROOT / "data" / "lowcountry"

SYNTHETIC = "Synthetic PDFs (text layer)"
LOWCOUNTRY = "Lowcountry PDFs (second client)"
FIELDS = [
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "po_number",
    "subtotal",
    "tax",
    "total",
    "remit_to_bank_last4",
    "line_count",
    "lines_exact",
]
COMMON_FIELDS = ["invoice_number", "invoice_date", "total"]
SOURCE_KEYS = {
    "synthetic": SYNTHETIC,
    "lowcountry": LOWCOUNTRY,
    "company": "Company Documents (text PDFs)",
    "kaggle": "Kaggle invoice images, clean",
    "kaggle-degraded": "Kaggle invoice images, degraded",
    "fatura": "FATURA (unseen layouts), clean",
    "fatura-degraded": "FATURA (unseen layouts), degraded",
    "midd": "MIDD (text only, NO OCR)",
}


def _squash(text: str | None) -> str | None:
    return None if text is None else re.sub(r"\s+", " ", text).strip().lower()


def _money(value: Any) -> Decimal | None:
    return None if value is None else Decimal(str(value))


# ---------------------------------------------------------------- scoring


def field_matches(got: InvoiceDraft | None, expected: dict[str, Any]) -> dict[str, bool]:
    """Synthetic set: which fields were extracted exactly right. All False with no extraction."""
    if got is None:
        return dict.fromkeys(FIELDS, False)
    exp_lines = expected["lines"]
    lines_exact = len(got.lines) == len(exp_lines) and all(
        g.sku == e["sku"]
        and g.quantity == e["quantity"]
        and g.unit_price == _money(e["unit_price"])
        and g.line_total == _money(e["line_total"])
        for g, e in zip(got.lines, exp_lines, strict=False)
    )
    return {
        "vendor_name": _squash(got.vendor_name) == _squash(expected["vendor_name"]),
        "invoice_number": got.invoice_number.strip() == expected["invoice_number"],
        "invoice_date": got.invoice_date.isoformat() == expected["invoice_date"],
        "po_number": got.po_number == expected["po_number"],
        "subtotal": got.subtotal == _money(expected["subtotal"]),
        "tax": got.tax == _money(expected["tax"]),
        "total": got.total == _money(expected["total"]),
        "remit_to_bank_last4": got.remit_to_bank_last4 == expected["remit_to_bank_last4"],
        "line_count": len(got.lines) == len(exp_lines),
        "lines_exact": lines_exact,
    }


def common_matches(got: InvoiceDraft | None, expected: Expected) -> dict[str, bool | None]:
    """Every source: number, date, total. None = not annotated for this document (unscored)."""
    out: dict[str, bool | None] = {}
    if expected.invoice_number is None:
        out["invoice_number"] = None
    else:
        out["invoice_number"] = got is not None and same_invoice_number(
            got.invoice_number, expected.invoice_number
        )
    if expected.invoice_date is None:
        out["invoice_date"] = None
    else:
        out["invoice_date"] = got is not None and got.invoice_date == expected.invoice_date
    if expected.total is None:
        out["total"] = None
    else:
        out["total"] = got is not None and got.total == expected.total
    return out


# ---------------------------------------------------------------- running


def synthetic_samples(
    golden_dir: Path = GOLDEN_DIR, invoice_dir: Path = INVOICE_DIR, pattern: str = "inv_*.json"
) -> Iterator[tuple[Sample, dict[str, Any]]]:
    for path in sorted(golden_dir.glob(pattern)):
        golden = json.loads(path.read_text(encoding="utf-8"))
        fields = golden["expected_fields"]
        expected = Expected(
            fields["invoice_number"],
            date.fromisoformat(fields["invoice_date"]),
            Decimal(fields["total"]),
        )
        yield Sample(golden["file"], expected, path=invoice_dir / golden["file"]), golden


def load(sample: Sample) -> DocumentText:
    if sample.text is not None:
        return DocumentText([PageText(sample.text, "text_layer")])
    assert sample.path is not None
    return read_document(sample.path.read_bytes())


def run_one(
    sample: Sample,
    llm: LLMClient,
    vision: LLMClient | None,
    min_confidence: float,
) -> tuple[ExtractionResult, dict[str, bool | None]]:
    result = extract_document(load(sample), llm, vision, min_confidence)
    return result, common_matches(result.invoice, sample.expected)


def row(source: str, sample: Sample, result: ExtractionResult, **extra: Any) -> dict[str, Any]:
    return {
        "source": source,
        "file": sample.name,
        "status": result.status,
        "method": result.method,
        "ocr_confidence": result.ocr_confidence,
        "attempts": result.attempts,
        "errors": result.attempt_errors,
        "arithmetic_errors": result.arithmetic_errors,  # kept but flagged for a human
        "got": result.invoice.model_dump(mode="json") if result.invoice else None,
        "expected": {k: str(v) for k, v in vars(sample.expected).items()},
        **extra,
    }


def evaluate(
    keys: list[str],
    llm: LLMClient,
    vision: LLMClient | None,
    min_confidence: float,
    limit: int | None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Returns one row per document, and a note for every source that could not run."""
    rows: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    have_tesseract = shutil.which("tesseract") is not None
    for key in keys:
        source = SOURCE_KEYS[key]
        print(f"\n{source}")
        if key in ("synthetic", "lowcountry"):
            found = (
                synthetic_samples()
                if key == "synthetic"
                else synthetic_samples(
                    LOWCOUNTRY_DIR / "golden", LOWCOUNTRY_DIR / "invoices", "lc_*.json"
                )
            )
            for sample, golden in list(found)[:limit]:
                result, common = run_one(sample, llm, vision, min_confidence)
                matches = field_matches(result.invoice, golden["expected_fields"])
                rows.append(
                    row(
                        source,
                        sample,
                        result,
                        layout=golden["layout"],
                        scenario=golden["scenario"],
                        matches=matches,
                        common=common,
                    )
                )
                wrong = [f for f, ok in matches.items() if not ok]
                print(f"  {sample.name:<28} {result.status:<12} wrong: {wrong or '-'}")
            continue

        loader, needs_ocr = SOURCES[source]
        if needs_ocr and not have_tesseract:
            skipped[source] = "Tesseract not installed here: run `uv run python tasks.py accuracy`"
            print(f"  skipped: {skipped[source]}")
            continue
        samples = list(loader())[:limit]
        if not samples:
            skipped[source] = "no files in data/raw/: run `uv run python tasks.py download`"
            print(f"  skipped: {skipped[source]}")
            continue
        for sample in samples:
            result, common = run_one(sample, llm, vision, min_confidence)
            rows.append(row(source, sample, result, common=common))
            wrong = [f for f, ok in common.items() if ok is False]
            conf = "" if result.ocr_confidence is None else f"ocr {result.ocr_confidence:4.0f}"
            print(
                f"  {sample.name[:36]:<38}{result.status:<13}{result.method:<11}{conf:<9}"
                f"wrong: {wrong or '-'}"
            )
    return rows, skipped


# ---------------------------------------------------------------- reports


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:5.1f}%" if d else "  n/a"


def synthetic_report(rows: list[dict[str, Any]], model: str, source: str = SYNTHETIC) -> None:
    rows = [r for r in rows if r["source"] == source]
    if not rows:
        return
    n = len(rows)
    print(f"\nPer-field accuracy: {source}, model {model}, {n} invoices")
    statuses = Counter(r["status"] for r in rows)
    print(
        f"  status: {dict(statuses)}   first-attempt: "
        f"{sum(r['attempts'] == 1 and r['status'] == 'extracted' for r in rows)}/{n}"
    )
    by_layout: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_layout[r["layout"]].append(r)
    layouts = sorted(by_layout)
    header = f"  {'field':<22}{'all':>8}" + "".join(f"{'layout ' + lay:>11}" for lay in layouts)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name in FIELDS:
        cells = [pct(sum(r["matches"][name] for r in rows), n)]
        cells += [
            pct(sum(r["matches"][name] for r in by_layout[lay]), len(by_layout[lay]))
            for lay in layouts
        ]
        print(f"  {name:<22}{cells[0]:>8}" + "".join(f"{c:>11}" for c in cells[1:]))
    all_right = sum(all(r["matches"].values()) for r in rows)
    print(f"  {'every field right':<22}{pct(all_right, n):>8}")


def _table_row(label: str, group: list[dict[str, Any]]) -> str:
    n = len(group)
    methods = Counter(r["method"] for r in group)
    read_by = ", ".join(f"{m} {c}" for m, c in sorted(methods.items()))
    confs = [r["ocr_confidence"] for r in group if r["ocr_confidence"] is not None]
    conf = f"{sum(confs) / len(confs):.0f}" if confs else "-"
    cells = []
    for name in COMMON_FIELDS:
        scored = [r["common"][name] for r in group if r["common"][name] is not None]
        cells.append(f"{pct(sum(scored), len(scored)).strip()} ({sum(scored)}/{len(scored)})")
    extracted = sum(r["status"] == "extracted" for r in group)
    # The dangerous case: extracted, wrong total, and no arithmetic flag to stop it.
    silent = sum(
        r["status"] == "extracted" and r["common"]["total"] is False and not r["arithmetic_errors"]
        for r in group
    )
    return (
        f"| {label} | {n} | {read_by} | {conf} | {pct(extracted, n).strip()} "
        f"| {pct(n - extracted, n).strip()} | " + " | ".join(cells) + f" | {silent} |"
    )


def source_table(
    rows: list[dict[str, Any]],
    skipped: dict[str, str],
    net_total_files: Collection[str] = frozenset(),
) -> list[str]:
    """Markdown table, one row per source.

    A Kaggle source whose labels include `net_total_files` (labels that record the net amount as
    the total) gets a second row without those images, so both numbers are visible."""
    lines = [
        "| Source | Docs | Read by | Mean OCR conf. | Extracted | Needs review "
        "| Invoice no. | Date | Total | Wrong total, unflagged |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
    for source in SOURCE_KEYS.values():
        if source in skipped:
            lines.append(f"| {source} | - | skipped: {skipped[source]} | | | | | | | |")
            continue
        group = by_source.get(source)
        if not group:
            continue
        lines.append(_table_row(source, group))
        flagged = (
            [r for r in group if r["file"] in net_total_files]
            if source.startswith("Kaggle") and net_total_files
            else []
        )
        if flagged:
            kept = [r for r in group if r["file"] not in net_total_files]
            label = f"{source}, excluding {len(flagged)} labels with net recorded as total"
            lines.append(_table_row(label, kept))
    return lines


def net_total_files_or_empty() -> set[str]:
    try:
        return kaggle_net_total_files()
    except FileNotFoundError:  # Kaggle data not downloaded: nothing to exclude
        return set()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources",
        default=",".join(SOURCE_KEYS),
        help=f"comma-separated, from: {', '.join(SOURCE_KEYS)}",
    )
    parser.add_argument("--limit", type=int, default=None, help="documents per source")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--allow-paid", action="store_true", help="allow LLM_PROVIDER=anthropic (run_eval sets it)"
    )
    parser.add_argument("--json", type=Path, help="also write per-document results here")
    parser.add_argument("--markdown", type=Path, help="also write the per-source table here")
    args = parser.parse_args()
    keys = [k.strip() for k in args.sources.split(",") if k.strip()]
    unknown = [k for k in keys if k not in SOURCE_KEYS]
    if unknown:
        parser.error(f"unknown source(s): {unknown}")

    settings = get_settings()
    configure_logging("WARNING")
    if settings.llm_provider == "anthropic" and not args.allow_paid:
        print("This script defaults to the free local model. Paid runs go through run_eval.py.")
        return 2
    llm: LLMClient = get_llm_client(settings)
    vision = get_vision_client(settings)
    if not args.no_cache:
        cache = CACHE_DIR / f"llm_{settings.model_name.replace(':', '_')}.json"
        llm = RecordingClient(llm, cache)
        if vision is not None:
            vision_cache = CACHE_DIR / f"llm_{vision.model.replace(':', '_')}.json"
            vision = RecordingClient(vision, vision_cache)

    rows, skipped = evaluate(keys, llm, vision, settings.ocr_min_confidence, args.limit)
    synthetic_report(rows, settings.model_name)
    synthetic_report(rows, settings.model_name, LOWCOUNTRY)
    vision_note = vision.model if vision is not None else "none configured (VISION_MODEL_NAME)"
    print(
        f"\nAccuracy by source: model {settings.model_name}, vision fallback {vision_note}, "
        f"OCR threshold {settings.ocr_min_confidence:.0f}"
    )
    table = source_table(rows, skipped, net_total_files_or_empty())
    print("\n".join(table))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, default=str) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text("\n".join(table) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
