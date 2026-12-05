"""OCR module: page routing (text layer vs OCR), confidence, file types.

Most tests stub Tesseract so they run anywhere. The last test runs the real binary: it is
skipped when Tesseract is not installed, unless REQUIRE_TESSERACT=1 (set in Docker/CI), where a
missing binary is a failure. On a machine without Tesseract, `uv run python tasks.py accuracy`
exercises real OCR inside the API image instead.
"""

import io
import os
import shutil
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas

from app import ocr
from app.ocr import (
    DocumentText,
    PageText,
    UnsupportedFileError,
    file_kind,
    read_document,
    to_png,
    words_to_text,
)

TESSERACT_DATA = {
    "text": ["", "Invoice", "#", "INV-7", "", "Total", "$12.50"],
    "conf": [-1, 96, 90, 88, -1, 95, 70],
    "block_num": [1, 1, 1, 1, 2, 2, 2],
    "par_num": [1, 1, 1, 1, 1, 1, 1],
    "line_num": [1, 1, 1, 1, 1, 1, 1],
}


def test_words_are_rebuilt_into_lines_and_non_words_ignored() -> None:
    text, confidences = words_to_text(TESSERACT_DATA)
    assert text == "Invoice # INV-7\nTotal $12.50"
    assert confidences == [96, 90, 88, 95, 70]


def test_document_confidence_is_weighted_by_words() -> None:
    doc = DocumentText(
        [
            PageText("a", "ocr", confidence=90, word_count=30),
            PageText("b", "ocr", confidence=50, word_count=10),
            PageText("c", "text_layer"),
        ]
    )
    assert doc.ocr_confidence == pytest.approx(80.0)
    assert doc.method == "ocr"
    assert DocumentText([PageText("c", "text_layer")]).ocr_confidence is None


def _pdf(tmp_path: Path, text: str | None) -> bytes:
    path = tmp_path / "doc.pdf"
    canvas = Canvas(str(path), pagesize=letter, invariant=1)
    if text:
        canvas.drawString(72, 720, text)
    else:
        canvas.rect(72, 600, 200, 100)  # a drawing, no text: looks like a scan to us
    canvas.save()
    return path.read_bytes()


def _fake_ocr(monkeypatch: pytest.MonkeyPatch) -> list[Image.Image]:
    seen: list[Image.Image] = []

    def fake(image: Image.Image) -> PageText:
        seen.append(image)
        return PageText("Invoice # INV-7", "ocr", confidence=91, word_count=3, image=image)

    monkeypatch.setattr(ocr, "ocr_image", fake)
    return seen


def test_text_pdf_uses_the_text_layer_without_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _fake_ocr(monkeypatch)
    doc = read_document(_pdf(tmp_path, "Invoice # INV-777  Total due $12.50"))
    assert doc.method == "text_layer"
    assert "INV-777" in doc.text
    assert seen == []


def test_image_only_pdf_page_is_rendered_at_300_dpi_and_ocrd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _fake_ocr(monkeypatch)
    doc = read_document(_pdf(tmp_path, None))
    assert doc.method == "ocr"
    assert doc.text == "Invoice # INV-7"
    assert doc.ocr_confidence == 91
    # Letter page (8.5 in wide) at 300 dpi
    assert seen[0].width == pytest.approx(8.5 * 300, abs=2)


def test_image_file_goes_through_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_ocr(monkeypatch)
    buffer = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buffer, format="JPEG")
    doc = read_document(buffer.getvalue())
    assert doc.method == "ocr" and len(seen) == 1
    assert doc.page_images()[0].startswith(b"\x89PNG")


def test_file_type_comes_from_content_not_name() -> None:
    assert file_kind(b"%PDF-1.7 ...") == "pdf"
    assert file_kind(b"\x89PNG\r\n\x1a\n...") == "image"
    assert file_kind(b"\xff\xd8\xff\xe0...") == "image"
    assert file_kind(b"<html>invoice</html>") is None
    with pytest.raises(UnsupportedFileError):
        read_document(b"PK\x03\x04 a zip file")


def test_corrupt_image_is_unsupported() -> None:
    with pytest.raises(UnsupportedFileError):
        read_document(b"\x89PNG\r\n\x1a\n but not really")


def test_images_for_the_vision_model_are_capped_in_size() -> None:
    png = to_png(Image.new("L", (5000, 2500), "white"))
    with Image.open(io.BytesIO(png)) as image:
        assert max(image.size) == ocr.VISION_MAX_SIDE


@pytest.mark.skipif(
    shutil.which("tesseract") is None and os.environ.get("REQUIRE_TESSERACT") != "1",
    reason="Tesseract not installed (runs in Docker/CI with REQUIRE_TESSERACT=1)",
)
def test_real_tesseract_reads_a_rendered_scan() -> None:
    image = Image.new("L", (1400, 300), "white")
    font = ImageFont.load_default(size=48)
    ImageDraw.Draw(image).text((40, 100), "INVOICE INV-20417 TOTAL 1284.50", font=font)
    doc = pymupdf.open()  # wrap it in a PDF page with no text layer, like a scanner would
    page = doc.new_page(width=1400 * 72 / 300, height=300 * 72 / 300)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    page.insert_image(page.rect, stream=buffer.getvalue())
    result = read_document(doc.tobytes())
    assert result.method == "ocr"
    assert "INV-20417" in result.text and "1284.50" in result.text
    assert result.ocr_confidence is not None and result.ocr_confidence > 80
