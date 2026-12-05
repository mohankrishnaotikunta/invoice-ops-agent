"""Get text out of any invoice file: the PDF text layer when there is one, OCR when there isn't.

For each PDF page we first try the embedded text layer (exact and free). A page with almost no
text is a scan: we render it at 300 dpi and run Tesseract, keeping each word's confidence
(0-100). Image files (PNG/JPEG/TIFF) always go through OCR.

The mean word confidence tells the extractor how far to trust the text: below the configured
threshold it should look at the page image with a vision model instead (see app/extract.py).
"""

import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import pymupdf
from PIL import Image

MIN_TEXT_CHARS = 20  # a page with less text than this is treated as a scan
OCR_DPI = 300
VISION_MAX_SIDE = 1600  # long edge of page images sent to a vision model, in pixels
# File types are recognised by their first bytes, not by the (uploader-controlled) file name.
IMAGE_SIGNATURES = (b"\x89PNG", b"\xff\xd8\xff", b"II*\x00", b"MM\x00*")  # PNG JPEG TIFF TIFF


class UnsupportedFileError(ValueError):
    """Not a PDF or an image we can read."""


@dataclass
class PageText:
    text: str
    method: Literal["text_layer", "ocr"]
    confidence: float | None = None  # mean OCR word confidence, 0-100; None for a text layer
    word_count: int = 0
    image: Image.Image | None = field(default=None, repr=False)  # kept for the vision fallback


@dataclass
class DocumentText:
    pages: list[PageText]

    @property
    def text(self) -> str:
        return "\n".join(page.text for page in self.pages)

    @property
    def method(self) -> Literal["text_layer", "ocr"]:
        return "ocr" if any(page.method == "ocr" for page in self.pages) else "text_layer"

    @property
    def ocr_confidence(self) -> float | None:
        """Mean confidence over every OCR'd word in the document, or None if nothing was OCR'd."""
        ocr_pages = [p for p in self.pages if p.method == "ocr" and p.confidence is not None]
        words = sum(p.word_count for p in ocr_pages)
        if not ocr_pages:
            return None
        if words == 0:
            return 0.0
        return sum(p.confidence * p.word_count for p in ocr_pages) / words  # type: ignore[operator]

    def page_images(self) -> list[bytes]:
        """PNG bytes of every OCR'd page, scaled down for a vision model."""
        return [to_png(p.image) for p in self.pages if p.image is not None]


def words_to_text(data: Mapping[str, Sequence[Any]]) -> tuple[str, list[float]]:
    """Rebuild lines of text from pytesseract.image_to_data output.

    Words are grouped by (block, paragraph, line) in reading order. Returns the text and the
    confidence of each real word (Tesseract reports -1 for boxes that are not words)."""
    lines: dict[tuple[int, int, int], list[str]] = {}
    confidences: list[float] = []
    for i, word in enumerate(data["text"]):
        word = str(word).strip()
        conf = float(data["conf"][i])
        if not word or conf < 0:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        lines.setdefault(key, []).append(word)
        confidences.append(conf)
    return "\n".join(" ".join(words) for words in lines.values()), confidences


def ocr_image(image: Image.Image) -> PageText:
    import pytesseract  # imported here so text-layer PDFs work without Tesseract installed

    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    text, confidences = words_to_text(data)
    mean = sum(confidences) / len(confidences) if confidences else 0.0
    return PageText(text, "ocr", confidence=mean, word_count=len(confidences), image=image)


def to_png(image: Image.Image) -> bytes:
    copy = image.convert("RGB")
    copy.thumbnail((VISION_MAX_SIDE, VISION_MAX_SIDE))
    buffer = io.BytesIO()
    copy.save(buffer, format="PNG")
    return buffer.getvalue()


def _render(page: pymupdf.Page) -> Image.Image:
    pixmap = page.get_pixmap(dpi=OCR_DPI)
    return Image.open(io.BytesIO(pixmap.tobytes("png")))


def file_kind(data: bytes) -> Literal["pdf", "image"] | None:
    if data.startswith(b"%PDF"):
        return "pdf"
    if data.startswith(IMAGE_SIGNATURES):
        return "image"
    return None


def read_document(data: bytes) -> DocumentText:
    """Text of a PDF or image file (PNG, JPEG, TIFF), page by page."""
    kind = file_kind(data)
    if kind is None:
        raise UnsupportedFileError("not a PDF, PNG, JPEG or TIFF file")
    if kind == "image":
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except OSError as exc:
            raise UnsupportedFileError(f"cannot read image: {exc}") from exc
        return DocumentText([ocr_image(image)])

    pages = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            text = page.get_text()
            if len(text.strip()) >= MIN_TEXT_CHARS:
                pages.append(PageText(text, "text_layer"))
            else:
                pages.append(ocr_image(_render(page)))
    return DocumentText(pages)
