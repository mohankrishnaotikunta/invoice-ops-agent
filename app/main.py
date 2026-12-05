"""FastAPI application: health, invoice upload and lookup."""

import uuid
from collections.abc import Awaitable, Callable, Iterator
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from sqlalchemy.orm import Session, selectinload

from app.config import get_settings
from app.db import get_engine, make_session_factory
from app.invoices import DuplicateFileError, ingest
from app.llm import LLMClient, get_llm_client, get_vision_client
from app.log import bind_contextvars, clear_contextvars, configure_logging, get_logger
from app.models import Invoice
from app.ocr import file_kind
from app.schemas import InvoiceOut

configure_logging(get_settings().log_level)
log = get_logger(__name__)

app = FastAPI(title="InvoiceOps Agent", version="0.1.0")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def get_session() -> Iterator[Session]:
    with make_session_factory(get_engine())() as session:
        yield session


def get_llm() -> LLMClient:
    return get_llm_client()


def get_vision_llm() -> LLMClient | None:
    return get_vision_client()


SessionDep = Annotated[Session, Depends(get_session)]
LLMDep = Annotated[LLMClient, Depends(get_llm)]
VisionDep = Annotated[LLMClient | None, Depends(get_vision_llm)]


@app.middleware("http")
async def request_id_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give every request an id (or reuse the caller's) and put it on every log line."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    clear_contextvars()
    bind_contextvars(request_id=request_id)
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    log.info(
        "http_request", method=request.method, path=request.url.path, status=response.status_code
    )
    return response


@app.get("/health")
def health() -> dict[str, str]:
    settings = get_settings()
    return {"status": "ok", "llm_provider": settings.llm_provider, "model": settings.model_name}


@app.post("/invoices", response_model=InvoiceOut, status_code=201)
def upload_invoice(
    file: UploadFile, session: SessionDep, llm: LLMDep, vision_llm: VisionDep
) -> Invoice:
    """Upload a PDF or a scan (PNG/JPEG/TIFF). Extraction runs now; the result is `extracted`
    or `needs_review`.
    The exact same file uploaded again is refused with 409 and the original invoice id."""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large")
    if file_kind(data) is None:
        raise HTTPException(415, "only PDF, PNG, JPEG or TIFF files are accepted")
    try:
        return ingest(
            session,
            file.filename or "upload",
            data,
            llm,
            vision_llm=vision_llm,
            min_ocr_confidence=get_settings().ocr_min_confidence,
        )
    except DuplicateFileError as exc:
        raise HTTPException(
            409, {"message": "this file was already received", "invoice_id": exc.invoice_id}
        ) from exc


@app.get("/invoices/{invoice_id}", response_model=InvoiceOut)
def get_invoice(invoice_id: int, session: SessionDep) -> Invoice:
    invoice = session.get(Invoice, invoice_id, options=[selectinload(Invoice.lines)])
    if invoice is None:
        raise HTTPException(404, f"invoice {invoice_id} not found")
    return invoice
