"""FastAPI application: health, invoice upload and lookup."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.config import get_settings
from app.corrections import CorrectionError, dashboard, list_corrections, record_correction
from app.db import get_engine, make_session_factory
from app.erp import ErpUnavailable
from app.invoices import DuplicateFileError, ingest
from app.llm import LLMClient, get_llm_client, get_vision_client
from app.log import bind_contextvars, clear_contextvars, configure_logging, get_logger
from app.models import DEFAULT_TENANT, Correction, Invoice, Role
from app.ocr import file_kind
from app.schemas import (
    CorrectionIn,
    CorrectionOut,
    DashboardOut,
    DecisionIn,
    DecisionOut,
    InvoiceOut,
    RetryOut,
)
from app.service import (
    DecisionError,
    Runner,
    default_deps,
    make_checkpointer,
    record_decision,
    retry_due_invoices,
    retry_erp,
)
from app.tenants import available_tenants

configure_logging(get_settings().log_level)

log = get_logger(__name__)


def _sweep_erp_retries() -> None:
    """One pass of the automatic ERP retry for every client. Never raises: it runs unattended."""
    settings = get_settings()
    for tenant in available_tenants():
        try:
            retry_due_invoices(
                _runner(tenant),
                settings.erp_auto_retry_delay_seconds,
                settings.erp_auto_retry_max,
            )
        except Exception:
            log.exception("erp_auto_retry_failed", tenant=tenant)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """While the API runs, retry invoices stuck in `erp_unavailable` (see ERP_AUTO_RETRY_*)."""
    settings = get_settings()

    async def loop() -> None:
        interval = max(5.0, settings.erp_auto_retry_delay_seconds / 4)
        while True:
            await asyncio.sleep(interval)
            await asyncio.to_thread(_sweep_erp_retries)

    task = (
        asyncio.create_task(loop())
        if settings.erp_auto_retry_enabled and settings.erp_auto_retry_max > 0
        else None
    )
    try:
        yield
    finally:
        if task:
            task.cancel()


app = FastAPI(title="InvoiceOps Agent", version="0.1.0", lifespan=lifespan)


MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def get_session() -> Iterator[Session]:

    with make_session_factory(get_engine())() as session:
        yield session


def get_llm() -> LLMClient:

    return get_llm_client()


def get_vision_llm() -> LLMClient | None:

    return get_vision_client()


@lru_cache
def _checkpointer() -> Any:

    return make_checkpointer(get_settings().database_url)


@lru_cache
def _runner(tenant_id: str) -> Runner:

    return Runner.create(default_deps(get_settings(), tenant_id=tenant_id), _checkpointer())


def get_tenant(x_tenant: Annotated[str | None, Header()] = None) -> str:
    """Which client the request is for. Every query below is filtered by it, so one client can

    never see or touch another's invoices. (A real deployment takes this from the login.)"""

    tenant = (x_tenant or DEFAULT_TENANT).strip().lower()

    if tenant not in available_tenants():
        raise HTTPException(400, f"unknown tenant {tenant!r}")

    return tenant


TenantDep = Annotated[str, Depends(get_tenant)]


def get_runner(tenant: TenantDep) -> Runner:

    return _runner(tenant)


RunnerDep = Annotated[Runner, Depends(get_runner)]


@dataclass(frozen=True)
class Actor:
    name: str

    role: Role


def get_actor(
    x_user: Annotated[str | None, Header()] = None, x_role: Annotated[str | None, Header()] = None
) -> Actor:
    """Who is acting. The approval tier is enforced in the service layer from this role, never in

    the UI. (A real deployment would take both from a verified login, not from headers.)"""

    if not x_user or not x_user.strip():
        raise HTTPException(401, "X-User header is required")

    try:
        role = Role((x_role or "").lower())

    except ValueError:
        raise HTTPException(401, "X-Role must be 'clerk' or 'manager'") from None

    return Actor(x_user.strip(), role)


ActorDep = Annotated[Actor, Depends(get_actor)]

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
    file: UploadFile,
    session: SessionDep,
    llm: LLMDep,
    vision_llm: VisionDep,
    tenant: TenantDep,
    process: bool = False,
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
        invoice = ingest(
            session,
            file.filename or "upload",
            data,
            llm,
            vision_llm=vision_llm,
            min_ocr_confidence=get_settings().ocr_min_confidence,
            tenant_id=tenant,
        )

    except DuplicateFileError as exc:
        raise HTTPException(
            409, {"message": "this file was already received", "invoice_id": exc.invoice_id}
        ) from exc

    if process:  # run the checks and workflow now; it stops at the human approval step
        # Resolved only now, so a plain upload never needs the workflow's checkpoint connection.

        factory = app.dependency_overrides.get(get_runner, get_runner)

        runner = factory(tenant) if factory is get_runner else factory()

        runner.process(invoice.id)

        session.refresh(invoice)

    return invoice


@app.get("/invoices/{invoice_id}", response_model=InvoiceOut)
def get_invoice(invoice_id: int, session: SessionDep, tenant: TenantDep) -> Invoice:

    invoice = session.get(
        Invoice,
        invoice_id,
        options=[
            selectinload(Invoice.lines),
            selectinload(Invoice.exceptions),
            selectinload(Invoice.approvals),
            selectinload(Invoice.payments),
        ],
    )

    if invoice is None or invoice.tenant_id != tenant:
        raise HTTPException(404, f"invoice {invoice_id} not found")

    return invoice


@app.get("/invoices", response_model=list[InvoiceOut])
def list_invoices(
    session: SessionDep, tenant: TenantDep, status: str | None = None, limit: int = 200
) -> list[Invoice]:

    query = (
        select(Invoice)
        .options(
            selectinload(Invoice.lines),
            selectinload(Invoice.exceptions),
            selectinload(Invoice.approvals),
            selectinload(Invoice.payments),
        )
        .where(Invoice.tenant_id == tenant)
        .order_by(Invoice.id.desc())
        .limit(min(limit, 500))
    )

    if status:
        query = query.where(Invoice.status == status)

    return list(session.scalars(query))


@app.post("/invoices/{invoice_id}/process", response_model=DecisionOut)
def process_invoice(invoice_id: int, runner: RunnerDep) -> DecisionOut:
    """Run a received invoice through the workflow. It stops at the human approval step."""

    try:
        status = runner.process(invoice_id)

    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc

    return DecisionOut(invoice_id=invoice_id, status=status, approvals=0, approvals_needed=0)


@app.post("/invoices/{invoice_id}/retry", response_model=RetryOut)
def retry_invoice(invoice_id: int, runner: RunnerDep, actor: ActorDep) -> RetryOut:
    """Run an invoice that is stuck in `erp_unavailable` again. Harmless to repeat: an invoice
    that is not waiting on the ERP is left as it is, and a payment is never made twice."""
    try:
        return RetryOut(**retry_erp(runner, invoice_id).__dict__)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ErpUnavailable as exc:  # the payment step could not reach the ERP either
        raise HTTPException(503, str(exc)) from exc


def _decide(
    invoice_id: int, decision: str, body: DecisionIn, actor: Actor, runner: Runner
) -> DecisionOut:

    try:
        result = record_decision(
            runner,
            invoice_id,
            actor.name,
            actor.role,
            decision,  # type: ignore[arg-type]
            body.comment,
        )

    except DecisionError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc

    return DecisionOut(**result.__dict__ | {"invoice_id": result.invoice_id})


@app.post("/invoices/{invoice_id}/approve", response_model=DecisionOut)
def approve_invoice(
    invoice_id: int, runner: RunnerDep, actor: ActorDep, body: DecisionIn | None = None
) -> DecisionOut:
    """Record an approval; when the policy is met the workflow resumes and the payment posts

    (once: calling this again is harmless). Needs X-User and X-Role headers."""

    return _decide(invoice_id, "approved", body or DecisionIn(), actor, runner)


@app.post("/invoices/{invoice_id}/reject", response_model=DecisionOut)
def reject_invoice(
    invoice_id: int, runner: RunnerDep, actor: ActorDep, body: DecisionIn | None = None
) -> DecisionOut:

    return _decide(invoice_id, "rejected", body or DecisionIn(), actor, runner)


@app.post("/invoices/{invoice_id}/correct", response_model=CorrectionOut, status_code=201)
def correct_invoice(
    invoice_id: int, body: CorrectionIn, session: SessionDep, tenant: TenantDep, actor: ActorDep
) -> Correction:
    """Record a reviewer's correction of an extracted field. It is an audit entry only: the

    invoice, the checks and the approval tier keep using the extracted figures."""

    try:
        return record_correction(
            session,
            invoice_id,
            tenant,
            body.field,
            body.new_value,
            body.reason,
            actor.name,
            actor.role,
        )

    except CorrectionError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@app.get("/invoices/{invoice_id}/corrections", response_model=list[CorrectionOut])
def get_corrections(invoice_id: int, session: SessionDep, tenant: TenantDep) -> list[Correction]:

    invoice = session.get(Invoice, invoice_id)

    if invoice is None or invoice.tenant_id != tenant:
        raise HTTPException(404, f"invoice {invoice_id} not found")

    return list_corrections(session, invoice_id, tenant)


@app.get("/dashboard", response_model=DashboardOut)
def get_dashboard(session: SessionDep, tenant: TenantDep) -> DashboardOut:

    return dashboard(session, tenant)
