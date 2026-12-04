"""Mock ERP: a separate FastAPI service that plays Piedmont's ERP.

    uvicorn mock_erp.main:app --port 8001      (docker compose runs it as `mock_erp`)

It reads POs, receipts and vendors from the shared database and keeps its own payment ledger
(`erp_payments`). It is deliberately unreliable when ERP_FAILURE_RATE > 0 (see faults.py).
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Iterator
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import Engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload, sessionmaker

from app.config import Settings, get_settings
from app.db import get_engine, make_session_factory
from app.log import bind_contextvars, clear_contextvars, configure_logging, get_logger
from app.models import GoodsReceipt, PurchaseOrder, Vendor
from mock_erp.faults import FaultInjector
from mock_erp.models import ErpPayment, payment_ref_for
from mock_erp.schemas import PaymentIn, PaymentOut, PurchaseOrderOut, ReceiptOut, VendorOut

log = get_logger("mock_erp")


class IdempotencyConflict(Exception):
    """The key was already used for a different payment."""


def post_payment(
    session_factory: sessionmaker[Session], key: str, body: PaymentIn
) -> tuple[ErpPayment, bool]:
    """Create the payment for `key`, or return the one already created for it.

    Returns (payment, replayed). Safe under concurrency: if two requests with the same key race,
    the UNIQUE constraint on idempotency_key lets exactly one insert win; the loser rolls back
    and returns the winner's payment.
    """
    with session_factory() as session:
        existing = session.scalar(select(ErpPayment).where(ErpPayment.idempotency_key == key))
        if existing is not None:
            return _replay(existing, body), True
        if session.get(Vendor, body.vendor_id) is None:
            raise LookupError(f"vendor {body.vendor_id} not found")

        payment = ErpPayment(
            idempotency_key=key,
            invoice_ref=body.invoice_id,
            vendor_id=body.vendor_id,
            amount=body.amount,
            currency=body.currency,
        )
        session.add(payment)
        try:
            session.flush()
            payment.payment_ref = payment_ref_for(payment.id)
            session.commit()
            return payment, False
        except IntegrityError:
            session.rollback()
            winner = session.scalar(select(ErpPayment).where(ErpPayment.idempotency_key == key))
            if winner is None:  # the violation was something else: don't hide it
                raise
            return _replay(winner, body), True


def _replay(existing: ErpPayment, body: PaymentIn) -> ErpPayment:
    same = (
        existing.invoice_ref == body.invoice_id
        and existing.vendor_id == body.vendor_id
        and existing.amount == body.amount
        and existing.currency == body.currency
    )
    if not same:
        raise IdempotencyConflict(existing.idempotency_key)
    return existing


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    session_factory = make_session_factory(engine or get_engine(settings.database_url))
    faults = FaultInjector(settings.erp_failure_rate, settings.erp_failure_seed)

    app = FastAPI(title="Mock ERP", version="0.1.0")

    def get_session() -> Iterator[Session]:
        with session_factory() as session:
            yield session

    SessionDep = Annotated[Session, Depends(get_session)]

    @app.middleware("http")
    async def inject_faults(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        clear_contextvars()
        bind_contextvars(request_id=request.headers.get("X-Request-ID") or uuid.uuid4().hex)
        if request.url.path == "/health":
            return await call_next(request)
        fault = faults.next_fault()
        if fault == "error":
            log.warning("erp_fault_injected", fault="error", path=request.url.path)
            return JSONResponse({"detail": "ERP temporarily unavailable"}, status_code=503)
        response = await call_next(request)  # the work is done (and committed) here
        if fault == "slow":
            log.warning("erp_fault_injected", fault="slow", path=request.url.path)
            await asyncio.sleep(settings.erp_slow_seconds)
        return response

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "failure_rate": faults.failure_rate}

    @app.get("/po/{po_number}", response_model=PurchaseOrderOut)
    def get_po(po_number: str, session: SessionDep) -> PurchaseOrder:
        po = session.scalar(
            select(PurchaseOrder)
            .where(PurchaseOrder.po_number == po_number)
            .options(selectinload(PurchaseOrder.lines))
        )
        if po is None:
            raise HTTPException(404, f"PO {po_number} not found")
        return po

    @app.get("/receipts/{po_number}", response_model=list[ReceiptOut])
    def get_receipts(po_number: str, session: SessionDep) -> list[GoodsReceipt]:
        po_id = session.scalar(select(PurchaseOrder.id).where(PurchaseOrder.po_number == po_number))
        if po_id is None:
            raise HTTPException(404, f"PO {po_number} not found")
        return list(
            session.scalars(
                select(GoodsReceipt)
                .where(GoodsReceipt.po_id == po_id)
                .order_by(GoodsReceipt.receipt_number)
            )
        )

    @app.get("/vendors/{vendor_id}", response_model=VendorOut)
    def get_vendor(vendor_id: int, session: SessionDep) -> Vendor:
        vendor = session.get(Vendor, vendor_id)
        if vendor is None:
            raise HTTPException(404, f"vendor {vendor_id} not found")
        return vendor

    @app.post("/payments", response_model=PaymentOut, status_code=201)
    def create_payment(
        body: PaymentIn,
        response: Response,
        idempotency_key: Annotated[str, Header(min_length=1, max_length=100)],
    ) -> ErpPayment:
        """Requires an Idempotency-Key header. A repeated key returns the original payment."""
        try:
            payment, replayed = post_payment(session_factory, idempotency_key, body)
        except IdempotencyConflict as exc:
            raise HTTPException(
                409, "Idempotency-Key was already used for a different payment"
            ) from exc
        except LookupError as exc:
            raise HTTPException(422, str(exc)) from exc
        if replayed:
            response.status_code = 200
            response.headers["Idempotent-Replayed"] = "true"
        log.info(
            "erp_payment",
            payment_ref=payment.payment_ref,
            invoice_id=payment.invoice_ref,
            replayed=replayed,
        )
        return payment

    @app.get("/payments/{idempotency_key}", response_model=PaymentOut)
    def get_payment(idempotency_key: str, session: SessionDep) -> ErpPayment:
        """Lets a caller that timed out ask "did my payment go through?"."""
        payment = session.scalar(
            select(ErpPayment).where(ErpPayment.idempotency_key == idempotency_key)
        )
        if payment is None:
            raise HTTPException(404, "no payment for this key")
        return payment

    return app


app = create_app()
