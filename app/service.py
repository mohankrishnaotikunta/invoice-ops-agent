"""Running the workflow and recording human decisions. Used by the API and by `run-all`."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from sqlalchemy import select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.approval import approvals_satisfied, requirement_for, role_allows
from app.config import Settings, get_settings
from app.contracts import get_embedder
from app.db import get_engine, make_session_factory
from app.erp import ERPAdapter, ErpUnavailable, MockErpAdapter
from app.erp_csv import CsvErpAdapter
from app.llm import LLMClient, RecordingClient, get_llm_client, get_vision_client
from app.log import get_logger
from app.models import (
    DEFAULT_TENANT,
    Approval,
    ApprovalDecision,
    Invoice,
    InvoiceStatus,
    Role,
    Vendor,
)
from app.tenants import ROOT, MockApiErp, TenantConfig, load_tenant
from app.workflow import Deps, build_graph

log = get_logger(__name__)


def make_checkpointer(database_url: str) -> PostgresSaver:
    """A LangGraph checkpointer on Postgres (creates its tables on first use)."""
    url = make_url(database_url).set(drivername="postgresql").render_as_string(hide_password=False)
    conn = psycopg.connect(url, autocommit=True, row_factory=dict_row)  # type: ignore[arg-type]
    saver = PostgresSaver(conn)  # type: ignore[arg-type]
    saver.setup()
    return saver


def cached(llm: LLMClient, cache_path: Path | None) -> LLMClient:
    return RecordingClient(llm, cache_path) if cache_path else llm


def build_erp(tenant: TenantConfig, settings: Settings, session_factory: Any) -> ERPAdapter:
    """The ERP adapter the tenant's configuration names. This is the only place that knows which
    kinds of ERP exist; the workflow only sees the `ERPAdapter` interface."""
    erp = tenant.erp
    if isinstance(erp, MockApiErp):
        return MockErpAdapter(erp.base_url or settings.erp_base_url)
    with session_factory() as session:
        vendor_ids = {
            code: vendor_id
            for vendor_id, code in session.execute(
                select(Vendor.id, Vendor.vendor_code).where(Vendor.tenant_id == tenant.tenant_id)
            )
        }
    return CsvErpAdapter(erp, ROOT, vendor_ids)


def default_deps(
    settings: Settings | None = None,
    cache_path: Path | None = None,
    tenant_id: str = DEFAULT_TENANT,
) -> Deps:
    """Production dependencies for one tenant. With `cache_path`, LLM answers are cached in that
    file, so a re-run over the same invoices is instant and free (a changed prompt is a new key)."""
    settings = settings or get_settings()
    tenant = load_tenant(tenant_id)
    session_factory = make_session_factory(get_engine(settings.database_url))
    return Deps(
        session_factory=session_factory,
        llm=cached(get_llm_client(settings), cache_path),
        vision_llm=get_vision_client(settings),
        erp=build_erp(tenant, settings, session_factory),
        config=tenant.check_config(),
        policy=tenant.policy(),
        upload_dir=Path(settings.upload_dir),
        embedder_factory=get_embedder,
        min_ocr_confidence=settings.ocr_min_confidence,
        tenant_id=tenant.tenant_id,
        enabled_checks=frozenset(tenant.checks.enabled),
    )


@dataclass
class Runner:
    """The compiled graph plus the dependencies it was built with."""

    deps: Deps
    graph: Any

    @classmethod
    def create(cls, deps: Deps, checkpointer: Any) -> "Runner":
        return cls(deps, build_graph(deps, checkpointer))

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def process(self, invoice_id: int) -> str:
        """Run a received invoice through the graph, until it pauses for a human or ends.
        Returns the invoice status. A paused invoice is not run again (it is already waiting)."""
        with self.deps.session_factory() as session:
            invoice = session.get(Invoice, invoice_id)
            if invoice is None or invoice.tenant_id != self.deps.tenant_id:
                raise LookupError(f"invoice {invoice_id} not found")
            if invoice.thread_id:
                snapshot = self.graph.get_state(self._config(invoice.thread_id))
                if snapshot.next:  # paused at the approval step already
                    return str(invoice.status)
            if invoice.status in (InvoiceStatus.PAID, InvoiceStatus.REJECTED):
                return str(invoice.status)
            invoice.thread_id = f"invoice-{invoice_id}-{uuid.uuid4().hex[:8]}"
            session.commit()
            thread_id = invoice.thread_id
        self.graph.invoke({"invoice_id": invoice_id}, self._config(thread_id))
        with self.deps.session_factory() as session:
            return str(session.get(Invoice, invoice_id).status)  # type: ignore[union-attr]


Action = Literal["approved", "rejected"]


class DecisionError(Exception):
    """A decision the rules refuse. `status_code` is the HTTP status the API answers with."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class DecisionResult:
    invoice_id: int
    status: str
    approvals: int
    approvals_needed: int
    payment: str | None = None  # paid | already_paid | rejected | not_approved
    note: str | None = None


def record_decision(
    runner: Runner,
    invoice_id: int,
    approver: str,
    role: Role,
    decision: Action,
    comment: str | None = None,
) -> DecisionResult:
    """Store a human decision, and when the policy is satisfied resume the workflow so the
    payment posts. Safe to call twice (a double click): the same approver is recorded once, and a
    payment is posted at most once. Raises `DecisionError` for anything the rules refuse."""
    deps = runner.deps
    with deps.session_factory() as session:
        invoice = session.scalar(select(Invoice).where(Invoice.id == invoice_id).with_for_update())
        if invoice is None or invoice.tenant_id != deps.tenant_id:
            raise DecisionError(404, f"invoice {invoice_id} not found")
        if invoice.status == InvoiceStatus.PAID:
            return _result(session, invoice, deps, payment="already_paid")
        if invoice.status == InvoiceStatus.REJECTED:
            if decision == "rejected":
                return _result(session, invoice, deps)
            raise DecisionError(409, "this invoice was rejected")
        # A document that could not be extracted can be rejected (never approved or paid).
        reject_unreadable = invoice.status == InvoiceStatus.NEEDS_REVIEW and decision == "rejected"
        if not reject_unreadable and (
            invoice.status
            not in (
                InvoiceStatus.AWAITING_APPROVAL,
                InvoiceStatus.EXCEPTION,
                InvoiceStatus.APPROVED,
                InvoiceStatus.ERP_UNAVAILABLE,
            )
            or (invoice.status == InvoiceStatus.ERP_UNAVAILABLE and not invoice.thread_id)
        ):
            raise DecisionError(409, f"an invoice with status '{invoice.status}' cannot be decided")
        if (
            decision == "approved"
            and invoice.status == InvoiceStatus.ERP_UNAVAILABLE
            and (invoice.decision or {}).get("route") == "erp_unavailable"
        ):
            raise DecisionError(
                409, "the ERP was unavailable while checking this invoice: retry it first"
            )
        if invoice.total is None and not reject_unreadable:
            raise DecisionError(409, "the invoice has no total")

        requirement = requirement_for(
            invoice.total or Decimal(0),
            [(e.type, e.severity) for e in invoice.exceptions],
            deps.policy,
        )
        if decision == "approved":
            if requirement.blocked:
                raise DecisionError(
                    409,
                    "approval is blocked: "
                    + ", ".join(requirement.blocked_reasons)
                    + ". Reject the invoice or correct it and re-check.",
                )
            if not role_allows(role, requirement.role):
                raise DecisionError(
                    403, f"a {requirement.role.value} must approve this invoice, not a {role.value}"
                )
            if requirement.comment_required and not (comment and comment.strip()):
                raise DecisionError(
                    422,
                    "a written reason is required to approve an invoice with a critical exception",
                )

        existing = session.scalar(
            select(Approval).where(Approval.invoice_id == invoice.id, Approval.approver == approver)
        )
        if existing is None:
            session.add(
                Approval(
                    invoice_id=invoice.id,
                    approver=approver,
                    role=role.value,
                    decision=ApprovalDecision(decision).value,
                    comment=comment,
                )
            )
            session.flush()
        elif existing.decision != decision:
            raise DecisionError(
                409, f"{approver} already recorded a '{existing.decision}' decision"
            )

        if decision == "rejected":
            invoice.status = InvoiceStatus.REJECTED
            session.commit()
            _resume(runner, invoice.thread_id)
            return _result(session, invoice, deps, payment="rejected")

        approved = [
            (a.approver, Role(a.role))
            for a in session.scalars(select(Approval).where(Approval.invoice_id == invoice.id))
            if a.decision == ApprovalDecision.APPROVED
        ]
        if not approvals_satisfied(requirement, approved):
            session.commit()
            return _result(session, invoice, deps, note="waiting for another approver")
        if invoice.status != InvoiceStatus.ERP_UNAVAILABLE:
            invoice.status = InvoiceStatus.APPROVED
        session.commit()
        thread_id = invoice.thread_id

    try:
        _resume(runner, thread_id)
    except ErpUnavailable:
        with deps.session_factory() as session:
            invoice = session.get(Invoice, invoice_id)
            assert invoice is not None
            invoice.status = InvoiceStatus.ERP_UNAVAILABLE
            session.commit()
            log.error("payment_erp_unavailable", invoice_id=invoice_id)
            return _result(
                session, invoice, deps, note="the ERP is unavailable; approve again to retry"
            )
    with deps.session_factory() as session:
        invoice = session.get(Invoice, invoice_id)
        assert invoice is not None
        return _result(session, invoice, deps)


def _resume(runner: Runner, thread_id: str | None) -> None:
    """Continue the paused graph, if it is paused. A second resume finds it finished: no-op."""
    if not thread_id:
        return
    config = runner._config(thread_id)
    if runner.graph.get_state(config).next:
        runner.graph.invoke(None, config)


def _result(
    session: Session,
    invoice: Invoice,
    deps: Deps,
    payment: str | None = None,
    note: str | None = None,
) -> DecisionResult:
    requirement = requirement_for(
        invoice.total or 0,
        [(e.type, e.severity) for e in invoice.exceptions],
        deps.policy,  # type: ignore[arg-type]
    )
    count = len(
        {
            a.approver
            for a in session.scalars(select(Approval).where(Approval.invoice_id == invoice.id))
            if a.decision == ApprovalDecision.APPROVED
        }
    )
    if payment is None and invoice.status == InvoiceStatus.PAID:
        payment = "paid"
    return DecisionResult(
        invoice.id, str(invoice.status), count, requirement.approvers, payment, note
    )


# ---------------------------------------------------------------- retrying the ERP


@dataclass(frozen=True)
class RetryResult:
    invoice_id: int
    status: str
    retried: bool  # False: the invoice was not waiting on the ERP (e.g. a double click)
    attempts: int  # automatic attempts used so far


def _stamp(invoice: Invoice, auto: bool, now: datetime) -> None:
    """Remember when the ERP was last tried and how many automatic retries have been used."""
    decision = dict(invoice.decision or {})
    attempts = int(decision.get("retry_attempts", 0)) + (1 if auto else 0)
    invoice.decision = {
        **decision,
        "retry_attempts": attempts,
        "last_attempt_at": now.isoformat(),
    }


def retry_erp(
    runner: Runner, invoice_id: int, auto: bool = False, now: datetime | None = None
) -> RetryResult:
    """Run an `erp_unavailable` invoice again. Safe to repeat and to double-click.

    * The ERP failed while checking the invoice (nothing was approved): the workflow starts again
      from the stored extraction.
    * The ERP failed when the payment was posted (approved, not paid): the paused payment step is
      resumed. The payment carries its idempotency key, so a payment the ERP did record before
      the connection dropped is found again, never made twice.
    An invoice in any other status is left alone (`retried=False`)."""
    deps = runner.deps
    stamp = now or datetime.now(UTC)
    with deps.session_factory() as session:
        invoice = session.scalar(select(Invoice).where(Invoice.id == invoice_id).with_for_update())
        if invoice is None or invoice.tenant_id != deps.tenant_id:
            raise LookupError(f"invoice {invoice_id} not found")
        if invoice.status != InvoiceStatus.ERP_UNAVAILABLE:
            used = int((invoice.decision or {}).get("retry_attempts", 0))
            return RetryResult(invoice.id, str(invoice.status), False, used)
        _stamp(invoice, auto, stamp)
        carried = {k: invoice.decision[k] for k in ("retry_attempts", "last_attempt_at")}  # type: ignore[index]
        at_payment = (invoice.decision or {}).get("route") != "erp_unavailable"
        thread_id = invoice.thread_id
        if not at_payment:
            invoice.status = (
                InvoiceStatus.EXTRACTED
            )  # claimed under the row lock: a second click no-ops
            invoice.decision = None
        session.commit()

    if at_payment:
        try:
            _resume(runner, thread_id)
        except ErpUnavailable:
            log.error("payment_erp_unavailable", invoice_id=invoice_id)
    else:
        runner.process(invoice_id)

    with deps.session_factory() as session:
        invoice = session.get(Invoice, invoice_id)
        assert invoice is not None
        if invoice.status == InvoiceStatus.ERP_UNAVAILABLE:
            invoice.decision = {**(invoice.decision or {}), **carried}
            session.commit()
        log.info("erp_retry_done", invoice_id=invoice_id, status=invoice.status, auto=auto)
        return RetryResult(invoice.id, str(invoice.status), True, carried["retry_attempts"])


def retry_due_invoices(
    runner: Runner, delay_seconds: float, max_attempts: int, now: datetime | None = None
) -> list[RetryResult]:
    """One sweep: retry every `erp_unavailable` invoice that has waited `delay_seconds` since its
    last attempt and has used fewer than `max_attempts` automatic retries."""
    deps = runner.deps
    moment = now or datetime.now(UTC)
    with deps.session_factory() as session:
        rows = session.execute(
            select(Invoice.id, Invoice.decision, Invoice.updated_at).where(
                Invoice.tenant_id == deps.tenant_id,
                Invoice.status == InvoiceStatus.ERP_UNAVAILABLE,
            )
        ).all()
    due: list[int] = []
    for invoice_id, decision, updated_at in rows:
        decision = decision or {}
        if int(decision.get("retry_attempts", 0)) >= max_attempts:
            continue
        last = decision.get("last_attempt_at")
        since = datetime.fromisoformat(last) if last else updated_at
        if since.tzinfo is None:
            since = since.replace(tzinfo=UTC)
        if moment - since >= timedelta(seconds=delay_seconds):
            due.append(invoice_id)
    return [retry_erp(runner, i, auto=True, now=moment) for i in due]
