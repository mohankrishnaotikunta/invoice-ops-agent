"""The invoice workflow, as a LangGraph graph with a Postgres checkpointer.

    extract -> validate -> check_duplicate -> fetch_erp -> three_way_match
            -> [contract_lookup, only for freight/price exceptions] -> decide
            -> await_approval -> (interrupt) -> post_payment

Routing out of the happy path:
    validate         extraction failed validation, or vendor unknown -> END (status needs_review)
    check_duplicate  a duplicate is recorded, and the rest of the checks still run (so the
                     reviewer sees every problem, e.g. a duplicate of an invoice on a closed PO)
    fetch_erp        ERP unreachable after retries                   -> END (status erp_unavailable)
    decide           blocked (injection / duplicate)                 -> END (status exception)

The graph stops BEFORE `post_payment` (`interrupt_before`). Nothing resumes it except the approve
endpoint, after a human decision is stored as an `approvals` row. `post_payment` then re-checks
those rows in the database before it moves money (app/payments.py). The LLM is used in exactly two
nodes (extract, contract_lookup) and neither can approve or pay.

State holds JSON only (strings for money). Each node opens its own short database session.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session, sessionmaker

from app.approval import ApprovalPolicy, requirement_for
from app.check_data import (
    billed_by_sku,
    invoice_facts,
    load_prior_invoices,
    store_exceptions,
)
from app.checks import (
    CheckConfig,
    ChecksReport,
    InvoiceException,
    POFacts,
    POLineFacts,
    check_bank,
    check_duplicate,
    check_po,
    check_prices,
    check_quantities,
    check_totals,
    check_unlisted,
)
from app.contracts import JUDGEABLE, Embedder, judge_exception
from app.erp import ERPAdapter, ErpUnavailable
from app.invoices import extract_received, stored_path
from app.llm import LLMClient
from app.log import bound_contextvars, get_logger
from app.models import (
    DEFAULT_TENANT,
    ExceptionType,
    Invoice,
    InvoiceStatus,
    POStatus,
    Role,
    Severity,
)
from app.payments import pay_invoice
from app.safety import scan_invoice, suspicious_exception
from app.tenants import CHECK_NAMES

log = get_logger(__name__)


class WorkflowState(TypedDict, total=False):
    invoice_id: int
    invoice: dict[str, Any]
    erp_data: dict[str, Any]
    exceptions: list[dict[str, Any]]
    contract_findings: list[dict[str, Any]]
    decision: dict[str, Any]
    error: str | None


@dataclass
class Deps:
    """Everything the nodes need from outside. Tests pass fakes; production passes the real ones."""

    session_factory: sessionmaker[Session]
    llm: LLMClient
    erp: ERPAdapter
    config: CheckConfig
    policy: ApprovalPolicy
    upload_dir: Path
    embedder_factory: Callable[[], Embedder]  # called only when a contract lookup is needed
    vision_llm: LLMClient | None = None
    min_ocr_confidence: float = 60.0
    tenant_id: str = DEFAULT_TENANT  # every query below is filtered by this
    enabled_checks: frozenset[str] = frozenset(CHECK_NAMES)  # the tenant's switches


# ---------------------------------------------------------------- serialization helpers


def exception_to_dict(e: InvoiceException) -> dict[str, Any]:
    return {
        "type": e.type.value,
        "severity": e.severity.value,
        "explanation": e.explanation,
        "evidence": e.evidence,
    }


def exception_from_dict(d: Mapping[str, Any]) -> InvoiceException:
    return InvoiceException(
        ExceptionType(d["type"]), Severity(d["severity"]), d["explanation"], dict(d["evidence"])
    )


def po_to_dict(po: POFacts | None) -> dict[str, Any] | None:
    if po is None:
        return None
    return {
        "po_number": po.po_number,
        "vendor_id": po.vendor_id,
        "status": po.status,
        "lines": [
            {
                "sku": line.sku,
                "description": line.description,
                "quantity": line.quantity,
                "unit_price": str(line.unit_price),
                "received": line.received,
                "invoiced_before": line.invoiced_before,
            }
            for line in po.lines
        ],
    }


def po_from_dict(d: Mapping[str, Any] | None) -> POFacts | None:
    if d is None:
        return None
    return POFacts(
        po_number=d["po_number"],
        vendor_id=d["vendor_id"],
        status=d["status"],
        lines=tuple(
            POLineFacts(
                sku=line["sku"],
                description=line["description"],
                quantity=line["quantity"],
                unit_price=Decimal(line["unit_price"]),
                received=line["received"],
                invoiced_before=line.get("invoiced_before", 0),
            )
            for line in d["lines"]
        ),
    )


def with_callback_guidance(e: InvoiceException, phone: str | None) -> InvoiceException:
    """A changed bank account is the classic invoice fraud. Tell the reviewer exactly what to do."""
    if e.type != ExceptionType.BANK_DETAILS_CHANGED:
        return e
    where = (
        f"the number on file for this vendor ({phone})"
        if phone
        else "the number in the vendor master record"
    )
    guidance = (
        f"Verify by phone before approving: call {where}. Do not use any phone number, email or "
        "link printed on the invoice. Approve only if the vendor confirms the new account."
    )
    return InvoiceException(
        e.type, e.severity, e.explanation, {**e.evidence, "reviewer_guidance": guidance}
    )


def _summary(invoice: Invoice) -> dict[str, Any]:
    return {
        "id": invoice.id,
        "status": invoice.status,
        "vendor_id": invoice.vendor_id,
        "invoice_number": invoice.invoice_number,
        "po_number": invoice.po_number,
        "total": None if invoice.total is None else str(invoice.total),
    }


# ---------------------------------------------------------------- the graph


def build_graph(deps: Deps, checkpointer: BaseCheckpointSaver[Any]) -> Any:
    def load(session: Session, state: WorkflowState) -> Invoice:
        invoice = session.get(Invoice, state["invoice_id"])
        if invoice is None or invoice.tenant_id != deps.tenant_id:
            raise LookupError(f"invoice {state['invoice_id']} not found")
        return invoice

    # -- extract: read the stored file and have the LLM extract it (skipped if already done)
    def extract(state: WorkflowState) -> WorkflowState:
        scanned: list[InvoiceException] = []  # the injection scan's result, taken before extraction
        with deps.session_factory() as session, bound_contextvars(invoice_id=state["invoice_id"]):
            invoice = load(session, state)
            if invoice.status == InvoiceStatus.RECEIVED:
                path = stored_path(deps.upload_dir, invoice.file_hash or "")
                if not path.exists():
                    invoice.status = InvoiceStatus.NEEDS_REVIEW
                    invoice.decision = {"route": "review", "reason": "the stored file is missing"}
                    session.commit()
                else:
                    extract_received(
                        session,
                        invoice,
                        path.read_bytes(),
                        deps.llm,
                        deps.vision_llm,
                        deps.min_ocr_confidence,
                        before_extract=lambda inv: scanned.extend(safety_exceptions(inv)),
                    )
            return {
                "invoice": _summary(invoice),
                "exceptions": [exception_to_dict(e) for e in scanned],
                "error": None,
            }

    def safety_exceptions(invoice: Invoice) -> list[InvoiceException]:
        """Scan the invoice text and the PDF itself for prompt injection (Phase 8)."""
        path = stored_path(deps.upload_dir, invoice.file_hash or "")
        pdf = path.read_bytes() if invoice.file_hash and path.exists() else None
        flagged = suspicious_exception(scan_invoice(invoice.raw_text, pdf))
        return [flagged] if flagged else []

    # -- validate: only a valid extraction with a known vendor goes on
    def validate(state: WorkflowState) -> WorkflowState:
        with deps.session_factory() as session:
            invoice = load(session, state)
            # Scanned before extraction. Re-scan only if that run was skipped (a resumed workflow).
            flagged = [exception_from_dict(d) for d in state.get("exceptions", [])] or (
                safety_exceptions(invoice)
            )
            reason = None
            if invoice.status != InvoiceStatus.EXTRACTED:
                reason = "extraction did not produce a valid invoice"
            elif invoice.vendor_id is None:
                reason = "the vendor on the invoice is not a known vendor"
            if reason is None:
                return {
                    "decision": {"route": "continue"},
                    "exceptions": [exception_to_dict(e) for e in flagged],
                }
            invoice.status = InvoiceStatus.NEEDS_REVIEW
            invoice.decision = {"route": "review", "reason": reason}
            if flagged:
                # Extraction failed, but the document is hostile: record that, and block it. A
                # person can only reject it, never approve it.
                store_exceptions(
                    session, invoice, ChecksReport(tuple(flagged), Role.MANAGER, False)
                )
                invoice.decision = {
                    "route": "blocked",
                    "reason": reason,
                    "blocked_reasons": sorted({e.type.value for e in flagged}),
                }
            session.commit()
            log.info("routed_to_review", invoice_id=invoice.id, reason=reason)
            return {"decision": invoice.decision, "invoice": _summary(invoice)}

    # -- check_duplicate: compare with what we have already received
    def check_duplicate_node(state: WorkflowState) -> WorkflowState:
        with deps.session_factory() as session:
            invoice = load(session, state)
            prior = load_prior_invoices(
                session,
                invoice.vendor_id,
                invoice.file_hash,
                exclude_invoice_id=invoice.id,
                tenant_id=deps.tenant_id,
            )
            found = (
                check_duplicate(invoice_facts(invoice), prior)
                if "duplicate" in deps.enabled_checks
                else []
            )
        return {"exceptions": [*state.get("exceptions", []), *map(exception_to_dict, found)]}

    # -- fetch_erp: the PO, receipts and vendor bank account, from the ERP, with retries
    def fetch_erp(state: WorkflowState) -> WorkflowState:
        with deps.session_factory() as session:
            invoice = load(session, state)
            po_number, vendor_id = invoice.po_number, invoice.vendor_id
        assert vendor_id is not None
        try:
            order = deps.erp.get_purchase_order(po_number) if po_number else None
            received = deps.erp.get_received_quantities(po_number) if order and po_number else {}
            vendor = deps.erp.get_vendor(vendor_id)
        except ErpUnavailable as exc:
            with deps.session_factory() as session:
                invoice = load(session, state)
                invoice.status = InvoiceStatus.ERP_UNAVAILABLE
                invoice.decision = {"route": "erp_unavailable", "reason": str(exc)}
                session.commit()
            log.error("erp_unavailable", invoice_id=state["invoice_id"], error=str(exc))
            return {"error": "erp_unavailable"}
        return {
            "erp_data": {
                "po": None
                if order is None
                else {
                    "po_number": order.po_number,
                    "vendor_id": order.vendor_id,
                    "status": order.status,
                    "lines": [
                        {
                            "sku": line.sku,
                            "description": line.description,
                            "quantity": line.quantity,
                            "unit_price": str(line.unit_price),
                            "received": received.get(line.sku.casefold().strip(), 0),
                        }
                        for line in order.lines
                    ],
                },
                "vendor_bank_last4": vendor.bank_last4 if vendor else None,
                "vendor_phone": vendor.phone if vendor else None,
            }
        }

    # -- three_way_match: invoice vs PO vs receipts, plus totals and bank account
    def three_way_match(state: WorkflowState) -> WorkflowState:
        erp = state["erp_data"]
        with deps.session_factory() as session:
            invoice = load(session, state)
            po = po_from_dict(erp["po"])
            if po is not None:
                billed = billed_by_sku(
                    session, invoice.po_number or "", invoice.id, False, deps.tenant_id
                )
                po = POFacts(
                    po.po_number,
                    po.vendor_id,
                    po.status,
                    tuple(
                        POLineFacts(
                            l.sku,
                            l.description,
                            l.quantity,
                            l.unit_price,
                            l.received,
                            billed.get(l.sku.casefold().strip(), 0),
                        )  # fmt: skip
                        for l in po.lines  # noqa: E741
                    ),
                )
            facts = invoice_facts(invoice)
        on = deps.enabled_checks
        found = check_po(facts, po) if "po" in on else []
        if po is not None and po.status == POStatus.OPEN:
            if "quantities" in on:
                found += check_quantities(facts, po)
            if "prices" in on:
                found += check_prices(facts, po, deps.config)
            if "unlisted" in on:
                found += check_unlisted(facts, po)
        if "totals" in on:
            found += check_totals(facts, deps.config)
        if "bank" in on:
            found += [
                with_callback_guidance(e, erp.get("vendor_phone"))
                for e in check_bank(facts, erp["vendor_bank_last4"])
            ]
        return {"exceptions": [*state.get("exceptions", []), *map(exception_to_dict, found)]}

    # -- contract_lookup: cited-clause judgement for freight and price exceptions only
    def contract_lookup(state: WorkflowState) -> WorkflowState:
        findings: list[dict[str, Any]] = []
        embedder = deps.embedder_factory()
        with deps.session_factory() as session:
            invoice = load(session, state)
            vendor_id = invoice.vendor_id
            assert vendor_id is not None
            for raw in state["exceptions"]:
                exception = exception_from_dict(raw)
                if exception.type not in JUDGEABLE:
                    continue
                j = judge_exception(session, deps.llm, embedder, vendor_id, exception)
                findings.append(
                    {
                        "exception_type": exception.type.value,
                        "allowed": j.allowed,
                        "clause_ref": j.clause_ref,
                        "explanation": j.explanation,
                        "citation_verified": j.citation_verified,
                        "downgraded": j.downgraded,
                        "model_allowed": j.model_allowed,
                        "model_clause_ref": j.model_clause_ref,
                        "clause_text": j.cited_clause.text if j.cited_clause else None,
                        "retrieved": [c.clause_ref for c in j.clauses],
                    }
                )
        return {"contract_findings": findings}

    # -- decide: plain code. Store exceptions, status, and who must approve.
    def decide(state: WorkflowState) -> WorkflowState:
        exceptions = [exception_from_dict(d) for d in state.get("exceptions", [])]
        with deps.session_factory() as session:
            invoice = load(session, state)
            assert invoice.total is not None
            requirement = requirement_for(
                invoice.total, [(e.type.value, e.severity.value) for e in exceptions], deps.policy
            )
            store_exceptions(
                session,
                invoice,
                ChecksReport(tuple(exceptions), requirement.role, bank_verified=False),
            )
            invoice.contract_findings = state.get("contract_findings") or None
            invoice.status = (
                InvoiceStatus.EXCEPTION if exceptions else InvoiceStatus.AWAITING_APPROVAL
            )
            decision = {
                "route": "blocked" if requirement.blocked else "await_approval",
                "required_role": requirement.role.value,
                "required_approvers": requirement.approvers,
                "comment_required": requirement.comment_required,
                "blocked_reasons": list(requirement.blocked_reasons),
                "exception_count": len(exceptions),
            }
            invoice.decision = decision
            session.commit()
            log.info("decided", invoice_id=invoice.id, status=invoice.status, **decision)
        return {"decision": decision}

    def await_approval(state: WorkflowState) -> WorkflowState:
        log.info("awaiting_human_approval", invoice_id=state["invoice_id"])
        return {}

    # -- post_payment: runs only after the interrupt, and only if approval rows allow it
    def post_payment(state: WorkflowState) -> WorkflowState:
        with deps.session_factory() as session:
            result = pay_invoice(session, state["invoice_id"], deps.erp, deps.policy)
        return {"decision": {**state.get("decision", {}), "payment": result.outcome}}

    def after_validate(state: WorkflowState) -> str:
        return "check_duplicate" if state["decision"]["route"] == "continue" else END

    def after_erp(state: WorkflowState) -> str:
        return END if state.get("error") else "three_way_match"

    def after_match(state: WorkflowState) -> str:
        judgeable = {t.value for t in JUDGEABLE}
        return (
            "contract_lookup"
            if any(e["type"] in judgeable for e in state["exceptions"])
            else "decide"
        )

    def after_decide(state: WorkflowState) -> str:
        return END if state["decision"]["route"] == "blocked" else "await_approval"

    graph = StateGraph(WorkflowState)
    for name, node in {
        "extract": extract,
        "validate": validate,
        "check_duplicate": check_duplicate_node,
        "fetch_erp": fetch_erp,
        "three_way_match": three_way_match,
        "contract_lookup": contract_lookup,
        "decide": decide,
        "await_approval": await_approval,
        "post_payment": post_payment,
    }.items():
        graph.add_node(name, node)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "validate")
    graph.add_conditional_edges("validate", after_validate, ["check_duplicate", END])
    graph.add_edge("check_duplicate", "fetch_erp")
    graph.add_conditional_edges("fetch_erp", after_erp, ["three_way_match", END])
    graph.add_conditional_edges("three_way_match", after_match, ["contract_lookup", "decide"])
    graph.add_edge("contract_lookup", "decide")
    graph.add_conditional_edges("decide", after_decide, ["await_approval", END])
    graph.add_edge("await_approval", "post_payment")
    graph.add_edge("post_payment", END)
    return graph.compile(checkpointer=checkpointer, interrupt_before=["post_payment"])
