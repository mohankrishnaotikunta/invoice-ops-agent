"""Pure helpers for the review UI: ordering and labelling. No Streamlit, so they are unit-tested."""

from typing import Any

SEVERITY_RANK = {"critical": 3, "warning": 2, "info": 1}
# Invoices a person still has to look at. Paid, approved and rejected ones are finished.
OPEN_STATUSES = ("exception", "awaiting_approval", "needs_review", "erp_unavailable")


def top_severity(invoice: dict[str, Any]) -> str:
    """The worst exception on the invoice, or 'none'. needs_review has no exceptions but no
    extracted data either, so it is ranked as a warning, above a clean invoice."""
    ranks = [SEVERITY_RANK.get(e["severity"], 0) for e in invoice.get("exceptions", [])]
    if ranks:
        worst = max(ranks)
        return next(name for name, rank in SEVERITY_RANK.items() if rank == worst)
    if invoice.get("status") in ("needs_review", "erp_unavailable"):
        return "warning"
    return "none"


def sort_queue(invoices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Most severe first; within a severity, the oldest invoice first."""
    return sorted(
        invoices,
        key=lambda i: (-SEVERITY_RANK.get(top_severity(i), 0), i["id"]),
    )


def queue_row(invoice: dict[str, Any]) -> dict[str, Any]:
    exceptions = sorted({e["type"] for e in invoice.get("exceptions", [])})
    return {
        "id": invoice["id"],
        "severity": top_severity(invoice),
        "status": invoice["status"],
        "invoice": invoice.get("invoice_number") or "(not read)",
        "po": invoice.get("po_number") or "",
        "total": invoice.get("total") or "",
        "problems": ", ".join(exceptions) if exceptions else "none",
    }


def verdict_label(allowed: str | None) -> str:
    """The contract judge's answer is 'yes', 'no' or 'unclear'; anything else reads as unclear."""
    return {"yes": "allowed", "no": "not allowed"}.get(allowed or "", "unclear")


def approval_progress(invoice: dict[str, Any]) -> str:
    """e.g. '1 of 2 approvals (manager needed, comment required)'."""
    decision = invoice.get("decision") or {}
    if decision.get("route") == "blocked":
        reasons = ", ".join(decision.get("blocked_reasons") or [])
        return f"Blocked: nobody can approve this ({reasons})"
    needed = decision.get("required_approvers")
    if needed is None:
        return "No approval is needed yet: the invoice is not ready"
    given = sum(1 for a in invoice.get("approvals", []) if a["decision"] == "approved")
    extra = [f"{decision.get('required_role', 'clerk')} or above"]
    if decision.get("comment_required"):
        extra.append("comment required")
    return f"{given} of {needed} approvals ({', '.join(extra)})"
