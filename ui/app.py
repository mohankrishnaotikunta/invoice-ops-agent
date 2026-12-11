"""Review queue: invoices a person must look at, worst first, with Approve / Reject / Correct.

streamlit run ui/app.py        (the API must be running; set API_URL if it is not on :8000)
"""

import sys
from pathlib import Path
from typing import Any

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `ui.*` imports work

from ui.api import ApiClient, ApiError
from ui.common import client_from_sidebar
from ui.logic import (
    OPEN_STATUSES,
    approval_progress,
    queue_row,
    sort_queue,
    top_severity,
    verdict_label,
)

FIELDS = ("invoice_number", "po_number", "invoice_date", "subtotal", "tax", "total")
ICON = {"critical": "🔴", "warning": "🟠", "info": "🔵", "none": "🟢"}

st.set_page_config(page_title="InvoiceOps review queue", layout="wide")
api = client_from_sidebar()
st.title("Review queue")


def load_queue(client: ApiClient) -> list[dict[str, Any]]:
    return sort_queue([i for i in client.invoices() if i["status"] in OPEN_STATUSES])


def show_exceptions(invoice: dict[str, Any]) -> None:
    if not invoice["exceptions"]:
        st.success("No exceptions were found.")
    for e in invoice["exceptions"]:
        st.markdown(f"{ICON.get(e['severity'], '')} **{e['type']}** ({e['severity']})")
        st.write(e["explanation"])
        guidance = e["evidence_json"].get("reviewer_guidance")
        if guidance:
            st.warning(guidance)
        with st.expander("Evidence"):
            st.json(e["evidence_json"])


def show_contract_findings(invoice: dict[str, Any]) -> None:
    for f in invoice.get("contract_findings") or []:
        verdict = verdict_label(f["allowed"])
        cited = f["clause_ref"] if f["citation_verified"] else "no verified clause"
        st.markdown(f"**{f['exception_type']}**: contract says *{verdict}* (clause {cited})")
        st.write(f["explanation"])
        if f.get("clause_text"):
            st.caption(f["clause_text"])


def show_detail(invoice: dict[str, Any]) -> None:
    st.subheader(f"Invoice {invoice['invoice_number'] or '(not read)'}  ·  #{invoice['id']}")
    st.caption(f"{ICON[top_severity(invoice)]} status: **{invoice['status']}**")
    left, right = st.columns(2)
    with left:
        st.markdown("**Extracted fields**")
        st.table(
            {
                "field": list(FIELDS),
                "value": [str(invoice.get(f) or "") for f in FIELDS],
            }
        )
    with right:
        st.markdown("**Line items**")
        st.dataframe(invoice["lines"], hide_index=True, width="stretch")
    st.markdown("### Exceptions")
    show_exceptions(invoice)
    if invoice.get("contract_findings"):
        st.markdown("### Contract findings")
        show_contract_findings(invoice)
    st.markdown("### Approval")
    st.info(approval_progress(invoice))
    for a in invoice["approvals"]:
        st.write(f"{a['decision']} by {a['approver']} ({a['role']}) {a['comment'] or ''}")
    for p in invoice["payments"]:
        st.success(f"Payment {p['status']}: {p['amount']} {p['currency']} ({p['idempotency_key']})")


def act(invoice: dict[str, Any]) -> None:
    blocked = (invoice.get("decision") or {}).get("route") == "blocked"
    deciding = invoice["status"] in ("exception", "awaiting_approval") and not blocked
    comment = st.text_area(
        "Comment (needed for bank-detail changes)", key=f"comment-{invoice['id']}"
    )
    approve_col, reject_col, _ = st.columns([1, 1, 4])
    verb = None
    if approve_col.button("Approve", type="primary", disabled=not deciding):
        verb = "approve"
    if reject_col.button("Reject", disabled=not deciding):
        verb = "reject"
    if invoice["status"] == "erp_unavailable":
        used = (invoice.get("decision") or {}).get("retry_attempts", 0)
        st.warning(
            "The ERP could not be reached for this invoice. It is retried automatically "
            f"({used} automatic retries used so far); you can also retry now."
        )
        if st.button("Retry", key=f"retry-{invoice['id']}"):
            try:
                result = api.retry(invoice["id"])
            except ApiError as exc:
                st.error(f"{exc.status_code}: {exc}")
            else:
                st.session_state["flash"] = (
                    f"Invoice #{result['invoice_id']} retried: it is now {result['status']}."
                    if result["retried"]
                    else f"Invoice #{result['invoice_id']} was not waiting on the ERP "
                    f"(status {result['status']})."
                )
                st.rerun()
    if blocked:
        st.error("This invoice is blocked and cannot be approved by anyone. Reject it.")
        if reject_col.button("Reject blocked invoice", key="reject-blocked"):
            verb = "reject"
    if verb:
        try:
            call = api.approve if verb == "approve" else api.reject
            result = call(invoice["id"], comment.strip() or None)
        except ApiError as exc:
            st.error(f"{exc.status_code}: {exc}")
        else:
            st.session_state["flash"] = (
                f"Invoice #{result['invoice_id']} is now {result['status']}"
                + (
                    f" ({result['approvals']} of {result['approvals_needed']} approvals)"
                    if result["status"] == "awaiting_approval"
                    else ""
                )
                + (f". {result['note']}" if result.get("note") else "")
            )
            st.rerun()


def correct(invoice: dict[str, Any]) -> None:
    with st.expander("Correct a field"):
        st.caption(
            "A correction is saved for the audit trail only. The checks and the approval tier "
            "keep using the extracted figures, so it cannot change what gets paid."
        )
        with st.form(f"correct-{invoice['id']}", clear_on_submit=True):
            field = st.selectbox("Field", FIELDS)
            value = st.text_input("Correct value")
            reason = st.text_input("Reason")
            if st.form_submit_button("Save correction"):
                try:
                    api.correct(invoice["id"], field, value, reason or None)
                except ApiError as exc:
                    st.error(f"{exc.status_code}: {exc}")
                else:
                    st.session_state["flash"] = f"Correction to {field} saved."
                    st.rerun()
        for c in api.corrections(invoice["id"]):
            st.write(f"{c['field']}: {c['old_value']} → {c['new_value']}  ({c['corrected_by']})")


if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

try:
    queue = load_queue(api)
except ApiError as exc:
    st.error(f"Could not load the queue: {exc}")
    st.stop()

if not queue:
    st.info("Nothing is waiting for a decision.")
    st.stop()

st.dataframe([queue_row(i) for i in queue], hide_index=True, width="stretch")
labels = {i["id"]: f"#{i['id']}  {queue_row(i)['problems']}" for i in queue}
chosen = st.selectbox("Open an invoice", list(labels), format_func=labels.get)
detail = api.invoice(chosen)
show_detail(detail)
act(detail)
correct(detail)
