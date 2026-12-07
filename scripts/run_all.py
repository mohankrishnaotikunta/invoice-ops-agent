"""Process every invoice in data/invoices/ through the workflow and compare with the answer keys.

    uv run python tasks.py run-all        (needs Ollama, the seeded database, and the mock ERP)

Each PDF is received, extracted by the LLM, checked, and routed: to the approval queue
(status awaiting_approval) or the exception queue (exception, needs_review, erp_unavailable).
Nothing is ever paid here: payment needs a human approval. Re-running is safe: a file already
received is not received again, and an invoice already waiting is not run again.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.invoices import DuplicateFileError, receive_file  # noqa: E402
from app.log import configure_logging  # noqa: E402
from app.models import Invoice, InvoiceStatus  # noqa: E402
from app.service import Runner, default_deps, make_checkpointer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INVOICES = ROOT / "data" / "invoices"
GOLDEN = ROOT / "data" / "golden"
APPROVAL_QUEUE = {InvoiceStatus.AWAITING_APPROVAL}
EXCEPTION_QUEUE = {
    InvoiceStatus.EXCEPTION,
    InvoiceStatus.NEEDS_REVIEW,
    InvoiceStatus.ERP_UNAVAILABLE,
}


def queue_of(status: str) -> str:
    if status in APPROVAL_QUEUE:
        return "approval"
    if status in EXCEPTION_QUEUE:
        return "exception"
    return "other"


TENANT_DATA = {
    "piedmont": (ROOT / "data" / "invoices", ROOT / "data" / "golden", "inv_*.pdf"),
    "lowcountry": (
        ROOT / "data" / "lowcountry" / "invoices",
        ROOT / "data" / "lowcountry" / "golden",
        "lc_*.pdf",
    ),
}


def run_tenant(tenant_id: str) -> tuple[int, int, int]:
    """Process one tenant's invoices. Returns (invoices, routed correctly, outside both queues)."""
    settings = get_settings()
    invoices, golden, pattern = TENANT_DATA[tenant_id]
    model = settings.model_name.replace(":", "_")
    cache = ROOT / "data" / "cache" / f"run_all_{settings.llm_provider}_{model}.json"
    deps = default_deps(settings, cache_path=cache, tenant_id=tenant_id)  # LLM answers cached
    runner = Runner.create(deps, make_checkpointer(settings.database_url))
    print(f"\n== {tenant_id} ==")
    rows = []
    for pdf in sorted(invoices.glob(pattern)):
        with deps.session_factory() as session:
            try:
                invoice_id = receive_file(
                    session, pdf.name, pdf.read_bytes(), deps.upload_dir, tenant_id
                ).id
            except DuplicateFileError as exc:
                invoice_id = exc.invoice_id
        status = runner.process(invoice_id)
        with deps.session_factory() as session:
            invoice = session.scalar(select(Invoice).where(Invoice.id == invoice_id))
            found = sorted({e.type for e in invoice.exceptions}) if invoice else []
        key_file = golden / f"{pdf.stem}.json"
        want_queue, want_types = None, None
        if key_file.exists():
            key = json.loads(key_file.read_text(encoding="utf-8"))
            want_queue = "approval" if key["expected_outcome"] == "auto_approve" else "exception"
            want_types = sorted(key["expected_exception_types"])
        right = want_queue is None or (queue_of(status) == want_queue and found == want_types)
        rows.append((pdf.name, status, queue_of(status), found, want_types, right))
        print(
            f"{pdf.name:<12} {status:<18} {queue_of(status):<10} {'ok' if right else 'DIFFERENT'}"
            f"  {found if found else ''}",
            flush=True,
        )
    queues = Counter(r[2] for r in rows)
    correct = sum(r[5] for r in rows)
    print(
        f"{tenant_id}: {len(rows)} invoices: {queues['approval']} in the approval queue, "
        f"{queues['exception']} in the exception queue, {queues['other']} elsewhere; "
        f"{correct}/{len(rows)} routed to the right queue with the right exceptions"
    )
    for name, status, _, found, want, right in rows:
        if not right:
            print(f"  DIFFERENT {name}: status {status}, found {found}, expected {want}")
    return len(rows), correct, queues["other"]


def main() -> int:
    configure_logging("WARNING")
    tenants = sys.argv[1:] or list(TENANT_DATA)
    totals = [run_tenant(t) for t in tenants]
    print(f"\nall tenants: {sum(t[1] for t in totals)}/{sum(t[0] for t in totals)} correct")
    return 0 if sum(t[2] for t in totals) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
