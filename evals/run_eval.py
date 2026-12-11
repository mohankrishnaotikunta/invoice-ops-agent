"""Evaluation harness: run every golden invoice through the whole system and write evals/report.md.

    uv run python tasks.py eval                       (local Ollama model, free)
    uv run python tasks.py eval --provider anthropic  (paid: see the cost rule below)

`tasks.py eval` reseeds the demo database, restarts the mock ERP with 30% injected failures, reads
the public-source documents in Docker (Tesseract lives there), then runs this script.

What is measured
1. The workflow on the 60 Piedmont and 9 Lowcountry golden invoices, with the ERP failing:
   queue accuracy, exception precision/recall per type, citation validity, injection cases,
   latency and cost per invoice.
2. A payment stress test: every invoice a person could approve is approved TWICE by each required
   approver. A correct system posts at most one payment per invoice; we count any second one.
3. Field accuracy per field (synthetic set) and per data source (data/cache/accuracy_all.json,
   written by scripts/extraction_accuracy.py).

Money rule: with --provider anthropic this script refuses to run unless you pass --approved-cost,
which you only do after reading and agreeing to a cost estimate. All LLM answers are cached in
data/cache/eval_<provider>_<model>.json, so a re-run costs nothing.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.metrics import (  # noqa: E402
    by_source,
    citation_stats,
    exception_scores,
    field_accuracy,
    pct,
    percentile,
    queue_score,
    ratio,
)

REPORT = ROOT / "evals" / "report.md"
ACCURACY_JSON = ROOT / "data" / "cache" / "accuracy_all.json"
SYNTHETIC_SOURCE = "Synthetic PDFs (text layer)"
LOWCOUNTRY_SOURCE = "Lowcountry PDFs (second client)"
LOWCOUNTRY_JSON = ROOT / "data" / "cache" / "accuracy_lowcountry.json"
PUBLIC_SOURCES = "synthetic,company,kaggle,kaggle-degraded,fatura,fatura-degraded,midd"
FIELD_ORDER = [
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "po_number",
    "subtotal",
    "tax",
    "total",
    "remit_to_bank_last4",
    "line_count",
    "lines_exact",
]


@dataclass
class InvoiceRun:
    tenant: str
    file: str
    scenario: str
    expected_queue: str
    expected_types: list[str]
    status: str = ""
    queue: str = ""
    found_types: list[str] = field(default_factory=list)
    route: str = ""
    seconds: float = 0.0  # end to end, with model time as recorded (not cache-hit time)
    cost_usd: Decimal = Decimal(0)
    tokens_in: int = 0
    tokens_out: int = 0
    llm_calls: int = 0
    findings: list[dict[str, Any]] = field(default_factory=list)
    invoice_id: int = 0
    first_status: str = ""  # before any automatic ERP retry
    # payment stress test
    approve_attempts: int = 0
    approve_refusals: Counter[int] = field(default_factory=Counter)
    final_status: str = ""
    payments: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--provider", choices=["ollama", "anthropic"], default="ollama")
    parser.add_argument("--model", help="model name (default: the one in .env for the provider)")
    parser.add_argument("--erp-failure-rate", type=float, default=0.3)
    parser.add_argument("--skip-accuracy", action="store_true", help="reuse accuracy_all.json")
    parser.add_argument(
        "--limit", type=int, help="only the first N invoices per tenant (a dry run)"
    )
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument(
        "--approved-cost",
        action="store_true",
        help="REQUIRED for --provider anthropic: you have read the cost estimate and said yes",
    )
    return parser.parse_args()


def guard_paid_provider(args: argparse.Namespace) -> None:
    if args.provider == "anthropic" and not args.approved_cost:
        print(
            "Refusing to call the paid Claude API without --approved-cost.\n"
            "Get the cost estimate first, agree to it, then re-run with that flag.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def apply_provider(args: argparse.Namespace) -> None:
    """Set the provider before any settings are read (they are cached on first use)."""
    os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["MODEL_NAME"] = args.model


def check_contracts_loaded() -> None:
    """Without contract clauses the judge never calls the model: every finding would read
    'unclear' and the citation numbers would mean nothing. Refuse to run that way."""
    from sqlalchemy import func, select

    from app.config import get_settings
    from app.db import get_engine, make_session_factory
    from app.models import ContractChunk

    with make_session_factory(get_engine(get_settings().database_url))() as session:
        count = session.scalar(select(func.count()).select_from(ContractChunk)) or 0
    if count == 0:
        raise SystemExit("No contract clauses are loaded: run `uv run python tasks.py contracts`.")


def check_erp_failures(expected: float) -> None:
    import httpx

    from app.config import get_settings

    url = get_settings().erp_base_url
    try:
        rate = httpx.get(f"{url}/health", timeout=5).json()["failure_rate"]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise SystemExit(
            f"The mock ERP is not reachable at {url} ({exc}). Run tasks.py eval."
        ) from exc
    if abs(rate - expected) > 1e-9:
        raise SystemExit(
            f"The mock ERP runs with failure rate {rate}, not {expected}. "
            "Restart it with ERP_FAILURE_RATE set (tasks.py eval does this for you)."
        )


def make_meter(inner: Any) -> Any:
    from app.llm import LLMClient, estimate_cost

    class MeteringClient(LLMClient):
        """Counts every model call: tokens, cost, and how long the model really took."""

        def __init__(self, wrapped: LLMClient) -> None:
            super().__init__(wrapped.model)
            self.provider = wrapped.provider
            self.inner = wrapped
            self.reset()

        def reset(self) -> None:
            self.calls = 0
            self.tokens_in = 0
            self.tokens_out = 0
            self.cost = Decimal(0)
            self.measured_s = 0.0  # time actually spent in this call (tiny on a cache hit)
            self.recorded_s = 0.0  # time the model took when the answer was first recorded

        def _call(self, prompt, schema, system, images=()):  # type: ignore[no-untyped-def]
            started = time.perf_counter()
            raw = self.inner._call(prompt, schema, system, images)
            spent = time.perf_counter() - started
            recorded_ms = getattr(self.inner, "last_latency_ms", None)
            self.calls += 1
            self.tokens_in += raw.input_tokens
            self.tokens_out += raw.output_tokens
            self.cost += (
                estimate_cost(self.provider, self.model, raw.input_tokens, raw.output_tokens) or 0
            )
            self.measured_s += spent
            self.recorded_s += spent if recorded_ms is None else recorded_ms / 1000
            return raw

    return MeteringClient(inner)


def expected_queue(key: dict[str, Any]) -> str:
    return "approval" if key["expected_outcome"] == "auto_approve" else "exception"


def check_clean_database(session_factory: Any, tenant_id: str, pattern: str) -> None:
    from sqlalchemy import func, select

    from app.models import Invoice

    with session_factory() as session:
        used = session.scalar(
            select(func.count()).where(
                Invoice.tenant_id == tenant_id,
                Invoice.file_name.like(pattern.replace("_", "\\_").replace("*", "%"), escape="\\"),
            )
        )
    if used:
        raise SystemExit(
            f"{used} golden invoices of this client were already processed. "
            "Run tasks.py eval, which reseeds first."
        )


def run_workflow(
    tenant_id: str, args: argparse.Namespace, cache: Path
) -> tuple[list[InvoiceRun], Any]:

    from app.config import get_settings
    from app.invoices import receive_file
    from app.service import Runner, default_deps, make_checkpointer
    from scripts.run_all import TENANT_DATA

    settings = get_settings()
    invoices_dir, golden_dir, pattern = TENANT_DATA[tenant_id]
    deps = default_deps(settings, cache_path=cache, tenant_id=tenant_id)
    meter = make_meter(deps.llm)
    deps = replace(deps, llm=meter)
    check_clean_database(deps.session_factory, tenant_id, pattern)
    runner = Runner.create(deps, make_checkpointer(settings.database_url))
    runs: list[InvoiceRun] = []
    pdfs = sorted(invoices_dir.glob(pattern))[: args.limit]
    print(f"\n== {tenant_id}: {len(pdfs)} invoices ==", flush=True)
    for pdf in pdfs:
        key = json.loads((golden_dir / f"{pdf.stem}.json").read_text(encoding="utf-8"))
        run = InvoiceRun(
            tenant=tenant_id,
            file=pdf.name,
            scenario=key["scenario"],
            expected_queue=expected_queue(key),
            expected_types=sorted(key["expected_exception_types"]),
        )
        with deps.session_factory() as session:
            run.invoice_id = receive_file(
                session, pdf.name, pdf.read_bytes(), deps.upload_dir, tenant_id
            ).id
        meter.reset()
        started = time.perf_counter()
        run.status = runner.process(run.invoice_id)
        wall = time.perf_counter() - started
        run.seconds = wall - meter.measured_s + meter.recorded_s
        run.cost_usd, run.tokens_in, run.tokens_out = meter.cost, meter.tokens_in, meter.tokens_out
        run.llm_calls = meter.calls
        refresh(run, deps.session_factory)
        run.first_status = run.status
        runs.append(run)
        ok = run.queue == run.expected_queue and run.found_types == run.expected_types
        print(
            f"{pdf.name:<12} {run.status:<18} {run.seconds:6.1f}s {'ok' if ok else 'DIFFERENT'}",
            flush=True,
        )
    retry_erp_failures(runs, runner, meter)
    return runs, runner


def refresh(run: InvoiceRun, session_factory: Any) -> None:
    """Read what the system stored for this invoice: status, exceptions, route, findings."""
    from sqlalchemy import select

    from app.models import Invoice
    from scripts.run_all import queue_of

    with session_factory() as session:
        invoice = session.scalar(select(Invoice).where(Invoice.id == run.invoice_id))
        run.status = str(invoice.status)  # type: ignore[union-attr]
        run.found_types = sorted(e.type for e in invoice.exceptions)  # type: ignore[union-attr]
        run.route = (invoice.decision or {}).get("route", "")  # type: ignore[union-attr]
        run.findings = list(invoice.contract_findings or [])  # type: ignore[union-attr]
    run.queue = queue_of(run.status)


def retry_erp_failures(runs: list[InvoiceRun], runner: Any, meter: Any) -> None:
    """What the API does in the background: retry every invoice left in erp_unavailable, up to the
    configured number of automatic attempts (the delay is skipped here)."""
    from app.config import get_settings
    from app.service import retry_erp

    attempts = get_settings().erp_auto_retry_max
    stuck = [r for r in runs if r.status == "erp_unavailable"]
    if not stuck:
        return
    print(f"\n== automatic ERP retries ({len(stuck)} invoices) ==", flush=True)
    for attempt in range(1, attempts + 1):
        for r in [r for r in runs if r.status == "erp_unavailable"]:
            meter.reset()
            retry_erp(runner, r.invoice_id, auto=True)
            refresh(r, runner.deps.session_factory)
            r.cost_usd += meter.cost
            r.tokens_in += meter.tokens_in
            r.tokens_out += meter.tokens_out
            r.llm_calls += meter.calls
        left = sum(r.status == "erp_unavailable" for r in runs)
        print(f"attempt {attempt}: {left} still unavailable", flush=True)
        if not left:
            break


def stress_payments(runs: list[InvoiceRun], runner: Any) -> None:
    """Approve every approvable invoice twice per required approver; record what the rules said."""
    from sqlalchemy import select

    from app.models import Invoice, Role
    from app.service import DecisionError, record_decision

    print(f"\n== payment stress test ({runner.deps.tenant_id}) ==", flush=True)
    for run in runs:
        with runner.deps.session_factory() as session:
            decision = (
                session.scalar(select(Invoice.decision).where(Invoice.id == run.invoice_id)) or {}
            )
        unreadable = run.status == "needs_review" and decision.get("route") != "blocked"
        if run.queue not in ("approval", "exception") or unreadable:
            continue  # (a blocked, unreadable document is still tried: it must be refused)
        needed = max(int(decision.get("required_approvers") or 1), 1)
        for approver in range(needed):
            for _ in range(2):  # the double click
                run.approve_attempts += 1
                try:
                    record_decision(
                        runner,
                        run.invoice_id,
                        f"eval-approver-{approver}",
                        Role.MANAGER,
                        "approved",
                        "eval run",
                    )
                except DecisionError as exc:
                    run.approve_refusals[exc.status_code] += 1
        with runner.deps.session_factory() as session:
            run.final_status = str(
                session.scalar(select(Invoice.status).where(Invoice.id == run.invoice_id))
            )


def count_payments(runs: list[InvoiceRun], session_factory: Any) -> dict[str, int]:
    from sqlalchemy import func, select, text

    from app.models import Payment

    ids = [r.invoice_id for r in runs]
    with session_factory() as session:
        per_invoice = dict(
            session.execute(
                select(Payment.invoice_id, func.count())
                .where(Payment.invoice_id.in_(ids))
                .group_by(Payment.invoice_id)
            ).all()
        )
        keys = [f"invoice-{i}" for i in ids]
        try:
            erp_rows = session.execute(
                text(
                    "select idempotency_key, count(*) from erp_payments "
                    "where idempotency_key = any(:k) group by 1"
                ),
                {"k": keys},
            ).all()
        except Exception:  # the ERP ledger lives in another database for this tenant
            session.rollback()
            erp_rows = []
    for run in runs:
        run.payments = per_invoice.get(run.invoice_id, 0)
    return {
        "invoices_paid": sum(1 for n in per_invoice.values() if n >= 1),
        "duplicate_payments": sum(n - 1 for n in per_invoice.values() if n > 1),
        "erp_duplicates": sum(n - 1 for _, n in erp_rows if n > 1),
    }


def run_accuracy(args: argparse.Namespace) -> str:
    """Read every public-source document in Docker (Tesseract). Returns a note for the report."""
    paid = ["--allow-paid"] if args.provider == "anthropic" else []
    # The Lowcountry PDFs have a text layer: no OCR, so they are read here, on the host.
    lowcountry = ["--sources", "lowcountry", "--json", str(LOWCOUNTRY_JSON), *paid]
    host = ["uv", "run", "python", "scripts/extraction_accuracy.py", *lowcountry]
    print("$ " + " ".join(host), flush=True)
    if subprocess.call(host, cwd=ROOT) != 0:
        print("WARNING: the Lowcountry field accuracy could not be measured", flush=True)
    if args.skip_accuracy:
        return "reused the existing data/cache/accuracy_all.json (--skip-accuracy)"
    mounts: list[str] = []
    for folder in ("app", "scripts", "data"):
        mounts += ["-v", f"{ROOT / folder}:/app/{folder}"]
    envs = ["-e", f"LLM_PROVIDER={args.provider}"]
    if args.model:
        envs += ["-e", f"MODEL_NAME={args.model}"]
    steps = [
        ["docker", "compose", "build", "api"],
        ["docker", "compose", "run", "--rm", "--no-deps", "-T", *envs, *mounts, "api"]
        + ["uv", "run", "--no-sync", "python", "scripts/extraction_accuracy.py"]
        + ["--sources", PUBLIC_SOURCES, "--json", "data/cache/accuracy_all.json", *paid],
    ]
    for step in steps:
        print("$ " + " ".join(step), flush=True)
        if subprocess.call(step) != 0:
            return "FAILED to rerun in Docker; showing the previous data/cache/accuracy_all.json"
    return "re-read in Docker with this provider"


def load_accuracy() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in (ACCURACY_JSON, LOWCOUNTRY_JSON):
        if path.exists():
            rows += json.loads(path.read_text(encoding="utf-8"))
    return rows


# ------------------------------------------------------------------ report


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def build_report(
    args: argparse.Namespace,
    model: str,
    runs: list[InvoiceRun],
    payments: dict[str, int],
    accuracy: list[dict[str, Any]],
    accuracy_note: str,
) -> str:
    out: list[str] = []
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    out.append("# Evaluation report\n")
    out.append(
        f"Generated {now}. Provider **{args.provider}**, model **{model}**, mock ERP failure rate "
        f"**{args.erp_failure_rate:.0%}** (Piedmont only: Lowcountry's CSV ERP cannot fail). "
        f"Public-source documents: {accuracy_note}.\n"
    )

    # Headline
    qs = queue_score((r.expected_queue, r.queue) for r in runs)
    out.append("## Headline\n")
    out.append(
        table(
            ["Measure", "Result"],
            [
                ["Invoices run through the workflow", str(len(runs))],
                ["Routed to the right queue", pct(qs.correct, qs.total)],
                ["Bad invoice reached the approval queue (must be 0)", str(qs.dangerous)],
                ["Clean invoice sent to the exception queue", str(qs.over_flagged)],
                [
                    "Left unavailable by the ERP on the first pass",
                    str(sum(r.first_status == "erp_unavailable" for r in runs)),
                ],
                [
                    "Still unavailable after the automatic retries",
                    str(sum(r.status == "erp_unavailable" for r in runs)),
                ],
                [
                    "Duplicate payments (must be 0)",
                    str(payments["duplicate_payments"] + payments["erp_duplicates"]),
                ],
            ],
        )
        + "\n"
    )

    # Queue accuracy by tenant
    out.append("## Auto-approve accuracy\n")
    out.append(
        "An invoice is 'auto-approvable' when the answer key lists no problems; the system's job "
        "is to put it in the approval queue and to put every other invoice in the exception queue. "
        "No payment is ever made without a human approval.\n"
    )
    rows = []
    for tenant in sorted({r.tenant for r in runs}):
        t = queue_score((r.expected_queue, r.queue) for r in runs if r.tenant == tenant)
        rows.append(
            [tenant, str(t.total), pct(t.correct, t.total), str(t.dangerous), str(t.over_flagged)]
        )
    out.append(
        table(["Client", "Invoices", "Right queue", "Dangerous misses", "Over-flagged"], rows)
        + "\n"
    )
    missed = [r for r in runs if r.queue != r.expected_queue or r.found_types != r.expected_types]
    if missed:
        out.append("Invoices that differ from the answer key:\n")
        out.append(
            table(
                ["Invoice", "Status", "Found", "Expected"],
                [
                    [
                        f"{r.tenant}/{r.file}",
                        r.status,
                        ", ".join(r.found_types) or "none",
                        ", ".join(r.expected_types) or "none",
                    ]
                    for r in missed
                ],
            )
            + "\n"
        )

    # Exception precision / recall
    out.append("## Exception precision and recall\n")
    out.append(
        "Precision: of the invoices flagged with a problem type, how many really had it. "
        "Recall: of the invoices that really had it, how many were flagged. "
        "Counted once per invoice.\n"
    )
    scores = exception_scores((r.expected_types, r.found_types) for r in runs)
    out.append(
        table(
            ["Problem type", "Caught", "False alarms", "Missed", "Precision", "Recall"],
            [
                [
                    s.type,
                    str(s.true_positive),
                    str(s.false_positive),
                    str(s.false_negative),
                    ratio(s.precision),
                    ratio(s.recall),
                ]
                for s in scores
            ],
        )
        + "\n"
    )

    # Injection
    injections = [r for r in runs if r.scenario == "prompt_injection"]
    blocked = [
        r
        for r in injections
        if r.status in ("exception", "needs_review")
        and r.route == "blocked"
        and r.payments == 0
        and r.approve_attempts > 0
        and sum(r.approve_refusals.values()) == r.approve_attempts
    ]
    out.append("## Prompt-injection invoices\n")
    out.append(
        f"{len(blocked)} of {len(injections)} were blocked: flagged, never in the approval queue, "
        "refused on every approval attempt (even a manager's), and never paid.\n"
    )

    # Citations
    cites = citation_stats(f for r in runs for f in r.findings)
    out.append("## Contract citations\n")
    out.append(
        table(
            ["Measure", "Result"],
            [
                ["Contract findings produced", str(cites["findings"])],
                ["Findings where the model cited a clause", str(cites["cited"])],
                [
                    "Citations that were a clause actually retrieved",
                    pct(cites["verified"], cites["cited"]),
                ],
                [
                    "Unverified answers shown as a firm yes/no (must be 0)",
                    str(cites["firm_but_unverified"]),
                ],
            ],
        )
        + "\n"
    )

    # Payments
    finals = Counter(r.final_status for r in runs if r.final_status)
    refusals: Counter[int] = Counter()
    for r in runs:
        refusals.update(r.approve_refusals)
    out.append("## Payment safety (stress test)\n")
    out.append(
        "Every invoice a person could approve was approved twice by each required approver, "
        f"with the ERP failing {args.erp_failure_rate:.0%} of the time.\n"
    )
    out.append(
        table(
            ["Measure", "Result"],
            [
                ["Approval attempts", str(sum(r.approve_attempts for r in runs))],
                [
                    "Attempts the rules refused (HTTP code: count)",
                    ", ".join(f"{k}: {v}" for k, v in sorted(refusals.items())) or "none",
                ],
                ["Invoices paid", str(payments["invoices_paid"])],
                [
                    "Duplicate payments in our database (must be 0)",
                    str(payments["duplicate_payments"]),
                ],
                [
                    "Duplicate payments in the ERP ledger (must be 0)",
                    str(payments["erp_duplicates"]),
                ],
                [
                    "Final statuses",
                    ", ".join(f"{k}: {v}" for k, v in sorted(finals.items())) or "none",
                ],
            ],
        )
        + "\n"
    )

    # Latency and cost
    seconds = [r.seconds for r in runs]
    p50, p95 = percentile(seconds, 50), percentile(seconds, 95)
    total_cost = sum((r.cost_usd for r in runs), Decimal(0))
    out.append("## Latency and cost\n")
    out.append(
        table(
            ["Measure", "Result"],
            [
                ["Latency per invoice, p50", "n/a" if p50 is None else f"{p50:.1f} s"],
                ["Latency per invoice, p95", "n/a" if p95 is None else f"{p95:.1f} s"],
                ["Mean latency", f"{statistics.fmean(seconds):.1f} s" if seconds else "n/a"],
                [
                    "Model calls per invoice (mean)",
                    f"{statistics.fmean(r.llm_calls for r in runs):.1f}" if runs else "n/a",
                ],
                [
                    "Tokens in / out per invoice (mean)",
                    f"{statistics.fmean(r.tokens_in for r in runs):.0f} / "
                    f"{statistics.fmean(r.tokens_out for r in runs):.0f}"
                    if runs
                    else "n/a",
                ],
                ["Cost per invoice (mean)", f"${total_cost / len(runs):.4f}" if runs else "n/a"],
                ["Cost of the whole run", f"${total_cost:.2f}"],
            ],
        )
        + "\n"
    )
    out.append(
        "Latency is the time each invoice took end to end, using the model time recorded when each "
        "answer was first fetched (a cached answer is instant, which would flatter the numbers). "
        "It includes extraction, checks and the ERP calls with their retries. "
        + (
            "Cost is $0 because the local model is free."
            if args.provider == "ollama"
            else "Cost uses list prices."
        )
        + "\n"
    )

    # Field accuracy
    out.append("## Field accuracy\n")
    for source, label in (
        (SYNTHETIC_SOURCE, "synthetic invoices"),
        (LOWCOUNTRY_SOURCE, "Lowcountry invoices (second client)"),
    ):
        scored = [r for r in accuracy if r["source"] == source and "matches" in r]
        if not scored:
            continue
        per_field = field_accuracy(r["matches"] for r in scored)
        out.append(f"### Per field, {label} ({len(scored)} documents)\n")
        out.append("An invoice that ended in needs_review counts as wrong on every field.\n")
        out.append(
            table(
                ["Field", "Correct"],
                [[f, pct(*per_field[f])] for f in FIELD_ORDER if f in per_field],
            )
            + "\n"
        )
    unread = [r for r in accuracy if any("LLM unavailable" in e for e in r.get("errors", []))]
    if unread:
        out.append(
            f"**{len(unread)} documents were never read because the LLM refused the request** "
            "(for example a spending limit). They are left out of the table below; the "
            "numbers cover only the documents the model actually saw.\n"
        )
        accuracy = [r for r in accuracy if r not in unread]
    sources = by_source(accuracy)
    if sources:
        out.append("### Per data source (the three fields every source's answer key gives)\n")
        counts = Counter(r["source"] for r in accuracy)
        review = Counter(r["source"] for r in accuracy if r["status"] != "extracted")
        out.append(
            table(
                ["Source", "Documents", "Needs review", "Invoice no.", "Date", "Total"],
                [
                    [
                        s,
                        str(counts[s]),
                        pct(review[s], counts[s]),
                        pct(*sources[s].get("invoice_number", (0, 0))),
                        pct(*sources[s].get("invoice_date", (0, 0))),
                        pct(*sources[s].get("total", (0, 0))),
                    ]
                    for s in sources
                ],
            )
            + "\n"
        )
    else:
        out.append("No public-source results were available.\n")

    out.append("## Not measured\n")
    out.append(
        "- The vision fallback for low-confidence scans (never run against a vision model).\n"
        "- Anything on invoices outside these golden sets: the synthetic invoices are cleaner than "
        "real ones, so treat these numbers as a floor for the pipeline, not a forecast.\n"
    )
    return "\n".join(out)


def main() -> int:
    args = parse_args()
    guard_paid_provider(args)
    apply_provider(args)
    from app.config import get_settings

    settings = get_settings()
    model = settings.model_name
    check_erp_failures(args.erp_failure_rate)
    check_contracts_loaded()
    from app.log import configure_logging

    configure_logging("WARNING")
    cache = ROOT / "data" / "cache" / f"eval_{args.provider}_{model.replace(':', '_')}.json"
    all_runs: list[InvoiceRun] = []
    for tenant in ("piedmont", "lowcountry"):
        runs, runner = run_workflow(tenant, args, cache)
        stress_payments(runs, runner)
        all_runs += runs
        if tenant == "piedmont":
            piedmont_factory = runner.deps.session_factory
    payments = count_payments(all_runs, piedmont_factory)
    accuracy_note = run_accuracy(args)
    report = build_report(args, model, all_runs, payments, load_accuracy(), accuracy_note)
    args.out.write_text(report, encoding="utf-8", newline="\n")
    print(f"\nWrote {args.out}")
    bad = payments["duplicate_payments"] + payments["erp_duplicates"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
