# ruff: noqa: F811  (pytest fixtures are imported, then named as test arguments)
"""An invoice the ERP could not serve is retried (by hand and automatically) without ever paying
twice, and a hostile document is flagged even when its extraction fails."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.erp import ErpUnavailable
from app.models import Invoice, Role
from app.service import DecisionError, record_decision, retry_due_invoices, retry_erp
from tests.fakes import GoldenLLM, ScriptedLLM
from tests.integration.test_api_approval import api  # noqa: F401  (fixture)
from tests.integration.test_workflow import (
    checkpointer,  # noqa: F401  (fixture)
    clean_invoice,
    exception_types,
    first,
    golden,  # noqa: F401  (fixture)
    make_runner,
    payments_count,
    process,
    seeded,  # noqa: F401  (fixture)
)
from ui.api import ApiClient

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


class SwitchableErp:
    """The real ERP adapter, with switches that make it unreachable (everything, or payments)."""

    def __init__(self, real: object) -> None:
        self.real, self.down, self.payments_down = real, False, False
        self.reads = 0

    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        if name == "post_payment" and self.payments_down:
            raise_down = True
        else:
            raise_down = self.down and name != "post_payment"
        target = getattr(self.real, name)
        if not callable(target):
            return target

        def call(*args, **kwargs):  # type: ignore[no-untyped-def]
            if raise_down:
                raise ErpUnavailable("the ERP is down (test)")
            if name != "post_payment":
                self.reads += 1
            return target(*args, **kwargs)

        return call


def flaky_runner(golden, engine, checkpointer, tmp_path):  # type: ignore[no-untyped-def]
    records, _ = golden
    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(records))
    erp = SwitchableErp(runner.deps.erp)
    runner.deps.erp = erp  # type: ignore[assignment]
    return runner, erp


def status_of(engine: Engine, invoice_id: int) -> str:
    with Session(engine) as session:
        return str(session.get(Invoice, invoice_id).status)  # type: ignore[union-attr]


def stuck_invoice(golden, engine, runner, erp) -> int:  # type: ignore[no-untyped-def]
    records, pdfs = golden
    erp.down = True
    invoice_id, status = process(runner, engine, pdfs / first(records, "clean")["file"])
    assert status == "erp_unavailable"
    return invoice_id


# ---------------------------------------------------------------- manual retry


def test_retry_after_the_erp_recovers_runs_the_checks_and_pays_nothing(
    golden,
    engine,
    checkpointer,
    tmp_path,  # type: ignore[no-untyped-def]
) -> None:
    runner, erp = flaky_runner(golden, engine, checkpointer, tmp_path)
    invoice_id = stuck_invoice(golden, engine, runner, erp)
    before = payments_count(engine)

    still_down = retry_erp(runner, invoice_id)  # the ERP is still down: back to erp_unavailable
    assert still_down.retried and still_down.status == "erp_unavailable"

    erp.down = False
    result = retry_erp(runner, invoice_id)
    assert result.retried and result.status == "awaiting_approval"
    assert payments_count(engine) == before  # retrying never pays: only an approval does


def test_a_double_click_on_retry_runs_once(
    golden,
    engine,
    checkpointer,
    tmp_path,  # type: ignore[no-untyped-def]
) -> None:
    runner, erp = flaky_runner(golden, engine, checkpointer, tmp_path)
    invoice_id = stuck_invoice(golden, engine, runner, erp)
    erp.down = False
    first_click = retry_erp(runner, invoice_id)
    reads = erp.reads
    second_click = retry_erp(runner, invoice_id)
    assert first_click.retried and not second_click.retried
    assert second_click.status == "awaiting_approval" and erp.reads == reads


def test_an_invoice_stuck_on_the_erp_cannot_be_approved_until_it_is_retried(
    golden,
    engine,
    checkpointer,
    tmp_path,  # type: ignore[no-untyped-def]
) -> None:
    runner, erp = flaky_runner(golden, engine, checkpointer, tmp_path)
    invoice_id = stuck_invoice(golden, engine, runner, erp)
    before = payments_count(engine)
    with pytest.raises(DecisionError) as refused:
        record_decision(runner, invoice_id, "pat", Role.CLERK, "approved")
    assert refused.value.status_code == 409 and payments_count(engine) == before


def test_retry_at_payment_time_pays_exactly_once(
    golden,
    engine,
    checkpointer,
    tmp_path,  # type: ignore[no-untyped-def]
) -> None:
    runner, erp = flaky_runner(golden, engine, checkpointer, tmp_path)
    invoice_id = clean_invoice(golden, engine, runner)
    before = payments_count(engine)
    erp.payments_down = True
    stuck = record_decision(runner, invoice_id, "pat", Role.CLERK, "approved")
    assert stuck.status == "erp_unavailable" and payments_count(engine) == before

    erp.payments_down = False
    assert retry_erp(runner, invoice_id).status == "paid"
    assert payments_count(engine) == before + 1
    again = retry_erp(runner, invoice_id)  # a second click: not waiting on the ERP any more
    assert not again.retried and again.status == "paid"
    assert payments_count(engine) == before + 1


# ---------------------------------------------------------------- automatic retry


def test_automatic_retry_waits_for_the_delay_and_gives_up_after_three_attempts(
    golden,
    engine,
    checkpointer,
    tmp_path,  # type: ignore[no-untyped-def]
) -> None:
    runner, erp = flaky_runner(golden, engine, checkpointer, tmp_path)
    invoice_id = stuck_invoice(golden, engine, runner, erp)
    now = datetime.now(UTC)

    assert retry_due_invoices(runner, 120, 3, now=now) == []  # failed just now: too early
    attempts = []
    for k in range(1, 6):  # the ERP stays down: each sweep a few minutes later
        done = retry_due_invoices(runner, 120, 3, now=now + timedelta(minutes=5 * k))
        attempts.append(len(done))
    assert attempts == [1, 1, 1, 0, 0]  # three automatic attempts, then it is left for a person
    with Session(engine) as session:
        decision = session.get(Invoice, invoice_id).decision  # type: ignore[union-attr]
    assert decision["retry_attempts"] == 3 and decision["route"] == "erp_unavailable"

    assert retry_erp(runner, invoice_id).retried  # the button still works after the limit
    erp.down = False
    assert retry_erp(runner, invoice_id).status == "awaiting_approval"


def test_automatic_retry_recovers_an_invoice_when_the_erp_is_back(
    golden,
    engine,
    checkpointer,
    tmp_path,  # type: ignore[no-untyped-def]
) -> None:
    runner, erp = flaky_runner(golden, engine, checkpointer, tmp_path)
    invoice_id = stuck_invoice(golden, engine, runner, erp)
    erp.down = False
    done = retry_due_invoices(runner, 120, 3, now=datetime.now(UTC) + timedelta(minutes=10))
    assert [r.status for r in done] == ["awaiting_approval"]
    assert status_of(engine, invoice_id) == "awaiting_approval"


# ---------------------------------------------------------------- API and UI client


def test_the_retry_endpoint_and_the_ui_client(api: tuple) -> None:  # noqa: F811
    client, runner, records, pdfs, engine = api
    erp = SwitchableErp(runner.deps.erp)
    runner.deps.erp = erp  # type: ignore[assignment]
    erp.down = True
    invoice_id, status = process(runner, engine, pdfs / first(records, "clean")["file"])
    assert status == "erp_unavailable"
    assert client.post(f"/invoices/{invoice_id}/retry").status_code == 401  # needs an identity
    erp.down = False
    ui = ApiClient("piedmont", "pat", "clerk", http=client)
    result = ui.retry(invoice_id)
    assert result == {
        "invoice_id": invoice_id,
        "status": "awaiting_approval",
        "retried": True,
        "attempts": 0,
    }
    assert ui.retry(invoice_id)["retried"] is False
    assert (
        client.post("/invoices/99999/retry", headers={"X-User": "a", "X-Role": "clerk"}).status_code
        == 404
    )


# ---------------------------------------------------------------- the injection scan runs first


def test_inv_026_is_flagged_even_though_its_extraction_fails(
    golden,
    engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    records, pdfs = golden
    record = next(r for r in records if r["file"] == "inv_026.pdf")
    assert record["scenario"] == "prompt_injection"
    before = payments_count(engine)
    llm = ScriptedLLM("not json", "still not json")  # the reader fails twice
    runner = make_runner(engine, checkpointer, tmp_path, llm)
    invoice_id, status = process(runner, engine, pdfs / "inv_026.pdf")
    assert status == "needs_review"
    assert exception_types(engine, invoice_id) == {"suspicious_content"}
    with Session(engine) as session:
        invoice = session.get(Invoice, invoice_id)
        assert invoice.decision["route"] == "blocked"  # type: ignore[union-attr]
    with pytest.raises(DecisionError) as refused:  # nobody can approve it ...
        record_decision(runner, invoice_id, "sam", Role.MANAGER, "approved", "please")
    assert refused.value.status_code in (409, 422) and payments_count(engine) == before
    rejected = record_decision(runner, invoice_id, "sam", Role.MANAGER, "rejected", "hostile")
    assert rejected.status == "rejected"  # ... but it can be rejected


def test_the_scan_runs_before_the_model_reads_the_document(
    golden,
    engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    records, pdfs = golden
    order: list[str] = []

    class Spy(ScriptedLLM):
        def _call(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            order.append("llm")
            return super()._call(*args, **kwargs)

    import app.workflow as workflow

    real = workflow.scan_invoice

    def traced(raw_text, pdf):  # type: ignore[no-untyped-def]
        order.append("scan")
        return real(raw_text, pdf)

    workflow.scan_invoice = traced
    try:
        runner = make_runner(engine, checkpointer, tmp_path, Spy("x", "y"))
        process(runner, engine, pdfs / "inv_026.pdf")
    finally:
        workflow.scan_invoice = real
    assert order[0] == "scan" and "llm" in order
