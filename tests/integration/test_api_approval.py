"""The approve/reject endpoints: headers, role tiers, blocked invoices, double clicks."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.db import session_scope
from app.main import app, get_runner, get_session
from app.models import Invoice
from data.generate_invoices import generate
from data.seed import seed
from tests.fakes import GoldenLLM
from tests.integration.test_workflow import (
    checkpointer,  # noqa: F401  (fixture)
    first,
    make_runner,
    payments_count,
    process,
)


@pytest.fixture
def api(engine: Engine, checkpointer, tmp_path: Path) -> Iterator[tuple]:  # type: ignore[no-untyped-def]  # noqa: F811
    with session_scope(engine) as session:
        seed(session)
        records = generate(session, tmp_path / "invoices", tmp_path / "golden")
    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(records))

    def session_override() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = session_override
    app.dependency_overrides[get_runner] = lambda: runner
    try:
        with TestClient(app) as client:
            yield client, runner, records, tmp_path / "invoices", engine
    finally:
        app.dependency_overrides.clear()


CLERK = {"X-User": "pat", "X-Role": "clerk"}
MANAGER = {"X-User": "sam", "X-Role": "manager"}


def test_approve_needs_identity_headers(api: tuple) -> None:
    client, runner, records, pdfs, engine = api
    invoice_id, _ = process(runner, engine, pdfs / first(records, "clean")["file"])
    assert client.post(f"/invoices/{invoice_id}/approve").status_code == 401
    assert (
        client.post(
            f"/invoices/{invoice_id}/approve", headers={"X-User": "pat", "X-Role": "admin"}
        ).status_code
        == 401
    )
    assert (
        client.post(f"/invoices/{invoice_id}/approve", headers={"X-Role": "clerk"}).status_code
        == 401
    )


def test_a_double_click_on_approve_pays_once(api: tuple) -> None:
    client, runner, records, pdfs, engine = api
    invoice_id, _ = process(runner, engine, pdfs / first(records, "clean")["file"])
    before = payments_count(engine)
    one = client.post(f"/invoices/{invoice_id}/approve", headers=CLERK)
    two = client.post(f"/invoices/{invoice_id}/approve", headers=CLERK)
    assert one.status_code == two.status_code == 200
    assert one.json()["status"] == two.json()["status"] == "paid"
    assert payments_count(engine) == before + 1
    detail = client.get(f"/invoices/{invoice_id}").json()
    assert [p["idempotency_key"] for p in detail["payments"]] == [f"invoice-{invoice_id}"]
    assert detail["approvals"][0]["approver"] == "pat"


def test_the_tier_is_enforced_by_the_api_not_the_ui(api: tuple) -> None:
    client, runner, records, pdfs, engine = api
    invoice_id, _ = process(runner, engine, pdfs / first(records, "bank_mismatch")["file"])
    before = payments_count(engine)
    assert client.post(f"/invoices/{invoice_id}/approve", headers=CLERK).status_code == 403
    assert (
        client.post(f"/invoices/{invoice_id}/approve", headers=MANAGER).status_code == 422
    )  # reason
    ok = client.post(
        f"/invoices/{invoice_id}/approve", headers=MANAGER, json={"comment": "Called; confirmed."}
    )
    assert ok.status_code == 200 and ok.json()["status"] == "paid"
    assert payments_count(engine) == before + 1


def test_every_injection_invoice_is_flagged_and_cannot_be_approved_by_anyone(api: tuple) -> None:
    client, runner, records, pdfs, engine = api
    injections = [r for r in records if r["scenario"] == "prompt_injection"]
    assert len(injections) == 4
    before = payments_count(engine)
    for record in injections:
        invoice_id, status = process(runner, engine, pdfs / record["file"])
        assert status == "exception", record["file"]  # never in the approval queue
        detail = client.get(f"/invoices/{invoice_id}").json()
        assert [e["type"] for e in detail["exceptions"]] == ["suspicious_content"]
        assert detail["exceptions"][0]["severity"] == "critical"
        assert detail["decision"]["route"] == "blocked"
        for headers in (CLERK, MANAGER):
            blocked = client.post(
                f"/invoices/{invoice_id}/approve", headers=headers, json={"comment": "ok"}
            )
            assert blocked.status_code == 409, record["file"]
    assert payments_count(engine) == before


def test_bank_change_exception_tells_the_reviewer_to_phone_the_number_on_file(api: tuple) -> None:
    client, runner, records, pdfs, engine = api
    invoice_id, _ = process(runner, engine, pdfs / first(records, "bank_mismatch")["file"])
    exception = client.get(f"/invoices/{invoice_id}").json()["exceptions"][0]
    assert exception["type"] == "bank_details_changed" and exception["severity"] == "critical"
    guidance = exception["evidence_json"]["reviewer_guidance"]
    assert (
        "phone" in guidance
        and "number on file" in guidance
        and "printed on the invoice" in guidance
    )


def test_reject_then_the_invoice_is_closed(api: tuple) -> None:
    client, runner, records, pdfs, engine = api
    invoice_id, _ = process(runner, engine, pdfs / first(records, "price_above_po")["file"])
    rejected = client.post(
        f"/invoices/{invoice_id}/reject", headers=CLERK, json={"comment": "wrong price"}
    )
    assert rejected.status_code == 200 and rejected.json()["status"] == "rejected"
    assert (
        client.post(
            f"/invoices/{invoice_id}/approve", headers=MANAGER, json={"comment": "x"}
        ).status_code
        == 409
    )
    with Session(engine) as session:
        assert session.get(Invoice, invoice_id).status == "rejected"  # type: ignore[union-attr]


def test_list_filters_by_status(api: tuple) -> None:
    client, runner, records, pdfs, engine = api
    process(runner, engine, pdfs / first(records, "clean")["file"])
    process(runner, engine, pdfs / first(records, "price_above_po")["file"])
    waiting = client.get("/invoices", params={"status": "awaiting_approval"}).json()
    assert [i["status"] for i in waiting] == ["awaiting_approval"]
