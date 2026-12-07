"""Corrections (audit trail only) and the dashboard numbers."""

from collections.abc import Iterator
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.db import session_scope
from app.main import app, get_runner, get_session
from app.models import (
    Correction,
    ExceptionRecord,
    Invoice,
    InvoiceStatus,
    Payment,
    Vendor,
)
from data.seed import seed
from data.seed_lowcountry import seed_vendors

CLERK = {"X-User": "pat", "X-Role": "clerk"}
LC = {"X-Tenant": "lowcountry"}


@pytest.fixture
def api(engine: Engine) -> Iterator[tuple[TestClient, Engine]]:
    with session_scope(engine) as session:
        seed(session)
        seed_vendors(session)

    def session_override() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = session_override
    app.dependency_overrides[get_runner] = lambda: None
    try:
        with TestClient(app) as client:
            yield client, engine
    finally:
        app.dependency_overrides.clear()


def make_invoice(engine: Engine, tenant: str = "piedmont", **kw: object) -> int:
    with Session(engine) as session:
        invoice = Invoice(
            tenant_id=tenant,
            status=kw.pop("status", InvoiceStatus.EXCEPTION),
            invoice_number="INV-1",
            total=Decimal("100.00"),
            **kw,
        )
        session.add(invoice)
        session.commit()
        return invoice.id


def test_a_correction_is_recorded_but_does_not_change_the_invoice(
    api: tuple[TestClient, Engine],
) -> None:
    client, engine = api
    invoice_id = make_invoice(engine)
    reply = client.post(
        f"/invoices/{invoice_id}/correct",
        headers=CLERK,
        json={"field": "total", "new_value": "90.00", "reason": "misread the 1"},
    )
    assert reply.status_code == 201
    body = reply.json()
    assert (body["field"], body["old_value"], body["new_value"]) == ("total", "100.00", "90.00")
    assert (body["corrected_by"], body["role"], body["reason"]) == ("pat", "clerk", "misread the 1")
    with Session(engine) as session:
        assert session.get(Invoice, invoice_id).total == Decimal("100.00")  # type: ignore[union-attr]
    assert [c["new_value"] for c in client.get(f"/invoices/{invoice_id}/corrections").json()] == [
        "90.00"
    ]


@pytest.mark.parametrize(
    ("payload", "headers", "code"),
    [
        ({"field": "status", "new_value": "paid"}, CLERK, 422),  # not a correctable field
        ({"field": "total", "new_value": "  "}, CLERK, 422),
        ({"field": "total", "new_value": "100.00"}, CLERK, 422),  # unchanged
        ({"field": "total", "new_value": "5"}, {}, 401),  # no identity
    ],
)
def test_bad_corrections_are_refused(
    api: tuple[TestClient, Engine], payload: dict, headers: dict, code: int
) -> None:
    client, engine = api
    invoice_id = make_invoice(engine)
    assert (
        client.post(f"/invoices/{invoice_id}/correct", headers=headers, json=payload).status_code
        == code
    )
    with Session(engine) as session:
        assert session.scalars(select(Correction)).all() == []


def test_a_paid_invoice_cannot_be_corrected(api: tuple[TestClient, Engine]) -> None:
    client, engine = api
    invoice_id = make_invoice(engine, status=InvoiceStatus.PAID)
    reply = client.post(
        f"/invoices/{invoice_id}/correct", headers=CLERK, json={"field": "total", "new_value": "1"}
    )
    assert reply.status_code == 409


def test_corrections_respect_the_tenant(api: tuple[TestClient, Engine]) -> None:
    client, engine = api
    theirs = make_invoice(engine, tenant="piedmont")
    body = {"field": "total", "new_value": "1"}
    assert (
        client.post(f"/invoices/{theirs}/correct", headers=CLERK | LC, json=body).status_code == 404
    )
    assert client.get(f"/invoices/{theirs}/corrections", headers=LC).status_code == 404


def test_dashboard_counts_one_tenant_only(api: tuple[TestClient, Engine]) -> None:
    client, engine = api
    before = client.get("/dashboard").json()  # the seed already holds some demo invoices
    with Session(engine) as session:
        vendor_id = session.scalar(select(Vendor.id).where(Vendor.tenant_id == "piedmont"))
    exception_id = make_invoice(engine)
    make_invoice(engine, status=InvoiceStatus.AWAITING_APPROVAL)
    paid_id = make_invoice(
        engine,
        status=InvoiceStatus.PAID,
        extraction_meta={"est_cost_usd": "0.30"},
    )
    make_invoice(engine, tenant="lowcountry")
    with Session(engine) as session:
        session.add(
            ExceptionRecord(
                invoice_id=exception_id, type="price_above_po", severity="warning", explanation="x"
            )
        )
        session.add(
            Payment(
                tenant_id="piedmont",
                invoice_id=paid_id,
                vendor_id=vendor_id,
                amount=Decimal("250.00"),
                idempotency_key=f"invoice-{paid_id}",
            )
        )
        session.commit()
    data = client.get("/dashboard").json()
    assert data["invoices"] == before["invoices"] + 3

    def gained(key: str, name: str) -> int:
        return data[key].get(name, 0) - before[key].get(name, 0)

    assert (gained("by_status", "exception"), gained("by_status", "awaiting_approval")) == (1, 1)
    assert gained("by_status", "paid") == 1
    assert gained("exception_types", "price_above_po") == 1
    assert Decimal(data["paid_total"]) - Decimal(before["paid_total"]) == Decimal("250.00")
    expected_cost = (Decimal("0.30")) / data["invoices"]
    assert abs(Decimal(data["cost_per_invoice_usd"]) - expected_cost) < Decimal("0.00001")
    assert data["avg_processing_seconds"] is not None
    lc = client.get("/dashboard", headers=LC).json()
    assert lc["invoices"] == 1 and Decimal(lc["paid_total"]) == 0


def test_an_empty_dashboard_has_no_averages(api: tuple[TestClient, Engine]) -> None:
    client, _ = api
    data = client.get("/dashboard", headers=LC).json()  # Lowcountry has vendors but no invoices
    assert data["invoices"] == 0 and data["cost_per_invoice_usd"] is None
    assert data["avg_processing_seconds"] is None
