"""Mock ERP against the real test database. The headline guarantee: a repeated Idempotency-Key
never creates a second payment, whether the repeat is sequential, concurrent, or a retry after
an injected failure."""

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, event, func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import make_session_factory, session_scope
from app.models import Vendor
from data.seed import seed
from mock_erp.main import create_app, post_payment
from mock_erp.models import ErpPayment
from mock_erp.schemas import PaymentIn

PAYMENT = {"invoice_id": 9001, "vendor_id": 1, "amount": "1234.50", "currency": "USD"}


@pytest.fixture
def seeded(engine: Engine) -> Engine:
    """These tests commit (the ERP opens its own sessions), so seed with a committed session."""
    with session_scope(engine) as session:
        seed(session)
    return engine


def client_for(engine: Engine, rate: float = 0.0, seed_: int | None = 1) -> TestClient:
    settings = Settings(
        _env_file=None, erp_failure_rate=rate, erp_failure_seed=seed_, erp_slow_seconds=0.01
    )
    return TestClient(create_app(settings, engine))


@pytest.fixture
def erp(seeded: Engine) -> Iterator[TestClient]:
    with client_for(seeded) as client:
        yield client


def erp_payment_count(engine: Engine, key: str | None = None) -> int:
    with session_scope(engine) as session:
        query = select(func.count()).select_from(ErpPayment)
        if key is not None:
            query = query.where(ErpPayment.idempotency_key == key)
        return session.scalar(query) or 0


# ---------------------------------------------------------------- reads


def test_get_po_with_lines(erp: TestClient) -> None:
    body = erp.get("/po/PO-2026-0002").json()
    assert body["po_number"] == "PO-2026-0002"
    assert body["lines"]
    assert Decimal(body["total"]) == sum(
        line["quantity"] * Decimal(line["unit_price"]) for line in body["lines"]
    )
    assert isinstance(body["total"], str)  # money travels as an exact string


def test_unknown_po_is_404(erp: TestClient) -> None:
    assert erp.get("/po/PO-1999-0000").status_code == 404
    assert erp.get("/receipts/PO-1999-0000").status_code == 404


def test_receipts_for_po(erp: TestClient) -> None:
    receipts = erp.get("/receipts/PO-2026-0002").json()
    assert receipts and all(r["quantity_received"] >= 0 for r in receipts)


def test_vendor_includes_bank_last4_and_phone(erp: TestClient) -> None:
    body = erp.get("/vendors/1").json()
    assert len(body["bank_account_last4"]) == 4
    assert body["phone"]
    assert erp.get("/vendors/999").status_code == 404


# ---------------------------------------------------------------- idempotent payments


def test_payment_requires_idempotency_key(erp: TestClient, seeded: Engine) -> None:
    before = erp_payment_count(seeded)
    assert erp.post("/payments", json=PAYMENT).status_code == 422
    assert erp.post("/payments", json=PAYMENT, headers={"Idempotency-Key": ""}).status_code == 422
    assert erp_payment_count(seeded) == before


def test_repeated_key_returns_original_payment(erp: TestClient, seeded: Engine) -> None:
    headers = {"Idempotency-Key": "invoice-9001"}
    first = erp.post("/payments", json=PAYMENT, headers=headers)
    second = erp.post("/payments", json=PAYMENT, headers=headers)
    third = erp.post("/payments", json=PAYMENT, headers=headers)

    assert first.status_code == 201
    assert second.status_code == third.status_code == 200
    assert second.headers["Idempotent-Replayed"] == "true"
    assert first.json() == second.json() == third.json()
    assert erp_payment_count(seeded, "invoice-9001") == 1


def test_same_key_different_payment_is_a_conflict(erp: TestClient, seeded: Engine) -> None:
    headers = {"Idempotency-Key": "invoice-9002"}
    assert erp.post("/payments", json=PAYMENT, headers=headers).status_code == 201
    changed = {**PAYMENT, "amount": "9999.99"}
    assert erp.post("/payments", json=changed, headers=headers).status_code == 409
    assert erp_payment_count(seeded, "invoice-9002") == 1


def test_lookup_by_key_after_a_timeout(erp: TestClient) -> None:
    assert erp.get("/payments/invoice-9003").status_code == 404
    erp.post("/payments", json=PAYMENT, headers={"Idempotency-Key": "invoice-9003"})
    assert erp.get("/payments/invoice-9003").json()["invoice_id"] == 9001


def test_unknown_vendor_is_rejected(erp: TestClient) -> None:
    body = {**PAYMENT, "vendor_id": 999}
    assert erp.post("/payments", json=body, headers={"Idempotency-Key": "k-1"}).status_code == 422


def test_concurrent_requests_with_one_key_create_one_payment(seeded: Engine) -> None:
    """Twenty threads race to post the same payment. The UNIQUE constraint lets exactly one
    insert win; every other thread gets that same payment back."""
    factory = make_session_factory(seeded)
    body = PaymentIn.model_validate(PAYMENT)

    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(lambda _: post_payment(factory, "race-key", body), range(20)))

    assert erp_payment_count(seeded, "race-key") == 1
    assert len({payment.payment_ref for payment, _ in results}) == 1
    assert sum(not replayed for _, replayed in results) == 1


def test_forced_race_goes_through_the_unique_constraint(seeded: Engine) -> None:
    """Make the race certain: every thread passes the "key already used?" check, then waits at
    a barrier just before its INSERT. All five inserts are attempted; the database lets exactly
    one win, and the four losers recover the winner's payment from the IntegrityError path."""
    threads = 5
    barrier = threading.Barrier(threads)
    base = make_session_factory(seeded)

    def factory() -> Session:
        session = base()
        event.listen(session, "before_flush", lambda *_: barrier.wait(timeout=10), once=True)
        return session

    body = PaymentIn.model_validate(PAYMENT)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = list(
            pool.map(lambda _: post_payment(factory, "forced-race", body), range(threads))  # type: ignore[arg-type]
        )

    assert erp_payment_count(seeded, "forced-race") == 1
    assert sorted(replayed for _, replayed in results) == [False, True, True, True, True]
    assert len({payment.payment_ref for payment, _ in results}) == 1


def test_historical_payments_are_in_the_erp_ledger(erp: TestClient, seeded: Engine) -> None:
    assert erp_payment_count(seeded) == 5
    assert erp.get("/payments/invoice-1").status_code == 200


# ---------------------------------------------------------------- failure injection


def test_failures_are_injected_and_health_is_exempt(seeded: Engine) -> None:
    with client_for(seeded, rate=1.0) as client:
        assert client.get("/health").status_code == 200
        statuses = {client.get("/vendors/1").status_code for _ in range(20)}
    assert statuses == {200, 503}  # 503s, plus slow-but-successful answers


def test_seeded_failures_are_reproducible(seeded: Engine) -> None:
    def run() -> list[int]:
        with client_for(seeded, rate=0.5, seed_=123) as client:
            return [client.get("/vendors/1").status_code for _ in range(30)]

    assert run() == run()


def test_retrying_through_failures_never_pays_twice(seeded: Engine) -> None:
    """A client retrying until it gets an answer, with the ERP failing half the time. "Slow"
    faults process the payment before delaying, like a response lost after the work was done."""
    headers = {"Idempotency-Key": "invoice-9100"}
    answers = []
    with client_for(seeded, rate=0.5, seed_=99) as client:
        for _ in range(20):
            response = client.post("/payments", json=PAYMENT, headers=headers)
            answers.append(response.status_code)
    assert 503 in answers and 201 in answers  # the sequence really did include failures
    assert erp_payment_count(seeded, "invoice-9100") == 1


def test_vendor_table_untouched_by_payments(erp: TestClient, seeded: Engine) -> None:
    erp.post("/payments", json=PAYMENT, headers={"Idempotency-Key": "invoice-9200"})
    with session_scope(seeded) as session:
        assert session.scalar(select(func.count()).select_from(Vendor)) == 10
