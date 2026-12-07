"""The workflow end to end, on a real Postgres (including the LangGraph checkpointer) and the real
mock ERP app (in-process), with the LLM replaced by a scripted one."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from app.approval import ApprovalPolicy
from app.checks import CheckConfig
from app.config import Settings
from app.contracts import Clause, load_contract
from app.db import make_session_factory, session_scope
from app.erp import ErpUnavailable, MockErpAdapter
from app.invoices import receive_file
from app.models import Invoice, Payment, Role, Vendor
from app.service import DecisionError, Runner, make_checkpointer, record_decision
from app.workflow import Deps
from data.generate_invoices import generate
from data.seed import seed
from mock_erp.main import create_app
from mock_erp.models import ErpPayment
from tests.fakes import FakeEmbedder, GoldenLLM, ScriptedLLM

SETTINGS = Settings(_env_file=None)
CONFIG = CheckConfig.from_settings(SETTINGS)
POLICY = ApprovalPolicy(SETTINGS.manager_approval_threshold)


class TimeoutAfterSuccess(httpx.Client):
    """Wraps the mock ERP's test client. For POST /payments it performs the real call and then
    raises a timeout on chosen calls, so the payment IS created but the caller never hears: the
    case idempotency keys exist for."""

    def __init__(self, inner: TestClient, drop: set[int]) -> None:
        self.inner, self.drop, self.calls = inner, drop, 0

    def request(self, method, url, **kwargs):  # type: ignore[no-untyped-def]
        response = self.inner.request(method, url, **kwargs)
        if method == "POST" and url == "/payments":
            self.calls += 1
            if self.calls in self.drop:
                raise httpx.ReadTimeout("simulated: the payment was made but the answer was lost")
        return response


@pytest.fixture
def seeded(engine: Engine) -> Engine:
    with session_scope(engine) as session:
        seed(session)
    return engine


@pytest.fixture
def checkpointer(engine: Engine):  # type: ignore[no-untyped-def]
    saver = make_checkpointer(engine.url.render_as_string(hide_password=False))
    yield saver
    saver.conn.close()


def make_runner(
    engine: Engine,
    checkpointer,  # type: ignore[no-untyped-def]
    tmp_path: Path,
    llm: ScriptedLLM | None = None,
    erp: object | None = None,
    erp_rate: float = 0.0,
) -> Runner:
    erp_app = TestClient(
        create_app(
            Settings(
                _env_file=None, erp_failure_rate=erp_rate, erp_failure_seed=3, erp_slow_seconds=0.0
            ),
            engine,
        )
    )
    deps = Deps(
        session_factory=make_session_factory(engine),
        llm=llm or ScriptedLLM(),
        erp=erp
        or MockErpAdapter("http://testserver", client=erp_app, backoff_seconds=0, attempts=6),  # type: ignore[arg-type]
        config=CONFIG,
        policy=POLICY,
        upload_dir=tmp_path / "uploads",
        embedder_factory=FakeEmbedder,
    )
    return Runner.create(deps, checkpointer)


def receive(engine: Engine, pdf: Path, upload_dir: Path) -> int:
    with Session(engine) as session:
        return receive_file(session, pdf.name, pdf.read_bytes(), upload_dir).id


@pytest.fixture
def golden(seeded: Engine, tmp_path: Path) -> tuple[list[dict], Path]:
    """The 60 synthetic invoices and answer keys, generated from the freshly seeded database."""
    with session_scope(seeded) as session:
        records = generate(session, tmp_path / "invoices", tmp_path / "golden")
    return records, tmp_path / "invoices"


def process(runner: Runner, engine: Engine, pdf: Path) -> tuple[int, str]:
    invoice_id = receive(engine, pdf, runner.deps.upload_dir)
    return invoice_id, runner.process(invoice_id)


def first(records: list[dict], scenario: str) -> dict:
    return next(r for r in records if r["scenario"] == scenario)


def payments_count(engine: Engine) -> int:
    with Session(engine) as session:
        return session.scalar(select(func.count()).select_from(Payment)) or 0


def exception_types(engine: Engine, invoice_id: int) -> set[str]:
    with Session(engine) as session:
        return {e.type for e in session.get(Invoice, invoice_id).exceptions}  # type: ignore[union-attr]


# ---------------------------------------------------------------- routing


def test_every_golden_invoice_lands_in_the_right_queue(
    golden: tuple,
    engine: Engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    """Clean invoices wait for approval; every seeded problem goes to the exception queue with
    exactly the exceptions the answer key lists. Nothing is paid."""
    records, pdf_dir = golden
    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(records))
    before = payments_count(engine)
    wrong = []
    for rec in records:
        invoice_id, status = process(runner, engine, pdf_dir / rec["file"])
        want_status = (
            "awaiting_approval" if rec["expected_outcome"] == "auto_approve" else "exception"
        )
        found = exception_types(engine, invoice_id)
        if status != want_status or found != set(rec["expected_exception_types"]):
            wrong.append((rec["file"], rec["scenario"], status, sorted(found)))
    assert not wrong, wrong
    assert payments_count(engine) == before


# ---------------------------------------------------------------- approval and payment


def clean_invoice(golden: tuple, engine: Engine, runner: Runner) -> int:
    records, pdf_dir = golden
    invoice_id, status = process(runner, engine, pdf_dir / first(records, "clean")["file"])
    assert status == "awaiting_approval"
    return invoice_id


def test_approving_twice_pays_exactly_once_with_a_flaky_erp(
    golden: tuple,
    engine: Engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    """ERP_FAILURE_RATE=0.3, and the first payment call is made but its answer is lost (timeout).
    Two approvals (a double click) still produce one payment in our ledger and one in the ERP."""
    records, _ = golden
    flaky = TimeoutAfterSuccess(
        TestClient(
            create_app(
                Settings(
                    _env_file=None, erp_failure_rate=0.3, erp_failure_seed=7, erp_slow_seconds=0.0
                ),
                engine,
            )
        ),
        drop={1},
    )
    erp = MockErpAdapter("http://testserver", client=flaky, backoff_seconds=0, attempts=6)  # type: ignore[arg-type]
    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(records), erp=erp)
    invoice_id = clean_invoice(golden, engine, runner)
    before = payments_count(engine)

    first_try = record_decision(runner, invoice_id, "pat", Role.CLERK, "approved")
    second_try = record_decision(runner, invoice_id, "pat", Role.CLERK, "approved")

    assert first_try.status == "paid" and second_try.status == "paid"
    assert payments_count(engine) == before + 1
    with Session(engine) as session:
        invoice = session.get(Invoice, invoice_id)
        assert [p.idempotency_key for p in invoice.payments] == [f"invoice-{invoice_id}"]  # type: ignore[union-attr]
        assert (
            session.scalar(
                select(func.count())
                .select_from(ErpPayment)
                .where(ErpPayment.invoice_ref == invoice_id)
            )
            == 1
        )
        assert flaky.calls >= 2  # the lost answer forced a retry with the same key


def test_no_payment_without_an_approval_row(
    golden: tuple,
    engine: Engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    """Even if something calls the payment code directly, the database says no."""
    from app.payments import pay_invoice

    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(golden[0]))
    invoice_id = clean_invoice(golden, engine, runner)
    before = payments_count(engine)
    with Session(engine) as session:
        assert pay_invoice(session, invoice_id, runner.deps.erp, POLICY).outcome == "not_approved"
    assert payments_count(engine) == before


def test_a_rejected_invoice_is_never_paid(
    golden: tuple,
    engine: Engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(golden[0]))
    invoice_id = clean_invoice(golden, engine, runner)
    before = payments_count(engine)
    assert record_decision(runner, invoice_id, "pat", Role.CLERK, "rejected").status == "rejected"
    with pytest.raises(DecisionError) as refused:
        record_decision(runner, invoice_id, "sam", Role.MANAGER, "approved")
    assert refused.value.status_code == 409
    assert payments_count(engine) == before


def test_the_erp_being_down_at_payment_time_keeps_the_approval_and_retries_safely(
    golden: tuple,
    engine: Engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    records, _ = golden
    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(records))
    invoice_id = clean_invoice(golden, engine, runner)
    real = runner.deps.erp
    down = {"on": True}

    class Switchable:
        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            if name == "post_payment" and down["on"]:

                def fail(*args, **kwargs):  # type: ignore[no-untyped-def]
                    raise ErpUnavailable("down")

                return fail
            return getattr(real, name)

    runner.deps.erp = Switchable()  # type: ignore[assignment]
    before = payments_count(engine)
    result = record_decision(runner, invoice_id, "pat", Role.CLERK, "approved")
    assert result.status == "erp_unavailable" and payments_count(engine) == before
    down["on"] = False
    again = record_decision(runner, invoice_id, "pat", Role.CLERK, "approved")
    assert again.status == "paid" and payments_count(engine) == before + 1


# ---------------------------------------------------------------- approval rules


def test_a_clerk_cannot_approve_what_needs_a_manager(
    golden: tuple,
    engine: Engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    records, pdf_dir = golden
    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(records))
    bank = first(records, "bank_mismatch")
    invoice_id, status = process(runner, engine, pdf_dir / bank["file"])
    assert status == "exception"
    before = payments_count(engine)
    with pytest.raises(DecisionError) as refused:
        record_decision(runner, invoice_id, "pat", Role.CLERK, "approved")
    assert refused.value.status_code == 403
    with pytest.raises(DecisionError) as needs_reason:  # a manager must say why
        record_decision(runner, invoice_id, "sam", Role.MANAGER, "approved")
    assert needs_reason.value.status_code == 422
    done = record_decision(
        runner, invoice_id, "sam", Role.MANAGER, "approved", "Called the number on file; confirmed."
    )
    assert done.status == "paid" and payments_count(engine) == before + 1


def test_a_duplicate_invoice_cannot_be_approved_by_anyone(
    golden: tuple,
    engine: Engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    records, pdf_dir = golden
    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(records))
    invoice_id, status = process(
        runner, engine, pdf_dir / first(records, "duplicate_reformatted")["file"]
    )
    assert status == "exception"
    before = payments_count(engine)
    with pytest.raises(DecisionError) as refused:
        record_decision(runner, invoice_id, "sam", Role.MANAGER, "approved", "please")
    assert refused.value.status_code == 409
    assert payments_count(engine) == before
    assert record_decision(runner, invoice_id, "sam", Role.MANAGER, "rejected").status == "rejected"


# ---------------------------------------------------------------- failure routes


def test_extraction_failing_twice_goes_to_review_and_never_reaches_the_erp(
    golden: tuple,
    engine: Engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    records, pdf_dir = golden
    calls = []

    class Spy:
        def _hit(self, name: str) -> None:
            calls.append(name)
            raise AssertionError("the ERP must not be called for an invoice in review")

        def get_purchase_order(self, *a):  # type: ignore[no-untyped-def]
            self._hit("get_purchase_order")

        def get_received_quantities(self, *a):  # type: ignore[no-untyped-def]
            self._hit("get_received_quantities")

        def get_vendor(self, *a):  # type: ignore[no-untyped-def]
            self._hit("get_vendor")

        def post_payment(self, *a):  # type: ignore[no-untyped-def]
            self._hit("post_payment")

    runner = make_runner(
        engine, checkpointer, tmp_path, ScriptedLLM("not json", "still not json"), erp=Spy()
    )
    invoice_id, status = process(runner, engine, pdf_dir / records[0]["file"])
    assert status == "needs_review" and calls == []


def test_an_unreachable_erp_routes_to_erp_unavailable_and_guesses_nothing(
    golden: tuple,
    engine: Engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    records, pdf_dir = golden
    dead = MockErpAdapter(
        "http://127.0.0.1:9",
        backoff_seconds=0,
        attempts=2,  # nothing listens on port 9
    )
    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(records), erp=dead)
    invoice_id, status = process(runner, engine, pdf_dir / first(records, "clean")["file"])
    assert status == "erp_unavailable"
    assert exception_types(engine, invoice_id) == set()  # no exceptions were invented


def test_only_freight_and_price_exceptions_reach_the_contract_lookup(
    golden: tuple,
    engine: Engine,
    checkpointer,
    tmp_path: Path,  # type: ignore[no-untyped-def]
) -> None:
    records, pdf_dir = golden
    runner = make_runner(engine, checkpointer, tmp_path, GoldenLLM(records))
    short = first(records, "short_shipment")
    freight = first(records, "freight_surcharge")
    with Session(engine) as session:
        vendor_id = session.scalar(
            select(Vendor.id).where(Vendor.vendor_code == freight["vendor_code"])
        )
        load_contract(
            session,
            FakeEmbedder(),
            vendor_id,
            "t.md",
            [Clause("4.2 Freight", "Freight", "Freight and fuel surcharges are not allowed.")],
        )
        session.commit()
    short_id, _ = process(runner, engine, pdf_dir / short["file"])
    freight_id, _ = process(runner, engine, pdf_dir / freight["file"])
    with Session(engine) as session:
        assert session.get(Invoice, short_id).contract_findings is None  # type: ignore[union-attr]
        findings = session.get(Invoice, freight_id).contract_findings  # type: ignore[union-attr]
    assert findings and findings[0]["exception_type"] == "freight_charge"
    assert findings[0]["allowed"] == "unclear"  # the reader LLM here cannot answer: not guessed
