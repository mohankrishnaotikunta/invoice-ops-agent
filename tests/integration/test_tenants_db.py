"""Second client (Lowcountry, CSV ERP) through the same workflow, and tenant isolation."""

from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.check_data import load_prior_invoices
from app.db import make_session_factory, session_scope
from app.erp_csv import CsvErpAdapter
from app.invoices import DuplicateFileError, match_vendor, receive_file
from app.main import app, get_runner, get_session
from app.models import Invoice, InvoiceStatus, Payment, Role, Vendor
from app.service import DecisionError, Runner, record_decision
from app.tenants import load_tenant
from app.workflow import Deps
from data.seed import seed
from data.seed_lowcountry import generate_files, seed_vendors, write_erp_exports
from tests.fakes import FakeEmbedder, GoldenLLM
from tests.integration.test_workflow import checkpointer  # noqa: F401  (fixture)

TENANT = load_tenant("lowcountry")


@pytest.fixture
def lowcountry(
    engine: Engine,
    checkpointer,  # type: ignore[no-untyped-def]  # noqa: F811
    tmp_path: Path,
) -> tuple[Runner, list[dict], Path]:
    with session_scope(engine) as session:
        seed(session)
        seed_vendors(session)
    records = generate_files(tmp_path / "invoices", tmp_path / "golden")
    write_erp_exports(tmp_path / "erp")
    factory = make_session_factory(engine)
    with factory() as session:
        vendor_ids = {
            v.vendor_code: v.id
            for v in session.scalars(select(Vendor).where(Vendor.tenant_id == "lowcountry"))
        }
    erp_config = TENANT.erp.model_copy(update={"directory": str(tmp_path / "erp")})  # type: ignore[union-attr]
    deps = Deps(
        session_factory=factory,
        llm=GoldenLLM(records),
        erp=CsvErpAdapter(erp_config, tmp_path, vendor_ids),  # type: ignore[arg-type]
        config=TENANT.check_config(),
        policy=TENANT.policy(),
        upload_dir=tmp_path / "uploads",
        embedder_factory=FakeEmbedder,
        tenant_id="lowcountry",
        enabled_checks=frozenset(TENANT.checks.enabled),
    )
    return Runner.create(deps, checkpointer), records, tmp_path


def run_one(runner: Runner, engine: Engine, tmp: Path, name: str) -> tuple[int, str]:
    pdf = tmp / "invoices" / f"{name}.pdf"
    with Session(engine) as session:
        invoice_id = receive_file(
            session, pdf.name, pdf.read_bytes(), runner.deps.upload_dir, "lowcountry"
        ).id
    return invoice_id, runner.process(invoice_id)


def test_every_lowcountry_invoice_is_routed_correctly(lowcountry: tuple, engine: Engine) -> None:
    runner, records, tmp = lowcountry
    wrong = []
    for record in records:
        invoice_id, status = run_one(runner, engine, tmp, record["file"].removesuffix(".pdf"))
        with Session(engine) as session:
            invoice = session.get(Invoice, invoice_id)
            found = sorted(e.type for e in invoice.exceptions)  # type: ignore[union-attr]
        want = "awaiting_approval" if record["expected_outcome"] == "auto_approve" else "exception"
        if status != want or found != sorted(record["expected_exception_types"]):
            wrong.append((record["file"], status, found))
    assert wrong == []
    assert len(records) == 9


def test_lowcountry_needs_two_approvers_above_5000_and_pays_once(
    lowcountry: tuple, engine: Engine
) -> None:
    runner, _, tmp = lowcountry
    invoice_id, status = run_one(runner, engine, tmp, "lc_002")  # total 6,517.50
    assert status == "awaiting_approval"
    first = record_decision(runner, invoice_id, "pat", Role.CLERK, "approved")
    assert (first.status, first.approvals, first.approvals_needed) == ("awaiting_approval", 1, 2)
    same_again = record_decision(runner, invoice_id, "pat", Role.CLERK, "approved")
    assert same_again.status == "awaiting_approval"  # the same person twice is still one approver
    second = record_decision(runner, invoice_id, "lee", Role.CLERK, "approved")
    assert second.status == "paid"
    ledger = (tmp / "erp" / "payments_out.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(ledger) == 2 and ledger[1].startswith(f"invoice-{invoice_id},")  # header + one row
    with Session(engine) as session:
        payment = session.scalar(select(Payment).where(Payment.invoice_id == invoice_id))
        assert payment is not None and payment.tenant_id == "lowcountry"
        assert payment.amount == Decimal("6517.50")


def test_a_small_lowcountry_invoice_needs_one_approver(lowcountry: tuple, engine: Engine) -> None:
    runner, _, tmp = lowcountry
    invoice_id, _ = run_one(runner, engine, tmp, "lc_001")  # total 3,000.00
    assert record_decision(runner, invoice_id, "pat", Role.CLERK, "approved").status == "paid"


def test_the_largest_invoice_needs_a_manager_and_two_approvers(
    lowcountry: tuple, engine: Engine
) -> None:
    runner, _, tmp = lowcountry
    invoice_id, _ = run_one(runner, engine, tmp, "lc_004")  # 11,840.00
    with pytest.raises(DecisionError) as clerk:
        record_decision(runner, invoice_id, "pat", Role.CLERK, "approved")
    assert clerk.value.status_code == 403
    assert record_decision(runner, invoice_id, "sam", Role.MANAGER, "approved").status != "paid"
    assert record_decision(runner, invoice_id, "kim", Role.MANAGER, "approved").status == "paid"


def test_the_client_specific_price_tolerance_applies(lowcountry: tuple, engine: Engine) -> None:
    """lc_005 is 8% over the PO: an exception at Lowcountry's 3% tolerance."""
    runner, _, tmp = lowcountry
    _, status = run_one(runner, engine, tmp, "lc_005")
    assert status == "exception"
    assert runner.deps.config.price_tolerance_pct == Decimal("3")


def test_a_lowcountry_runner_cannot_see_or_decide_a_piedmont_invoice(
    lowcountry: tuple, engine: Engine
) -> None:
    runner, _, _ = lowcountry
    with Session(engine) as session:
        other = Invoice(
            tenant_id="piedmont", status=InvoiceStatus.AWAITING_APPROVAL, total=Decimal("10")
        )
        session.add(other)
        session.commit()
        other_id = other.id
    with pytest.raises(DecisionError) as refused:
        record_decision(runner, other_id, "pat", Role.CLERK, "approved")
    assert refused.value.status_code == 404
    with pytest.raises(LookupError):
        runner.process(other_id)


# ---------------------------------------------------------------- isolation


@pytest.fixture
def seeded(engine: Engine) -> Engine:
    with session_scope(engine) as session:
        seed(session)
        seed_vendors(session)
    return engine


def test_the_same_file_can_be_received_by_two_clients_but_not_twice_by_one(seeded: Engine) -> None:
    with Session(seeded) as session:
        a = receive_file(session, "x.pdf", b"%PDF-same bytes", None, "piedmont")
        b = receive_file(session, "x.pdf", b"%PDF-same bytes", None, "lowcountry")
        assert a.id != b.id and (a.tenant_id, b.tenant_id) == ("piedmont", "lowcountry")
        with pytest.raises(DuplicateFileError):
            receive_file(session, "x.pdf", b"%PDF-same bytes", None, "lowcountry")


def test_vendor_matching_never_crosses_clients(seeded: Engine) -> None:
    with Session(seeded) as session:
        piedmont_name = session.scalar(select(Vendor.name).where(Vendor.tenant_id == "piedmont"))
        assert match_vendor(session, piedmont_name, "piedmont") is not None
        assert match_vendor(session, piedmont_name, "lowcountry") is None
        assert match_vendor(session, "Carolina Dental Depot", "piedmont") is None
        assert match_vendor(session, "Carolina Dental Depot", "lowcountry") is not None


def test_the_duplicate_history_of_one_client_is_invisible_to_another(seeded: Engine) -> None:
    with Session(seeded) as session:
        vendor_id = session.scalar(select(Vendor.id).where(Vendor.tenant_id == "lowcountry"))
        session.add(
            Invoice(
                tenant_id="lowcountry",
                status=InvoiceStatus.EXTRACTED,
                vendor_id=vendor_id,
                invoice_number_normalized="1",
                total=Decimal("5"),
            )
        )
        session.commit()
        assert len(load_prior_invoices(session, vendor_id, None, tenant_id="lowcountry")) == 1
        assert load_prior_invoices(session, vendor_id, None, tenant_id="piedmont") == []


@pytest.fixture
def api(seeded: Engine) -> Iterator[tuple[TestClient, Engine]]:
    def session_override() -> Iterator[Session]:
        with Session(seeded) as session:
            yield session

    app.dependency_overrides[get_session] = session_override
    app.dependency_overrides[get_runner] = lambda: None
    try:
        with TestClient(app) as client:
            yield client, seeded
    finally:
        app.dependency_overrides.clear()


def test_the_api_filters_every_read_by_tenant(api: tuple[TestClient, Engine]) -> None:
    client, engine = api
    with Session(engine) as session:
        mine = Invoice(tenant_id="lowcountry", status=InvoiceStatus.EXCEPTION, total=Decimal("1"))
        theirs = Invoice(tenant_id="piedmont", status=InvoiceStatus.EXCEPTION, total=Decimal("2"))
        session.add_all([mine, theirs])
        session.commit()
        mine_id, theirs_id = mine.id, theirs.id
    lc = {"X-Tenant": "lowcountry"}
    assert client.get(f"/invoices/{mine_id}", headers=lc).status_code == 200
    assert client.get(f"/invoices/{theirs_id}", headers=lc).status_code == 404
    assert client.get(f"/invoices/{mine_id}").status_code == 404  # default tenant is piedmont
    assert [i["id"] for i in client.get("/invoices", headers=lc).json()] == [mine_id]
    assert theirs_id in [i["id"] for i in client.get("/invoices").json()]
    assert client.get("/invoices", headers={"X-Tenant": "nobody"}).status_code == 400
    assert client.get("/invoices", headers={"X-Tenant": "../x"}).status_code == 400


def test_adding_a_client_needs_no_change_to_the_workflow_code() -> None:
    """The onboarding claim, checked: nothing under app/ names Lowcountry."""
    root = Path(__file__).resolve().parents[2] / "app"
    offenders = [
        p.name for p in root.glob("*.py") if "lowcountry" in p.read_text(encoding="utf-8").lower()
    ]
    assert offenders == [], offenders
