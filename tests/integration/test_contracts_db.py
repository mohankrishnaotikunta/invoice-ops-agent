"""Contract storage and retrieval against a real Postgres with pgvector.

The embedder is a deterministic fake (words hashed into 384 slots), so retrieval order is known and
needs no model download. A final test uses the real all-MiniLM-L6-v2 model on our own contracts."""

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from app.checks import InvoiceException
from app.contracts import (
    Clause,
    chunk_markdown,
    find_clauses,
    judge_exception,
    load_contract,
)
from app.db import session_scope
from app.models import ContractChunk, ExceptionType, Severity, Vendor
from data.seed import seed
from evals.contract_retrieval import Outcome, rate, run_eval
from tests.fakes import FakeEmbedder, ScriptedLLM

ROOT = Path(__file__).resolve().parents[2]
EMBEDDER = FakeEmbedder()

FREIGHT = Clause(
    "4.2 Freight", "Freight", "All delivery freight costs are included in unit prices."
)
PRICES = Clause("3.2 Prices", "Prices", "Prices are fixed on an accepted purchase order.")
LATE = Clause("5.2 Late fee", "Late fee", "Overdue invoices accrue interest every month.")
TERM = Clause("7.1 Term", "Term", "Either party may terminate on ninety days written notice.")


@pytest.fixture
def seeded(engine: Engine) -> Engine:
    with session_scope(engine) as session:
        seed(session)
    return engine


@pytest.fixture
def db(seeded: Engine) -> Iterator[Session]:
    with Session(seeded) as session:
        yield session


def vendor_id(db: Session, code: str) -> int:
    return db.scalars(select(Vendor.id).where(Vendor.vendor_code == code)).one()


def load(db: Session, code: str, clauses: list[Clause], source: str | None = None) -> int:
    return load_contract(db, EMBEDDER, vendor_id(db, code), source or f"test/{code}.md", clauses)


# ---------------------------------------------------------------- storing


def test_a_contract_is_stored_as_embedded_chunks_for_its_vendor(db: Session) -> None:
    assert load(db, "V004", [FREIGHT, PRICES, LATE]) == 3
    rows = db.scalars(select(ContractChunk).order_by(ContractChunk.id)).all()
    assert [r.clause_ref for r in rows] == ["4.2 Freight", "3.2 Prices", "5.2 Late fee"]
    assert {r.vendor_id for r in rows} == {vendor_id(db, "V004")}
    assert all(len(r.embedding) == 384 for r in rows)
    assert rows[0].heading == "Freight" and "freight costs" in rows[0].text


def test_loading_a_contract_again_replaces_it(db: Session) -> None:
    load(db, "V004", [FREIGHT, PRICES, LATE])
    load(db, "V004", [FREIGHT, PRICES])
    assert db.scalar(select(func.count()).select_from(ContractChunk)) == 2


def test_loading_one_contract_leaves_other_contracts_alone(db: Session) -> None:
    load(db, "V004", [FREIGHT])
    load(db, "V008", [PRICES, LATE])
    load(db, "V004", [TERM])
    sources = db.scalars(select(ContractChunk.source).order_by(ContractChunk.id)).all()
    assert sorted(sources) == ["test/V004.md", "test/V008.md", "test/V008.md"]


# ---------------------------------------------------------------- retrieving


def test_the_nearest_clause_comes_first(db: Session) -> None:
    load(db, "V004", [FREIGHT, PRICES, LATE, TERM])
    found = find_clauses(db, EMBEDDER, vendor_id(db, "V004"), "are freight costs included?", k=3)
    assert found[0].clause_ref == "4.2 Freight"
    assert [c.distance for c in found] == sorted(c.distance for c in found)
    assert 0 <= found[0].distance < found[1].distance


def test_k_limits_the_number_of_clauses(db: Session) -> None:
    load(db, "V004", [FREIGHT, PRICES, LATE, TERM])
    assert len(find_clauses(db, EMBEDDER, vendor_id(db, "V004"), "prices", k=2)) == 2
    assert len(find_clauses(db, EMBEDDER, vendor_id(db, "V004"), "prices", k=10)) == 4


def test_only_the_requested_vendors_contract_is_searched(db: Session) -> None:
    """Vendor V008 has a clause that matches the question far better, but a V004 invoice must
    never be judged against it."""
    load(db, "V004", [PRICES, LATE])
    load(db, "V008", [Clause("4.2 Freight", "Freight", "Freight costs are included in prices.")])
    found = find_clauses(db, EMBEDDER, vendor_id(db, "V004"), "are freight costs included?", k=5)
    assert {c.vendor_id for c in found} == {vendor_id(db, "V004")}
    assert "4.2 Freight" not in {c.clause_ref for c in found}


def test_a_vendor_with_no_contract_gets_no_clauses(db: Session) -> None:
    load(db, "V004", [FREIGHT])
    assert find_clauses(db, EMBEDDER, vendor_id(db, "V001"), "freight") == []


def test_a_long_clause_split_in_parts_is_returned_once(db: Session) -> None:
    parts = [Clause("6.6 Long", "Long", f"freight part {i} freight freight") for i in range(4)]
    load(db, "V004", [*parts, PRICES, LATE, TERM])
    found = find_clauses(db, EMBEDDER, vendor_id(db, "V004"), "freight", k=3)
    refs = [c.clause_ref for c in found]
    assert refs.count("6.6 Long") == 1 and len(set(refs)) == len(refs) == 3


def test_the_vendor_filter_uses_ids_not_codes_so_a_reseed_cannot_leak(db: Session) -> None:
    load(db, "V004", [FREIGHT])
    other = find_clauses(db, EMBEDDER, vendor_id(db, "V004") + 1, "freight")
    assert other == []


# ---------------------------------------------------------------- freight / price exceptions


def freight_exception() -> InvoiceException:
    return InvoiceException(
        ExceptionType.FREIGHT_CHARGE,
        Severity.WARNING,
        "x",
        {
            "description": "Freight and fuel surcharge",
            "sku": None,
            "quantity": 1,
            "unit_price": "88.82",
            "amount": "88.82",
            "po_number": "PO-2026-0020",
        },
    )


def test_a_freight_exception_is_judged_against_the_vendors_own_clauses(db: Session) -> None:
    load(db, "V004", [FREIGHT, PRICES, LATE, TERM])
    llm = ScriptedLLM(
        {"allowed": "no", "clause_ref": "4.2 Freight", "explanation": "Freight is included."}
    )
    result = judge_exception(db, llm, EMBEDDER, vendor_id(db, "V004"), freight_exception())
    assert (result.allowed, result.clause_ref, result.citation_verified) == (
        "no",
        "4.2 Freight",
        True,
    )
    assert "All delivery freight costs are included" in llm.prompts[0]  # retrieved clause was shown
    assert "$88.82" in llm.prompts[0]


def test_a_citation_of_a_clause_that_was_not_retrieved_is_downgraded_end_to_end(
    db: Session,
) -> None:
    """With k=1 only the freight clause is shown; the model cites the late-fee clause it was not
    shown, so the answer is unclear."""
    load(db, "V004", [FREIGHT, PRICES, LATE, TERM])
    llm = ScriptedLLM({"allowed": "yes", "clause_ref": "5.2 Late fee", "explanation": "Allowed."})
    result = judge_exception(db, llm, EMBEDDER, vendor_id(db, "V004"), freight_exception(), k=1)
    assert result.allowed == "unclear" and result.downgraded and not result.citation_verified


def test_a_vendor_with_no_contract_is_unclear_and_the_model_is_not_asked(db: Session) -> None:
    llm = ScriptedLLM()
    result = judge_exception(db, llm, EMBEDDER, vendor_id(db, "V001"), freight_exception())
    assert result.allowed == "unclear" and llm.prompts == []


# ---------------------------------------------------------------- the retrieval eval


def test_the_hit_rate_counts_a_clause_found_anywhere_in_the_top_k() -> None:
    hit = Outcome("V1", "own", "q", "4.2", ["3.2 Prices", "4.2 Freight", "5.2 Late"])
    miss = Outcome("V1", "own", "q", "4.2", ["3.2 Prices", "5.2 Late", "7.1 Term"])
    assert (hit.hit, hit.rank, miss.hit, miss.rank) == (True, 2, False, None)
    assert rate([hit, miss]) == "1/2 = 50%" and rate([]) == "-"


def test_the_eval_asks_each_question_of_its_own_vendor(db: Session) -> None:
    load(db, "V004", [FREIGHT, PRICES, LATE, TERM])
    load(db, "V008", [PRICES, LATE, TERM])
    questions = [
        {
            "vendor_code": "V004",
            "kind": "own",
            "question": "freight costs included",
            "expected_clause": "4.2",
        },
        {
            "vendor_code": "V008",
            "kind": "own",
            "question": "freight costs included",
            "expected_clause": "4.2",
        },
    ]
    outcomes = run_eval(db, EMBEDDER, questions, k=1)
    assert [o.hit for o in outcomes] == [True, False]  # V008 has no 4.2 to find


def test_every_question_in_the_eval_file_names_a_real_vendor_and_clause() -> None:
    """Catches a typo in contract_questions.json: each expected clause must exist in that vendor's
    contract (our own, which we can read; the CUAD ones are checked by running the eval)."""
    questions = json.loads((ROOT / "evals" / "contract_questions.json").read_text("utf-8"))
    own = [q for q in questions["questions"] if q["kind"] == "own"]
    assert len(questions["questions"]) == 20 and len(own) == 14
    for q in own:
        clauses = chunk_markdown(
            (ROOT / "data" / "contracts" / f"{q['vendor_code']}.md").read_text("utf-8")
        )
        assert q["expected_clause"] in {c.clause_ref.split(" ")[0] for c in clauses}, q


# ---------------------------------------------------------------- the real model


@pytest.fixture(scope="module")
def real_embedder():  # type: ignore[no-untyped-def]
    """The real all-MiniLM-L6-v2. Skipped when the model can't be loaded (no network, no package)
    unless REQUIRE_EMBEDDINGS=1, which CI sets so a missing model fails instead of skipping."""
    try:
        from app.config import Settings
        from app.contracts import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(Settings(_env_file=None).embedding_model)
    except Exception as exc:  # noqa: BLE001 - any load failure means "model unavailable"
        if os.environ.get("REQUIRE_EMBEDDINGS") == "1":
            pytest.fail(f"embedding model unavailable: {exc}")
        pytest.skip(f"embedding model unavailable ({exc.__class__.__name__})")


@pytest.mark.filterwarnings("ignore")  # torch and transformers emit their own deprecation warnings
def test_the_real_model_finds_the_right_clause_in_our_own_contracts(
    db: Session,
    real_embedder,  # type: ignore[no-untyped-def]
) -> None:
    for code in ("V004", "V008"):
        text = (ROOT / "data" / "contracts" / f"{code}.md").read_text("utf-8")
        load_contract(
            db, real_embedder, vendor_id(db, code), f"contracts/{code}.md", chunk_markdown(text)
        )
    asked = [
        ("V004", "Can the vendor add a separate delivery charge to the invoice?", "4.2"),
        ("V008", "What is the most the vendor may charge for freight on one shipment?", "4.2"),
        ("V008", "How many days do we have to pay an invoice?", "5.1"),
        ("V004", "Is there any penalty for paying an invoice late?", "5.2"),
    ]
    for code, question, expected in asked:
        found = find_clauses(db, real_embedder, vendor_id(db, code), question, k=3)
        assert expected in {c.clause_ref.split(" ")[0] for c in found}, (question, found)
