"""Top-3 retrieval hit rate for contract clause search.

    uv run python evals/contract_retrieval.py        (or: uv run python tasks.py retrieval)

Needs the contracts loaded (tasks.py contracts). Asks each question in contract_questions.json
of its vendor's contract and checks whether the clause we know holds the answer is among the 3
retrieved. Prints the hit rate overall and for our own short contracts vs the real CUAD
agreements, which are longer and messier, then lists every miss with what was retrieved instead.
Retrieval only: no LLM is called, so this is free and deterministic.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.contracts import Embedder, find_clauses, get_embedder  # noqa: E402
from app.db import session_scope  # noqa: E402
from app.models import Vendor  # noqa: E402

QUESTIONS = Path(__file__).resolve().parent / "contract_questions.json"


@dataclass(frozen=True)
class Outcome:
    vendor_code: str
    kind: str
    question: str
    expected: str
    retrieved: list[str]  # clause_refs, nearest first

    @property
    def hit(self) -> bool:
        return self.expected in {ref.split(" ")[0] for ref in self.retrieved}

    @property
    def rank(self) -> int | None:
        """1 for the nearest clause, None on a miss."""
        for i, ref in enumerate(self.retrieved, start=1):
            if ref.split(" ")[0] == self.expected:
                return i
        return None


def run_eval(
    session: Session, embedder: Embedder, questions: list[dict[str, str]], k: int = 3
) -> list[Outcome]:
    vendor_ids = {v.vendor_code: v.id for v in session.scalars(select(Vendor))}
    return [
        Outcome(
            q["vendor_code"],
            q["kind"],
            q["question"],
            q["expected_clause"],
            [
                c.clause_ref
                for c in find_clauses(
                    session, embedder, vendor_ids[q["vendor_code"]], q["question"], k
                )
            ],
        )
        for q in questions
    ]


def rate(outcomes: list[Outcome]) -> str:
    hits = sum(o.hit for o in outcomes)
    return f"{hits}/{len(outcomes)} = {100 * hits / len(outcomes):.0f}%" if outcomes else "-"


def main() -> int:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    with session_scope() as session:
        outcomes = run_eval(session, get_embedder(), questions)
    print("Contract clause retrieval, top-3 hit rate")
    print(f"  all questions            {rate(outcomes)}")
    for kind, label in (("own", "our short contracts"), ("cuad", "real CUAD agreements")):
        print(f"  {label:<24} {rate([o for o in outcomes if o.kind == kind])}")
    first = [o for o in outcomes if o.rank == 1]
    print(f"  expected clause ranked 1st  {len(first)}/{len(outcomes)}")
    for o in outcomes:
        if not o.hit:
            print(f"\n  MISS {o.vendor_code} ({o.kind}): {o.question}")
            print(f"       expected {o.expected}; retrieved {o.retrieved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
