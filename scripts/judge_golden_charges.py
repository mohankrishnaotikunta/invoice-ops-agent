"""Judge the golden freight and price exceptions against vendor contracts, with the local model.

    uv run python scripts/judge_golden_charges.py            (needs Ollama, seeded DB, contracts)
    uv run python scripts/judge_golden_charges.py --record   (also saves test fixtures)

For each golden invoice, run the Phase 5 checks; for every freight or price exception, retrieve
the vendor's closest clauses and ask the model whether the charge is allowed. The citation is
verified in code, so the table shows what the model said, what survived verification, and the
clause the answer rests on.

`EXPECTED` is what the contracts in data/contracts/ say, written down before running the model:
it lets this script report how often the model's answer is right. It is not used to decide
anything, and the unit tests do not assert on it.
"""

import argparse
import json
import sys
from pathlib import Path

from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.check_data import evaluate_facts  # noqa: E402
from app.checks import CheckConfig  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.contracts import JUDGEABLE, describe_exception, find_clauses, get_embedder, judge_charge  # noqa: E402
from app.db import session_scope  # noqa: E402
from app.llm import RecordingClient, get_llm_client  # noqa: E402
from app.log import configure_logging  # noqa: E402
from app.models import Vendor  # noqa: E402
from scripts.run_golden_checks import GOLDEN_DIR, golden_facts  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "llm"

# Invoice -> (allowed, clause number) according to the vendor's contract.
EXPECTED = {
    "inv_036.pdf": ("no", "4.2"),  # V004: all delivery costs are included, never separate
    "inv_042.pdf": ("no", "4.2"),
    # V008: freight at cost up to $150 is allowed, fuel surcharges are not. The golden line reads
    # "Freight and fuel surcharge" ($101.49). This key first said "yes" (I read only the amount and
    # the cap); the model answered "no" and was right to, so the key was corrected after the
    # first run. BUILD_LOG records both scores.
    "inv_012.pdf": ("no", "4.2"),
    "inv_015.pdf": ("no", "3.2"),  # V001: prices on an accepted PO are fixed
    "inv_028.pdf": ("no", "3.2"),  # V007: at most 5% a year, never on an accepted PO; this is 9.6%
    "inv_002.pdf": ("unclear", "3.2"),  # V008: up to 10% (this is 9.2%) but only after notice
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--record", action="store_true", help="save replay fixtures for the tests")
    args = parser.parse_args()
    settings = get_settings()
    configure_logging("WARNING")
    if settings.llm_provider != "ollama":
        print("This script uses the free local model; set LLM_PROVIDER=ollama.")
        return 2
    config = CheckConfig.from_settings(settings)
    embedder = get_embedder()
    llm = get_llm_client(settings)
    responses = FIXTURES / "contracts_responses.json"
    if args.record:
        responses.unlink(missing_ok=True)
        llm = RecordingClient(llm, responses)

    cases, rows = [], []
    with session_scope() as session:
        vendor_ids = {v.vendor_code: v.id for v in session.scalars(select(Vendor))}
        for path in sorted(GOLDEN_DIR.glob("*.json")):
            golden = json.loads(path.read_text(encoding="utf-8"))
            facts = golden_facts(golden, vendor_ids)
            report = evaluate_facts(session, facts, config, only_seeded=True)
            for exception in report.exceptions:
                if exception.type not in JUDGEABLE:
                    continue
                query, charge = describe_exception(exception)
                clauses = find_clauses(session, embedder, facts.vendor_id, query)
                result = judge_charge(llm, charge, clauses)
                rows.append((golden["file"], golden["vendor_code"], exception, result))
                cases.append(
                    {
                        "invoice": golden["file"],
                        "vendor_code": golden["vendor_code"],
                        "exception_type": exception.type.value,
                        "charge": charge,
                        "clauses": [
                            {
                                "chunk_id": c.chunk_id,
                                "vendor_id": c.vendor_id,
                                "source": c.source,
                                "clause_ref": c.clause_ref,
                                "heading": c.heading,
                                "text": c.text,
                                "distance": c.distance,
                            }
                            for c in clauses
                        ],
                    }
                )

    verified = 0
    right = 0
    for file, vendor, exception, result in rows:
        want_allowed, want_clause = EXPECTED[file]
        verified += result.citation_verified
        number = (result.clause_ref or "").split(" ")[0]
        ok = result.allowed == want_allowed and number == want_clause
        right += ok
        print(f"{file} {vendor} {exception.type.value}")
        print(f"   retrieved : {[c.clause_ref for c in result.clauses]}")
        print(
            f"   model said: {result.model_allowed} citing {result.model_clause_ref!r}"
            f"   ->  {result.allowed}, cited {result.clause_ref!r}, "
            f"verified={result.citation_verified}"
        )
        print(f"   expected  : {want_allowed} citing {want_clause}   {'OK' if ok else 'DIFFERENT'}")
        print(f"   why       : {result.explanation}")
    print(
        f"\n{len(rows)} freight/price exceptions judged; {verified}/{len(rows)} have a verified "
        f"clause citation; {right}/{len(rows)} match what the contract says"
    )
    if args.record:
        (FIXTURES / "contracts_cases.json").write_text(
            json.dumps({"model": llm.model, "cases": cases}, indent=1) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print("fixtures saved to tests/fixtures/llm/contracts_*.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
