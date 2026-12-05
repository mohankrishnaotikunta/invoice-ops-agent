"""Load vendor contracts into `contract_chunks`, with embeddings.

    uv run python data/load_contracts.py        (or: uv run python tasks.py contracts)

Needs the seeded database (tasks.py seed) and, for the five real agreements, the CUAD download
(tasks.py download). The first run downloads the embedding model (about 90 MB).

    V001 V002 V004 V007 V008   our own short contracts, data/contracts/<vendor_code>.md
    V003 V005 V006 V009 V010   a real CUAD supply or transportation agreement each (data/raw/cuad)

The CUAD agreements are real SEC filings between other companies. Assigning them to our synthetic
vendors gives the retrieval something realistic and messy to search. Loading again replaces a
contract's chunks, so it is safe to re-run.
"""

import sys
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.contracts import (  # noqa: E402
    Clause,
    Embedder,
    chunk_markdown,
    chunk_numbered_sections,
    get_embedder,
    load_contract,
)
from app.db import session_scope  # noqa: E402
from app.models import Vendor  # noqa: E402
from data.download import CUAD_FILES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS_DIR = ROOT / "data" / "contracts"
CUAD_DIR = ROOT / "data" / "raw" / "cuad"

# Which real agreement belongs to which vendor (matched loosely by product area):
CUAD_VENDORS = {
    "V003": CUAD_FILES[0],  # Tidewater Diagnostics      <- INTERSECT ENT supply agreement
    "V005": CUAD_FILES[1],  # Sandhills Sterile Packaging <- Apollo Endosurgery supply agreement
    "V006": CUAD_FILES[2],  # Yadkin Valley Clinical      <- Dynamex transportation services
    "V009": CUAD_FILES[3],  # Uwharrie Wound Care         <- MediWound supply agreement
    "V010": CUAD_FILES[4],  # Crystal Coast Infusion      <- Vapotherm supply agreement
}


def contract_sources() -> list[tuple[str, str, list[Clause]]]:
    """(vendor_code, source name, clauses) for every contract file that is available."""
    found = []
    for path in sorted(CONTRACTS_DIR.glob("V*.md")):
        found.append((path.stem, f"contracts/{path.name}", chunk_markdown(_read(path))))
    for code, name in CUAD_VENDORS.items():
        path = CUAD_DIR / name
        if path.exists():
            found.append((code, f"cuad/{name}", chunk_numbered_sections(_read(path))))
    return found


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def load_all(session: Session, embedder: Embedder) -> list[tuple[str, str, int]]:
    vendor_ids = {v.vendor_code: v.id for v in session.scalars(select(Vendor))}
    loaded = []
    for code, source, clauses in contract_sources():
        if code not in vendor_ids:
            raise SystemExit(f"vendor {code} is not in the database; run tasks.py seed first")
        loaded.append(
            (code, source, load_contract(session, embedder, vendor_ids[code], source, clauses))
        )
    return loaded


def main() -> int:
    if not CUAD_DIR.exists():
        print("note: data/raw/cuad is missing, so only our own contracts load (tasks.py download)")
    embedder = get_embedder()
    with session_scope() as session:
        for code, source, count in load_all(session, embedder):
            print(f"{code}  {count:>4} clauses  {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
