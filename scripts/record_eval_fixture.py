"""Cut the CI replay fixture out of an LLM response cache.

    uv run python scripts/record_eval_fixture.py [--cache data/cache/llm_qwen2.5_7b.json]

Runs the real extraction on the 60 synthetic invoices, answering every request from the cache,
and writes only the answers it used to tests/fixtures/llm/synthetic_extraction.json. CI replays
that file (evals/replay_eval.py), so it needs no model and no API key.

Re-run it after changing the extraction prompt or the schema (record the new answers first with
`tasks.py accuracy`, which fills the cache). Needs data/invoices/ (`tasks.py seed`).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.extract import extract_document  # noqa: E402
from app.llm import RawCompletion, ReplayClient, response_key  # noqa: E402
from app.ocr import read_document  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "llm" / "synthetic_extraction.json"


class CapturingReplay(ReplayClient):
    """Replays from the full cache and remembers which entries were used."""

    def __init__(self, path: Path, model: str) -> None:
        super().__init__(path, model)
        self.used: dict[str, dict] = {}

    def _call(self, prompt, schema, system, images=()):  # type: ignore[no-untyped-def]
        key = response_key(self.model, system, prompt, schema, images)
        completion: RawCompletion = super()._call(prompt, schema, system, images)
        entry = self.recorded[key]
        self.used[key] = {k: entry[k] for k in ("text", "input_tokens", "output_tokens")}
        return completion


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "data" / "cache" / "llm_qwen2.5_7b.json"
    )
    parser.add_argument("--model", default="qwen2.5:7b")
    args = parser.parse_args()
    llm = CapturingReplay(args.cache, args.model)
    pdfs = sorted((ROOT / "data" / "invoices").glob("inv_*.pdf"))
    if not pdfs:
        print("No invoices: run `uv run python tasks.py seed` first.")
        return 2
    for pdf in pdfs:
        extract_document(read_document(pdf.read_bytes()), llm, None, settings.ocr_min_confidence)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(
        json.dumps(llm.used, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{len(llm.used)} responses for {len(pdfs)} invoices -> {FIXTURE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
