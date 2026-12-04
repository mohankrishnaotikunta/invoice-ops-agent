"""Record real LLM responses for the extraction tests (tests/fixtures/llm/extraction.json).

    uv run python scripts/record_fixtures.py     (needs Ollama running; free)

Re-run after changing the extraction prompt: the replay tests fail until the fixtures match.
The fixture also stores each invoice's PDF text, so tests don't need the generated PDFs.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.extract import extract_invoice, read_pdf_text  # noqa: E402
from app.llm import RecordingClient, get_llm_client  # noqa: E402
from app.log import configure_logging  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "llm"
# One clean invoice per layout, the wrong-math case, and one prompt injection.
FILES = ["inv_001.pdf", "inv_004.pdf", "inv_006.pdf", "inv_058.pdf", "inv_048.pdf"]


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    if settings.llm_provider != "ollama":
        print("Fixtures are recorded with the free local model; set LLM_PROVIDER=ollama.")
        return 2
    responses = FIXTURES / "extraction_responses.json"
    responses.unlink(missing_ok=True)
    llm = RecordingClient(get_llm_client(settings), responses)
    documents = {}
    for name in FILES:
        text = read_pdf_text((ROOT / "data" / "invoices" / name).read_bytes())
        result = extract_invoice(text, llm)
        documents[name] = {"text": text, "status": result.status, "attempts": result.attempts}
        print(f"{name}: {result.status} after {result.attempts} attempt(s)")
    (FIXTURES / "extraction_documents.json").write_text(
        json.dumps({"model": llm.model, "documents": documents}, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
