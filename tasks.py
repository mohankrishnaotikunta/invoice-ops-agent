"""Project task runner. Works on Windows, macOS and Linux (standard library only).

    uv run python tasks.py <command>

Commands: up, down, logs, test, lint, fmt, smoke, seed, download, contracts, retrieval, ui,
checks, judge, accuracy, run-all, replay, eval.
Extra arguments after `accuracy` or `eval` are passed to the script, e.g. `accuracy --limit 5`.
Each command prints what it runs, and exits with the failing step's exit code.
"""

import argparse
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

Step = list[str]
ROOT = Path(__file__).resolve().parent
EXTRA: list[str] = []  # arguments after the command, for tasks that pass them on


def run(*steps: Step) -> int:
    """Run steps in order. Stop at the first failure and return its exit code."""
    for step in steps:
        print("$ " + " ".join(step), flush=True)
        code = subprocess.call(step)
        if code != 0:
            return code
    return 0


def not_yet(phase: str) -> Callable[[], int]:
    def task() -> int:
        print(f"Not implemented yet ({phase}).", file=sys.stderr)
        return 1

    return task


LINT: list[Step] = [
    ["uv", "run", "ruff", "check", "."],
    ["uv", "run", "ruff", "format", "--check", "."],
]


def accuracy() -> int:
    """Run the accuracy script inside the API image, which has Tesseract installed, so OCR works
    the same on every machine. Code and data are mounted, so no rebuild is needed after edits.
    The container reaches Ollama on the host (OLLAMA_HOST in docker-compose.yml)."""
    mounts = []
    for folder in ("app", "scripts", "data"):
        mounts += ["-v", f"{ROOT / folder}:/app/{folder}"]
    return run(
        ["docker", "compose", "build", "api"],
        ["docker", "compose", "run", "--rm", "--no-deps", "-T", *mounts, "api"]
        + ["uv", "run", "--no-sync", "python", "scripts/extraction_accuracy.py", *EXTRA],
    )


def eval_task() -> int:
    """Reseed, run the mock ERP with 30% injected failures, run the eval, then restore the ERP.
    Extra arguments go to evals/run_eval.py, e.g. `eval --provider anthropic --approved-cost`."""
    rate = "0.3"
    for i, arg in enumerate(EXTRA):
        if arg == "--erp-failure-rate" and i + 1 < len(EXTRA):
            rate = EXTRA[i + 1]
    seed_code = TASKS["seed"][1]()
    if seed_code != 0:
        return seed_code
    contracts_code = TASKS["contracts"][1]()  # seed empties the contract clauses; load them again
    if contracts_code != 0:
        return contracts_code
    up = ["docker", "compose", "up", "-d", "--wait", "--force-recreate", "mock_erp"]
    print(f"$ ERP_FAILURE_RATE={rate} " + " ".join(up), flush=True)
    code = subprocess.call(up, env={**os.environ, "ERP_FAILURE_RATE": rate})
    if code == 0:
        code = run(["uv", "run", "python", "evals/run_eval.py", *EXTRA])
    print("$ restoring the mock ERP to 0% failures", flush=True)
    subprocess.call(up, env={**os.environ, "ERP_FAILURE_RATE": "0.0"})
    return code


TASKS: dict[str, tuple[str, Callable[[], int]]] = {
    "up": (
        "start Postgres + API (Docker Compose), wait until healthy",
        lambda: run(["docker", "compose", "up", "-d", "--build", "--wait"]),
    ),
    "down": ("stop containers", lambda: run(["docker", "compose", "down"])),
    "logs": ("follow container logs", lambda: run(["docker", "compose", "logs", "-f"])),
    "lint": ("ruff check + format check", lambda: run(*LINT)),
    "fmt": (
        "auto-fix lint and format",
        lambda: run(
            ["uv", "run", "ruff", "format", "."],
            ["uv", "run", "ruff", "check", "--fix", "."],
        ),
    ),
    "test": ("ruff + pytest", lambda: run(*LINT, ["uv", "run", "pytest"])),
    "smoke": (
        "ask the configured LLM for one JSON object",
        lambda: run(["uv", "run", "python", "scripts/smoke_llm.py"]),
    ),
    "seed": (
        "migrate + seed DB (resets demo data), generate invoices + golden keys",
        lambda: run(
            ["uv", "run", "alembic", "upgrade", "head"],
            ["uv", "run", "python", "data/seed.py"],
            ["uv", "run", "python", "data/generate_invoices.py"],
            ["uv", "run", "python", "data/seed_lowcountry.py"],
        ),
    ),
    "download": (
        "fetch dataset samples into data/raw/, then make degraded copies",
        lambda: run(
            ["uv", "run", "python", "data/download.py"],
            ["uv", "run", "python", "data/degrade.py"],
        ),
    ),
    "contracts": (
        "load vendor contracts + embeddings into the database (after seed and download)",
        lambda: run(["uv", "run", "python", "data/load_contracts.py"]),
    ),
    "retrieval": (
        "contract clause retrieval: top-3 hit rate on evals/contract_questions.json",
        lambda: run(["uv", "run", "python", "evals/contract_retrieval.py"]),
    ),
    "checks": (
        "run the deterministic checks on the golden set and compare with its answer keys",
        lambda: run(["uv", "run", "python", "scripts/run_golden_checks.py"]),
    ),
    "judge": (
        "judge golden freight/price exceptions against contracts with the local model",
        lambda: run(["uv", "run", "python", "scripts/judge_golden_charges.py"]),
    ),
    "accuracy": ("extraction accuracy per data source (OCR in Docker)", accuracy),
    "run-all": (
        "process every invoice in data/invoices/ through the workflow (needs Ollama + mock ERP)",
        lambda: run(["uv", "run", "python", "scripts/run_all.py"]),
    ),
    "ui": (
        "run the Streamlit review UI locally on :8501 (the API must be up)",
        lambda: run(["uv", "run", "streamlit", "run", "ui/app.py"]),
    ),
    "replay": (
        "replayed extraction eval (CI's accuracy floor; no model, free)",
        lambda: run(["uv", "run", "python", "evals/replay_eval.py"]),
    ),
    "eval": ("reseed, run the eval harness with ERP failures, write evals/report.md", eval_task),
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="InvoiceOps tasks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {name:<9} {help_}" for name, (help_, _) in TASKS.items()),
    )
    parser.add_argument("command", choices=list(TASKS), metavar="command")
    args, extra = parser.parse_known_args()
    if extra and args.command not in ("accuracy", "eval"):
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    EXTRA.extend(extra)
    _, task = TASKS[args.command]
    return task()


if __name__ == "__main__":
    sys.exit(main())
