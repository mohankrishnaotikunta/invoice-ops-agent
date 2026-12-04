"""Project task runner. Works on Windows, macOS and Linux (standard library only).

    uv run python tasks.py <command>

Commands: up, down, logs, test, lint, fmt, smoke, seed, download, run-all, eval.
Each command prints what it runs, and exits with the failing step's exit code.
"""

import argparse
import subprocess
import sys
from collections.abc import Callable

Step = list[str]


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
        ),
    ),
    "download": (
        "fetch dataset samples into data/raw/, then make degraded copies",
        lambda: run(
            ["uv", "run", "python", "data/download.py"],
            ["uv", "run", "python", "data/degrade.py"],
        ),
    ),
    "run-all": ("process every invoice in data/invoices/", not_yet("Phase 7")),
    "eval": ("run the eval harness, write evals/report.md", not_yet("Phase 10")),
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="InvoiceOps tasks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {name:<8} {help_}" for name, (help_, _) in TASKS.items()),
    )
    parser.add_argument("command", choices=list(TASKS), metavar="command")
    args = parser.parse_args()
    _, task = TASKS[args.command]
    return task()


if __name__ == "__main__":
    sys.exit(main())
