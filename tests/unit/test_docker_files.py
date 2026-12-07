"""The image must contain everything the code reads at runtime (a missing folder only shows up
inside the container, never in local tests)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_dockerfile_copies_every_runtime_folder() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    for folder in ("app", "config", "mock_erp", "ui"):
        assert f"COPY {folder} ./{folder}" in dockerfile, folder


def test_the_ui_service_talks_to_the_api_not_the_database() -> None:
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    ui = compose.split("\n  ui:\n", 1)[1].split("\nvolumes:", 1)[0]
    assert "API_URL: http://api:8000" in ui and "DATABASE_URL" not in ui
