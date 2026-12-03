# If `uv` is not on your PATH, run e.g. `make test UV="python -m uv"`.
UV ?= uv

.PHONY: help install up down logs test lint fmt smoke seed run-all eval

help:
	@echo "install  install Python deps with uv"
	@echo "up       start Postgres + API (Docker Compose) and wait until healthy"
	@echo "down     stop containers"
	@echo "test     ruff + pytest"
	@echo "smoke    ask the configured LLM for one JSON object"
	@echo "seed     (Phase 1) migrate + seed DB"
	@echo "run-all  (Phase 7) process every invoice"
	@echo "eval     (Phase 10) run the eval harness"

install:
	$(UV) sync

up:
	docker compose up -d --build --wait

down:
	docker compose down

logs:
	docker compose logs -f

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

fmt:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

test: lint
	$(UV) run pytest

smoke:
	$(UV) run python scripts/smoke_llm.py

seed:
	@echo "seed: not implemented yet (Phase 1)"; exit 1

run-all:
	@echo "run-all: not implemented yet (Phase 7)"; exit 1

eval:
	@echo "eval: not implemented yet (Phase 10)"; exit 1
