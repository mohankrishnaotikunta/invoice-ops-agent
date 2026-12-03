# Build log

One entry per phase: what was built, key decisions (and why), what was deferred, known issues.

---

## Phase 0: Skeleton and LLM client (2026-12-03)

### What was built
- Repo layout from CLAUDE.md (`app/`, `mock_erp/`, `ui/`, `data/`, `config/tenants/`, `evals/`,
  `tests/{unit,integration,fixtures}`, `docs/adr/`, `infra/`).
- `pyproject.toml` managed by uv (application mode, no packaging), ruff + pytest config, `uv.lock`.
- `app/config.py`: one `Settings` class (pydantic-settings) reading `.env`: `DATABASE_URL`,
  `LLM_PROVIDER` (ollama|anthropic), `MODEL_NAME`, `OLLAMA_HOST`, `ANTHROPIC_API_KEY`, timeout, log level.
- `app/llm.py`: `LLMClient.complete_json(prompt, schema)` with `OllamaClient` and `AnthropicClient`,
  chosen by `get_llm_client()` from config.
- `app/log.py`: structlog JSON logs; `request_id` bound per HTTP request via contextvars
  (the same mechanism will carry `invoice_id` from Phase 4 on).
- `app/main.py`: FastAPI with `GET /health` and an `X-Request-ID` middleware.
- `Dockerfile`, `docker-compose.yml` (`db` = pgvector/pgvector:pg16 with healthcheck, `api`),
  `Makefile` (`up`, `down`, `test`, `lint`, `fmt`, `smoke`; `seed`/`run-all`/`eval` are stubs that fail loudly).
- `scripts/smoke_llm.py`: asks the configured model for a tiny invoice JSON and prints it.
- 13 unit tests (config, LLM client, health endpoint). None of them call a real model.

### Key design decisions
- **The base class does the bookkeeping, providers only make the call.** `complete_json` times the
  call, estimates cost, logs model/tokens/latency/cost, and validates the reply against the Pydantic
  schema. A provider subclass only implements `_call()`. So no provider can skip logging or
  validation, and adding a third provider is ~30 lines.
- **Invalid output is an exception, never a value.** A reply that doesn't match the schema raises
  `LLMOutputError`, carrying the raw text and the validation error. Phase 4 retries once with that
  error appended and then routes to `needs_review`. Nothing half-valid ever reaches the money logic.
- **Constrained decoding on both providers.** Ollama gets the JSON schema in its `format` field;
  Claude uses structured outputs (`messages.parse`). This cuts malformed JSON at the source, but we
  still validate in our own code because the rule is "code decides".
- **Cost is an estimate from a price table, logged per call.** Ollama is $0. Claude prices are list
  prices per million tokens. Unknown models log `null` cost, not a guess.
- **Fakes, not network, in tests.** Ollama tests use `httpx.MockTransport`; Anthropic tests inject a
  fake SDK client. CI can never call a paid API by accident.
- **The smoke script refuses to call Claude without `--allow-paid`.** It's a cheap guard against
  spending money by mistake.

### Done when
- `make test` passes: **PASS** (ruff check + format check + 13 tests).
- `make up` runs: **NOT YET VERIFIED.** The Docker Desktop engine was not running on this machine.
  `docker compose config` validates the file.
- Smoke script returns valid JSON from Ollama: **NOT YET VERIFIED.** Ollama is not installed. The
  script fails cleanly ("connection refused", exit 1), as designed.

### Deferred / known issues
- `uv` was installed with `pip install --user uv`, and its folder is not on PATH; use
  `make test UV="python -m uv"` or add the user Scripts folder to PATH.
- The health endpoint does not check the DB yet (no DB layer until Phase 1).
