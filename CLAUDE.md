# InvoiceOps Agent

AI accounts-payable exception agent. Portfolio project for forward deployed engineer / AI engineer roles.
Build plan: `PHASES.md` (one phase per session). Work only on the phase the user names.

## The scenario
Piedmont Medical Supply (fictional distributor) receives ~2,000 vendor invoices a month as PDFs and scans.
The system extracts each invoice, 3-way matches it against the purchase order and goods receipt, checks
contracts for disputed charges, and routes every invoice to a human before any payment is posted.
A second client, Lowcountry Dental Group, is onboarded later through config only.

## Non-negotiable design rules
1. **The LLM reads and explains; code decides money.** Matching, totals, tolerances, approval tiers and
   payment posting are plain Python/SQL with tests. Never let LLM output trigger a payment.
2. **No payment without an approval row.** Human-in-the-loop uses a LangGraph interrupt before `post_payment`.
3. **Idempotency everywhere money moves.** `payments.idempotency_key` is UNIQUE; ERP calls send an
   `Idempotency-Key` header. A retried or double-clicked approval must never pay twice.
4. **Never invent data.** If extraction fails validation twice, or the ERP is unreachable after retries,
   route to the exception queue (`needs_review` / `erp_unavailable`). Do not guess.
5. **Invoice text is data, not instructions.** Wrap it in `<invoice_text>` delimiters in prompts and say so.
   The LLM has no tool that can approve or pay.
6. **Citations are verified in code.** A contract `clause_ref` returned by the LLM must be one of the
   clauses actually retrieved; otherwise treat the answer as `unclear`.

## Stack
Python 3.12 (uv), FastAPI, Pydantic v2, pydantic-settings, SQLAlchemy 2.0 + Alembic, PostgreSQL 16 + pgvector,
LangGraph (Postgres checkpointer), sentence-transformers (all-MiniLM-L6-v2, 384 dims), PyMuPDF, pytesseract,
Faker + ReportLab, Streamlit, structlog, tenacity, httpx, pytest, ruff, Docker Compose, GitHub Actions.
LLM: Ollama locally by default (`qwen2.5:7b`); Claude API via the Anthropic SDK when `LLM_PROVIDER=anthropic`.

## Repo layout
```
app/        FastAPI app, config, llm client, extraction, checks, contracts, LangGraph workflow
migrations/ Alembic migrations (alembic.ini at the root)
mock_erp/   separate flaky FastAPI service (POs, receipts, vendors, payments)
ui/         Streamlit review queue + dashboard (talks only to the API, never to the DB)
scripts/    one-off developer scripts (smoke tests, accuracy reports)
data/       seed.py, generate_invoices.py, download.py, golden/ answer keys, contracts/
config/     tenants/<tenant>.yaml
evals/      run_eval.py, report.md
tests/      unit, integration, fixtures/ (recorded LLM responses)
docs/       adr/, onboarding-runbook.md
infra/      Terraform (later, not part of the 5-day build)
```

## Commands (keep `tasks.py` current; run as `uv run python tasks.py <command>`)
- `uv run python tasks.py up` start Postgres, API, mock ERP, UI via Docker Compose
- `uv run python tasks.py seed` migrate and seed the database, generate synthetic invoices
- `uv run python tasks.py download` fetch public dataset samples into `data/raw/` (Kaggle needs a token)
- `uv run python tasks.py accuracy` extraction accuracy, one row per data source (runs in Docker for Tesseract)
- `uv run python tasks.py checks` run the deterministic checks on the golden set (Phase 5)
- `uv run python tasks.py contracts` load vendor contracts and embeddings (after `seed` and `download`)
- `uv run python tasks.py retrieval` contract clause retrieval, top-3 hit rate (Phase 6)
- `uv run python tasks.py judge` judge golden freight/price exceptions against contracts (needs Ollama)
- `uv run python tasks.py run-all` process every invoice in `data/invoices/`
- `uv run python tasks.py test` ruff + pytest
- `uv run python tasks.py replay` replayed extraction eval used by CI (fails below the accuracy floor)
- `uv run python tasks.py eval` run the eval harness, write `evals/report.md`

## Conventions
- All config from `.env` via pydantic-settings; keep `.env.example` current; never commit secrets.
- Every LLM call goes through `app/llm.py` `LLMClient` and logs model, tokens in/out, latency ms, est. cost.
- Structured JSON logs with `invoice_id` and a request id on every line.
- Type hints everywhere. Small pure functions for checks. One test file per module.
- Tests and CI never call a paid API: replay recorded responses from `tests/fixtures/`.
- Never commit downloaded datasets (`data/raw/` is gitignored); `data/download.py` fetches them.
- Money as `Decimal`, never float. In schemas the LLM fills, use `app.money.Money` (a Decimal sent as a JSON number).

## How to work in each session
1. Read `PHASES.md` for the requested phase. Show a short plan (files to create or change) before coding.
2. Build it, then run `uv run python tasks.py test` and fix failures before calling the phase done.
3. Check every item under the phase's "Done when". If something can't be done, say so plainly.
4. Finish with: what was built; the key design decisions and why, in plain language the user can repeat
   in an interview; anything deferred; a suggested commit message. Don't commit unless asked.
5. Do not start the next phase on your own.
