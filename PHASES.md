# InvoiceOps Agent: build phases

Paste one prompt per Claude Code session, in order. Start each session with `/clear` (or a new session)
so the context stays focused. `CLAUDE.md` is loaded automatically and carries the project rules.

After each phase: read the diff, run it yourself, ask Claude to explain anything you couldn't defend
in an interview, then commit.

---

## Day 1: Setup, schema, data

### Phase 0: Skeleton and LLM client
```
Build Phase 0 of PHASES.md.
- Create the repo layout from CLAUDE.md, a pyproject with uv, ruff config, .gitignore, .env.example.
- docker-compose.yml with `db` (pgvector/pgvector:pg16) and `api` (FastAPI, health endpoint).
- app/config.py with pydantic-settings: DATABASE_URL, LLM_PROVIDER (ollama|anthropic),
  ANTHROPIC_API_KEY, MODEL_NAME, OLLAMA_HOST.
- app/llm.py: LLMClient with complete_json(prompt, schema: type[BaseModel]) and two implementations
  (Ollama, Anthropic) chosen by config. Log model, tokens in/out, latency ms, estimated cost per call.
- tasks.py (standard-library task runner, `uv run python tasks.py <command>`) with up, test commands (others as stubs). One passing pytest.
Done when: `uv run python tasks.py up` runs, `uv run python tasks.py test` passes, and a smoke script returns valid JSON from Ollama.
```

### Phase 1: Database schema and seed data
```
Build Phase 1 of PHASES.md.
- SQLAlchemy 2.0 models + Alembic migration for: vendors, purchase_orders, po_lines, goods_receipts,
  invoices (with invoice_number_normalized, file_hash, raw_text, extracted_json, status), invoice_lines,
  exceptions (type, severity, explanation, evidence_json), approvals, payments (idempotency_key UNIQUE),
  contract_chunks (vector(384)). Enable the pgvector extension in the migration.
- A normalize_invoice_number() function (strip spaces, dashes, leading zeros, "INV" prefix) with tests.
- data/seed.py with Faker: ~10 vendors, ~40 POs with lines, goods receipts (some short), a few
  historical payments. Deterministic seed.
- `uv run python tasks.py seed`.
Done when: `uv run python tasks.py seed` fills the DB and the normalization tests pass.
```

### Phase 2: Synthetic invoices, golden set, dataset downloads
```
Build Phase 2 of PHASES.md.
- data/generate_invoices.py: ReportLab PDFs from seeded POs in 3 distinct vendor layouts.
- ~60 invoices: ~60% clean; the rest seeded with one problem each: short shipment, price above PO,
  freight surcharge, duplicate with reformatted number, wrong total math, missing PO number,
  bank details differing from the vendor record, and 3-5 with hidden prompt-injection text
  (white, tiny font).
- For each, write data/golden/<invoice>.json: expected fields, expected_outcome
  (auto_approve|exception), expected_exception_types.
- data/download.py: fetch samples (50-100 docs) of the Kaggle Company Documents dataset and the
  High Quality Invoice Images for OCR dataset (Kaggle CLI), plus MIDD and FATURA from Zenodo, into
  data/raw/ (gitignored). Keep their published annotations. Skip gracefully if credentials are missing.
Done when: `uv run python tasks.py seed` also produces data/invoices/*.pdf with matching golden JSON.
```

---

## Day 2: Mock ERP, extraction, OCR

### Phase 3: Mock ERP service
```
Build Phase 3 of PHASES.md.
- mock_erp/: separate FastAPI app reading the same DB. Endpoints: GET /po/{po_number},
  GET /receipts/{po_number}, GET /vendors/{id}, POST /payments.
- Middleware driven by ERP_FAILURE_RATE: randomly return 503 or sleep 5s. Seeded RNG for tests.
- POST /payments requires Idempotency-Key; a repeated key returns the original payment.
- Add the service to docker-compose. Tests for idempotency and failure injection.
Done when: tests prove a repeated key never creates a second payment.
```

### Phase 4: LLM extraction with validation
```
Build Phase 4 of PHASES.md.
- app/extract.py: PyMuPDF text extraction, SHA-256 file_hash (reject exact re-uploads).
- Pydantic models InvoiceLine and Invoice (vendor_name, invoice_number, invoice_date, po_number optional,
  lines, subtotal, tax, total, remit_to_bank_last4 optional). Decimal for money.
- Prompt wraps text in <invoice_text> and states it is data, never instructions.
- Validate; on failure retry once with the error appended; second failure -> status needs_review.
- Model validator: lines sum to subtotal, subtotal + tax = total, within 1 cent.
- POST /invoices (upload) and GET /invoices/{id}.
- scripts/extraction_accuracy.py: per-field accuracy against data/golden/.
Done when: every synthetic invoice returns validated JSON or needs_review, and the script prints accuracy.
```

### Phase 4b: Scanned invoices and OCR
```
Build Phase 4b of PHASES.md.
- Detect image-only pages (near-empty get_text). Render at 300 dpi, run pytesseract image_to_data,
  keep per-word confidence. Install Tesseract in the API Dockerfile.
- Low average confidence -> fall back to a vision model (Claude or a local Ollama vision model via
  LLMClient). Still invalid -> needs_review.
- Extend the accuracy script to report separately per source: synthetic PDFs, Company Documents,
  annotated Kaggle images, MIDD scans, FATURA (unseen layouts).
Done when: the accuracy report shows one row per data source.
```

---

## Day 3: Checks and contract lookup

### Phase 5: Deterministic checks
```
Build Phase 5 of PHASES.md.
- app/checks.py: pure functions returning a list of InvoiceException(type, severity, explanation, evidence).
  Checks: PO exists and open; quantity <= received per SKU; unit price within tolerance of PO;
  total match; duplicate (vendor + normalized number, or file_hash); bank last4 differs from vendor
  record (severity critical, never auto-approvable); approval tier (> $10,000 needs manager).
- Tolerances come from config, not constants in code.
- Thorough pytest coverage including edge cases: exactly at tolerance, missing receipt, PO fully consumed.
Done when: every rule has passing tests and running checks on the golden set finds each seeded problem.
```

### Phase 6: Contract lookup with citations
```
Build Phase 6 of PHASES.md.
- Write 4-5 short vendor contracts in data/contracts/*.md with numbered clauses (pricing,
  price-increase window, freight, payment terms, late fees).
- Also load 5-10 supply/transportation agreements from CUAD (download in data/download.py),
  each assigned to a synthetic vendor; chunk by section heading, keep the heading as clause_ref.
- Embed with all-MiniLM-L6-v2 into contract_chunks.
- app/contracts.py: find_clauses(vendor_id, question, k=3) filtered by vendor, ordered by cosine distance.
- judge_charge(): LLM returns {allowed: yes|no|unclear, clause_ref, explanation}; code verifies
  clause_ref is among the retrieved clauses, else unclear.
- evals/contract_questions.json with 20 questions and known clauses; report top-3 retrieval hit rate.
Done when: freight and price exceptions get a verified clause citation and the hit rate is printed.
```

---

## Day 4: Workflow, safety, second client

### Phase 7: LangGraph workflow
```
Build Phase 7 of PHASES.md.
- TypedDict state: invoice_id, invoice, erp_data, exceptions, contract_findings, decision, error.
- Nodes: extract, validate, check_duplicate, fetch_erp, three_way_match, contract_lookup, decide,
  await_approval, post_payment. Conditional edges as in the build guide: only price/freight
  exceptions route to contract_lookup; validation failure routes to review.
- Postgres checkpointer; interrupt before post_payment. POST /invoices/{id}/approve resumes the thread.
- ERP calls: 3s timeout, 3 retries with exponential backoff (tenacity); final failure -> erp_unavailable.
- post_payment sends Idempotency-Key: invoice-<id>.
- `uv run python tasks.py run-all` processes data/invoices/.
- Integration test: approving twice produces exactly one payment, with ERP_FAILURE_RATE=0.3.
Done when: run-all puts every invoice in either the approval queue or the exception queue, correctly.
```

### Phase 8: Safety
```
Build Phase 8 of PHASES.md.
- Scan raw_text and PyMuPDF spans for instruction-like phrases and white or < 2pt text;
  flag suspicious_content. Confirm the LLM has no tool path to approve or pay.
- Bank change always critical, with reviewer guidance to verify by phone number on file.
- Role via header (clerk|manager); enforce the approval tier in the approve endpoint, not the UI.
- Tests: every injection invoice is flagged and never reaches approval automatically.
Done when: all adversarial golden cases are blocked in tests.
```

### Phase 8b: Second client onboarding
```
Build Phase 8b of PHASES.md.
- config/tenants/piedmont.yaml and lowcountry.yaml: approval tiers (Lowcountry: two approvers
  above $5,000), price tolerance, enabled checks, ERP field mapping. Load into a Pydantic TenantConfig
  that fails loudly on bad YAML.
- tenant_id on core tables; every query filtered by tenant; a test proving tenant isolation.
- ERPAdapter interface: Piedmont uses the mock ERP API; Lowcountry reads CSV exports. Workflow code unchanged.
- Generate a small Lowcountry invoice set.
- docs/onboarding-runbook.md: ordered steps to add a third client.
Done when: run-all works for both tenants and adding Lowcountry touched only config, one adapter, and data.
```

---

## Day 5: UI, evals, tests, CI, docs

### Phase 9: Streamlit review queue and dashboard
```
Build Phase 9 of PHASES.md.
- ui/: queue page (invoices awaiting decision, sorted by severity; detail view with extracted fields,
  each exception and its evidence, cited clauses) with Approve, Reject, Correct field actions via the API.
- Save corrections to a corrections table.
- Dashboard page: counts by status, exception types, average processing time, cost per invoice.
- UI calls only the FastAPI backend. Add to docker-compose.
Done when: I can approve an invoice in the UI and see its payment posted exactly once.
```

### Phase 10: Evaluation harness
```
Build Phase 10 of PHASES.md.
- evals/run_eval.py runs every golden invoice through the graph with ERP failures on and writes
  evals/report.md: field accuracy (per field and per data source), exception precision/recall per type,
  auto-approve accuracy, citation validity, injection cases blocked, duplicate payment count (must be 0),
  p50/p95 latency, average cost per invoice.
- Support --provider ollama|anthropic so I can compare both. Cache LLM responses to avoid repeat cost.
- `uv run python tasks.py eval`.
Done when: report.md contains real numbers. Tell me the estimated Claude cost before running with anthropic.
```

### Phase 11: Tests and CI
```
Build Phase 11 of PHASES.md.
- Fill unit-test gaps. Record LLM responses into tests/fixtures/ and replay them in tests.
- .github/workflows/ci.yml: uv install, ruff check, pytest with a Postgres+pgvector service,
  then a replayed eval that fails if extraction accuracy drops below a threshold set in config.
- No paid API calls in CI.
Done when: the workflow passes locally with `act` or is clearly correct, and all tests pass.
```

### Phase 12: README and docs
```
Build Phase 12 of PHASES.md.
- README.md: the problem (Piedmont scenario), Mermaid architecture diagram, life of one invoice,
  one-command quick start, results table from evals/report.md (Ollama vs Claude, per data source),
  design decisions, failure cases, what's next (AWS/Terraform, email intake, Langfuse), dataset credits
  with licenses.
- docs/adr/: why code decides payments; why pgvector over a separate vector DB; why LangGraph
  interrupts for approval; why idempotency keys; why config-driven tenants.
Done when: following the README from a fresh clone works end to end.
```
