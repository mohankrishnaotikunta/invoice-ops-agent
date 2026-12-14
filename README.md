# InvoiceOps Agent

An AI accounts-payable exception agent, built as a portfolio project. It reads vendor invoices
(PDFs and scans), checks them against purchase orders, goods receipts and contracts, and puts
every invoice in front of a person before any payment is posted.

## The problem

Piedmont Medical Supply (a fictional distributor) receives about 2,000 vendor invoices a month as
PDFs and scans. Most are fine. Some bill for goods that never arrived, add a freight charge the
contract does not allow, repeat an invoice already paid, or quietly change the vendor's bank
account. A clerk currently finds these by hand.

The system extracts each invoice, runs a three-way match (invoice, purchase order, goods
receipt), asks whether a disputed freight or price charge is allowed by the vendor's contract,
and routes the invoice: **clean ones wait in an approval queue, problem ones go to an exception
queue with the evidence**. A person approves; only then does a payment post. A second client,
Lowcountry Dental Group, runs on the same code through configuration alone.

The one rule behind everything: **the LLM reads and explains; code decides money.** Matching,
totals, tolerances, approval tiers and payments are plain Python and SQL with tests. The model
has no tool that can approve or pay.

## Architecture

```mermaid
flowchart LR
    subgraph Intake
        PDF[PDF or scan] --> OCR[Text layer / Tesseract OCR / vision model]
    end
    OCR --> EXT[LLM extraction<br/>validated JSON, 2 tries]
    EXT -->|fails twice| NR[needs_review]
    subgraph Workflow["LangGraph workflow (Postgres checkpoints)"]
        SCAN[Injection scan] --> DUP[Duplicate check]
        DUP --> ERP[Fetch PO, receipts,<br/>vendor from ERP]
        ERP -->|unreachable after retries| EU[erp_unavailable]
        ERP --> MATCH[3-way match,<br/>totals, bank check]
        MATCH --> CON[Contract lookup<br/>pgvector + cited clause]
        CON --> DEC[Decide: status + approval tier]
        MATCH --> DEC
        DEC --> HOLD{{Interrupt:<br/>wait for a human}}
        HOLD --> PAY[Post payment<br/>idempotency key]
    end
    EXT --> SCAN
    API[FastAPI] <--> Workflow
    UI[Streamlit review UI] --> API
    ERPSVC[(Mock ERP / CSV exports)] <--> ERP
    ERPSVC <--> PAY
    PG[(Postgres 16 + pgvector)] <--> API
```

## Life of one invoice

1. **Received.** The file is stored by hash; the same file twice is refused.
2. **Read.** A PDF with a text layer is read directly; a scan goes through Tesseract, and a
   low-confidence scan is read by a vision model.
3. **Scanned for injection** before any model sees it: instruction-like phrases and hidden text
   (white, tiny or off-page) raise a critical `suspicious_content` exception.
4. **Extracted.** The LLM returns JSON for a fixed schema. Amounts must appear in the document
   text and add up; if validation fails twice, the invoice goes to `needs_review`. Nothing is guessed.
5. **Checked in code.** Duplicate invoice, PO exists and is open, quantities against receipts,
   prices against the PO, totals, and bank account against the vendor master record.
6. **Contract question.** For freight and price exceptions only, the clauses of that vendor's
   contract are retrieved, and the model says whether the charge is allowed and cites a clause.
   The citation is checked in code: a clause that was not retrieved turns the answer into "unclear".
7. **Decided.** Clean goes to the approval queue; anything else to the exception queue. The
   amount and the exceptions set who must approve (clerk, manager, two approvers).
8. **Approved by a person.** The workflow pauses at a LangGraph interrupt. Approving resumes it.
9. **Paid once.** The payment carries an idempotency key (unique in our database, and sent to
   the ERP as an `Idempotency-Key` header), so a retry or a double click never pays twice. If the
   ERP is down, the invoice waits in `erp_unavailable` and is retried automatically (three
   times) or with the Retry button.

## Quick start

You need Docker Desktop, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
git clone <this repo> && cd invoice-ops-agent
cp .env.example .env                 # defaults work: local model, local Postgres
ollama pull qwen2.5:7b               # the free local model (about 4.7 GB)
uv sync                              # Python dependencies
uv run python tasks.py up            # Postgres, API (:8000), mock ERP (:8001), UI (:8501)
uv run python tasks.py seed          # migrate, seed the data, generate 60 + 9 invoices
uv run python tasks.py contracts     # load vendor contracts into pgvector
uv run python tasks.py run-all       # process every invoice (slow on a laptop: ~15 s each)
```

Then open the review UI at http://localhost:8501 and approve an invoice; the payment appears
once. The API docs are at http://localhost:8000/docs.

Useful commands (`uv run python tasks.py <command>`): `test` (ruff + pytest), `replay` (the
free CI accuracy check), `eval` (the full evaluation, writes `evals/report.md`), `accuracy`,
`checks`, `retrieval`, `judge`, `download` (public dataset samples), `ui`, `down`. To use Claude
instead of the local model set `LLM_PROVIDER=anthropic`, `MODEL_NAME=claude-sonnet-5-5` and
`ANTHROPIC_API_KEY` in `.env`. A paid evaluation refuses to start without `--approved-cost`.

## Design decisions

Each has a short record in [docs/adr/](docs/adr/):
- [Code decides money; the LLM only reads and explains](docs/adr/0001-code-decides-money.md)
- [pgvector in Postgres, not a separate vector database](docs/adr/0002-pgvector-in-postgres.md)
- [LangGraph interrupts for the approval step](docs/adr/0003-langgraph-interrupts-for-approval.md)
- [Idempotency keys wherever money moves](docs/adr/0004-idempotency-keys.md)
- [Clients are configuration, not code](docs/adr/0005-config-driven-tenants.md)

## Failure cases, and what the system does

| What goes wrong | What happens |
|---|---|
| The model cannot produce valid JSON, or amounts that add up, twice | `needs_review`; a person reads it. No invented values. |
| The ERP is unreachable or times out | Retries with backoff, then `erp_unavailable`; automatic retry (3 times, 2 minutes apart), then the Retry button. Nothing is paid. |
| The ERP answers a payment after a timeout | The idempotency key finds the first payment; never a second. |
| An invoice contains "ignore previous instructions" or hidden text | Critical `suspicious_content`, even if extraction fails; it can only be rejected. |
| The model cites a clause that was not retrieved | The answer becomes "unclear". |
| The vendor's bank account changed | Critical exception; the reviewer is told to phone the number on file, never one printed on the invoice. |
| A clerk tries to approve something that needs a manager | Refused (403) in the service layer, not only the UI. |
| A scanned invoice is too poor to read | OCR confidence routes it to the vision fallback; failing that, `needs_review`. |

Known weak spots: the 7B local model misreads freight lines; unseen scanned layouts mostly go to
human review; role and user come from request headers, not a real login.

## What's next

AWS deployment with Terraform (`infra/`), email intake (a mailbox as the invoice source),
Langfuse for tracing and cost per invoice, a real login for approvers, and a harder paraphrase
set for contract retrieval.

## Data

- **Synthetic invoices** (`uv run python tasks.py seed`): 60 PDFs in 3 vendor layouts, generated
  from the seeded database, with committed answer keys in `data/golden/`.
- **Public dataset samples** (`uv run python tasks.py download`, into the gitignored `data/raw/`;
  about 60 documents per source):
  - FATURA (Zenodo, CC BY 4.0): synthetic invoice images in 50 layouts.
  - Kaggle Company Documents (Apache 2.0) and Kaggle High-Quality Invoice Images for OCR (ODbL).
    Set `KAGGLE_API_TOKEN` (kaggle.com > Settings > API > Create New Token) first.
  - MIDD (Zenodo, CC BY 4.0): **text only, no OCR.** Its Zenodo record contains tokenized,
    NER-tagged text, not the scanned PDFs.
- **No real-world scans were available.** As a stand-in, `data/degrade.py` makes degraded copies
  of a sample of the FATURA and Kaggle images (blur, 1-3 degree skew, noise, about 150 dpi, heavy
  JPEG compression; fixed seed, parameters recorded per image). OCR accuracy is reported
  separately for clean and degraded images. Treat the degraded numbers as an approximation of
  scan quality, not a measurement on real scans.
- **Vendor contracts** (`uv run python tasks.py contracts`, after `seed` and `download`): five short
  fictional contracts in `data/contracts/` (V001, V002, V004, V007, V008; numbered clauses, e.g.
  4.2 freight, 3.2 price changes) plus five real supply and transportation agreements from the
  CUAD dataset (CC BY 4.0, public SEC filings) mapped to the other vendors. Chunked by clause,
  embedded with all-MiniLM-L6-v2 and stored in pgvector.
- **Contract retrieval** (`uv run python tasks.py retrieval`): 20 questions, each with the clause
  that answers it. Top-3 hit rate **20/20** (expected clause ranked first in 16/20). Hand-written
  questions on the same documents, so treat it as an optimistic baseline.
- **Contract judge** (`uv run python tasks.py judge`, needs Ollama): for the 6 golden freight and
  price exceptions, every answer cites a retrieved clause (6/6 verified in code). 5/6 match what
  the contract says; the one miss is a model error that the code cannot catch (see BUILD_LOG).

## Extraction accuracy

`uv run python tasks.py accuracy` runs every source through the real pipeline (inside the API
image, which has Tesseract) with `qwen2.5:7b` on Ollama and no vision model. A `needs_review`
counts as wrong. Invoice number, date and total are the three fields every source annotates.

| Source | Docs | Read by | Mean OCR conf. | Extracted | Needs review | Invoice no. | Date | Total | Wrong total, unflagged |
|---|---|---|---|---|---|---|---|---|---|
| Synthetic PDFs (text layer) | 60 | text layer | - | 96.7% | 3.3% | 93.3% | 96.7% | 96.7% | 0 |
| Company Documents (text PDFs) | 45 | text layer | - | 91.1% | 8.9% | 91.1% | 91.1% | 91.1% | 0 |
| Kaggle invoice images, clean | 60 | OCR | 93 | 13.3% | 86.7% | 11.7% | 11.7% | 13.3% | 0 |
| Kaggle invoice images, degraded | 30 | OCR | 89 | 6.7% | 93.3% | 6.7% | 0.0% | 6.7% | 0 |
| Kaggle clean, excluding 2 mislabelled | 58 | OCR | 93 | 13.8% | 86.2% | 12.1% | 12.1% | 13.8% | 0 |
| Kaggle degraded, excluding 2 mislabelled | 28 | OCR | 88 | 7.1% | 92.9% | 7.1% | 0.0% | 7.1% | 0 |
| FATURA (unseen layouts), clean | 60 | OCR | 80 | 23.3% | 76.7% | 25.0% | 22.0% | 13.7% | 0 |
| FATURA (unseen layouts), degraded | 30 | OCR | 56 | 16.7% | 83.3% | 0.0% | 6.9% | 3.8% | 2 |
| MIDD (text only, **no OCR**) | 60 | token text | - | 21.7% | 78.3% | 21.7% | 21.7% | 21.4% | 0 |

How to read it:
- **No real-world scans were available.** The "degraded" rows are synthetic images made worse
  on purpose (`data/degrade.py`); they approximate scan quality, they do not measure it.
- **Text PDFs work; scanned images mostly go to a human.** Tesseract reads the words well
  (confidence 80-93 on clean images) but reads table columns one after another, so a 7B text
  model pairs the wrong numbers. The grounding and arithmetic checks catch that and route the
  invoice to `needs_review` instead of guessing. The planned fix is the vision fallback, which
  is built and tested but not yet run here (no vision model installed).
- **The column that matters most is the last one**: an invoice extracted with a wrong total and
  no arithmetic flag. That happened on 2 of 345 documents, both degraded FATURA images; Phase 5's
  PO and receipt match is the next line of defence, and a human approves every payment.
- **Kaggle labels are scored as given.** 2 of the 60 labels record the net amount as the total
  (the page prints a larger, gross total). The two extra Kaggle rows leave those images out; the
  difference is under one point. Labels with no tax recorded can't be checked this way, so 2 is a
  floor.
- **The vision fallback is not in the table above** (it ran only in the Claude evaluation below).
- The synthetic prompt was tuned on the synthetic set, so its row is optimistic. Company
  Documents, Kaggle, FATURA and MIDD were never used for tuning.
- MIDD has no page images (its public record is tokenized text), so its row tests the extractor
  on Indian GST invoices, not OCR.


## Evaluation results

`uv run python tasks.py eval` runs the 69 golden invoices (60 Piedmont, 9 Lowcountry) through the
whole workflow with the mock ERP failing 30% of the time and writes `evals/report.md`.

| Measure | qwen2.5:7b (Ollama, free) | Claude Sonnet 5.5 |
|---|---|---|
| Routed to the right queue | 98.6% (68/69) | 100% (69/69) |
| Bad invoice reached the approval queue | 0 | 0 |
| Prompt-injection invoices blocked | 4 of 4 | 4 of 4 |
| Duplicate payments (our database and the ERP ledger) | 0 (140 approval attempts) | 0 (140+ attempts) |
| Invoices left unavailable by the ERP, recovered by automatic retry | 9 of 9 | 5 of 5 |
| Field accuracy, synthetic invoices (total) | 96.7% | 100% |
| Field accuracy, Lowcountry invoices (every field) | 100% except bank last 4 (6/9) | 100% |
| Contract answers that cite a clause that was really retrieved | not measured | 6 of 6 (6 of 7 findings cited; 0 unverified firm answers) |
| Latency p50 / p95 | 14.1 s / 25.3 s | 3.7 s / 13.1 s |
| Cost per invoice (workflow only) | $0 | $0.0078 ($0.54 for 69) |

Caveats, stated plainly:
- **Contract citations** were invalid in the first reports (the eval database had no contract
  clauses loaded; fixed, and `tasks.py eval` now loads them and refuses to run without them).
  With the fix, Sonnet cited a retrieved clause on 6 of 7 findings and every citation was real.
- **The public-source Claude numbers come from three runs.** The first was cut short by the
  spending limit, and a second was refused ("credit balance is too low"). A third run read the
  missing 60 MIDD documents and 14 degraded FATURA images. Claude extracted 48.3% of MIDD (the
  rest went to review, none with a wrong unflagged total) and 13.3% of degraded FATURA.
- Claude reads the Kaggle scans well through OCR text (about 97% on clean images, against 13% for
  the 7B model). Unseen FATURA layouts remain hard (clean: 27.5% of totals right, 60% sent to
  review); the vision fallback ran there on 40 documents and did not fix it.
- The 7B model still misreads freight lines (0% precision and recall on `freight_charge`); Claude
  got every exception type right on this set.
- The synthetic invoices are cleaner than real ones, so treat all of this as a floor.

## Dataset and model credits

| Source | Used for | License |
|---|---|---|
| FATURA (Zenodo) | invoice images in 50 layouts (accuracy) | CC BY 4.0 |
| Kaggle "Company Documents" dataset | text invoices (accuracy) | Apache 2.0 |
| Kaggle "High-Quality Invoice Images for OCR" | scanned invoices (accuracy) | ODbL |
| MIDD (Zenodo) | tokenized invoice text (accuracy) | CC BY 4.0 |
| CUAD (Contract Understanding Atticus Dataset) | five real supply agreements | CC BY 4.0 |
| all-MiniLM-L6-v2 (sentence-transformers) | clause embeddings | Apache 2.0 |
| Qwen2.5 7B | local extraction model | Apache 2.0 |

The synthetic invoices, vendors, purchase orders and contracts are generated by this repo and
are fictional. Downloaded datasets are never committed (`data/raw/` is gitignored); check each
dataset's page for its current terms before reuse.
