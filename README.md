# InvoiceOps Agent

AI accounts-payable exception agent (work in progress). See `PHASES.md` for the build plan and
`docs/BUILD_LOG.md` for progress. A full README arrives in Phase 12.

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
- **The public-source accuracy numbers come from the first Claude run, which was cut short** by
  the spending limit: all 60 MIDD documents and 14 of the 30 degraded FATURA images have no
  Claude result. A second attempt was refused ("credit balance is too low"), so they stay open.
- Claude reads the Kaggle scans well through OCR text (about 97% on clean images, against 13% for
  the 7B model). Unseen FATURA layouts remain hard (clean: 27.5% of totals right, 60% sent to
  review); the vision fallback ran there on 40 documents and did not fix it.
- The 7B model still misreads freight lines (0% precision and recall on `freight_charge`); Claude
  got every exception type right on this set.
- The synthetic invoices are cleaner than real ones, so treat all of this as a floor.
