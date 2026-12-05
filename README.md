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
- **The vision fallback has not been run against a real model.** None of these numbers include
  it. It is evaluated in Phase 10, on low-confidence images only.
- The synthetic prompt was tuned on the synthetic set, so its row is optimistic. Company
  Documents, Kaggle, FATURA and MIDD were never used for tuning.
- MIDD has no page images (its public record is tokenized text), so its row tests the extractor
  on Indian GST invoices, not OCR.

