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
