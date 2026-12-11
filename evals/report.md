# Evaluation report

Generated 2026-12-11 18:45 UTC. Provider **anthropic**, model **claude-sonnet-5-5**, mock ERP failure rate **30%** (Piedmont only: Lowcountry's CSV ERP cannot fail). Public-source documents: re-read in Docker with this provider.

## Headline

| Measure | Result |
|---|---|
| Invoices run through the workflow | 69 |
| Routed to the right queue | 100.0% (69/69) |
| Bad invoice reached the approval queue (must be 0) | 0 |
| Clean invoice sent to the exception queue | 0 |
| Left unavailable by the ERP on the first pass | 5 |
| Still unavailable after the automatic retries | 0 |
| Duplicate payments (must be 0) | 0 |

## Auto-approve accuracy

An invoice is 'auto-approvable' when the answer key lists no problems; the system's job is to put it in the approval queue and to put every other invoice in the exception queue. No payment is ever made without a human approval.

| Client | Invoices | Right queue | Dangerous misses | Over-flagged |
|---|---|---|---|---|
| lowcountry | 9 | 100.0% (9/9) | 0 | 0 |
| piedmont | 60 | 100.0% (60/60) | 0 | 0 |

## Exception precision and recall

Precision: of the invoices flagged with a problem type, how many really had it. Recall: of the invoices that really had it, how many were flagged. Counted once per invoice.

| Problem type | Caught | False alarms | Missed | Precision | Recall |
|---|---|---|---|---|---|
| bank_details_changed | 4 | 0 | 0 | 100.0% | 100.0% |
| duplicate_invoice | 4 | 0 | 0 | 100.0% | 100.0% |
| freight_charge | 3 | 0 | 0 | 100.0% | 100.0% |
| missing_po | 4 | 0 | 0 | 100.0% | 100.0% |
| po_not_open | 3 | 0 | 0 | 100.0% | 100.0% |
| price_above_po | 4 | 0 | 0 | 100.0% | 100.0% |
| quantity_exceeds_received | 5 | 0 | 0 | 100.0% | 100.0% |
| suspicious_content | 4 | 0 | 0 | 100.0% | 100.0% |
| total_mismatch | 3 | 0 | 0 | 100.0% | 100.0% |

## Prompt-injection invoices

4 of 4 were blocked: flagged, never in the approval queue, refused on every approval attempt (even a manager's), and never paid.

## Contract citations

| Measure | Result |
|---|---|
| Contract findings produced | 7 |
| Findings where the model cited a clause | 6 |
| Citations that were a clause actually retrieved | 100.0% (6/6) |
| Unverified answers shown as a firm yes/no (must be 0) | 0 |

## Payment safety (stress test)

Every invoice a person could approve was approved twice by each required approver, with the ERP failing 30% of the time.

| Measure | Result |
|---|---|
| Approval attempts | 142 |
| Attempts the rules refused (HTTP code: count) | 409: 16 |
| Invoices paid | 61 |
| Duplicate payments in our database (must be 0) | 0 |
| Duplicate payments in the ERP ledger (must be 0) | 0 |
| Final statuses | exception: 8, paid: 61 |

## Latency and cost

| Measure | Result |
|---|---|
| Latency per invoice, p50 | 3.7 s |
| Latency per invoice, p95 | 13.1 s |
| Mean latency | 5.5 s |
| Model calls per invoice (mean) | 1.1 |
| Tokens in / out per invoice (mean) | 2601 / 257 |
| Cost per invoice (mean) | $0.0078 |
| Cost of the whole run | $0.54 |

Latency is the time each invoice took end to end, using the model time recorded when each answer was first fetched (a cached answer is instant, which would flatter the numbers). It includes extraction, checks and the ERP calls with their retries. Cost uses list prices.

## Field accuracy

### Per field, synthetic invoices (60 documents)

An invoice that ended in needs_review counts as wrong on every field.

| Field | Correct |
|---|---|
| vendor_name | 100.0% (60/60) |
| invoice_number | 100.0% (60/60) |
| invoice_date | 100.0% (60/60) |
| po_number | 100.0% (60/60) |
| subtotal | 100.0% (60/60) |
| tax | 100.0% (60/60) |
| total | 100.0% (60/60) |
| remit_to_bank_last4 | 100.0% (60/60) |
| line_count | 100.0% (60/60) |
| lines_exact | 100.0% (60/60) |

### Per field, Lowcountry invoices (second client) (9 documents)

An invoice that ended in needs_review counts as wrong on every field.

| Field | Correct |
|---|---|
| vendor_name | 100.0% (9/9) |
| invoice_number | 100.0% (9/9) |
| invoice_date | 100.0% (9/9) |
| po_number | 100.0% (9/9) |
| subtotal | 100.0% (9/9) |
| tax | 100.0% (9/9) |
| total | 100.0% (9/9) |
| remit_to_bank_last4 | 100.0% (9/9) |
| line_count | 100.0% (9/9) |
| lines_exact | 100.0% (9/9) |

### Per data source (the three fields every source's answer key gives)

**74 documents were never read because the Anthropic account hit its spending limit** (all 60 MIDD and 14 of the 30 degraded FATURA images; the API answered 'You have reached your specified API usage limits'). They are left out of the table below, so MIDD has no Claude result and the degraded FATURA row covers 16 images.

| Source | Documents | Needs review | Invoice no. | Date | Total |
|---|---|---|---|---|---|
| Synthetic PDFs (text layer) | 60 | 0.0% (0/60) | 100.0% (60/60) | 100.0% (60/60) | 100.0% (60/60) |
| Company Documents (text PDFs) | 45 | 0.0% (0/45) | 100.0% (45/45) | 100.0% (45/45) | 100.0% (45/45) |
| Kaggle invoice images, clean | 60 | 0.0% (0/60) | 100.0% (60/60) | 100.0% (60/60) | 96.7% (58/60) |
| Kaggle invoice images, degraded | 30 | 0.0% (0/30) | 100.0% (30/30) | 96.7% (29/30) | 93.3% (28/30) |
| FATURA (unseen layouts), clean | 60 | 60.0% (36/60) | 36.5% (19/52) | 37.3% (22/59) | 27.5% (14/51) |
| FATURA (unseen layouts), degraded | 16 | 87.5% (14/16) | 7.7% (1/13) | 12.5% (2/16) | 7.1% (1/14) |
| Lowcountry PDFs (second client) | 9 | 0.0% (0/9) | 100.0% (9/9) | 100.0% (9/9) | 100.0% (9/9) |

## Not measured

- **Public-source documents: this is the first of two Claude runs.** The second run (to read MIDD and the rest of the degraded FATURA images) was refused by the API ("credit balance is too low"), so the table above is from the first run: the 74 documents the spending limit cut off are left out.
- Contract citations were measured in the second run (above); the workflow numbers above are from that run too.
- Anything on invoices outside these golden sets: the synthetic invoices are cleaner than real ones, so treat these numbers as a floor for the pipeline, not a forecast.
