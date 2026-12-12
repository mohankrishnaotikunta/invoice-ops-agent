# Onboarding a new client

Lowcountry Dental Group was onboarded with no change to the matching, approval or payment code.
This is the checklist that was followed. Budget: about a day, most of it spent on the client's data.

## 1. Collect from the client
- Exports of open purchase orders, goods receipts and the vendor master (CSV or an API).
- A dozen real invoices, with the answers a person would give for each.
- Their approval limits: when does a manager sign, when do two people sign.
- Their tolerances: price difference in percent, total difference in dollars.

## 2. Write `config/tenants/<tenant_id>.yaml`
Copy `lowcountry.yaml`. Set:
- `tenant_id` (lowercase, letters, digits, underscore; it must match the file name) and `name`.
- `approval`: `manager_threshold` and `two_approver_threshold`.
- `checks`: tolerances and the `enabled` list. The injection scan cannot be switched off.
- `erp`: `adapter` (`csv` or `mock_api`) and, for csv, the folder, file names and the `fields` map from
  our field names to the client's column headings.

The file is validated on load. A typo, an unknown key or a missing field fails at startup with the
file name in the message, rather than at payment time.

## 3. Load their ERP data
- CSV adapter: put the exports in `data/<tenant>/erp/`. Payments are written to `payments_out.csv`,
  one row per idempotency key. That file is runtime state and is gitignored.
- API-based ERP: write one more adapter that satisfies the `ERPAdapter` protocol in `app/erp.py` and
  add it to the `ErpConfig` union in `app/tenants.py`. Nothing else changes, because the checks
  only see our own types.

## 4. Add golden answers
Put one JSON answer key per invoice in `data/<tenant>/golden/`. The eval scores extraction field by
field against these. Never tune the prompt on the same invoices you report accuracy on.

## 5. Verify before go-live
1. `uv run python tasks.py test` is green.
2. Run their sample invoices through the review queue. Every invoice must reach a human.
3. Run the eval (`uv run python tasks.py eval`) and read the dangerous-miss line. It must be 0.
4. Check the tenant in the UI picker, and confirm an approval above their second limit needs two
   different approvers.

## 6. What is intentionally not per-client
Money rules (code decides, no payment without an approval row, idempotency keys), the safety scan,
and citation verification are the same for every client. If a client asks to change one, that is a
design decision to record in `docs/adr/`, not a config option.
