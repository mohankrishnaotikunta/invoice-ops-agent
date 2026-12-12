# 4. Idempotency keys wherever money moves

Status: accepted

## Context
Approvals get double-clicked, requests time out after the ERP has already acted, and workers
retry. Paying an invoice twice is the worst failure this system can have.

## Decision
Each invoice has one deterministic idempotency key. `payments.idempotency_key` is UNIQUE, and the
same key is sent to the ERP as an `Idempotency-Key` header, where it is also unique. Posting a
payment first looks for an existing payment with the key; the database constraint is the final
guard if two workers race.

## Consequences
- A retry after a lost answer finds the original payment instead of creating a second one. This
  also makes the automatic `erp_unavailable` retry safe.
- The evaluation proves it: it approves every invoice twice per required approver, with the ERP
  failing 30% of the time, and counts duplicates in our database and the ERP ledger (0 so far).
- The key is per invoice, so a genuinely different second payment for the same invoice needs a
  deliberate new design; that is intended.
