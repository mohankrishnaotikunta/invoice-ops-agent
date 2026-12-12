# 1. Code decides money; the LLM only reads and explains

Status: accepted

## Context
Invoices are untrusted documents, and a language model can be wrong, or be talked into things by
text hidden in a document. The system moves real money.

## Decision
The model does two jobs only: turn a document into a fixed JSON schema, and explain whether a
contract clause allows a charge. Everything that decides money is plain Python and SQL with
tests: three-way matching, totals, tolerances, approval tiers, and payment posting. The model has
no tool that can approve or pay, and invoice text is wrapped in delimiters and labelled as data.
Anything the model returns is validated in code: amounts must appear in the document and add up,
and a cited clause must be one that was actually retrieved, otherwise the answer is "unclear".

## Consequences
- A wrong or manipulated model answer can send an invoice to a person; it cannot pay one.
- Checks are deterministic and unit-tested, so accuracy of the money logic does not depend on the
  model. Model quality only affects how many invoices need a human (see evals/report.md).
- When extraction cannot be validated, we route to `needs_review` instead of guessing.
