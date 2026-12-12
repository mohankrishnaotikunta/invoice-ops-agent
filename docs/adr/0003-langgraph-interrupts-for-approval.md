# 3. LangGraph interrupts for the approval step

Status: accepted

## Context
Every invoice needs a human decision before payment, and that decision can arrive hours later,
after a restart. The rule is: no payment without an approval row.

## Decision
The workflow is a LangGraph graph with a Postgres checkpointer, compiled with
`interrupt_before=["post_payment"]`. It runs until the decision step, saves its state, and stops.
Approving records a row in `approvals` and resumes the saved graph; `post_payment` then re-checks
the approval rows itself before calling the ERP.

## Consequences
- The pause is part of the graph, so there is no code path from extraction to payment that skips
  the human step; the payment step also refuses without enough approvals (defence in depth).
- State survives restarts and a second resume is a no-op.
- The approval tier (clerk, manager, two approvers) is enforced in the service layer from the
  caller's role, not in the UI.
- Cost: a dependency on LangGraph checkpoint tables and their serialization format.
