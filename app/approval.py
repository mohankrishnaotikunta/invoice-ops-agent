"""Who may approve an invoice, and how many approvals it needs. Plain Python, no database.

The LLM never appears here. The rules:

- `suspicious_content` and `duplicate_invoice` BLOCK approval: the invoice can only be rejected
  (or corrected and re-checked). A person cannot click through them.
- A total above the tenant's manager threshold, or any critical exception, needs a manager.
- A critical exception also needs a written reason from the approver (an override is on record).
- Some tenants need two different approvers above a second threshold.
- A manager can do anything a clerk can; a clerk cannot do what needs a manager.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from app.models import ExceptionType, Role, Severity

BLOCKING_TYPES = frozenset({ExceptionType.SUSPICIOUS_CONTENT, ExceptionType.DUPLICATE_INVOICE})


@dataclass(frozen=True)
class ApprovalPolicy:
    manager_threshold: Decimal  # total strictly above this needs a manager
    two_approver_threshold: Decimal | None = None  # total strictly above this needs two approvers


@dataclass(frozen=True)
class Requirement:
    role: Role  # lowest role that may approve
    approvers: int  # distinct approvers needed
    comment_required: bool  # an override of a critical exception needs a reason
    blocked_reasons: tuple[str, ...]  # non-empty: cannot be approved at all

    @property
    def blocked(self) -> bool:
        return bool(self.blocked_reasons)


def requirement_for(
    total: Decimal,
    exceptions: Iterable[tuple[str, str]],  # (type, severity)
    policy: ApprovalPolicy,
) -> Requirement:
    found = list(exceptions)
    blocked = tuple(sorted({t for t, _ in found if t in {b.value for b in BLOCKING_TYPES}}))
    critical = any(sev == Severity.CRITICAL for _, sev in found)
    needs_manager = critical or total > policy.manager_threshold
    two = policy.two_approver_threshold is not None and total > policy.two_approver_threshold
    return Requirement(
        role=Role.MANAGER if needs_manager else Role.CLERK,
        approvers=2 if two else 1,
        comment_required=critical,
        blocked_reasons=blocked,
    )


def role_allows(actual: Role, needed: Role) -> bool:
    return actual == Role.MANAGER or needed == Role.CLERK


def approvals_satisfied(requirement: Requirement, approved_by: Iterable[tuple[str, Role]]) -> bool:
    """True when enough distinct approvers, each holding a sufficient role, have approved."""
    people = {name for name, role in approved_by if role_allows(Role(role), requirement.role)}
    return not requirement.blocked and len(people) >= requirement.approvers
