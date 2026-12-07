from decimal import Decimal

from app.approval import ApprovalPolicy, approvals_satisfied, requirement_for, role_allows
from app.models import Role

POLICY = ApprovalPolicy(Decimal("10000"))
TWO = ApprovalPolicy(Decimal("10000"), two_approver_threshold=Decimal("5000"))


def test_a_small_clean_invoice_needs_one_clerk() -> None:
    r = requirement_for(Decimal("500"), [], POLICY)
    assert (r.role, r.approvers, r.comment_required, r.blocked) == (Role.CLERK, 1, False, False)


def test_the_threshold_itself_is_a_clerk_and_one_cent_over_is_a_manager() -> None:
    assert requirement_for(Decimal("10000.00"), [], POLICY).role == Role.CLERK
    assert requirement_for(Decimal("10000.01"), [], POLICY).role == Role.MANAGER


def test_a_critical_exception_needs_a_manager_and_a_reason() -> None:
    r = requirement_for(Decimal("50"), [("bank_details_changed", "critical")], POLICY)
    assert (r.role, r.comment_required, r.blocked) == (Role.MANAGER, True, False)


def test_warnings_alone_do_not_raise_the_bar() -> None:
    assert (
        requirement_for(Decimal("50"), [("price_above_po", "warning")], POLICY).role == Role.CLERK
    )


def test_injection_and_duplicates_are_blocked_outright() -> None:
    for kind in ("suspicious_content", "duplicate_invoice"):
        r = requirement_for(Decimal("50"), [(kind, "critical")], POLICY)
        assert r.blocked and r.blocked_reasons == (kind,)
        assert not approvals_satisfied(r, [("sam", Role.MANAGER)])


def test_two_approvers_above_the_second_threshold() -> None:
    assert requirement_for(Decimal("5000"), [], TWO).approvers == 1
    assert requirement_for(Decimal("5000.01"), [], TWO).approvers == 2


def test_the_same_person_twice_is_one_approver() -> None:
    r = requirement_for(Decimal("6000"), [], TWO)
    assert not approvals_satisfied(r, [("pat", Role.CLERK), ("pat", Role.CLERK)])
    assert approvals_satisfied(r, [("pat", Role.CLERK), ("lee", Role.CLERK)])


def test_a_clerk_approval_does_not_count_when_a_manager_is_required() -> None:
    r = requirement_for(Decimal("20000"), [], TWO)
    assert not approvals_satisfied(r, [("pat", Role.CLERK), ("lee", Role.CLERK)])
    assert approvals_satisfied(r, [("sam", Role.MANAGER), ("kim", Role.MANAGER)])


def test_roles() -> None:
    assert role_allows(Role.MANAGER, Role.MANAGER) and role_allows(Role.MANAGER, Role.CLERK)
    assert role_allows(Role.CLERK, Role.CLERK) and not role_allows(Role.CLERK, Role.MANAGER)
