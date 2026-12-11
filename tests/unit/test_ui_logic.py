"""The review UI's ordering and labelling, and its API client (no Streamlit, no server)."""

import httpx
import pytest

from ui.api import ApiClient, ApiError
from ui.logic import approval_progress, queue_row, sort_queue, top_severity, verdict_label


def inv(id_: int, status: str = "exception", *severities: str, **extra: object) -> dict:
    return {
        "id": id_,
        "status": status,
        "exceptions": [{"type": f"t{n}", "severity": s} for n, s in enumerate(severities)],
        **extra,
    }


def test_the_queue_is_worst_first_then_oldest_first() -> None:
    queue = [
        inv(1, "awaiting_approval"),
        inv(2, "exception", "warning"),
        inv(3, "exception", "critical", "info"),
        inv(4, "exception", "warning"),
        inv(5, "needs_review"),
    ]
    assert [i["id"] for i in sort_queue(queue)] == [3, 2, 4, 5, 1]


def test_top_severity() -> None:
    assert top_severity(inv(1, "exception", "info", "critical")) == "critical"
    assert top_severity(inv(1, "awaiting_approval")) == "none"
    assert top_severity(inv(1, "needs_review")) == "warning"
    assert top_severity(inv(1, "erp_unavailable")) == "warning"


def test_queue_row_summarizes_without_inventing_values() -> None:
    row = queue_row(inv(7, "exception", "critical", invoice_number=None, total="10.00"))
    assert row["invoice"] == "(not read)" and row["problems"] == "t0" and row["total"] == "10.00"
    assert queue_row(inv(8, "awaiting_approval"))["problems"] == "none"


@pytest.mark.parametrize(
    ("decision", "approvals", "expected"),
    [
        (None, [], "not ready"),
        (
            {"route": "blocked", "blocked_reasons": ["suspicious_content"]},
            [],
            "Blocked: nobody can approve this (suspicious_content)",
        ),
        (
            {"route": "await_approval", "required_approvers": 2, "required_role": "clerk"},
            [{"decision": "approved"}],
            "1 of 2 approvals (clerk or above)",
        ),
        (
            {
                "route": "await_approval",
                "required_approvers": 1,
                "required_role": "manager",
                "comment_required": True,
            },
            [{"decision": "rejected"}],
            "0 of 1 approvals (manager or above, comment required)",
        ),
    ],
)
def test_approval_progress(decision: dict | None, approvals: list, expected: str) -> None:
    assert expected in approval_progress({"decision": decision, "approvals": approvals})


def fake_api(handler) -> ApiClient:  # type: ignore[no-untyped-def]
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api")
    return ApiClient("lowcountry", "pat", "clerk", http=http)


def test_the_client_sends_tenant_and_identity_on_every_call() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=[])

    api = fake_api(handler)
    api.invoices()
    api.corrections(3)
    for request in seen:
        assert request.headers["x-tenant"] == "lowcountry"
        assert (request.headers["x-user"], request.headers["x-role"]) == ("pat", "clerk")


def test_api_errors_carry_the_status_and_the_servers_reason() -> None:
    api = fake_api(lambda r: httpx.Response(403, json={"detail": "needs a manager"}))
    with pytest.raises(ApiError) as caught:
        api.approve(1, None)
    assert (caught.value.status_code, str(caught.value)) == (403, "needs a manager")


def test_an_unreachable_api_is_a_readable_error_not_a_crash() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError) as caught:
        fake_api(handler).dashboard()
    assert caught.value.status_code == 0 and "cannot reach the API" in str(caught.value)


def test_contract_verdicts_read_the_judges_yes_no_unclear() -> None:
    assert [verdict_label(v) for v in ("yes", "no", "unclear", None, "maybe")] == [
        "allowed",
        "not allowed",
        "unclear",
        "unclear",
        "unclear",
    ]
