"""Phase 9 'Done when': approve an invoice through the UI's own client and see one payment.

The UI client talks HTTP to the real FastAPI app (in-process), the same path the Streamlit pages
use. Nothing here touches the database except to count payments."""

from decimal import Decimal

import pytest

from tests.integration.test_api_approval import api  # noqa: F401  (fixture)
from tests.integration.test_workflow import (
    checkpointer,  # noqa: F401  (fixture the api fixture needs)
    first,
    payments_count,
    process,
)
from ui.api import ApiClient, ApiError
from ui.logic import OPEN_STATUSES, sort_queue


def ui_client(test_client, role: str = "clerk", user: str = "pat") -> ApiClient:  # type: ignore[no-untyped-def]
    return ApiClient("piedmont", user, role, http=test_client)


def test_approving_in_the_ui_posts_the_payment_exactly_once(api: tuple) -> None:  # noqa: F811
    client, runner, records, pdfs, engine = api
    invoice_id, _ = process(runner, engine, pdfs / first(records, "clean")["file"])
    ui = ui_client(client)
    assert invoice_id in [i["id"] for i in ui.invoices() if i["status"] in OPEN_STATUSES]
    before = payments_count(engine)
    first_click = ui.approve(invoice_id, None)
    double_click = ui.approve(invoice_id, None)
    assert first_click["status"] == double_click["status"] == "paid"
    assert payments_count(engine) == before + 1
    detail = ui.invoice(invoice_id)
    assert len(detail["payments"]) == 1 and detail["status"] == "paid"
    assert invoice_id not in [i["id"] for i in ui.invoices() if i["status"] in OPEN_STATUSES]
    with pytest.raises(ApiError) as late:  # finished invoices can no longer be corrected
        ui.correct(invoice_id, "total", "1", None)
    assert late.value.status_code == 409


def test_the_ui_cannot_get_around_the_approval_tier(api: tuple) -> None:  # noqa: F811
    client, runner, records, pdfs, engine = api
    invoice_id, _ = process(runner, engine, pdfs / first(records, "bank_mismatch")["file"])
    before = payments_count(engine)
    with pytest.raises(ApiError) as refused:
        ui_client(client, "clerk").approve(invoice_id, "looks fine")
    assert refused.value.status_code == 403
    with pytest.raises(ApiError) as no_reason:
        ui_client(client, "manager", "sam").approve(invoice_id, None)
    assert no_reason.value.status_code == 422
    assert payments_count(engine) == before


def test_a_correction_through_the_ui_is_listed_and_changes_nothing_else(api: tuple) -> None:  # noqa: F811
    client, runner, records, pdfs, engine = api
    invoice_id, _ = process(runner, engine, pdfs / first(records, "price_above_po")["file"])
    ui = ui_client(client)
    before = ui.invoice(invoice_id)
    ui.correct(invoice_id, "po_number", "PO-0001", "typo")
    after = ui.invoice(invoice_id)
    assert after["po_number"] == before["po_number"] and after["total"] == before["total"]
    assert after["status"] == before["status"]
    assert [(c["field"], c["new_value"]) for c in ui.corrections(invoice_id)] == [
        ("po_number", "PO-0001")
    ]
    assert Decimal(after["total"]) == Decimal(before["total"])


def test_the_real_queue_sorts_critical_problems_first(api: tuple) -> None:  # noqa: F811
    client, runner, records, pdfs, engine = api
    for scenario in ("clean", "price_above_po", "bank_mismatch"):
        process(runner, engine, pdfs / first(records, scenario)["file"])
    queue = sort_queue([i for i in ui_client(client).invoices() if i["status"] in OPEN_STATUSES])
    severities = [
        max(
            (e["severity"] for e in i["exceptions"]),
            key=["info", "warning", "critical"].index,
            default="none",
        )
        for i in queue
    ]
    ranking = {"critical": 0, "warning": 1, "info": 2, "none": 3}
    assert [ranking[s] for s in severities] == sorted(ranking[s] for s in severities)
    assert severities[0] == "critical"
