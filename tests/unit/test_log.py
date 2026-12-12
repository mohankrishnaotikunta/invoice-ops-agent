"""Every log line is one JSON object carrying the bound invoice and request ids."""

import json

from app.log import (
    bind_contextvars,
    bound_contextvars,
    clear_contextvars,
    configure_logging,
    get_logger,
)


def test_a_log_line_is_json_with_the_bound_ids(capsys) -> None:  # type: ignore[no-untyped-def]
    configure_logging("INFO")
    clear_contextvars()
    bind_contextvars(request_id="req-1")
    with bound_contextvars(invoice_id=42):
        get_logger("test").info("something_happened", amount="10.00")
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["event"] == "something_happened" and line["level"] == "info"
    assert line["invoice_id"] == 42 and line["request_id"] == "req-1" and line["amount"] == "10.00"
    assert "timestamp" in line
    clear_contextvars()


def test_the_invoice_id_is_gone_after_the_invoice_run(capsys) -> None:  # type: ignore[no-untyped-def]
    configure_logging("INFO")
    clear_contextvars()
    with bound_contextvars(invoice_id=7):
        pass
    get_logger("test").info("after")
    assert "invoice_id" not in json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_the_level_filters_quieter_lines(capsys) -> None:  # type: ignore[no-untyped-def]
    configure_logging("WARNING")
    get_logger("test").info("quiet")
    get_logger("test").warning("loud")
    out = capsys.readouterr().out
    assert "quiet" not in out and "loud" in out
    configure_logging("INFO")
