from decimal import Decimal

import pytest
from pydantic import BaseModel, ValidationError

from app.money import Money


class Total(BaseModel):
    total: Money


def test_schema_advertises_a_plain_number() -> None:
    assert Total.model_json_schema()["properties"]["total"]["type"] == "number"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0.1", Decimal("0.1")), ("1284.50", Decimal("1284.50")), ("12345678901234.37", None)],
)
def test_json_number_parses_to_exact_decimal(raw: str, expected: Decimal | None) -> None:
    value = Total.model_validate_json(f'{{"total": {raw}}}').total
    assert isinstance(value, Decimal)
    assert value == (expected if expected is not None else Decimal(raw))


def test_formatted_currency_string_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Total.model_validate_json('{"total": "$1,284.50"}')
