"""The money type for every schema the LLM fills in.

`Money` is a plain `Decimal` in Python, so arithmetic is exact. In the JSON schema sent to the
LLM it is advertised as a JSON *number*. Without this, Pydantic advertises Decimal as
"number or string", and a local model happily returns strings like "$1,284.50", which we would
then have to guess how to parse (is "1.284,50" European?). We never guess: the model must send a
number, and Pydantic parses that number's text straight into a Decimal (no float rounding).
"""

from decimal import Decimal
from typing import Annotated

from pydantic import WithJsonSchema

Money = Annotated[Decimal, WithJsonSchema({"type": "number"})]
