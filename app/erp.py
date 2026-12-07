"""The ERP as the workflow sees it.

`ERPAdapter` is the only thing the workflow knows about an ERP. Piedmont's is the mock ERP over
HTTP (`MockErpAdapter`); a client whose ERP is a folder of CSV exports gets another adapter
(`app/erp_csv.py`) and the workflow does not change.

Reads and the payment call retry with exponential backoff; when the last attempt fails the
adapter raises `ErpUnavailable` and the workflow routes the invoice to `erp_unavailable`. It never
guesses what the ERP would have said.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_none,
)

from app.log import get_logger

log = get_logger(__name__)

TIMEOUT_SECONDS = 3.0
ATTEMPTS = 3


class ErpUnavailable(Exception):
    """The ERP did not answer correctly after all retries."""


class ErpRejected(Exception):
    """The ERP answered and refused (for example: the Idempotency-Key was used for a different
    payment). Retrying cannot help, so this is not retried and not treated as 'unavailable'."""


@dataclass(frozen=True)
class ErpPOLine:
    sku: str
    description: str
    quantity: int
    unit_price: Decimal


@dataclass(frozen=True)
class ErpPurchaseOrder:
    po_number: str
    vendor_id: int
    status: str
    currency: str
    lines: tuple[ErpPOLine, ...]


@dataclass(frozen=True)
class ErpVendor:
    bank_last4: str | None
    phone: str | None  # the number on file, for call-backs; never a number from an invoice


@dataclass(frozen=True)
class ErpPayment:
    payment_ref: str
    replayed: bool


class ERPAdapter(Protocol):
    def get_purchase_order(self, po_number: str) -> ErpPurchaseOrder | None: ...

    def get_received_quantities(self, po_number: str) -> dict[str, int]:
        """Total quantity received so far, by SKU (case-folded)."""
        ...

    def get_vendor(self, vendor_id: int) -> ErpVendor | None: ...

    def post_payment(
        self, idempotency_key: str, invoice_id: int, vendor_id: int, amount: Decimal, currency: str
    ) -> ErpPayment: ...


class _Retryable(Exception):
    """Internal: a failure worth retrying (timeout, connection error, 5xx)."""


def _log_retry(state: RetryCallState) -> None:
    outcome = state.outcome
    log.warning(
        "erp_retry",
        attempt=state.attempt_number,
        error=str(outcome.exception()) if outcome else None,
    )


class MockErpAdapter:
    """Talks to the mock ERP service. `client` can be injected (tests pass a TestClient).
    `backoff_seconds` is the first wait; it doubles each retry (0 in tests)."""

    def __init__(
        self,
        base_url: str,
        client: httpx.Client | None = None,
        backoff_seconds: float = 0.5,
        attempts: int = ATTEMPTS,
    ) -> None:
        # 3 s timeout on the client we build; an injected client (tests) brings its own.
        self._client = client or httpx.Client(base_url=base_url, timeout=TIMEOUT_SECONDS)
        self._backoff = backoff_seconds
        self._attempts = attempts

    def _request(
        self, method: str, path: str, *, headers: dict[str, str] | None = None, json: object = None
    ) -> httpx.Response:
        """One logical call with retries. Returns the final response for 2xx/4xx (4xx other than
        404 are the caller's to interpret); raises ErpUnavailable once the attempts run out."""

        @retry(
            retry=retry_if_exception_type(_Retryable),
            stop=stop_after_attempt(self._attempts),
            wait=(wait_exponential(multiplier=self._backoff) if self._backoff else wait_none()),
            before_sleep=_log_retry,
            reraise=True,
        )
        def attempt() -> httpx.Response:
            try:
                response = self._client.request(method, path, headers=headers, json=json)
            except httpx.HTTPError as exc:  # timeout, connection refused, ...
                raise _Retryable(f"{exc.__class__.__name__}: {exc}") from exc
            if response.status_code >= 500:
                raise _Retryable(f"HTTP {response.status_code}")
            return response

        try:
            return attempt()
        except _Retryable as exc:
            raise ErpUnavailable(
                f"{method} {path} failed after {self._attempts} attempts: {exc}"
            ) from exc

    def get_purchase_order(self, po_number: str) -> ErpPurchaseOrder | None:
        response = self._request("GET", f"/po/{po_number}")
        if response.status_code == 404:
            return None
        self._expect_ok(response)
        body = response.json()
        return ErpPurchaseOrder(
            po_number=body["po_number"],
            vendor_id=body["vendor_id"],
            status=body["status"],
            currency=body["currency"],
            lines=tuple(
                ErpPOLine(
                    sku=line["sku"],
                    description=line["description"],
                    quantity=line["quantity"],
                    unit_price=Decimal(str(line["unit_price"])),
                )
                for line in body["lines"]
            ),
        )

    def get_received_quantities(self, po_number: str) -> dict[str, int]:
        response = self._request("GET", f"/receipts/{po_number}")
        if response.status_code == 404:
            return {}
        self._expect_ok(response)
        received: dict[str, int] = {}
        for row in response.json():
            key = row["sku"].casefold().strip()
            received[key] = received.get(key, 0) + int(row["quantity_received"])
        return received

    def get_vendor(self, vendor_id: int) -> ErpVendor | None:
        response = self._request("GET", f"/vendors/{vendor_id}")
        if response.status_code == 404:
            return None
        self._expect_ok(response)
        body = response.json()
        return ErpVendor(str(body["bank_account_last4"]), body.get("phone"))

    def post_payment(
        self, idempotency_key: str, invoice_id: int, vendor_id: int, amount: Decimal, currency: str
    ) -> ErpPayment:
        """Post a payment. The same key always returns the same payment, so retrying after a
        timeout (when the payment may or may not have been created) can never pay twice."""
        response = self._request(
            "POST",
            "/payments",
            headers={"Idempotency-Key": idempotency_key},
            json={
                "invoice_id": invoice_id,
                "vendor_id": vendor_id,
                "amount": str(amount),
                "currency": currency,
            },
        )
        if response.status_code == 409:
            raise ErpRejected("the Idempotency-Key was already used for a different payment")
        if response.status_code == 422:
            raise ErpRejected(f"the ERP refused the payment: {response.text[:200]}")
        self._expect_ok(response)
        body = response.json()
        return ErpPayment(
            payment_ref=body["payment_ref"],
            replayed=response.status_code == 200
            or response.headers.get("Idempotent-Replayed") == "true",
        )

    @staticmethod
    def _expect_ok(response: httpx.Response) -> None:
        if response.status_code >= 400:
            raise ErpRejected(
                f"unexpected ERP answer HTTP {response.status_code}: {response.text[:200]}"
            )
