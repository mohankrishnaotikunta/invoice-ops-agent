"""The review UI's only link to the system: the FastAPI backend. It never opens the database."""

import os
from typing import Any

import httpx

API_URL = os.environ.get("API_URL", "http://localhost:8000")


class ApiError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        return response.text or response.reason_phrase
    if isinstance(detail, list):  # validation errors
        return "; ".join(str(d.get("msg", d)) for d in detail)
    return detail if isinstance(detail, str) else str(detail)


class ApiClient:
    def __init__(
        self,
        tenant: str,
        user: str,
        role: str,
        base_url: str = API_URL,
        http: httpx.Client | None = None,
    ) -> None:
        self.http = http or httpx.Client(base_url=base_url, timeout=30)
        self.headers = {"X-Tenant": tenant, "X-User": user, "X-Role": role}

    def _request(self, method: str, path: str, **kw: Any) -> Any:
        try:
            response = self.http.request(method, path, headers=self.headers, **kw)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"cannot reach the API: {exc}") from exc
        if response.status_code >= 400:
            raise ApiError(response.status_code, _detail(response))
        return response.json()

    def invoices(self, status: str | None = None) -> list[dict[str, Any]]:
        params = {"status": status, "limit": 500} if status else {"limit": 500}
        return self._request("GET", "/invoices", params=params)

    def invoice(self, invoice_id: int) -> dict[str, Any]:
        return self._request("GET", f"/invoices/{invoice_id}")

    def approve(self, invoice_id: int, comment: str | None) -> dict[str, Any]:
        return self._request("POST", f"/invoices/{invoice_id}/approve", json={"comment": comment})

    def reject(self, invoice_id: int, comment: str | None) -> dict[str, Any]:
        return self._request("POST", f"/invoices/{invoice_id}/reject", json={"comment": comment})

    def retry(self, invoice_id: int) -> dict[str, Any]:
        return self._request("POST", f"/invoices/{invoice_id}/retry")

    def correct(
        self, invoice_id: int, field: str, new_value: str, reason: str | None
    ) -> dict[str, Any]:
        body = {"field": field, "new_value": new_value, "reason": reason}
        return self._request("POST", f"/invoices/{invoice_id}/correct", json=body)

    def corrections(self, invoice_id: int) -> list[dict[str, Any]]:
        return self._request("GET", f"/invoices/{invoice_id}/corrections")

    def dashboard(self) -> dict[str, Any]:
        return self._request("GET", "/dashboard")
