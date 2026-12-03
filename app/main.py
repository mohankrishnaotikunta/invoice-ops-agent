"""FastAPI application. Phase 0: health endpoint and request-id logging only."""

import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response

from app.config import get_settings
from app.log import bind_contextvars, clear_contextvars, configure_logging, get_logger

configure_logging(get_settings().log_level)
log = get_logger(__name__)

app = FastAPI(title="InvoiceOps Agent", version="0.1.0")


@app.middleware("http")
async def request_id_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give every request an id (or reuse the caller's) and put it on every log line."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    clear_contextvars()
    bind_contextvars(request_id=request_id)
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    log.info(
        "http_request", method=request.method, path=request.url.path, status=response.status_code
    )
    return response


@app.get("/health")
def health() -> dict[str, str]:
    settings = get_settings()
    return {"status": "ok", "llm_provider": settings.llm_provider, "model": settings.model_name}
