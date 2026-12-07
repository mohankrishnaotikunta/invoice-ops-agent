"""The single gateway for every LLM call in the app.

`LLMClient.complete_json(prompt, schema)` asks the model for JSON matching a Pydantic schema and
returns the validated object. The base class does the parts every provider shares, so they can
never be forgotten:
  - time the call, estimate its cost, and log model / tokens in+out / latency ms / cost
  - validate the reply against the schema (invalid replies raise LLMOutputError, never pass through)

Each provider subclass only implements `_call()`: send the prompt, return text + token counts.
Prompts may carry page images (PNG bytes) for vision models: the scanned-invoice fallback.
The LLM only ever returns data. It has no tools, so it cannot approve or pay anything.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import anthropic
import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.log import get_logger

log = get_logger(__name__)

# USD per million tokens (input, output), first-party Anthropic API list prices, Nov 2026.
# Used only for cost *estimates* in logs and eval reports. Never used to decide anything.
ANTHROPIC_PRICES_PER_MTOK: dict[str, tuple[Decimal, Decimal]] = {
    "claude-opus-5-5": (Decimal("4.00"), Decimal("20.00")),
    "claude-sonnet-5-5": (Decimal("2.00"), Decimal("10.00")),
    "claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50")),
}
_MILLION = Decimal(1_000_000)


class LLMError(Exception):
    """The provider could not be reached or refused the request."""


class LLMOutputError(LLMError):
    """The model replied, but the reply is not valid JSON for the requested schema.

    Callers (Phase 4 extraction) retry once with `error` appended to the prompt.
    """

    def __init__(self, raw_text: str, error: str, usage: LLMUsage | None = None) -> None:
        super().__init__(error)
        self.raw_text = raw_text
        self.error = error
        self.usage = usage  # the failed call still cost tokens; callers count them


@dataclass(frozen=True)
class RawCompletion:
    """What a provider returns before validation."""

    text: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class LLMUsage:
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    est_cost_usd: Decimal | None  # None when we have no price for the model


@dataclass(frozen=True)
class LLMResult[T: BaseModel]:
    value: T
    raw_text: str
    usage: LLMUsage


def estimate_cost(
    provider: str, model: str, input_tokens: int, output_tokens: int
) -> Decimal | None:
    if provider == "ollama":
        return Decimal("0")  # runs locally
    prices = ANTHROPIC_PRICES_PER_MTOK.get(model)
    if prices is None:
        return None
    in_price, out_price = prices
    return (input_tokens * in_price + output_tokens * out_price) / _MILLION


class LLMClient(ABC):
    provider: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    def complete_json[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        system: str | None = None,
        images: Sequence[bytes] = (),
    ) -> LLMResult[T]:
        """`images`: PNG bytes shown to the model with the prompt (vision models only)."""
        start = time.perf_counter()
        raw = self._call(prompt, schema, system, images)
        latency_ms = int((time.perf_counter() - start) * 1000)

        usage = LLMUsage(
            provider=self.provider,
            model=self.model,
            input_tokens=raw.input_tokens,
            output_tokens=raw.output_tokens,
            latency_ms=latency_ms,
            est_cost_usd=estimate_cost(
                self.provider, self.model, raw.input_tokens, raw.output_tokens
            ),
        )
        log.info(
            "llm_call",
            provider=usage.provider,
            model=usage.model,
            schema=schema.__name__,
            images=len(images),
            tokens_in=usage.input_tokens,
            tokens_out=usage.output_tokens,
            latency_ms=usage.latency_ms,
            est_cost_usd=str(usage.est_cost_usd) if usage.est_cost_usd is not None else None,
        )

        try:
            value = schema.model_validate_json(raw.text)
        except ValidationError as exc:
            log.warning("llm_output_invalid", schema=schema.__name__, error=str(exc))
            raise LLMOutputError(raw.text, str(exc), usage) from exc
        return LLMResult(value=value, raw_text=raw.text, usage=usage)

    @abstractmethod
    def _call(
        self,
        prompt: str,
        schema: type[BaseModel],
        system: str | None,
        images: Sequence[bytes] = (),
    ) -> RawCompletion:
        """Send one request to the provider and return the raw text and token counts."""


class OllamaClient(LLMClient):
    """Local model via Ollama's /api/chat, with the JSON schema passed as `format`."""

    provider = "ollama"

    def __init__(
        self,
        model: str,
        host: str,
        timeout_seconds: float = 120.0,
        transport: httpx.BaseTransport | None = None,  # tests inject a fake transport
    ) -> None:
        super().__init__(model)
        self._http = httpx.Client(base_url=host, timeout=timeout_seconds, transport=transport)

    def _call(
        self,
        prompt: str,
        schema: type[BaseModel],
        system: str | None,
        images: Sequence[bytes] = (),
    ) -> RawCompletion:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        user: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user["images"] = [base64.b64encode(image).decode("ascii") for image in images]
        messages.append(user)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "format": schema.model_json_schema(),
            "stream": False,
            "options": {"temperature": 0},
        }
        try:
            response = self._http.post("/api/chat", json=body)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        data = response.json()
        return RawCompletion(
            text=data["message"]["content"],
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
        )


class AnthropicClient(LLMClient):
    """Claude via the Anthropic SDK, using structured outputs (`messages.parse`)."""

    provider = "anthropic"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        client: Any | None = None,  # tests inject a fake SDK client
    ) -> None:
        super().__init__(model)
        # With no api_key the SDK falls back to ANTHROPIC_API_KEY or an `ant auth login` profile.
        self._client = client or anthropic.Anthropic(api_key=api_key, timeout=timeout_seconds)

    def _call(
        self,
        prompt: str,
        schema: type[BaseModel],
        system: str | None,
        images: Sequence[bytes] = (),
    ) -> RawCompletion:
        content: list[dict[str, Any]] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(image).decode("ascii"),
                },
            }
            for image in images
        ]
        content.append({"type": "text", "text": prompt})
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 16000,
            "messages": [{"role": "user", "content": content}],
            "output_format": schema,
        }
        if system:
            kwargs["system"] = system
        try:
            response = self._client.messages.parse(**kwargs)
        except anthropic.APIError as exc:
            raise LLMError(f"Anthropic request failed: {exc}") from exc
        except ValidationError as exc:
            # The SDK validates while parsing; surface it the same way as our own validation.
            raise LLMOutputError("", str(exc)) from exc

        if response.stop_reason == "refusal":
            raise LLMError("Anthropic model refused the request")
        text = next((b.text for b in response.content if b.type == "text"), "")
        return RawCompletion(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """Pick the provider from config. This is the only place that decides which LLM is used."""
    settings = settings or get_settings()
    if settings.llm_provider == "anthropic":
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        return AnthropicClient(
            settings.model_name, api_key=key, timeout_seconds=settings.llm_timeout_seconds
        )
    return OllamaClient(
        settings.model_name, settings.ollama_host, timeout_seconds=settings.llm_timeout_seconds
    )


def get_vision_client(settings: Settings | None = None) -> LLMClient | None:
    """The model that reads page images when OCR is too poor to trust, or None if there is none.

    Claude reads images natively, so with the anthropic provider it is the main client. With
    Ollama it is a separate local vision model, used only if VISION_MODEL_NAME is set."""
    settings = settings or get_settings()
    if settings.llm_provider == "anthropic":
        return get_llm_client(settings)
    if not settings.vision_model_name:
        return None
    return OllamaClient(
        settings.vision_model_name,
        settings.ollama_host,
        timeout_seconds=settings.llm_timeout_seconds,
    )


# ---------------------------------------------------------------- record / replay


def response_key(
    model: str,
    system: str | None,
    prompt: str,
    schema: type[BaseModel],
    images: Sequence[bytes] = (),
) -> str:
    """Identifies one LLM request. Change the prompt, schema or images and the key changes.

    The full JSON schema is part of the key (not just the class name), because field
    descriptions and required-ness are part of what the model is asked."""
    schema_json = json.dumps(schema.model_json_schema(), sort_keys=True)
    parts = [model, system or "", prompt, schema_json]
    parts += [hashlib.sha256(image).hexdigest() for image in images]
    payload = json.dumps(parts, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RecordingClient(LLMClient):
    """Wraps a real client and saves every raw response to a JSON file, keyed by request.

    Record-or-replay: a request already in the file is answered from it without calling the
    model, so the file doubles as a response cache (start from an empty file to re-record).
    A changed prompt, schema or image is a new key, so the cache never returns a stale answer."""

    def __init__(self, inner: LLMClient, path: Path) -> None:
        super().__init__(inner.model)
        self.provider = inner.provider
        self.inner = inner
        self.path = path
        self.recorded: dict[str, dict[str, Any]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def _call(
        self,
        prompt: str,
        schema: type[BaseModel],
        system: str | None,
        images: Sequence[bytes] = (),
    ) -> RawCompletion:
        key = response_key(self.model, system, prompt, schema, images)
        if key in self.recorded:
            entry = self.recorded[key]
            return RawCompletion(entry["text"], entry["input_tokens"], entry["output_tokens"])
        raw = self.inner._call(prompt, schema, system, images)
        self.recorded[key] = {
            "text": raw.text,
            "input_tokens": raw.input_tokens,
            "output_tokens": raw.output_tokens,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file then swap it in, so a failed write (e.g. disk full) can never
        # leave an empty, unparseable cache behind.
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(self.recorded, indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        tmp.replace(self.path)
        return raw


class ReplayClient(LLMClient):
    """Serves recorded responses. Never touches the network, so tests and CI cost nothing."""

    def __init__(self, path: Path, model: str, provider: str = "ollama") -> None:
        super().__init__(model)
        self.provider = provider
        self.recorded: dict[str, dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))

    def _call(
        self,
        prompt: str,
        schema: type[BaseModel],
        system: str | None,
        images: Sequence[bytes] = (),
    ) -> RawCompletion:
        entry = self.recorded.get(response_key(self.model, system, prompt, schema, images))
        if entry is None:
            raise LLMError("no recorded response for this request (prompt changed? re-record)")
        return RawCompletion(entry["text"], entry["input_tokens"], entry["output_tokens"])
