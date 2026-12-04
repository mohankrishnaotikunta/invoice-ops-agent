"""LLMClient tests. No real model is called: Ollama gets a fake HTTP transport,
Anthropic gets a fake SDK client."""

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import BaseModel
from structlog.testing import capture_logs

from app.config import Settings
from app.llm import (
    AnthropicClient,
    LLMError,
    LLMOutputError,
    OllamaClient,
    RecordingClient,
    ReplayClient,
    estimate_cost,
    get_llm_client,
)


class Item(BaseModel):
    name: str
    amount: Decimal


def ollama_with_reply(content: str, status: int = 200) -> tuple[OllamaClient, list[dict]]:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        body = {"message": {"content": content}, "prompt_eval_count": 50, "eval_count": 10}
        return httpx.Response(status, json=body)

    client = OllamaClient("qwen2.5:7b", "http://ollama", transport=httpx.MockTransport(handler))
    return client, seen


def test_ollama_returns_validated_object_and_logs_usage() -> None:
    client, seen = ollama_with_reply('{"name": "gauze", "amount": "12.50"}')
    with capture_logs() as logs:
        result = client.complete_json("extract", Item, system="be precise")

    assert result.value == Item(name="gauze", amount=Decimal("12.50"))
    assert result.usage.input_tokens == 50
    assert result.usage.output_tokens == 10
    assert result.usage.est_cost_usd == Decimal("0")

    request = seen[0]
    assert request["model"] == "qwen2.5:7b"
    assert request["format"]["properties"].keys() == {"name", "amount"}
    assert request["messages"][0] == {"role": "system", "content": "be precise"}

    call_log = next(entry for entry in logs if entry["event"] == "llm_call")
    for field in ("model", "tokens_in", "tokens_out", "latency_ms", "est_cost_usd"):
        assert field in call_log


def test_invalid_json_raises_output_error_with_raw_text() -> None:
    client, _ = ollama_with_reply('{"name": "gauze"}')  # amount missing
    with pytest.raises(LLMOutputError) as exc_info:
        client.complete_json("extract", Item)
    assert exc_info.value.raw_text == '{"name": "gauze"}'
    assert "amount" in exc_info.value.error


def test_not_json_at_all_raises_output_error() -> None:
    client, _ = ollama_with_reply("Sure! Here is the invoice...")
    with pytest.raises(LLMOutputError):
        client.complete_json("extract", Item)


def test_ollama_http_error_raises_llm_error() -> None:
    client, _ = ollama_with_reply("", status=500)
    with pytest.raises(LLMError):
        client.complete_json("extract", Item)


class FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    def parse(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def fake_anthropic_response(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=1_000, output_tokens=200),
    )


def test_anthropic_returns_validated_object_and_cost() -> None:
    messages = FakeMessages(fake_anthropic_response('{"name": "gloves", "amount": "3.10"}'))
    client = AnthropicClient("claude-opus-5-5", client=SimpleNamespace(messages=messages))

    result = client.complete_json("extract", Item, system="sys")

    assert result.value.name == "gloves"
    assert messages.kwargs["output_format"] is Item
    assert messages.kwargs["system"] == "sys"
    # 1,000 in * $4/M + 200 out * $20/M = 0.004 + 0.004
    assert result.usage.est_cost_usd == Decimal("0.008")


def test_anthropic_refusal_raises() -> None:
    messages = FakeMessages(fake_anthropic_response("", stop_reason="refusal"))
    client = AnthropicClient("claude-opus-5-5", client=SimpleNamespace(messages=messages))
    with pytest.raises(LLMError):
        client.complete_json("extract", Item)


def test_estimate_cost_unknown_model_is_none() -> None:
    assert estimate_cost("anthropic", "some-future-model", 10, 10) is None


def test_factory_picks_provider_from_config() -> None:
    ollama = get_llm_client(Settings(_env_file=None, llm_provider="ollama"))
    assert isinstance(ollama, OllamaClient)
    claude = get_llm_client(
        Settings(
            _env_file=None,
            llm_provider="anthropic",
            model_name="claude-opus-5-5",
            anthropic_api_key="sk-test",
        )
    )
    assert isinstance(claude, AnthropicClient)
    assert claude.model == "claude-opus-5-5"


def test_recording_client_records_then_replays(tmp_path: Path) -> None:
    client, seen = ollama_with_reply('{"name": "gauze", "amount": "12.50"}')
    path = tmp_path / "rec.json"
    recorder = RecordingClient(client, path)
    first = recorder.complete_json("extract", Item)
    again = recorder.complete_json("extract", Item)  # cached: no second HTTP call
    assert first.value == again.value
    assert len(seen) == 1

    replay = ReplayClient(path, model="qwen2.5:7b")
    assert replay.complete_json("extract", Item).value == first.value
    with pytest.raises(LLMError, match="no recorded response"):
        replay.complete_json("a different prompt", Item)
