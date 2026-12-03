import pytest
from pydantic import ValidationError

from app.config import Settings


def test_defaults_use_local_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("LLM_PROVIDER", "MODEL_NAME", "OLLAMA_HOST", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "ollama"
    assert settings.model_name == "qwen2.5:7b"
    assert settings.anthropic_api_key is None


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("MODEL_NAME", "claude-opus-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "anthropic"
    assert settings.model_name == "claude-opus-5-5"
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-test"
    assert "sk-test" not in repr(settings)  # secret never printed


def test_unknown_provider_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
