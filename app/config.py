"""All configuration, read from environment variables / .env via pydantic-settings.

Nothing else in the app reads os.environ directly: import `get_settings()` instead.
"""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://invoiceops:invoiceops@localhost:5432/invoiceops"

    llm_provider: Literal["ollama", "anthropic"] = "ollama"
    model_name: str = "qwen2.5:7b"
    ollama_host: str = "http://localhost:11434"
    anthropic_api_key: SecretStr | None = None
    llm_timeout_seconds: float = 120.0

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Settings are read once per process. Tests build `Settings(...)` directly instead."""
    return Settings()
