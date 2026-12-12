"""All configuration, read from environment variables / .env via pydantic-settings.

Nothing else in the app reads os.environ directly: import `get_settings()` instead.
"""

from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # env_ignore_empty: `KEY=` with no value in .env means "use the default", not "empty string".
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    database_url: str = "postgresql+psycopg://invoiceops:invoiceops@localhost:5432/invoiceops"

    llm_provider: Literal["ollama", "anthropic"] = "ollama"
    model_name: str = "qwen2.5:7b"
    ollama_host: str = "http://localhost:11434"
    anthropic_api_key: SecretStr | None = None
    llm_timeout_seconds: float = 120.0

    # Scans: below this mean OCR word confidence (0-100), read the page image with a vision model.
    ocr_min_confidence: float = Field(default=60.0, ge=0.0, le=100.0)
    # Ollama vision model for the scan fallback, e.g. qwen2.5vl:7b. Unset = no vision fallback.
    # With LLM_PROVIDER=anthropic the main Claude model reads images itself.
    vision_model_name: str | None = None

    # Mock ERP: the service's own fault injection, and where the app finds it.
    erp_base_url: str = "http://localhost:8001"
    erp_failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    erp_failure_seed: int | None = None  # set for a reproducible sequence of faults
    erp_slow_seconds: float = 5.0
    # Invoices the ERP could not serve are retried automatically: this long after the last
    # attempt, at most this many times. A person can always press Retry in the review UI.
    erp_auto_retry_delay_seconds: float = Field(default=120.0, ge=0.0)
    erp_auto_retry_max: int = Field(default=3, ge=0)
    erp_auto_retry_enabled: bool = True

    # CI fails when the replayed extraction eval (evals/replay_eval.py) scores below this share of
    # (invoice, field) pairs correct.
    eval_min_extraction_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)

    # Contract clause embeddings (app/contracts.py): 384 dimensions, matches contract_chunks.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Deterministic checks (app/checks.py). Phase 9 moves these into per-client tenant config.
    # An invoice unit price may exceed the PO price by this many percent before it is an exception.
    price_tolerance_pct: Decimal = Field(default=Decimal("2"), ge=0)
    # The invoice's own arithmetic may be off by this much (dollars) before it is an exception.
    total_tolerance: Decimal = Field(default=Decimal("0.01"), ge=0)
    # An invoice total strictly above this needs a manager's approval; at or below, a clerk's.
    manager_approval_threshold: Decimal = Field(default=Decimal("10000"), gt=0)

    # Where received invoice files are kept so the workflow can read them (gitignored).
    upload_dir: str = "data/uploads"

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Settings are read once per process. Tests build `Settings(...)` directly instead."""
    return Settings()
