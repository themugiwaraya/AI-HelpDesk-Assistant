"""Application configuration and environment settings."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from app.exceptions import ConfigurationError

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

_ENV_TO_FIELD: dict[str, str] = {
    "GEMINI_API_KEY": "gemini_api_key",
    "GEMINI_MODEL": "gemini_model",
    "DATABASE_PATH": "database_path",
    "LLM_TIMEOUT_SECONDS": "llm_timeout_seconds",
    "LLM_MAX_RETRIES": "llm_max_retries",
    "LLM_MAX_CONCURRENCY": "llm_max_concurrency",
    "LLM_REQUESTS_PER_MINUTE": "llm_requests_per_minute",
    "CACHE_TTL_SECONDS": "cache_ttl_seconds",
    "MAX_PENDING_REQUESTS": "max_pending_requests",
    "STALE_PROCESSING_SECONDS": "stale_processing_seconds",
    "LOG_LEVEL": "log_level",
    "LOCAL_DEMO_MODE": "local_demo_mode",
}

_KNOWN_KEYS_LOWER: dict[str, str] = {
    **{env_key.lower(): field_name for env_key, field_name in _ENV_TO_FIELD.items()},
    **{field_name.lower(): field_name for field_name in _ENV_TO_FIELD.values()},
}


class Settings(BaseModel):
    """Validated runtime settings with safe conservative defaults.

    Supports loading from environment variables, `.env` files, and explicit
    override mappings (such as Streamlit `st.secrets`) without requiring
    Streamlit as a backend dependency.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    gemini_api_key: SecretStr | None = Field(default=None, repr=False)
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1)
    database_path: Path = Field(default=Path("data/helpdesk.db"))
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_max_concurrency: int = Field(default=3, ge=1, le=50)
    llm_requests_per_minute: int = Field(default=15, ge=1, le=10000)
    cache_ttl_seconds: int = Field(default=3600, ge=0, le=604800)
    max_pending_requests: int = Field(default=50, ge=1, le=10000)
    stale_processing_seconds: float = Field(default=120.0, gt=0.0, le=86400.0)
    log_level: LogLevel = Field(default="INFO")
    local_demo_mode: bool = Field(
        default=False,
        description="Enable full local ticket history access (local single-user demo only).",
    )

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _normalize_api_key(cls, value: Any) -> SecretStr | None:
        if value is None:
            return None
        if isinstance(value, SecretStr):
            raw = value.get_secret_value().strip()
            return SecretStr(raw) if raw else None
        if isinstance(value, str):
            stripped = value.strip()
            return SecretStr(stripped) if stripped else None
        raise ValueError("GEMINI_API_KEY must be a string or null")

    @field_validator("gemini_model", mode="before")
    @classmethod
    def _normalize_model(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("GEMINI_MODEL must be a string")
        stripped = value.strip()
        if not stripped:
            raise ValueError("GEMINI_MODEL cannot be empty")
        return stripped

    @field_validator("database_path", mode="before")
    @classmethod
    def _normalize_database_path(cls, value: Any) -> Path:
        if isinstance(value, Path):
            path_str = str(value).strip()
        elif isinstance(value, str):
            path_str = value.strip()
        else:
            raise ValueError("DATABASE_PATH must be a path or string")
        if not path_str:
            raise ValueError("DATABASE_PATH cannot be empty")
        return Path(path_str)

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("LOG_LEVEL must be a string")
        return value.strip().upper()

    @property
    def has_gemini_api_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return (
            self.gemini_api_key is not None
            and bool(self.gemini_api_key.get_secret_value().strip())
        )

    def require_gemini_api_key(self) -> str:
        """Return the configured Gemini API key or raise ConfigurationError."""
        if not self.has_gemini_api_key or self.gemini_api_key is None:
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in the "
                "environment, .env file, or Streamlit secrets before running analysis."
            )
        return self.gemini_api_key.get_secret_value()


def _extract_known_values(
    source: Mapping[str, Any],
    *,
    allow_clear_api_key: bool = False,
) -> dict[str, Any]:
    """Extract recognized setting fields from a flat or one-level nested mapping."""
    extracted: dict[str, Any] = {}

    def _collect(mapping: Mapping[str, Any], overwrite: bool) -> None:
        for key, value in mapping.items():
            if not isinstance(key, str):
                continue
            field_name = _KNOWN_KEYS_LOWER.get(key.strip().lower())
            if field_name is None:
                continue
            if not overwrite and field_name in extracted:
                continue
            if value is None:
                if allow_clear_api_key and field_name == "gemini_api_key":
                    extracted[field_name] = None
                continue
            if isinstance(value, str) and not value.strip():
                if allow_clear_api_key and field_name == "gemini_api_key":
                    extracted[field_name] = None
                continue
            extracted[field_name] = value

    _collect(source, overwrite=True)
    for value in source.values():
        if isinstance(value, Mapping):
            _collect(value, overwrite=False)

    return extracted


def load_settings(
    overrides: Mapping[str, Any] | None = None,
    *,
    env_file: str | Path | None = ".env",
    load_env: bool = True,
) -> Settings:
    """Load settings from optional `.env`, process environment, and explicit overrides.

    Precedence (lowest to highest):
    1. Model defaults
    2. `.env` file (when `load_env=True` and file exists)
    3. Process environment variables (`os.environ`)
    4. Explicit `overrides` mapping (e.g., `dict(st.secrets)` from Streamlit UI)
    """
    merged: dict[str, Any] = {}

    if load_env and env_file is not None:
        env_path = Path(env_file)
        if env_path.is_file():
            raw_dotenv = dotenv_values(env_path)
            merged.update(_extract_known_values(raw_dotenv))

    merged.update(_extract_known_values(os.environ))

    if overrides is not None:
        merged.update(_extract_known_values(overrides, allow_clear_api_key=True))

    return Settings(**merged)
