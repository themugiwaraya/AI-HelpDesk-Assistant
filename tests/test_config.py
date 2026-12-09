"""Tests for safe application configuration loading and secret masking."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings, load_settings
from app.exceptions import ConfigurationError


def test_default_settings_do_not_require_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings load cleanly without GEMINI_API_KEY so mock LLM tests can run."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = load_settings(load_env=False)

    assert settings.gemini_api_key is None
    assert settings.has_gemini_api_key is False
    assert settings.gemini_model == "gemini-2.5-flash"
    assert settings.database_path == Path("data/helpdesk.db")
    assert settings.llm_timeout_seconds == 30.0
    assert settings.llm_max_retries == 2
    assert settings.llm_max_concurrency == 3
    assert settings.llm_requests_per_minute == 15
    assert settings.cache_ttl_seconds == 3600
    assert settings.log_level == "INFO"
    assert settings.local_demo_mode is False


def test_missing_api_key_raises_clear_error_on_require(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attempting to require GEMINI_API_KEY without one raises ConfigurationError."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = load_settings(load_env=False)

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        settings.require_gemini_api_key()


def test_api_key_masked_in_repr_str_and_dumps() -> None:
    """API key must never appear in repr, str, or serialized model_dump output."""
    secret = "AIzaSyTestSecretKeyValue123456"
    settings = Settings(gemini_api_key=secret)

    assert settings.has_gemini_api_key is True
    assert settings.require_gemini_api_key() == secret
    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert secret not in repr(settings.gemini_api_key)
    assert secret not in str(settings.model_dump())
    assert secret not in str(settings.model_dump(mode="json"))


def test_load_settings_precedence_env_and_streamlit_secrets_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overrides (e.g. Streamlit secrets) override os.environ, which overrides .env."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=dotenv-key",
                "GEMINI_MODEL=gemini-2.0-flash",
                "LLM_REQUESTS_PER_MINUTE=10",
                "LOG_LEVEL=warning",
                "LOCAL_DEMO_MODE=true",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "20")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "45")

    streamlit_secrets_like = {
        "GEMINI_API_KEY": "secrets-key",
        "LLM_MAX_CONCURRENCY": 5,
        "unrelated_ui_section": {"theme": "dark"},
    }

    settings = load_settings(overrides=streamlit_secrets_like, env_file=env_file)

    assert settings.require_gemini_api_key() == "secrets-key"
    assert settings.gemini_model == "gemini-2.0-flash"
    assert settings.llm_requests_per_minute == 20
    assert settings.llm_timeout_seconds == 45.0
    assert settings.llm_max_concurrency == 5
    assert settings.log_level == "WARNING"
    assert settings.local_demo_mode is True


def test_invalid_config_values_raise_validation_error() -> None:
    """Invalid bounds or log levels fail fast with ValidationError."""
    with pytest.raises(ValidationError):
        Settings(llm_requests_per_minute=0)

    with pytest.raises(ValidationError):
        Settings(log_level="VERBOSE")  # type: ignore[arg-type]
