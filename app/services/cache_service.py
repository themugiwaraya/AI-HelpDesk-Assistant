"""Exact-match AIAnalysis caching service backed by SQLite."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Final

from pydantic import ValidationError

from app.database import Database
from app.metrics import ProcessMetrics
from app.prompts import PROMPT_VERSION
from app.schemas import ANALYSIS_SCHEMA_VERSION, AIAnalysis

_UNSAFE_CONTROL_CHARS_RE: Final[re.Pattern[str]] = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)
_WHITESPACE_RUN_RE: Final[re.Pattern[str]] = re.compile(r"\s+")


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


def normalize_ticket_text(text: str) -> str:
    """Safely normalize full ticket text without dropping negations, numbers, or scale.

    Applies NFKC normalization, strips unsafe control characters, collapses
    whitespace runs, and casefolds text while keeping every word, negation,
    number, and punctuation token intact.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _UNSAFE_CONTROL_CHARS_RE.sub("", normalized)
    normalized = _WHITESPACE_RUN_RE.sub(" ", normalized).strip().casefold()
    if not normalized:
        raise ValueError("text cannot be empty after normalization")
    return normalized


def build_cache_key(
    description: str,
    *,
    prompt_version: str = PROMPT_VERSION,
    model_name: str,
    schema_version: str = ANALYSIS_SCHEMA_VERSION,
) -> str:
    """Compute a deterministic SHA-256 exact-match cache key."""
    normalized_text = normalize_ticket_text(description)
    canonical_payload = json.dumps(
        {
            "model": model_name.strip(),
            "prompt_version": prompt_version,
            "schema_version": schema_version,
            "text": normalized_text,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


def is_cacheable_analysis(analysis: AIAnalysis) -> bool:
    """Return True only for complete, justified AIAnalysis objects not needing clarification."""
    if analysis.needs_clarification:
        return False
    if analysis.category is None or analysis.type is None or analysis.priority is None:
        return False
    if not analysis.reasoning.strip() or not analysis.priority_reason.strip():
        return False
    return True


class CacheService:
    """Exact-match SQLite cache storing validated AIAnalysis payloads with TTL."""

    def __init__(
        self,
        database: Database,
        *,
        ttl_seconds: int = 3600,
        prompt_version: str = PROMPT_VERSION,
        schema_version: str = ANALYSIS_SCHEMA_VERSION,
        clock: Callable[[], datetime] | None = None,
        metrics: ProcessMetrics | None = None,
    ) -> None:
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be >= 0")
        self._database = database
        self._ttl_seconds = ttl_seconds
        self._prompt_version = prompt_version
        self._schema_version = schema_version
        self._clock = clock or _default_clock
        self._metrics = metrics

    @property
    def ttl_seconds(self) -> int:
        """Configured cache entry lifetime in seconds."""
        return self._ttl_seconds

    def compute_key(self, description: str, *, model_name: str) -> str:
        """Build the exact-match SHA-256 key for a ticket description and model."""
        return build_cache_key(
            description,
            prompt_version=self._prompt_version,
            model_name=model_name,
            schema_version=self._schema_version,
        )

    async def get(self, cache_key: str) -> AIAnalysis | None:
        """Look up a non-expired, strictly validated AIAnalysis in cache."""
        if self._ttl_seconds <= 0:
            if self._metrics is not None:
                self._metrics.record_cache_miss()
            return None

        now = self._clock()
        row = await self._database.get_cache_entry(cache_key, now=now)
        if row is None:
            if self._metrics is not None:
                self._metrics.record_cache_miss()
            return None

        try:
            analysis = AIAnalysis.model_validate_json(row.analysis_json)
        except ValidationError:
            await self._database.delete_cache_entry(cache_key)
            if self._metrics is not None:
                self._metrics.record_cache_miss()
            return None

        if not is_cacheable_analysis(analysis):
            await self._database.delete_cache_entry(cache_key)
            if self._metrics is not None:
                self._metrics.record_cache_miss()
            return None

        if self._metrics is not None:
            self._metrics.record_cache_hit()
        return analysis

    async def set(self, cache_key: str, analysis: AIAnalysis) -> bool:
        """Persist a validated, cacheable AIAnalysis entry with configured TTL.

        Returns True when stored, False when skipped (disabled TTL or uncacheable result).
        """
        if self._ttl_seconds <= 0:
            return False

        validated = AIAnalysis.model_validate(analysis.model_dump())
        if not is_cacheable_analysis(validated):
            return False

        created_at = self._clock()
        expires_at = created_at + timedelta(seconds=self._ttl_seconds)
        await self._database.upsert_cache_entry(
            cache_key,
            validated.model_dump_json(),
            created_at=created_at,
            expires_at=expires_at,
        )
        return True
