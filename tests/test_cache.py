"""Tests for exact-match CacheService, safe normalization, and TTL behavior."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.database import Database
from app.metrics import ProcessMetrics
from app.prompts import PROMPT_VERSION
from app.schemas import ANALYSIS_SCHEMA_VERSION, AIAnalysis, Category, Priority, TicketType
from app.services.cache_service import (
    CacheService,
    build_cache_key,
    is_cacheable_analysis,
    normalize_ticket_text,
)


def _sample_analysis(**overrides: object) -> AIAnalysis:
    payload: dict[str, object] = {
        "category": Category.NETWORK_VPN,
        "type": TicketType.INCIDENT,
        "priority": Priority.HIGH,
        "recommendations": [
            "Проверьте доступ к интернету и перезапустите VPN-клиент.",
            "Передайте код ошибки в службу поддержки при повторении сбоя.",
        ],
        "reasoning": "Зафиксирована ошибка подключения к корпоративному VPN.",
        "priority_reason": "Удалённая работа сотрудника заблокирована, обходной путь не указан.",
        "needs_clarification": False,
        "clarifying_questions": [],
    }
    payload.update(overrides)
    return AIAnalysis(**payload)


def test_normalize_ticket_text_preserves_negations_numbers_and_scale() -> None:
    """Safe normalization keeps negations, numbers, error codes, and scale tokens."""
    raw = "  НЕ   работает\tVPN у 40 сотрудников\r\nошибка 0x80070005, без обходного пути!  "
    normalized = normalize_ticket_text(raw)

    assert "не работает vpn" in normalized
    assert "40" in normalized
    assert "0x80070005" in normalized
    assert "без обходного пути!" in normalized
    assert "  " not in normalized


def test_build_cache_key_includes_all_dimensions_and_distinguishes_similar_tickets() -> None:
    """SHA-256 key changes when text, prompt_version, model, or schema_version changes."""
    base_text = "Не работает VPN у меня, но могу работать из офиса"
    key_base = build_cache_key(
        base_text,
        prompt_version="1.0.0",
        model_name="gemini-2.5-flash",
        schema_version="1.0.0",
    )
    assert len(key_base) == 64

    # Equivalent whitespace/casing hits exact key.
    key_same = build_cache_key(
        "  не   работает VPN у меня,\nно могу работать из офиса ",
        prompt_version="1.0.0",
        model_name="gemini-2.5-flash",
        schema_version="1.0.0",
    )
    assert key_same == key_base

    # Changing prompt_version, model_name, or schema_version causes cache miss.
    assert (
        build_cache_key(
            base_text,
            prompt_version="1.0.1",
            model_name="gemini-2.5-flash",
            schema_version="1.0.0",
        )
        != key_base
    )
    assert (
        build_cache_key(
            base_text,
            prompt_version="1.0.0",
            model_name="gemini-2.5-pro",
            schema_version="1.0.0",
        )
        != key_base
    )
    assert (
        build_cache_key(
            base_text,
            prompt_version="1.0.0",
            model_name="gemini-2.5-flash",
            schema_version="2.0.0",
        )
        != key_base
    )

    # Similar meaning but different scale / negation -> must NOT collide.
    key_mass = build_cache_key(
        "Не работает VPN у 40 сотрудников финансового отдела, работа остановлена",
        prompt_version="1.0.0",
        model_name="gemini-2.5-flash",
        schema_version="1.0.0",
    )
    key_negation = build_cache_key(
        "Работает VPN у меня, но хочу настроить автозапуск",
        prompt_version="1.0.0",
        model_name="gemini-2.5-flash",
        schema_version="1.0.0",
    )
    assert key_mass != key_base
    assert key_negation != key_base


async def test_cache_service_hit_miss_and_ttl_expiration(tmp_path: Path) -> None:
    """Cache hits within TTL, expires cleanly after TTL, and tracks metrics."""
    now = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)

    def fake_clock() -> datetime:
        return now

    metrics = ProcessMetrics()
    async with Database(tmp_path / "cache_test.db", clock=fake_clock) as db:
        cache = CacheService(
            db,
            ttl_seconds=60,
            prompt_version=PROMPT_VERSION,
            schema_version=ANALYSIS_SCHEMA_VERSION,
            clock=fake_clock,
            metrics=metrics,
        )
        key = cache.compute_key("Не открывается Outlook", model_name="gemini-2.5-flash")

        # Initial miss.
        assert await cache.get(key) is None
        assert metrics.cache_misses == 1
        assert metrics.cache_hits == 0

        # Store valid AIAnalysis.
        analysis = _sample_analysis(category=Category.EMAIL_OUTLOOK)
        stored = await cache.set(key, analysis)
        assert stored is True

        # Hit before TTL expiration.
        now += timedelta(seconds=30)
        cached = await cache.get(key)
        assert cached == analysis
        assert metrics.cache_hits == 1

        # Verify stored JSON contains only AIAnalysis (no ticket_id or created_at).
        row = await db.get_cache_entry(key, now=now)
        assert row is not None
        assert "ticket_id" not in row.analysis_json
        assert "created_at" not in row.analysis_json

        # Advance clock past TTL -> miss and entry purged.
        now += timedelta(seconds=31)
        expired = await cache.get(key)
        assert expired is None
        assert metrics.cache_misses == 2
        stats = await db.get_persisted_stats(now=now)
        assert stats.total_cache_entries == 0


async def test_cache_service_skips_uncertain_results_and_zero_ttl(tmp_path: Path) -> None:
    """Uncertain results requiring clarification and zero-TTL configs are never cached."""
    metrics = ProcessMetrics()
    async with Database(tmp_path / "uncertain.db") as db:
        cache = CacheService(db, ttl_seconds=3600, metrics=metrics)
        uncertain = _sample_analysis(
            category=None,
            type=None,
            priority=None,
            needs_clarification=True,
            clarifying_questions=["Какой именно сервис не работает?"],
        )
        assert is_cacheable_analysis(uncertain) is False

        key = cache.compute_key("Ничего не работает", model_name="gemini-2.5-flash")
        assert await cache.set(key, uncertain) is False
        assert await cache.get(key) is None

        # Even if partial classification has needs_clarification=True, do not cache.
        clarify_only = _sample_analysis(
            needs_clarification=True,
            clarifying_questions=["Ошибка возникает только в офисе или из дома тоже?"],
        )
        assert await cache.set(key, clarify_only) is False

        # TTL=0 disables caching even for fully confident AIAnalysis.
        disabled_cache = CacheService(db, ttl_seconds=0, metrics=metrics)
        confident = _sample_analysis()
        assert await disabled_cache.set(key, confident) is False
        assert await disabled_cache.get(key) is None


async def test_cache_service_handles_corrupted_json_safely(tmp_path: Path) -> None:
    """Corrupted or invalid cached payloads behave as cache misses and are removed."""
    now = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)
    metrics = ProcessMetrics()
    async with Database(tmp_path / "corrupt.db", clock=lambda: now) as db:
        cache = CacheService(db, ttl_seconds=300, clock=lambda: now, metrics=metrics)
        key = cache.compute_key("Сбой 1С", model_name="gemini-2.5-flash")

        await db.upsert_cache_entry(
            key,
            "{invalid json",
            created_at=now,
            expires_at=now + timedelta(seconds=300),
        )

        result = await cache.get(key)
        assert result is None
        assert metrics.cache_misses == 1
        stats = await db.get_persisted_stats(now=now)
        assert stats.total_cache_entries == 0
