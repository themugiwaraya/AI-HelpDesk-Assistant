"""In-process runtime metrics separated from persisted SQLite statistics."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict


class ProcessMetricsSnapshot(BaseModel):
    """Point-in-time counters for the current Python process only (reset on restart)."""

    model_config = ConfigDict(extra="forbid")

    tickets_accepted: int = 0
    tickets_completed: int = 0
    tickets_failed: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    llm_calls: int = 0
    llm_retries: int = 0
    ticket_reprocesses: int = 0
    load_rejected: int = 0
    idempotency_replays: int = 0
    idempotency_conflicts: int = 0
    recovered_tickets: int = 0


class PersistedStats(BaseModel):
    """Aggregate counts persisted in SQLite across process restarts."""

    model_config = ConfigDict(extra="forbid")

    total_tickets: int = 0
    pending_tickets: int = 0
    processing_tickets: int = 0
    completed_tickets: int = 0
    failed_tickets: int = 0
    active_cache_entries: int = 0
    total_cache_entries: int = 0


class MetricsSnapshot(BaseModel):
    """Combined observability view keeping process metrics distinct from persisted data."""

    model_config = ConfigDict(extra="forbid")

    process: ProcessMetricsSnapshot
    persisted: PersistedStats


@dataclass
class ProcessMetrics:
    """Mutable in-memory counters for the current process."""

    tickets_accepted: int = 0
    tickets_completed: int = 0
    tickets_failed: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    llm_calls: int = 0
    llm_retries: int = 0
    ticket_reprocesses: int = 0
    load_rejected: int = 0
    idempotency_replays: int = 0
    idempotency_conflicts: int = 0
    recovered_tickets: int = 0

    def record_ticket_accepted(self) -> None:
        self.tickets_accepted += 1

    def record_ticket_completed(self) -> None:
        self.tickets_completed += 1

    def record_ticket_failed(self) -> None:
        self.tickets_failed += 1

    def record_cache_hit(self) -> None:
        self.cache_hits += 1

    def record_cache_miss(self) -> None:
        self.cache_misses += 1

    def record_llm_call(self) -> None:
        self.llm_calls += 1

    def record_llm_retry(self) -> None:
        self.llm_retries += 1

    def record_ticket_reprocess(self) -> None:
        self.ticket_reprocesses += 1

    def record_load_rejected(self) -> None:
        self.load_rejected += 1

    def record_idempotency_replay(self) -> None:
        self.idempotency_replays += 1

    def record_idempotency_conflict(self) -> None:
        self.idempotency_conflicts += 1

    def record_recovered_tickets(self, count: int = 1) -> None:
        self.recovered_tickets += count

    def snapshot(self) -> ProcessMetricsSnapshot:
        """Return an immutable snapshot of current-process counters."""
        return ProcessMetricsSnapshot(
            tickets_accepted=self.tickets_accepted,
            tickets_completed=self.tickets_completed,
            tickets_failed=self.tickets_failed,
            cache_hits=self.cache_hits,
            cache_misses=self.cache_misses,
            llm_calls=self.llm_calls,
            llm_retries=self.llm_retries,
            ticket_reprocesses=self.ticket_reprocesses,
            load_rejected=self.load_rejected,
            idempotency_replays=self.idempotency_replays,
            idempotency_conflicts=self.idempotency_conflicts,
            recovered_tickets=self.recovered_tickets,
        )
