"""Custom domain and service exceptions."""

from __future__ import annotations


class HelpDeskError(Exception):
    """Base exception for AI HelpDesk Assistant errors."""


class ConfigurationError(HelpDeskError):
    """Raised when required application configuration is missing or invalid."""


class LLMUnavailableError(HelpDeskError):
    """Raised when the LLM provider cannot be reached or fails transiently."""


class LLMTimeoutError(LLMUnavailableError):
    """Raised when the LLM provider request exceeds the configured timeout."""


class LLMRateLimitError(HelpDeskError):
    """Raised when LLM rate limits or daily quotas are exhausted."""


class LLMResponseError(HelpDeskError):
    """Raised when the LLM returns an empty, blocked, or invalid response."""


class DatabaseError(HelpDeskError):
    """Raised when a SQLite persistence operation fails unexpectedly."""


class IdempotencyConflictError(HelpDeskError):
    """Raised when an idempotency_key is reused with different ticket content."""


class TicketNotFoundError(HelpDeskError):
    """Raised when a requested ticket_id does not exist in storage."""


class TicketStateError(HelpDeskError):
    """Raised when a ticket cannot transition from its current processing state."""


class TicketAccessDeniedError(HelpDeskError):
    """Raised when access to ticket history or a ticket is denied for the current mode/session."""
