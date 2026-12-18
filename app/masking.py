"""Masking utilities for passwords, email addresses, and phone numbers."""

from __future__ import annotations

import re
from typing import Final

PASSWORD_PLACEHOLDER: Final[str] = "[PASSWORD]"
EMAIL_PLACEHOLDER: Final[str] = "[EMAIL]"
PHONE_PLACEHOLDER: Final[str] = "[PHONE]"

# Explicit password labels followed by separator (:, =, ->, =>, or dash) or password-like token.
_PASSWORD_KW: Final[str] = r"(?:парол(?:ь|я|ю|ем|е)?|passwords?|passwd|pwd|pass)"
_KV_CONTEXT_WORDS: Final[str] = r"(?:[ \t]+[^\s.,;!?:\n=()\"'«»`-]{1,24}){0,4}"
_DIRECT_CONTEXT_WORDS: Final[str] = (
    r"(?:[ \t]+(?:от|для|к|в|на|по|у|из|него|неё|этого|for|to|of|from|my|user|account|login|vpn|wi-fi|wifi|is|"
    r"уч[её]тки|уч[её]тной|записи|почты|входа|системы|аккаунта|клиента|домена|доступа)){0,4}"
)
_PASSWORD_VALUE: Final[str] = (
    r"(?:"
    r"\"[^\"\n]{1,128}\""
    r"|'[^'\n]{1,128}'"
    r"|«[^»\n]{1,128}»"
    r"|`[^`\n]{1,128}`"
    r"|\[PASSWORD\]"
    r"|[^\s,;)\]]+"
    r")"
)

# Combined single-pass password matcher (KV > dash > direct) so earlier matches are not re-matched.
_PASSWORD_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?<!\w)(?:"
    rf"(?P<kv_prefix>{_PASSWORD_KW}{_KV_CONTEXT_WORDS}[ \t]*(?::|=>|->|=)[ \t]*)(?P<kv_value>{_PASSWORD_VALUE})"
    rf"|(?P<dash_prefix>{_PASSWORD_KW}{_KV_CONTEXT_WORDS}[ \t]+[-–—][ \t]+)(?P<dash_value>{_PASSWORD_VALUE})"
    rf"|(?P<direct_prefix>{_PASSWORD_KW}{_DIRECT_CONTEXT_WORDS}[ \t]+)(?P<direct_value>{_PASSWORD_VALUE})"
    rf")",
    re.IGNORECASE,
)

# Common IT terms / Russian words that must NOT be mistaken for passwords when no `:`/`=` is used.
_KNOWN_NON_PASSWORD_TERMS: Final[frozenset[str]] = frozenset(
    {
        "windows",
        "outlook",
        "teams",
        "vpn",
        "ad",
        "mfa",
        "sso",
        "rdp",
        "wi-fi",
        "wifi",
        "pin",
        "api",
        "erp",
        "crm",
        "1c",
        "1с",
        "microsoft",
        "office",
        "excel",
        "word",
        "chrome",
        "edge",
        "zoom",
        "active",
        "directory",
        "onedrive",
        "sharepoint",
        "exchange",
        "helpdesk",
        "it",
        "and",
        "or",
        "is",
        "not",
        "for",
        "from",
        "to",
        "the",
        "in",
        "on",
        "reset",
        "expired",
        "blocked",
        "invalid",
        "wrong",
    }
)

_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9_%+-]|\.[A-Za-z0-9])"
)

_PHONE_CANDIDATE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_/-])(?:\+?\d|\(\d{3,5}\))[\d\s().-]{5,20}\d(?![A-Za-z0-9_/-]|\.\d)"
)

_IPV4_RE: Final[re.Pattern[str]] = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_DATE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[-./]\d{1,2}[-./]\d{2,4})$"
)
_UUID_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_PHONE_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:тел(?:ефон[ауе]?)?|номер[ауе]?|моб(?:ильн(?:ый|ого|ому))?|"
    r"контакт(?:ный)?|звон(?:ите|ить)|перезвон(?:ите|ить)|"
    r"phone|mobile|mob|tel|call|whatsapp|telegram|tg)\s*[:.= -]*$",
    re.IGNORECASE,
)


def _strip_trailing_sentence_punct(token: str) -> tuple[str, str]:
    """Split trailing sentence punctuation (`.`) from an unquoted token."""
    if len(token) > 1 and token.endswith("."):
        return token[:-1], "."
    return token, ""


def _is_quoted(value: str) -> bool:
    return len(value) >= 2 and (
        (value[0] == '"' and value[-1] == '"')
        or (value[0] == "'" and value[-1] == "'")
        or (value[0] == "«" and value[-1] == "»")
        or (value[0] == "`" and value[-1] == "`")
    )


def _looks_like_password_value(token: str) -> bool:
    """Return True when an unseparated token looks like an actual credential."""
    if token == PASSWORD_PLACEHOLDER:
        return False
    if _is_quoted(token):
        return True
    cleaned, _ = _strip_trailing_sentence_punct(token)
    if not cleaned or cleaned.endswith((":", "=")):
        return False
    lower = cleaned.lower()
    if lower in _KNOWN_NON_PASSWORD_TERMS:
        return False
    has_digit = any(ch.isdigit() for ch in cleaned)
    has_latin = any("a" <= ch.lower() <= "z" for ch in cleaned)
    has_cyrillic = any("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in cleaned)
    has_upper = any(ch.isupper() for ch in cleaned)
    has_lower = any(ch.islower() for ch in cleaned)
    has_symbol = any(not ch.isalnum() for ch in cleaned)

    if has_digit:
        return True
    if has_latin and not has_cyrillic:
        return True
    if has_upper and has_lower:
        return True
    if has_symbol and len(cleaned) >= 4:
        return True
    return False


def _mask_passwords(text: str) -> str:
    """Mask passwords after explicit labels or credential patterns."""

    def _replace_match(match: re.Match[str]) -> str:
        kv_prefix = match.group("kv_prefix")
        if kv_prefix is not None:
            value = match.group("kv_value")
            if value == PASSWORD_PLACEHOLDER:
                return match.group(0)
            if _is_quoted(value):
                return f"{kv_prefix}{PASSWORD_PLACEHOLDER}"
            cleaned, trailing = _strip_trailing_sentence_punct(value)
            if not cleaned:
                return match.group(0)
            return f"{kv_prefix}{PASSWORD_PLACEHOLDER}{trailing}"

        prefix = match.group("dash_prefix") or match.group("direct_prefix")
        value = match.group("dash_value") or match.group("direct_value")
        assert prefix is not None and value is not None
        if not _looks_like_password_value(value):
            return match.group(0)
        if _is_quoted(value):
            return f"{prefix}{PASSWORD_PLACEHOLDER}"
        _, trailing = _strip_trailing_sentence_punct(value)
        return f"{prefix}{PASSWORD_PLACEHOLDER}{trailing}"

    return _PASSWORD_RE.sub(_replace_match, text)


def _mask_emails(text: str) -> str:
    """Mask email addresses with `[EMAIL]`."""
    return _EMAIL_RE.sub(EMAIL_PLACEHOLDER, text)


def _is_probable_phone(raw: str, prefix_context: str) -> bool:
    """Return True if a candidate numeric sequence represents a phone number."""
    if ".." in raw or "--" in raw or "  " in raw:
        return False
    if _IPV4_RE.fullmatch(raw) or _DATE_RE.fullmatch(raw):
        return False
    # Reject pure dot-separated version/IP-like strings without international `+` prefix.
    if "." in raw and not raw.startswith("+") and " " not in raw and "-" not in raw:
        return False

    digits = "".join(ch for ch in raw if ch.isdigit())
    digit_count = len(digits)
    if digit_count < 7 or digit_count > 15:
        return False

    has_phone_format = any(ch in raw for ch in ("(", ")", "-", " "))
    has_phone_context = bool(_PHONE_CONTEXT_RE.search(prefix_context))

    if raw.startswith("+"):
        return True
    if digit_count == 11 and digits[0] in ("7", "8"):
        return True
    if digit_count == 10:
        return has_phone_format or digits[0] == "9" or has_phone_context
    if has_phone_context and (has_phone_format or ":" in prefix_context):
        return True
    return False


def _mask_phones(text: str) -> str:
    """Mask phone numbers with `[PHONE]` while preserving error codes, dates, IPs, and UUIDs."""
    uuid_spans = [(m.start(), m.end()) for m in _UUID_RE.finditer(text)]

    def _inside_uuid(start: int, end: int) -> bool:
        return any(u_start <= start and end <= u_end for u_start, u_end in uuid_spans)

    def _replace_phone(match: re.Match[str]) -> str:
        start, end = match.start(), match.end()
        if _inside_uuid(start, end):
            return match.group(0)
        raw = match.group(0)
        prefix_context = text[max(0, start - 32) : start]
        if _is_probable_phone(raw, prefix_context):
            return PHONE_PLACEHOLDER
        return raw

    return _PHONE_CANDIDATE_RE.sub(_replace_phone, text)


def mask_sensitive_data(text: str) -> str:
    """Mask passwords, email addresses, and phone numbers in ticket text.

    Masking order ensures credentials containing `@` or digits are masked as
    `[PASSWORD]` first, followed by `[EMAIL]`, then `[PHONE]`. The operation is
    deterministic and idempotent.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if not text:
        return text

    masked = _mask_passwords(text)
    masked = _mask_emails(masked)
    masked = _mask_phones(masked)
    return masked
