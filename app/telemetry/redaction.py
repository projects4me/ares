"""
Redaction of secrets in log output: values of fields whose name contains a deny-listed word
(key, password, secret, token) at any depth, and "name=value" / "name: value" pairs (also with a
quoted name, as in a printed dict) and Bearer/Basic credentials in text.
"""

import re
from typing import Any

REDACTED = "[REDACTED]"
TRUNCATED = "[TRUNCATED]"
MAX_DEPTH = 20
DENY_LIST = ("key", "password", "secret", "token")

_DENIED_NAME = "|".join(DENY_LIST)
_MESSAGE_PAIR = re.compile(rf"(?i)\b([\w.-]*(?:{_DENIED_NAME})[\w.-]*)([\"']?\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;&]+)")
_BEARER = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+")


def is_denied(name: str) -> bool:
    lowered = name.lower()
    return any(word in lowered for word in DENY_LIST)


def redact(value: Any, depth: int = 0) -> Any:
    """A copy of value with the values of deny-listed keys replaced, down to MAX_DEPTH levels
    (deeper, or circular, values are cut off)."""
    if depth > MAX_DEPTH and isinstance(value, (dict, list, tuple)):
        return TRUNCATED
    if isinstance(value, dict):
        return {k: REDACTED if isinstance(k, str) and is_denied(k) else redact(v, depth + 1)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v, depth + 1) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def redact_text(text: str) -> str:
    """text with the values of deny-listed "name=value" pairs and bearer credentials replaced."""
    text = _BEARER.sub(lambda m: f"{m.group(1)} {REDACTED}", text)
    return _MESSAGE_PAIR.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
