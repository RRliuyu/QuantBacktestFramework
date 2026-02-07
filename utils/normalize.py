"""Shared normalization helpers for config parsing."""

from typing import Any


def to_bool(value: Any, default: bool = False) -> bool:
    """Normalize various truthy/falsey inputs into a bool."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        candidate = value.strip().lower()
        if candidate in {"", "0", "false", "no", "off"}:
            return False
        if candidate in {"1", "true", "yes", "on"}:
            return True
    try:
        return bool(value)
    except Exception:
        return default


def to_int(value: Any, default: int = 0) -> int:
    """Safely normalize a value to int, falling back to default."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
