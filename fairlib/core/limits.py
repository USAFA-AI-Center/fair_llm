# fairlib/core/limits.py
"""Read the opt-in caps and hygiene switches from central settings.

Every cap in fairlib defaults to 0, which means unlimited, and every
hygiene switch defaults to off. This module is the one place that reads
those values for callers in core that cannot import fairlib.core.config
at module scope (config imports errors, which imports text_hygiene).
The settings import happens inside each call, so the values track
configure_settings() at any time. Components with a constructor
override keep using resolve_setting instead.
"""

from typing import Optional

__all__ = ["bounded", "limit", "limit_float", "switch", "unlimited"]


def _read(path: tuple[str, ...]) -> object:
    try:
        from fairlib.core.config import settings
    except ImportError:
        # Settings are not importable yet (partial package import). None
        # reads as 0 or off below, which is every knob's shipped default;
        # tests/core/test_limits.py pins the shipped defaults to exactly
        # that, so the two cannot drift apart unnoticed.
        return None
    from fairlib.core.errors import ConfigurationError

    value: object = settings
    for attr in path:
        try:
            value = getattr(value, attr)
        except AttributeError as exc:
            raise ConfigurationError(
                "Setting path '" + ".".join(path) + "' does not exist: " + str(exc)
            ) from exc
    return value


def limit(*path: str) -> int:
    """Return the integer cap at path under settings; 0 means unlimited."""
    value = _read(path)
    return int(value) if value else 0


def limit_float(*path: str) -> float:
    """Return the float cap at path under settings; 0 means unlimited."""
    value = _read(path)
    return float(value) if value else 0.0


def switch(*path: str) -> bool:
    """Return the boolean switch at path under settings; missing means off."""
    return bool(_read(path))


def unlimited(cap: Optional[int]) -> bool:
    """Whether a cap value means no bound (None or non-positive)."""
    return cap is None or cap <= 0


def bounded(text: str, cap: Optional[int]) -> str:
    """Return text bounded to cap characters, marking the cut with an ellipsis.

    Unchanged when cap is unlimited or the text fits. Otherwise the result
    is exactly cap characters and ends with "..." so a reader of a trace,
    an event, or a report can tell a cut string from a complete one; a cap
    of three or fewer characters has no room for the marker and is a plain
    cut. Every plain head cut in fairlib goes through here so cuts look
    the same everywhere; the compaction paths that keep a head and a tail
    of a body write their own marker naming how many characters they
    dropped, and ToolExecutor marks an observation cut with its own marker.
    """
    if unlimited(cap) or cap is None or len(text) <= cap:
        return text
    if cap > 3:
        return text[: cap - 3] + "..."
    return text[:cap]
