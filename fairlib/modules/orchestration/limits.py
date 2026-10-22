# <NOT_REVIEWED>
"""The orchestration caps, read from settings.limits.orchestration."""

from __future__ import annotations

from fairlib.core.config_schemas import OrchestrationSettings

__all__ = ["backoff_for_attempt", "orchestration_limits"]


def orchestration_limits() -> OrchestrationSettings:
    """Return a copy of settings.limits.orchestration as it stands now.

    The queue and the runner call this once, when they are built, so their
    caps stay what the settings held then. The section's schema validates
    every value when settings load or an overlay applies them.
    """
    from fairlib.core.config import settings

    return settings.limits.orchestration.model_copy()


def backoff_for_attempt(limits: OrchestrationSettings, attempt: int) -> float:
    """Exponential backoff for the given attempt number (1-based).

    The first attempt waits base_backoff_seconds, each later one twice the
    one before, up to max_backoff_seconds. 0 when either setting is 0 or the
    attempt is below 1.
    """
    growth = float(limits.base_backoff_seconds)
    max_backoff = float(limits.max_backoff_seconds)
    if growth <= 0.0 or max_backoff <= 0.0 or attempt < 1:
        return 0.0
    doublings = 0
    while doublings < (attempt - 1) and growth < max_backoff:
        next_growth = growth * 2.0
        if next_growth > max_backoff or next_growth == float("inf"):
            growth = max_backoff
            break
        growth = next_growth
        doublings += 1
    return min(max_backoff, growth)
