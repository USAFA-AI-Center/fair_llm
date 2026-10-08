<NOT_REVIEWed>
"""Build OrchestrationLimits from settings.limits.orchestration."""

from __future__ import annotations

from typing import Optional

from fairlib.core.interfaces.orchestration import OrchestrationLimits

__all__ = ["orchestration_limits_from_settings", "resolve_orchestration_limits"]


def orchestration_limits_from_settings() -> OrchestrationLimits:
    """Read validated fields from settings.limits.orchestration (no or-defaults)."""
    from fairlib.core.config import settings

    section = settings.limits.orchestration
    return OrchestrationLimits(
        claim_lease_seconds=float(section.claim_lease_seconds),
        max_attempts=int(section.max_attempts),
        base_backoff_seconds=float(section.base_backoff_seconds),
        max_backoff_seconds=float(section.max_backoff_seconds),
    )


def resolve_orchestration_limits(
    limits: Optional[OrchestrationLimits] = None,
) -> OrchestrationLimits:
    """Return the given limits, or load from settings when None."""
    if limits is not None:
        return limits
    return orchestration_limits_from_settings()
