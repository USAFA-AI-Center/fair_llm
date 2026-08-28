"""Planner provider and sanitizer settings helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.interfaces.llm import ModelDescription
from fairlib.core.limits import exception_text

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel


def provider_from_llm(llm: AbstractChatModel | None) -> str:
    """Resolve the MAL provider name for audit events from an LLM adapter.

    Any failure from describe_config() becomes ConfigurationError at this
    boundary so planner construction never surfaces raw adapter exceptions.
    """
    if llm is None:
        return "mal"
    adapter_name = type(llm).__name__
    describe_config = llm.describe_config
    try:
        described = describe_config()
    except FairlibError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"{adapter_name}.describe_config() failed: {exception_text(exc)}"
        ) from exc
    if not isinstance(described, ModelDescription):
        raise ConfigurationError(
            f"{adapter_name}.describe_config() must return ModelDescription; "
            f"got {type(described).__name__}."
        )
    if not isinstance(described.provider, str) or not described.provider:
        raise ConfigurationError(
            f"{adapter_name}.describe_config() must report a non-empty str provider."
        )
    return described.provider


def sanitizer_enabled_from_settings(explicit: Optional[bool] = None) -> bool:
    """Resolve sanitizer enablement from an explicit override or fleet settings."""
    if explicit is not None:
        return explicit
    try:
        from fairlib.core.config import settings

        return settings.sanitizer.enabled
    except (ImportError, FileNotFoundError, AttributeError):
        return False
