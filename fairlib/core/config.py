# fairlib.core.config.py

from pathlib import Path
from typing import Literal, Optional, TypeVar, overload

import yaml

from fairlib.core.config_schemas import AppSettings
from fairlib.core.errors import ConfigurationError

def load_settings() -> AppSettings:
    """
    Loads settings from the YAML file and validates them using Pydantic.
    
    Returns:
        An instance of AppSettings containing the application configuration.
        
    Raises:
        FileNotFoundError: If the settings file is not found.
        ValidationError: If the settings file does not match the schema.
    """
    config_path = Path(__file__).parent.parent / "config/settings.yml"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(config_path, 'r') as f:
        config_data = yaml.safe_load(f)

    # Pydantic will automatically validate the data and raise an error if it's invalid
    return AppSettings(**config_data)

# Create a single, validated settings object for the application to import
settings = load_settings()


T = TypeVar("T")


@overload
def resolve_setting(
    explicit: Optional[T], *path: str, required: Literal[True]
) -> T: ...


@overload
def resolve_setting(
    explicit: Optional[T], *path: str, required: bool = ...
) -> Optional[T]: ...


def resolve_setting(
    explicit: Optional[T], *path: str, required: bool = False
) -> Optional[T]:
    """Resolve an optional constructor override against central settings.

    Collapses the repeated pattern where a component takes an override knob
    defaulting to None and falls back to a field on the settings singleton
    when the caller did not pass one. explicit wins whenever it is not None,
    so a component stays constructable from an explicit value without reading
    settings. When explicit is None the value is read from settings by
    attribute path, e.g. resolve_setting(None, "tool_dispatch",
    "max_actions_per_turn") returns settings.tool_dispatch.max_actions_per_turn.

    An optional knob keeps its schema default and is returned as-is
    (optional-and-missing -> default). A knob the component cannot run without
    passes required=True, which turns a missing (None) value into a typed
    ConfigurationError rather than letting None flow on as a silent
    misconfiguration (mandatory-and-missing -> ConfigurationError).
    """
    if explicit is not None:
        return explicit
    value: object = settings
    for attr in path:
        try:
            value = getattr(value, attr)
        except AttributeError as exc:
            # A bad path segment is a programmer error, but it crosses the
            # config boundary, so it fails as a typed ConfigurationError like
            # the missing-required case rather than a raw AttributeError.
            raise ConfigurationError(
                "Setting path '" + ".".join(path) + "' does not exist: " + str(exc)
            ) from exc
    if value is None and required:
        raise ConfigurationError(
            "Required setting '" + ".".join(path) + "' is not configured."
        )
    return value  # type: ignore[return-value]
