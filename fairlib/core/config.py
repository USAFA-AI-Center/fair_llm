# fairlib.core.config.py

import os
from pathlib import Path
from typing import Literal, Optional, TypeVar, Union, overload

import yaml
from pydantic import ValidationError

from fairlib.core.config_schemas import AppSettings
from fairlib.core.errors import ConfigurationError

_SETTINGS_ENV_VAR = "FAIR_LLM_SETTINGS"
_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config/settings.yml"


def _resolve_config_path(path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the settings YAML path: explicit path, env override, then packaged default."""
    if path is not None:
        return Path(path).expanduser()
    env_path = os.environ.get(_SETTINGS_ENV_VAR)
    if env_path:
        return Path(env_path).expanduser()
    return _DEFAULT_CONFIG_PATH


def load_settings(path: Optional[Union[str, Path]] = None) -> AppSettings:
    """
    Loads settings from a YAML file and validates them using Pydantic.

    Resolution order when path is not given:
    1. FAIR_LLM_SETTINGS environment variable (absolute or relative path)
    2. Packaged fairlib/config/settings.yml inside the installed wheel

    Consumers that should not depend on the packaged file can set
    FAIR_LLM_SETTINGS to a project-local YAML, call configure_settings(path=...)
    to replace the module-level singleton, or construct adapters with explicit
    kwargs.

    The module-level settings object is created at first import; changing
    FAIR_LLM_SETTINGS after import does not reload configuration.

    Whoever controls the process environment controls which YAML file is
    loaded, including any security-related fields (for example allowed egress).
    Parsing uses yaml.safe_load only (no arbitrary object deserialization).

    Args:
        path: Optional explicit path to a settings YAML file (str or Path).

    Returns:
        An instance of AppSettings containing the application configuration.

    Raises:
        ConfigurationError: If the settings file is missing, empty, malformed,
            or fails schema validation.
    """
    config_path = _resolve_config_path(path)

    if not config_path.exists():
        raise ConfigurationError(f"Configuration file not found at: {config_path}")

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
    except OSError as exc:
        raise ConfigurationError(
            f"Cannot read configuration file: {config_path}"
        ) from exc
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"Invalid YAML in configuration file: {config_path}"
        ) from exc

    if config_data is None:
        raise ConfigurationError(f"Configuration file is empty: {config_path}")

    if not isinstance(config_data, dict):
        raise ConfigurationError(
            f"Configuration root must be a mapping, got {type(config_data).__name__}"
        )

    try:
        return AppSettings(**config_data)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid settings in {config_path}: {exc}") from exc


def configure_settings(path: Optional[Union[str, Path]] = None) -> AppSettings:
    """Load YAML and update the module-level settings singleton in place.

    Call before constructing ToolExecutor, SimpleAgent, or other components
    that read via resolve_setting() or import settings from fairlib.
    FAIR_LLM_SETTINGS still applies when path is None.

    Mutates the existing AppSettings instance so every reference (including
    fairlib.settings imported at package load) observes the new values.
    """
    loaded = load_settings(path)
    for field_name in type(loaded).model_fields:
        setattr(settings, field_name, getattr(loaded, field_name))
    return settings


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
