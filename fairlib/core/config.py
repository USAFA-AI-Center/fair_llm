"""Settings loading: YAML file -> validated AppSettings singleton, plus resolve_setting."""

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
    """Load a settings YAML file and validate it into AppSettings.

    Without an explicit path, the FAIR_LLM_SETTINGS environment variable is
    used, then the packaged fairlib/config/settings.yml. The module-level
    singleton is built at first import; use configure_settings to replace it.
    Parsing uses yaml.safe_load only.

    Args:
        path: Optional explicit path to a settings YAML file.

    Returns:
        The validated AppSettings.

    Raises:
        ConfigurationError: If the file is missing, unreadable, empty,
            malformed, or fails schema validation.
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

    The existing AppSettings instance is mutated so every reference, including
    fairlib.settings, observes the new values. Call it before constructing
    components that read settings.
    """
    loaded = load_settings(path)
    for field_name in type(loaded).model_fields:
        setattr(settings, field_name, getattr(loaded, field_name))
    return settings


# The validated settings singleton the rest of the framework imports.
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
    """Return explicit when given, else the settings value at the attribute path.

    resolve_setting(None, "tool_dispatch", "max_actions_per_turn") reads
    settings.tool_dispatch.max_actions_per_turn. With required=True a None
    result raises ConfigurationError instead of flowing on silently.
    """
    if explicit is not None:
        return explicit
    value: object = settings
    for attr in path:
        try:
            value = getattr(value, attr)
        except AttributeError as exc:
            # A bad path segment crosses the config boundary as a typed error.
            raise ConfigurationError(
                "Setting path '" + ".".join(path) + "' does not exist: " + str(exc)
            ) from exc
    if value is None and required:
        raise ConfigurationError(
            "Required setting '" + ".".join(path) + "' is not configured."
        )
    return value  # type: ignore[return-value]
