# <REVIEWED_APPROVED>
# fairlib/core/config.py
"""Settings loading: YAML file -> validated AppSettings singleton, plus resolve_setting."""

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import (
    Dict,
    Generator,
    Literal,
    Mapping,
    Optional,
    TypeVar,
    Union,
    overload,
)

import yaml
from pydantic import BaseModel, ValidationError

from fairlib.core.config_schemas import AppSettings
from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import exception_text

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
        raise ConfigurationError(
            f"Invalid settings in {config_path}: {exception_text(exc)}"
        ) from exc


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


def _with_value(section: BaseModel, dotted: str, value: object) -> BaseModel:
    """A copy of section with the field dotted names set to value, validated by its schema."""
    *path, name = dotted.split(".")[1:]
    data = section.model_dump()
    cursor = data
    for key in path:
        nested = cursor.get(key)
        if not isinstance(nested, dict):
            raise ConfigurationError(
                f"Overlay path {dotted!r} does not name a settings section at {key!r}."
            )
        cursor = nested
    if name not in cursor:
        owner = dotted.rsplit(".", 1)[0]
        raise ConfigurationError(
            f"Overlay path {dotted!r} names no settings field: {owner!r} has no "
            f"field {name!r}."
        )
    cursor[name] = value
    try:
        return type(section).model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(
            f"Overlay value for {dotted!r} is refused by the settings schema: "
            f"{exception_text(exc)}"
        ) from exc


_OVERLAY_LOCK = threading.Lock()
"""Held while a settings_overlay block is active; overlays never overlap."""


@contextmanager
def settings_overlay(
    overlay: Mapping[str, object],
) -> Generator[AppSettings, None, None]:
    """Run the block with overlay set on the settings singleton, then restore it.

    overlay maps dotted settings paths (section.field, or deeper) to the
    values they take. Every value is validated through its section's own
    schema before anything changes, so a refused overlay leaves the settings
    untouched. Inside the block the singleton is mutated in place, like
    configure_settings, so every reference observes the overlay; on exit,
    normal or raised, every field is restored to its value before the block.
    A component reads its settings when it is built, so the overlay reaches
    what the block builds.

    The overlay is process-global, so only one is active at a time: entering
    a second one while another is active (nested, in another coroutine, or
    in another thread) is refused, because restoring overlapping snapshots
    out of order would leave the singleton changed after both blocks end.
    A configure_settings call made inside the block is undone on exit.

    Raises:
        ConfigurationError: When another settings_overlay is already active,
            a path does not name a settings field, or a value is refused by
            the section's schema; nothing is changed then.
    """
    if not _OVERLAY_LOCK.acquire(blocking=False):
        raise ConfigurationError(
            "A settings_overlay is already active; overlays are process-global "
            "and run one at a time."
        )
    try:
        with _applied_overlay(overlay) as live:
            yield live
    finally:
        _OVERLAY_LOCK.release()


@contextmanager
def _applied_overlay(
    overlay: Mapping[str, object],
) -> Generator[AppSettings, None, None]:
    """Stage, validate and apply overlay, restoring every field on exit."""
    live = settings
    original = live.model_copy(deep=True)
    staged: Dict[str, BaseModel] = {}
    for dotted, value in overlay.items():
        parts = tuple(dotted.split("."))
        if len(parts) < 2 or parts[0] not in type(live).model_fields:
            raise ConfigurationError(
                f"Overlay path {dotted!r} does not name a settings field."
            )
        section = staged.get(parts[0], getattr(live, parts[0]))
        if not isinstance(section, BaseModel):
            raise ConfigurationError(
                f"Overlay path {dotted!r} does not start at a settings section."
            )
        staged[parts[0]] = _with_value(section, dotted, value)
    try:
        for name, section in staged.items():
            setattr(live, name, section)
        yield live
    finally:
        for name in type(original).model_fields:
            setattr(live, name, getattr(original, name))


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
                "Setting path '"
                + ".".join(path)
                + "' does not exist: "
                + exception_text(exc)
            ) from exc
    if value is None and required:
        raise ConfigurationError(
            "Required setting '" + ".".join(path) + "' is not configured."
        )
    return value  # type: ignore[return-value]
