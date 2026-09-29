"""Named settings overlays the evaluation grid runs under.

A condition names the switches that differ from the settings a run starts
with, as dotted settings paths and their values. Applying one validates each
value through the section's own schema, sets it on the settings singleton
for the duration of the block, and restores every field afterwards, so the
grid never leaves a switch behind and a value the schema refuses is a typed
error before any model call. C0 is the baseline: the settings as loaded,
with no overlay.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Dict, Iterator, Mapping, Tuple

from pydantic import BaseModel, ValidationError

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import exception_text

__all__ = ["CONDITIONS", "Condition", "applied", "condition_by_name"]


@dataclass(frozen=True)
class Condition:
    """One grid condition.

    Attributes:
        name: The id reports use (C0, ...).
        description: What the condition measures, in one line.
        overlay: Dotted settings paths (section.field, or deeper) and the
            values they take for the run; held read-only, and left out of
            the condition's hash and equality beyond its name.
    """

    name: str
    description: str
    overlay: Mapping[str, object] = field(
        default_factory=dict, hash=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "overlay", MappingProxyType(dict(self.overlay)))


CONDITIONS: Tuple[Condition, ...] = (
    Condition(
        "C0",
        "baseline: the settings as loaded, every switch at its shipped value",
    ),
)
"""The conditions the grid can run, in report order."""

_BY_NAME: Dict[str, Condition] = {condition.name: condition for condition in CONDITIONS}


def condition_by_name(name: str) -> Condition:
    """The condition called name.

    Raises:
        ConfigurationError: When no condition has that name.
    """
    condition = _BY_NAME.get(name)
    if condition is None:
        raise ConfigurationError(
            f"Unknown evaluation condition {name!r}; the conditions are "
            f"{', '.join(_BY_NAME)}."
        )
    return condition


def _with_value(section: BaseModel, path: Tuple[str, ...], value: object) -> BaseModel:
    """A copy of section with the field at path set to value, validated by its schema."""
    data = section.model_dump()
    cursor = data
    for key in path[:-1]:
        nested = cursor.get(key)
        if not isinstance(nested, dict):
            raise ConfigurationError(
                f"Condition path segment {key!r} does not name a settings section."
            )
        cursor = nested
    if path[-1] not in cursor:
        raise ConfigurationError(
            f"Condition path field {path[-1]!r} does not exist in its section."
        )
    cursor[path[-1]] = value
    try:
        return type(section).model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(
            f"Condition value for {'.'.join(path)!r} is refused by the settings "
            f"schema: {exception_text(exc)}"
        ) from exc


@contextmanager
def applied(condition: Condition) -> Iterator[None]:
    """Run the block with condition's overlay on the settings singleton, then restore it.

    Raises:
        ConfigurationError: When a path does not name a settings field or a
            value is refused by the section's schema; nothing is changed then.
    """
    import fairlib.core.config as config_mod

    live = config_mod.settings
    original = live.model_copy(deep=True)
    staged: Dict[str, BaseModel] = {}
    for dotted, value in condition.overlay.items():
        parts = tuple(dotted.split("."))
        if len(parts) < 2 or parts[0] not in type(live).model_fields:
            raise ConfigurationError(
                f"Condition path {dotted!r} does not name a settings field."
            )
        section = staged.get(parts[0], getattr(live, parts[0]))
        if not isinstance(section, BaseModel):
            raise ConfigurationError(
                f"Condition path {dotted!r} does not start at a settings section."
            )
        staged[parts[0]] = _with_value(section, parts[1:], value)
    try:
        for name, section in staged.items():
            setattr(live, name, section)
        yield
    finally:
        for name in type(original).model_fields:
            setattr(live, name, getattr(original, name))
