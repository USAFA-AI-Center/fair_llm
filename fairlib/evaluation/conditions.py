"""Named settings overlays the evaluation grid runs under.

A condition names the switches that differ from the settings a run starts
with, as dotted settings paths and their values. Applying one goes through
fairlib.core.config.settings_overlay: each value is validated through its
section's own schema, set on the settings singleton for the duration of the
block, and every field is restored afterwards, so the grid never leaves a
switch behind and a value the schema refuses is a typed error before any
model call. C0 is the baseline: the settings as loaded, with no overlay.
C0P is C0 with every prompt feature on (PROMPT_FEATURES), the time pinned.
C1, C2 and C3 set the planner's two decoding switches, each with every
prompt feature on: C1 the text path with lenient tool input, C2 the text
path with strict tool input, C3 constrained decoding wherever the route
declares response_schema (a route that does not declare it runs the lenient
text path, and the report shows it as not declared).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Dict, Iterator, Mapping, Tuple

from fairlib.core.config import settings_overlay
from fairlib.core.errors import ConfigurationError

__all__ = [
    "CONDITIONS",
    "PROMPT_FEATURES",
    "Condition",
    "applied",
    "condition_by_name",
]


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


PROMPT_FEATURES: Mapping[str, object] = MappingProxyType(
    {
        "prompts.temporal_context": True,
        "prompts.temporal_context_time": "2026-09-29T00:45:10-06:00",
    }
)
"""Every prompt feature fairlib ships, turned on; the time line's instant is
pinned so two runs render the same prompt. A condition that measures prompt
features spreads this into its own overlay."""

CONDITIONS: Tuple[Condition, ...] = (
    Condition(
        "C0",
        "baseline: the settings as loaded, every switch at its shipped value",
    ),
    Condition(
        "C0P",
        "C0 with every prompt feature fairlib ships turned on, the time pinned",
        PROMPT_FEATURES,
    ),
    Condition(
        "C1",
        "C0P on the text path: constrained decoding off, lenient tool input",
        {
            **PROMPT_FEATURES,
            "planner.constrained_decoding": False,
            "planner.tool_input_mode": "lenient",
        },
    ),
    Condition(
        "C2",
        "C0P on the text path: constrained decoding off, strict tool input",
        {
            **PROMPT_FEATURES,
            "planner.constrained_decoding": False,
            "planner.tool_input_mode": "strict",
        },
    ),
    Condition(
        "C3",
        "C0P with constrained decoding on; a route that does not declare "
        "response_schema runs the lenient text path and is reported not declared",
        {
            **PROMPT_FEATURES,
            "planner.constrained_decoding": True,
            "planner.tool_input_mode": "lenient",
        },
    ),
)
"""The conditions the grid can run, in report order."""


def _by_name(conditions: Tuple[Condition, ...]) -> Dict[str, Condition]:
    """The conditions keyed by name, refusing two that share one.

    Raises:
        ConfigurationError: When two conditions have the same name.
    """
    by_name: Dict[str, Condition] = {}
    for condition in conditions:
        if condition.name in by_name:
            raise ConfigurationError(
                f"Two evaluation conditions are named {condition.name!r}."
            )
        by_name[condition.name] = condition
    return by_name


_BY_NAME: Dict[str, Condition] = _by_name(CONDITIONS)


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


@contextmanager
def applied(condition: Condition) -> Iterator[None]:
    """Run the block with condition's overlay on the settings singleton, then restore it.

    The overlay is applied through settings_overlay, which validates every
    value before it changes anything and restores every field afterwards.

    Raises:
        ConfigurationError: When another settings_overlay is already active
            (overlays run one at a time), a path does not name a settings
            field, or a value is refused by the section's schema; nothing is
            changed then.
    """
    with settings_overlay(condition.overlay):
        yield
