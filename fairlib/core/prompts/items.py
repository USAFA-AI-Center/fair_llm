# <NOT_REVIEWED>
"""The small renderable items that make up the sections of a system prompt."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List, Optional

from pydantic import BaseModel

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import SideEffect
from fairlib.core.limits import exact_isinstance, exact_str, type_name
from fairlib.core.prompts.schema_render import (
    render_schema_hint,
    render_side_effect_hint,
)


def entry_name(item: object) -> Optional[str]:
    """The name a format instruction or example carries as a plain str, or None.

    Every comparison and report of a name reads it through here, so a str
    subclass's own hash, equality, or repr never runs.

    Raises:
        ConfigurationError: When the name is neither None nor a string.
    """
    name = getattr(item, "name", None)
    if name is None:
        return None
    if not exact_isinstance(name, str):
        raise ConfigurationError(
            f"A prompt entry name must be a string; got {type_name(name)}."
        )
    return exact_str(name)


def repeated_names(names: Iterable[Optional[str]]) -> List[str]:
    """The names that occur more than once in names, sorted; None is skipped.

    One pass over names, so the check costs linear time in the entry count.
    """
    seen: set = set()
    repeated: set = set()
    for name in names:
        if name is None:
            continue
        if name in seen:
            repeated.add(name)
        seen.add(name)
    return sorted(repeated)


class PromptItem(ABC):
    """Base class for any component of a system prompt."""

    @abstractmethod
    def render(self) -> str:
        """Render the component as prompt text."""
        pass


class RoleDefinition(PromptItem):
    """Defines the agent's role, goal, and overall purpose."""

    def __init__(self, text: str):
        self.text = text

    def render(self) -> str:
        return self.text


class ToolInstruction(PromptItem):
    """Describes a single available tool."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def render(self) -> str:
        return f"- {self.name}: {self.description}"


class ToolCatalogEntry(ToolInstruction):
    """A tool's catalog entry: the ToolInstruction summary, one line per input-schema field, and an example call.

    The field lines and the example call are the schema hint the executor
    shows when it refuses an input, rendered by the same function, so the
    model sees the call shape before its first call and the catalog and the
    refusal can never disagree. A closed schema with no fields shows the
    empty call {}; a schema with no fields that allows any key shows none.

    side_effect, when given, adds the effect line a batching planner's
    catalog shows: the declared side effect and whether the tool's calls may
    run at the same time as adjacent calls under parallel_read_only (the
    setting tool_dispatch.parallel_read_only). Without it the entry has no
    effect line.

    Raises:
        ConfigurationError: When side_effect is given and is not a SideEffect
            member, or as render_schema_hint.
    """

    def __init__(
        self,
        name: str,
        summary: str,
        input_schema: type[BaseModel],
        *,
        side_effect: Optional[SideEffect] = None,
        parallel_read_only: bool = True,
    ):
        super().__init__(name, summary)
        self.input_schema = input_schema
        # Rendered once at construction; the entry is immutable and a prepared
        # builder lives across plan calls.
        rendered = (
            f"- {self.name}: {self.description}\n"
            f"{render_schema_hint(self.input_schema)}"
        )
        if side_effect is not None:
            rendered += "\n" + render_side_effect_hint(side_effect, parallel_read_only)
        self._rendered: str = rendered

    def render(self) -> str:
        return self._rendered


class WorkerInstruction(PromptItem):
    """Describes a single available worker agent."""

    def __init__(self, name: str, role_description: str):
        self.name = name
        self.role_description = role_description

    def render(self) -> str:
        return f"- {self.name}: {self.role_description}"


class FormatInstruction(PromptItem):
    """One instruction on how the model should format its response.

    A name makes the instruction addressable: PromptBuilder replaces or
    removes it by that name, and the name travels with the text through
    the agent config export. The name is never rendered.
    """

    # A subclass whose __init__ does not call this one still reads as unnamed.
    name: Optional[str] = None

    def __init__(self, text: str, name: Optional[str] = None):
        self.text = text
        self.name = name

    def render(self) -> str:
        return self.text


class Example(PromptItem):
    """One few-shot example.

    A name makes the example addressable, as it does a FormatInstruction.
    """

    # A subclass whose __init__ does not call this one still reads as unnamed.
    name: Optional[str] = None

    def __init__(self, text: str, name: Optional[str] = None):
        self.text = text
        self.name = name

    def render(self) -> str:
        return self.text


__all__ = [
    "PromptItem",
    "RoleDefinition",
    "ToolInstruction",
    "ToolCatalogEntry",
    "WorkerInstruction",
    "FormatInstruction",
    "Example",
]
