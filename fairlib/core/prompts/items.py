# <REVIEWED_APPROVED>
# fairlib/core/prompts/items.py
"""The small renderable items that make up the sections of a system prompt."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Tuple, Union

from pydantic import BaseModel

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import exact_isinstance, exact_str, type_name
from fairlib.core.message import FinalAnswer, Observation, ToolCallBatch
from fairlib.core.prompts.schema_render import (
    render_schema_hint,
    render_side_effect_hint,
)
from fairlib.core.types import SideEffect


def entry_name(item: FormatInstruction | Example) -> Optional[str]:
    """The name a format instruction or example carries as a plain str, or None.

    Every comparison and report of a name reads it through here, so a str
    subclass's own hash, equality, or repr never runs.

    Raises:
        ConfigurationError: When the name is neither None nor a string.
    """
    name = item.name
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
    """A tool's catalog entry: the ToolInstruction summary, one line per input-schema field, and an example.

    The field lines and the example are the schema hint the executor shows
    when it refuses an input, rendered by the same function, so the model
    sees the call shape before its first call and the catalog and the
    refusal can never disagree on the input. A schema with no fields shows
    a directive line in place of field lines: a closed one shows the empty
    object {} as its example; one that allows other keys shows none.

    example_call, when given, writes the example in a planner's own call
    syntax: render_schema_hint calls it with the entry's name and the
    tool_input text, and labels the call text it returns "Example call:".
    Without it the example is the tool_input object alone.

    side_effect, when given, adds the effect line a batching planner's
    catalog shows: the declared side effect and whether the tool's calls may
    run at the same time as adjacent calls under parallel_read_only (the
    setting tool_dispatch.parallel_read_only). Without it the entry has no
    effect line.

    Raises:
        ConfigurationError: When side_effect is given and is not a SideEffect
            member, or as render_schema_hint (example_call is passed with the
            entry's name).
    """

    def __init__(
        self,
        name: str,
        summary: str,
        input_schema: type[BaseModel],
        *,
        side_effect: Optional[SideEffect] = None,
        parallel_read_only: bool = True,
        example_call: Optional[Callable[[str, str], str]] = None,
    ):
        super().__init__(name, summary)
        self.input_schema = input_schema
        # Rendered once at construction; the entry is immutable and a prepared
        # builder lives across plan calls.
        hint = (
            render_schema_hint(self.input_schema)
            if example_call is None
            else render_schema_hint(
                self.input_schema, tool_name=self.name, example_call=example_call
            )
        )
        rendered = f"- {self.name}: {self.description}\n{hint}"
        if side_effect is not None:
            rendered += "\n" + render_side_effect_hint(side_effect, parallel_read_only)
        self._rendered: str = rendered

    def render(self) -> str:
        return self._rendered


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


@dataclass(frozen=True)
class Example:
    """One few-shot example: an optional user request and the steps of its run.

    steps holds ToolCallBatch, Observation and FinalAnswer values in the order
    a run commits them. The planner that prepares the prompt writes each turn
    (PromptBuilder.set_example_renderer), so an example is written once and
    shown in whatever reply format the planner reads. An example may open on
    an Observation, a run already under way, and may end on a call. A name
    makes the example addressable, as it does a FormatInstruction. user is
    the author's own text and renders verbatim, as role_definition does.

    Raises:
        ConfigurationError: When name is neither None nor a non-blank str,
            user is neither None nor a str, steps is not a non-empty list or
            tuple of those values, an Observation answers no call or a call
            to another tool, or carries media, a step follows a call that has
            no result, or a final answer is not the last step.
    """

    user: Optional[str]
    steps: Tuple[Union[ToolCallBatch, Observation, FinalAnswer], ...]
    name: Optional[str] = None

    def __post_init__(self) -> None:
        name = entry_name(self)
        if name is not None and not name.strip():
            raise ConfigurationError(
                f"An example's name must be a non-blank string; got {name!r}."
            )
        if self.user is not None and not exact_isinstance(self.user, str):
            raise ConfigurationError(
                f"An example's user is {type_name(self.user)}, not a str."
            )
        if not exact_isinstance(self.steps, (list, tuple)):
            raise ConfigurationError(
                f"An example's steps is {type_name(self.steps)}; expected a list "
                "or tuple of steps."
            )
        steps = tuple(self.steps)
        if not steps:
            raise ConfigurationError("An example holds at least one step.")
        # The tools of the last batch's calls that have no result yet; None
        # before the first batch, where an example may open on results.
        unanswered: Optional[List[str]] = None
        for number, step in enumerate(steps, start=1):
            what = f"An example's step {number}"
            if exact_isinstance(step, Observation):
                if step.media:
                    raise ConfigurationError(
                        f"{what} carries media, which a system prompt cannot show."
                    )
                if unanswered is None:
                    continue
                if not unanswered:
                    raise ConfigurationError(
                        f"{what} answers no call: every call before it has its result."
                    )
                expected = unanswered.pop(0)
                if step.tool_name != expected:
                    raise ConfigurationError(
                        f"{what} answers {step.tool_name!r}, but the next call "
                        f"without a result is to {expected!r}."
                    )
            elif exact_isinstance(step, (ToolCallBatch, FinalAnswer)):
                if unanswered:
                    raise ConfigurationError(
                        f"{what} follows a call with no result; each call's "
                        "Observation comes before the next step."
                    )
                if exact_isinstance(step, FinalAnswer) and number < len(steps):
                    raise ConfigurationError(
                        f"{what} is a final answer, and a final answer is the "
                        "last step."
                    )
                if exact_isinstance(step, ToolCallBatch):
                    unanswered = [action.tool_name for action in step.actions]
            else:
                raise ConfigurationError(
                    f"{what} is {type_name(step)}; a step is a ToolCallBatch, an "
                    "Observation or a FinalAnswer."
                )
        object.__setattr__(self, "steps", steps)


__all__ = [
    "PromptItem",
    "RoleDefinition",
    "ToolInstruction",
    "ToolCatalogEntry",
    "FormatInstruction",
    "Example",
]
