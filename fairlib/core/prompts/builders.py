# <NOT_REVIEWED>
"""PromptBuilder: assembles the system prompt and the message list sent to the model."""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Callable, Iterable, List, Optional, Type, Union

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import AbstractToolRegistry, scheduling_side_effect
from fairlib.core.limits import exact_isinstance, exact_str, type_name
from fairlib.core.message import Message, coalesce_user_turns
from fairlib.core.prompts.items import (
    Example,
    FormatInstruction,
    RoleDefinition,
    ToolCatalogEntry,
    ToolInstruction,
    WorkerInstruction,
    entry_name,
    repeated_names,
)
from fairlib.core.prompts.schema_render import render_scheduling_rule

_NamedItem = Union[FormatInstruction, Example]

# The time line names the weekday in English whatever the host locale is;
# strftime("%A") would follow LC_TIME.
_WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def _checked_name(name: object) -> str:
    """Return name as a plain str when it is a non-empty string, else refuse it."""
    if exact_isinstance(name, str):
        key = exact_str(name)
        if key:
            return key
        shown = repr(key)
    else:
        shown = type_name(name)
    raise ConfigurationError(
        f"A prompt entry name must be a non-empty string; got {shown}."
    )


def _set_named(items: List, factory: Type[_NamedItem], name: object, text: str) -> None:
    """Replace the entry carrying name in place, or append a new one."""
    key = _checked_name(name)
    for index, item in enumerate(items):
        if entry_name(item) == key:
            items[index] = factory(text, name=key)
            return
    items.append(factory(text, name=key))


def _remove_named(items: List, name: object, kind: str) -> None:
    """Remove the entry carrying name, refusing a name no entry carries."""
    key = _checked_name(name)
    for index, item in enumerate(items):
        if entry_name(item) == key:
            del items[index]
            return
    raise ConfigurationError(f"No {kind} is named {key!r}.")


class PromptBuilder:
    """Assembles a system prompt from its items and combines it with history into a message list.

    Format instructions and examples may carry a name. A named entry is
    replaced or removed by that name, so a consumer customizes one
    instruction without rewriting the section; unnamed entries are plain
    list items as before.

    temporal_context switches the Current Time section for this builder:
    True or False beats the setting prompts.temporal_context, None (the
    default) follows it, and any other value is refused. A planner reads
    the attribute when it prepares its builder, a cached copy, so set it
    before the first plan or call the planner's invalidate_prompt_cache()
    after changing it.
    """

    def __init__(self):
        self.role_definition: Optional[RoleDefinition] = None
        self.tool_instructions: List[ToolInstruction] = []
        self.worker_instructions: List[WorkerInstruction] = []
        self.format_instructions: List[FormatInstruction] = []
        self.examples: List[Example] = []
        self._temporal_context: Optional[bool] = None
        # The scheduling rule the catalog opens with, set by add_tool_registry
        # for a planner that issues several calls per turn.
        self._scheduling_rule: Optional[str] = None

    @property
    def temporal_context(self) -> Optional[bool]:
        """The Current Time switch: True, False, or None to follow the setting."""
        return self._temporal_context

    @temporal_context.setter
    def temporal_context(self, value: Optional[bool]) -> None:
        """Set the switch, refusing anything but True, False, or None.

        Raises:
            ConfigurationError: When value is not True, False, or None.
        """
        if value is not True and value is not False and value is not None:
            raise ConfigurationError(
                "PromptBuilder.temporal_context must be True, False, or None; "
                f"got {type_name(value)}."
            )
        self._temporal_context = value

    def clone(self) -> "PromptBuilder":
        """Return a deep copy of this builder."""
        return copy.deepcopy(self)

    def set_format_instruction(self, name: str, text: str) -> None:
        """Replace the text of the format instruction with this name, or add one.

        A replaced instruction keeps its position, so overriding one
        instruction leaves the rest of the section in order.

        Raises:
            ConfigurationError: When name is not a non-empty string.
        """
        _set_named(self.format_instructions, FormatInstruction, name, text)

    def remove_format_instruction(self, name: str) -> None:
        """Remove the format instruction with this name.

        Raises:
            ConfigurationError: When no format instruction carries the name.
        """
        _remove_named(self.format_instructions, name, "format instruction")

    def set_example(self, name: str, text: str) -> None:
        """Replace the text of the example with this name, or add one.

        Raises:
            ConfigurationError: When name is not a non-empty string.
        """
        _set_named(self.examples, Example, name, text)

    def remove_example(self, name: str) -> None:
        """Remove the example with this name.

        Raises:
            ConfigurationError: When no example carries the name.
        """
        _remove_named(self.examples, name, "example")

    def check_names(self, reserved: Iterable[str] = ()) -> None:
        """Refuse a name two entries of one section share, or a reserved name.

        A planner reserves the names of its mandatory format instructions,
        so an application entry cannot pose as part of the parser contract.

        Raises:
            ConfigurationError: When a section repeats a name, or a format
                instruction carries a reserved name.
        """
        for kind, items in (
            ("format instruction", self.format_instructions),
            ("example", self.examples),
        ):
            repeated = repeated_names(entry_name(item) for item in items)
            if repeated:
                raise ConfigurationError(
                    f"More than one {kind} is named {', '.join(map(repr, repeated))}; "
                    "an entry name must be unique within its section."
                )
        named = {
            name
            for name in map(entry_name, self.format_instructions)
            if name is not None
        }
        taken = sorted(named & set(reserved))
        if taken:
            raise ConfigurationError(
                f"The format instruction name(s) {', '.join(map(repr, taken))} "
                "belong to the planner's mandatory format rules, which cannot "
                "be overridden; choose another name."
            )

    def add_tool_registry(
        self,
        tool_registry: AbstractToolRegistry,
        *,
        show_scheduling: bool = False,
        example_call: Optional[Callable[[str, str], str]] = None,
    ) -> None:
        """Add a ToolCatalogEntry for every registered tool, derived from its input schema.

        show_scheduling is for a planner that issues several calls per turn:
        each entry then states the tool's side effect, read through
        scheduling_side_effect, and the catalog opens with the one rule
        sentence saying which adjacent calls run at the same time. Both
        follow the rule AbstractToolExecutor states, with the setting
        tool_dispatch.parallel_read_only read here; an executor built with an
        explicit parallel_read_only that differs from the setting is not
        described by this catalog.

        example_call is passed to every entry (ToolCatalogEntry): a planner
        that teaches a call syntax passes the renderer of its examples.

        Raises:
            ConfigurationError: When example_call is given and is not
                callable, or as ToolCatalogEntry.
        """
        if example_call is not None and not callable(example_call):
            raise ConfigurationError(
                "add_tool_registry needs a callable example_call; got "
                f"{type_name(example_call)}."
            )
        parallel_read_only = False
        if show_scheduling:
            from fairlib.core.config import resolve_setting

            parallel_read_only = bool(
                resolve_setting(None, "tool_dispatch", "parallel_read_only")
            )
            self._scheduling_rule = render_scheduling_rule(parallel_read_only)
        for name, tool in tool_registry.get_all_tools().items():
            self.tool_instructions.append(
                ToolCatalogEntry(
                    name,
                    tool.description,
                    tool.input_schema,
                    side_effect=(
                        scheduling_side_effect(tool) if show_scheduling else None
                    ),
                    parallel_read_only=parallel_read_only,
                    example_call=example_call,
                )
            )

    def render_tool_catalog(self) -> str:
        """Render the available-tools section from the configured tool entries.

        When add_tool_registry was asked to show scheduling, the scheduling
        rule is the first line, stated once for the whole catalog.
        """
        lines = [] if self._scheduling_rule is None else [self._scheduling_rule]
        lines.extend(item.render() for item in self.tool_instructions)
        return "\n".join(lines)

    def _temporal_context_on(self) -> bool:
        """Whether the time line renders: the attribute, else the setting."""
        from fairlib.core.config import resolve_setting

        return (
            resolve_setting(self.temporal_context, "prompts", "temporal_context")
            is True
        )

    def _temporal_context_line(self) -> str:
        """The time line for the pinned instant, else for the clock read now."""
        from fairlib.core.config import resolve_setting

        instant = resolve_setting(None, "prompts", "temporal_context_time")
        if instant is None:
            instant = datetime.now().astimezone()
        stamp = instant.isoformat(timespec="seconds")
        return f"Current time: {stamp} ({_WEEKDAYS[instant.weekday()]})"

    def render_temporal_context(self) -> Optional[str]:
        """Return the Current Time line when the switch resolves on, else None.

        The line is the instant in ISO-8601 to the second with its UTC
        offset, then the English weekday. The instant is the setting
        prompts.temporal_context_time when it is set, else the local clock
        read at this call.
        """
        if not self._temporal_context_on():
            return None
        return self._temporal_context_line()

    def build_system_prompt_string(
        self, *, temporal_context: Optional[bool] = None
    ) -> str:
        """Build the system prompt string from all configured items.

        The sections run Role and Goal, Current Time, Available Tools,
        Available Workers, Example Workflows, Output Format, so the format
        rules close the prompt. temporal_context True or False beats the
        builder's attribute and the setting; False gives the stable string
        used for export and comparison.
        """
        if temporal_context is None:
            temporal_context = self._temporal_context_on()
        prompt_parts = []
        if self.role_definition:
            prompt_parts.append(
                f"# --- Role and Goal ---\n{self.role_definition.render()}"
            )
        if temporal_context:
            prompt_parts.append(
                f"# --- Current Time ---\n{self._temporal_context_line()}"
            )
        if self.tool_instructions:
            prompt_parts.append(
                f"# --- Available Tools ---\n{self.render_tool_catalog()}"
            )
        if self.worker_instructions:
            rendered_workers = "\n".join(
                [item.render() for item in self.worker_instructions]
            )
            prompt_parts.append(f"# --- Available Workers ---\n{rendered_workers}")
        if self.examples:
            rendered_examples = "\n\n".join(
                [
                    f"--- Example {i + 1} ---\n{item.render()}"
                    for i, item in enumerate(self.examples)
                ]
            )
            prompt_parts.append(f"# --- Example Workflows ---\n{rendered_examples}")
        if self.format_instructions:
            rendered_formats = "\n".join(
                [item.render() for item in self.format_instructions]
            )
            prompt_parts.append(f"# --- Output Format ---\n{rendered_formats}")
        return "\n\n".join(prompt_parts)

    def build_message_list(
        self, history: List[Message], user_input: Optional[str]
    ) -> List[Message]:
        """Build the message list for the model: system prompt, history, then the user turn.

        Adjacent user messages are joined into one (coalesce_user_turns), so
        an observation and the continuation after it reach the model as one
        user turn; the history itself is not changed.
        """
        messages = []
        system_prompt_content = self.build_system_prompt_string()

        if system_prompt_content:
            messages.append(Message(role="system", content=system_prompt_content))

        messages.extend(history)

        # Falsy check on purpose: None and "" both mean no user message this turn.
        if user_input:
            message = Message(role="user", content=user_input)
            # Skip only when this turn is already the last history entry (the
            # validator path pre-commits it); matching anywhere in history
            # would drop a repeated "yes" or "ok" as a false duplicate.
            if not history or history[-1] != message:
                messages.append(message)

        return coalesce_user_turns(messages)


__all__ = ["PromptBuilder"]
