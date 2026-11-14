# <REVIEWED_APPROVED>
# fairlib/core/prompts/builders.py
"""PromptBuilder: assembles the system prompt and the message list sent to the model."""

from __future__ import annotations

import copy
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Type,
    Union,
    cast,
)

from pydantic import BaseModel

from fairlib.core.errors import ConfigurationError, ToolInputValidationError
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    type_name,
)
from fairlib.core.message import (
    FinalAnswer,
    Message,
    Observation,
    ToolCallBatch,
    ToolCallBlock,
    ToolResultBlock,
    coalesce_user_turns,
)
from fairlib.core.prompts.items import (
    Example,
    FormatInstruction,
    RoleDefinition,
    ToolCatalogEntry,
    ToolInstruction,
    entry_name,
    repeated_names,
)
from fairlib.core.prompts.schema_render import render_scheduling_rule
from fairlib.core.tool_input_schema import validate_tool_input
from fairlib.core.tool_registry import ToolRegistry

if TYPE_CHECKING:
    from fairlib.core.interfaces.planner import AbstractPlanner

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


def _set_named(
    items: List, factory: Type[_NamedItem], name: object, *fields: Any
) -> None:
    """Replace the entry carrying name in place, or append a new one built from fields."""
    key = _checked_name(name)
    entry = factory(*fields, name=key)
    for index, item in enumerate(items):
        if entry_name(item) == key:
            items[index] = entry
            return
    items.append(entry)


def _remove_named(items: List, name: object, kind: str) -> None:
    """Remove the entry carrying name, refusing a name no entry carries."""
    key = _checked_name(name)
    for index, item in enumerate(items):
        if entry_name(item) == key:
            del items[index]
            return
    raise ConfigurationError(f"No {kind} is named {key!r}.")


def _quoted(tool_name: str) -> str:
    """An example's tool name, quoted and bounded for a refusal."""
    return repr(bounded(tool_name, MAX_QUOTED_KEY_CHARS))


def _catalog_schema(
    schemas: Dict[str, Type[BaseModel]], tool_name: str, refusal: str
) -> Type[BaseModel]:
    """The input_schema the catalog holds for tool_name; refusal opens the error when it holds none."""
    schema = schemas.get(exact_str(tool_name))
    if schema is None:
        raise ConfigurationError(
            f"{refusal} {_quoted(tool_name)}, which the tool catalog does not hold."
        )
    return schema


class PromptBuilder:
    """Assembles a system prompt from its items and combines it with history into a message list.

    Format instructions and examples may carry a name. A named entry is
    replaced or removed by that name, so a consumer customizes one
    instruction without rewriting the section; unnamed entries are plain
    list items. Examples render through the planner set with
    set_example_renderer, and every tool an example calls or answers must
    be in the catalog add_tool_registry built.

    temporal_context switches the Current Time section for this builder:
    True or False beats the setting prompts.temporal_context, None (the
    default) follows it, and any other value is refused. A planner reads
    the attribute each time it prepares the builder for a call, so a
    change reaches the next call.
    """

    def __init__(self):
        self.role_definition: Optional[RoleDefinition] = None
        self.tool_instructions: List[ToolInstruction] = []
        self.format_instructions: List[FormatInstruction] = []
        self.examples: List[Example] = []
        self._temporal_context: Optional[bool] = None
        # The scheduling rule the catalog opens with, set by add_tool_registry
        # for a planner that issues several calls per turn.
        self._scheduling_rule: Optional[str] = None
        # The planner whose renderers write the example turns.
        self._example_renderer: Optional[AbstractPlanner] = None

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
        """Return a deep copy of this builder; the example renderer is shared, not copied."""
        renderer = self._example_renderer
        return copy.deepcopy(self, {id(renderer): renderer})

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

    def set_example(
        self,
        name: str,
        user: Optional[str],
        steps: Sequence[Union[ToolCallBatch, Observation, FinalAnswer]],
    ) -> None:
        """Replace the example with this name by Example(user, steps), or add one.

        Raises:
            ConfigurationError: When name is not a non-empty string, or as
                Example.
        """
        _set_named(self.examples, Example, name, user, steps)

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

    def set_example_renderer(self, planner: AbstractPlanner) -> None:
        """Write the example turns with planner's render_step and render_observation.

        A planner sets itself on the builder it prepares for a call, so each
        example turn is the turn its history holds for the same step. An
        observation's call id is minted per example (example-1-1, ...).

        Raises:
            ConfigurationError: When planner is not an AbstractPlanner.
        """
        from fairlib.core.session_log import checked_planner

        self._example_renderer = checked_planner(
            planner, "PromptBuilder.set_example_renderer"
        )

    def add_tool_registry(
        self,
        tool_registry: ToolRegistry,
        *,
        show_scheduling: bool = False,
        example_call: Optional[Callable[[str, str], str]] = None,
    ) -> None:
        """Add a ToolCatalogEntry for every registered tool, derived from its input schema.

        show_scheduling is for a planner that issues several calls per turn:
        each entry then states the tool's side effect, and the catalog opens
        with the one rule sentence saying which adjacent calls run at the same
        time. Both
        follow the rule ToolExecutor states, with the setting
        tool_dispatch.parallel_read_only read here; an executor built with an
        explicit parallel_read_only that differs from the setting is not
        described by this catalog.

        example_call is passed to every entry (ToolCatalogEntry): a planner
        that teaches a call syntax passes the renderer of its examples, which
        returns the call text only; each entry writes the "Example call:"
        label.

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
                    side_effect=tool.side_effect if show_scheduling else None,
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
        Example Workflows, Output Format, so the format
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
        if self.examples:
            rendered_examples = "\n\n".join(
                f"--- Example {number} ---\n{self._render_example(number, item)}"
                for number, item in enumerate(self.examples, start=1)
            )
            prompt_parts.append(f"# --- Example Workflows ---\n{rendered_examples}")
        if self.format_instructions:
            rendered_formats = "\n".join(
                [item.render() for item in self.format_instructions]
            )
            prompt_parts.append(f"# --- Output Format ---\n{rendered_formats}")
        return "\n\n".join(prompt_parts)

    def _render_example(self, number: int, example: Example) -> str:
        """The example's user line, then each step's turn as the renderer writes it.

        Raises:
            ConfigurationError: When example is not an Example, no renderer
                is set, a step calls or answers a tool the catalog
                (add_tool_registry) does not hold, a call's input is refused
                by its tool's input_schema, or the renderer writes a native
                tool-call turn, which a system prompt cannot show.
        """
        from fairlib.core.session_log import rendered_observation, rendered_step

        if not exact_isinstance(example, Example):
            raise ConfigurationError(
                f"PromptBuilder: example {number} is {type_name(example)}, not an "
                "Example."
            )
        planner = self._example_renderer
        if planner is None:
            raise ConfigurationError(
                "PromptBuilder holds examples and no planner to render them; a "
                "planner sets itself with set_example_renderer when it prepares "
                "the prompt."
            )
        schemas = {
            entry.name: entry.input_schema
            for entry in self.tool_instructions
            if exact_isinstance(entry, ToolCatalogEntry)
        }
        name = entry_name(example)
        label = f"example {number}" if name is None else f"example {number} ({name!r})"
        lines = [] if example.user is None else [f"User: {example.user}"]
        results = 0
        for step_number, step in enumerate(example.steps, start=1):
            where = f"PromptBuilder: step {step_number} of {label}:"
            if exact_isinstance(step, Observation):
                _catalog_schema(schemas, step.tool_name, f"{where} it answers")
                results += 1
                call_id = f"example-{number}-{results}"
                turn = rendered_observation(planner, step, call_id)
            else:
                if exact_isinstance(step, ToolCallBatch):
                    for action in step.actions:
                        schema = _catalog_schema(
                            schemas, action.tool_name, f"{where} it calls"
                        )
                        try:
                            validate_tool_input(
                                schema, action.tool_input, tool_name=action.tool_name
                            )
                        except ToolInputValidationError as exc:
                            raise ConfigurationError(
                                f"{where} its input to {_quoted(action.tool_name)} "
                                f"is refused: {exception_text(exc)}"
                            ) from exc
                turn = rendered_step(
                    planner, cast(Union[ToolCallBatch, FinalAnswer], step)
                )
            if any(
                exact_isinstance(block, (ToolCallBlock, ToolResultBlock))
                for block in turn.content
            ):
                raise ConfigurationError(
                    f"{type_name(planner)} writes example {number} as a native "
                    "tool-call turn, which a system prompt cannot show."
                )
            lines.append(turn.text)
        return "\n".join(lines)

    def build_message_list(
        self, history: List[Message], continuation: Optional[str] = None
    ) -> List[Message]:
        """Build the message list for the model: system prompt, history, then the continuation.

        continuation, when given and not empty, is added as a user turn after
        the history. Adjacent user messages are joined into one
        (coalesce_user_turns), so an observation and the continuation after
        it reach the model as one user turn; the history itself is not
        changed.
        """
        messages = []
        system_prompt_content = self.build_system_prompt_string()

        if system_prompt_content:
            messages.append(Message.system(system_prompt_content))

        messages.extend(history)

        if continuation:
            messages.append(Message.user(continuation))

        return coalesce_user_turns(messages)


__all__ = ["PromptBuilder"]
