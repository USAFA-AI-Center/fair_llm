"""
Prompt item value types for FAIR-LLM prompt construction.

This module contains the small, renderable objects that make up prompt sections.
Prompt builders live in :mod:`fairlib.core.prompts.builders`; non-prompt concerns
such as conversation history and agent capabilities live on their own surfaces and
are re-exported from :mod:`fairlib.core.prompts` for backwards compatibility.
"""

from __future__ import annotations

import enum
import json
import types
from abc import ABC, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING, Dict, List, Literal, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

if TYPE_CHECKING:
    # Type-only import: AgentCapability lives on its own surface and importing it
    # at runtime would cycle (capabilities imports WorkerInstruction from here).
    from fairlib.core.capabilities import AgentCapability


class PromptItem(ABC):
    """An abstract base class for any component of a system prompt."""

    @abstractmethod
    def render(self) -> str:
        """Renders the component's content into a string."""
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


_PRIMITIVE_TYPE_LABELS = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    tuple: "array",
    set: "array",
    frozenset: "array",
    dict: "object",
}

# Container origins whose single element type is worth unwrapping into the label.
# JSON has only arrays, so all of these read as "array of <element>".
_SEQUENCE_ORIGINS = (list, tuple, set, frozenset)


def _type_label(annotation: object, _depth: int = 0) -> str:
    """A short, model-readable name for a field's type annotation.

    Optional and Union annotations (both Optional[str] and the str or None form)
    are unwrapped to their non-None members, so an optional field reads as its
    underlying type. A Literal or an Enum enumerates its allowed values, so the
    model sees the legal choices. A homogeneous sequence such as list[str] reads
    as "array of string", so the element type - and any Literal or Enum choices
    on it - reach the model instead of collapsing to a bare "array". A nested
    model is expanded one level into "object {field (type), ...}" so the model
    can see the shape it must build; deeper nesting and self-referential models
    stop at the type name to keep the line bounded. Anything else falls back to
    the type's own name.
    """
    origin = get_origin(annotation)
    if origin is Union or isinstance(annotation, types.UnionType):
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(members) == 1:
            return _type_label(members[0], _depth)
        if members:
            return " or ".join(_type_label(arg, _depth) for arg in members)
    if origin is Literal:
        return "one of " + ", ".join(_format_default(value) for value in get_args(annotation))
    if origin is not None:
        container = _PRIMITIVE_TYPE_LABELS.get(origin, getattr(origin, "__name__", str(origin)))
        if origin in _SEQUENCE_ORIGINS:
            elements = [arg for arg in get_args(annotation) if arg not in (Ellipsis, type(None))]
            if len(elements) == 1:
                return f"{container} of {_type_label(elements[0], _depth)}"
        return container
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return "one of " + ", ".join(_format_default(member.value) for member in annotation)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel) and _depth == 0:
        inner = ", ".join(
            f"{field_name} ({_type_label(field.annotation, _depth + 1)})"
            for field_name, field in annotation.model_fields.items()
        )
        return f"object {{{inner}}}" if inner else "object"
    return _PRIMITIVE_TYPE_LABELS.get(annotation, getattr(annotation, "__name__", str(annotation)))


def _format_default(value: object) -> str:
    """Render a field default the way the model should read it."""
    if isinstance(value, enum.Enum):
        # Show the value the model must emit ('normal'), not the member (Priority.NORMAL),
        # so a default reads the same way the enum's choices do.
        return _format_default(value.value)
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return repr(value)
    return str(value)


def _field_qualifier(field: FieldInfo) -> str:
    """The type-and-requiredness clause for one schema field.

    Required fields say so; optional fields show a concrete default when they
    have one, or read as optional when the default is None or a factory.
    """
    label = _type_label(field.annotation)
    if field.is_required():
        return f"{label}, required"
    if field.default_factory is not None or field.default is None:
        return f"{label}, optional"
    return f"{label}, default {_format_default(field.default)}"


def render_schema_fields(schema: type[BaseModel]) -> str:
    """Render one indented line per input field of a Pydantic schema.

    Each line is "name (type, requiredness): description" - the type and
    requiredness from the field annotation, the description from the field. A
    schema with no fields renders a single "(no input)" line. This is the one
    description of a tool's input shape: the prompt catalog shows it up front,
    and the executor echoes it back when it rejects a malformed call, so the
    model is coached from the same source it was given.
    """
    fields = schema.model_fields
    if not fields:
        return "    (no input)"
    lines = []
    for field_name, field in fields.items():
        description = field.description or "no description"
        lines.append(f"    {field_name} ({_field_qualifier(field)}): {description}")
    return "\n".join(lines)


def _example_value(annotation: object, _depth: int = 0) -> object:
    """A minimal placeholder value for a field annotation, for an example call.

    Mirrors _type_label's structure: Optional/Union picks the first concrete
    member, a Literal or Enum uses its first legal choice, a sequence becomes a
    one-element array, and a nested model becomes an example object one level
    deep. Deeper nesting collapses to a string placeholder so a self-referential
    schema cannot recurse forever. The result is structurally valid, not
    necessarily semantically meaningful.
    """
    origin = get_origin(annotation)
    if origin is Union or isinstance(annotation, types.UnionType):
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        if members:
            return _example_value(members[0], _depth)
    if origin is Literal:
        args = get_args(annotation)
        return args[0] if args else "value"
    if origin in _SEQUENCE_ORIGINS:
        elements = [arg for arg in get_args(annotation) if arg not in (Ellipsis, type(None))]
        return [_example_value(elements[0], _depth)] if len(elements) == 1 else []
    if origin is not None:
        # dict and other generics: an empty object is the safe placeholder.
        return {}
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        members = list(annotation)
        return members[0].value if members else "value"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel) and _depth < 1:
        return {
            field_name: _example_value(field.annotation, _depth + 1)
            for field_name, field in annotation.model_fields.items()
        }
    if annotation is bool:
        return True
    if annotation is int:
        return 0
    if annotation is float:
        return 0.0
    return "text" if annotation is str else "value"


def render_schema_example(schema: type[BaseModel]) -> str:
    """Render a minimal example tool_input JSON object for a schema.

    A weak model often does not infer from the field grammar alone that it must
    emit a JSON object; a concrete example makes the shape unambiguous. Each
    value is a placeholder - a Literal or Enum uses its first legal choice, a
    nested model becomes a nested object - so the example is structurally valid.
    """
    example = {
        field_name: _example_value(field.annotation)
        for field_name, field in schema.model_fields.items()
    }
    return json.dumps(example)


def render_schema_hint(schema: type[BaseModel]) -> str:
    """The correction block for a rejected tool call: field spec plus an example.

    The field lines say what each field is; the example line says the literal
    JSON shape to emit. A capable model needs only the fields; a weak one that
    did not realize it must produce JSON is shown the shape outright. This is
    what the agent loop echoes back into the observation on a validation error.
    """
    if not schema.model_fields:
        return render_schema_fields(schema)
    return f"{render_schema_fields(schema)}\n    Example call: {render_schema_example(schema)}"


class ToolCatalogEntry(ToolInstruction):
    """A tool's catalog entry, with its input fields derived from its schema.

    Subclasses ToolInstruction so the tool name and one-line summary store and
    serialize the same way. Its render adds one line per input field - name,
    type, whether it is required, any default, and the field's own description -
    read from the tool's Pydantic input schema, so the prompt the model sees and
    the schema the executor enforces cannot drift apart.
    """

    def __init__(self, name: str, summary: str, input_schema: type[BaseModel]):
        super().__init__(name, summary)
        self.input_schema = input_schema

    def render(self) -> str:
        return f"- {self.name}: {self.description}\n{render_schema_fields(self.input_schema)}"


class WorkerInstruction(PromptItem):
    """Describes a single available worker agent."""

    def __init__(self, name: str, role_description: str):
        self.name = name
        self.role_description = role_description

    def render(self) -> str:
        return f"- {self.name}: {self.role_description}"


class FormatInstruction(PromptItem):
    """Provides a single, specific instruction on how the LLM should format its response."""

    def __init__(self, text: str):
        self.text = text

    def render(self) -> str:
        return self.text


class Example(PromptItem):
    """Provides a single few-shot example to guide the LLM's behavior."""

    def __init__(self, text: str):
        self.text = text

    def render(self) -> str:
        return self.text


class StrictFormatInstruction(FormatInstruction):
    """
    Format instruction with explicit DO/DON'T rules for smaller models.

    Smaller models (3B-7B) often need very explicit formatting guidance
    to avoid common mistakes like code fences, nested JSON, or multi-turn outputs.
    """

    @staticmethod
    def json_output_rules() -> "StrictFormatInstruction":
        """Standard rules for JSON output without code fences."""
        return StrictFormatInstruction(
            "OUTPUT FORMAT RULES:\n"
            "1. Output EXACTLY one Thought line and one Action line\n"
            "2. Action must be a FLAT JSON object on a single line\n"
            "3. Do NOT wrap JSON in code fences (no ```)\n"
            "4. Do NOT nest the action inside another object\n"
            "5. Do NOT output multiple turns at once"
        )

    @staticmethod
    def delegation_rules(valid_workers: List[str]) -> "StrictFormatInstruction":
        """Rules specific to manager delegation."""
        workers_str = ", ".join(valid_workers)
        return StrictFormatInstruction(
            "DELEGATION RULES:\n"
            f"- Valid workers: {workers_str}\n"
            "- You can ONLY use 'delegate' or 'final_answer' as tool_name\n"
            "- You CANNOT use worker tools directly - you MUST delegate\n"
            "- Delegate to ONE worker at a time, then wait for the result"
        )

    @staticmethod
    def correct_format_example() -> "StrictFormatInstruction":
        """Shows correct vs incorrect format."""
        return StrictFormatInstruction(
            "CORRECT FORMAT:\n"
            "Thought: [your reasoning here]\n"
            'Action: {"tool_name": "delegate", "tool_input": {"worker_name": "WorkerName", "task": "task description"}}\n\n'
            "WRONG FORMATS (do not do these):\n"
            '- ```json\\n{...}\\n``` (no code fences)\n'
            '- {"thought": "...", "action": {...}} (no nested structure)\n'
            "- Multiple Thought/Action pairs in one response"
        )


class DateContextMixin:
    """Mixin to add date context to any component."""

    @staticmethod
    def get_current_date_context() -> Dict[str, str]:
        """Get comprehensive date context."""
        now = datetime.now()
        return {
            "current_date": now.strftime("%Y-%m-%d"),
            "current_year": str(now.year),
            "current_month": now.strftime("%B"),
            "current_day": str(now.day),
            "date_context": f"Today is {now.strftime('%A, %B %d, %Y')}",
            "timestamp": now.isoformat(),
        }

    def enhance_with_date(self, text: str) -> str:
        """Add date context to any text."""
        date_info = self.get_current_date_context()
        date_context = (
            f" (Current date: {date_info['current_month']} "
            f"{date_info['current_day']}, {date_info['current_year']})"
        )
        return text + date_context


class DelegationExample(Example):
    """
    A single-turn delegation example for manager agents.

    Unlike multi-turn examples, these show ONE decision point at a time,
    which smaller models handle much better.
    """

    def __init__(
        self,
        context: str,
        thought: str,
        worker_name: str,
        task: str,
        is_final_answer: bool = False,
    ):
        """
        Create a single-turn delegation example.

        Args:
            context: The situation (e.g., "User Request: ..." or "Tool Observation: ...")
            thought: The manager's reasoning
            worker_name: Which worker to delegate to (or ignored if is_final_answer)
            task: The task description (or the final answer text if is_final_answer)
            is_final_answer: If True, creates a final_answer action instead of delegate
        """
        self.context = context
        self.thought = thought
        self.worker_name = worker_name
        self.task = task
        self.is_final_answer = is_final_answer

        if is_final_answer:
            action_json = f'{{"tool_name": "final_answer", "tool_input": "{task}"}}'
        else:
            action_json = f'{{"tool_name": "delegate", "tool_input": {{"worker_name": "{worker_name}", "task": "{task}"}}}}'

        text = f"{context}\n\nThought: {thought}\nAction: {action_json}"
        super().__init__(text)

    @staticmethod
    def initial_delegation(
        user_request: str, thought: str, worker_name: str, task: str
    ) -> "DelegationExample":
        """Create an example for the first delegation step."""
        return DelegationExample(
            context=f"User Request: {user_request}",
            thought=thought,
            worker_name=worker_name,
            task=task,
        )

    @staticmethod
    def followup_delegation(
        observation: str, thought: str, worker_name: str, task: str
    ) -> "DelegationExample":
        """Create an example for a follow-up delegation after receiving results."""
        return DelegationExample(
            context=f"Tool Observation: {observation}",
            thought=thought,
            worker_name=worker_name,
            task=task,
        )

    @staticmethod
    def final_answer_example(
        observation: str, thought: str, answer: str
    ) -> "DelegationExample":
        """Create an example for providing the final answer."""
        return DelegationExample(
            context=f"Tool Observation: {observation}",
            thought=thought,
            worker_name="",
            task=answer,
            is_final_answer=True,
        )


class EnhancedWorkerInstruction(WorkerInstruction):
    """
    Worker instruction that includes capability details.

    Provides richer context about what a worker can do, which helps
    the manager make better delegation decisions.
    """

    def __init__(self, capability: "AgentCapability"):
        self.capability = capability
        super().__init__(capability.name, capability.primary_function)

    def render(self) -> str:
        """Render with extended details."""
        parts = [f"- {self.capability.name}: {self.capability.primary_function}"]

        if self.capability.input_format:
            parts.append(f"  Input: {self.capability.input_format}")

        if self.capability.output_format:
            parts.append(f"  Output: {self.capability.output_format}")

        if self.capability.delegation_keywords:
            parts.append(f"  Use when: {', '.join(self.capability.delegation_keywords)}")

        return "\n".join(parts)


__all__ = [
    "PromptItem",
    "RoleDefinition",
    "ToolInstruction",
    "ToolCatalogEntry",
    "render_schema_fields",
    "render_schema_example",
    "render_schema_hint",
    "WorkerInstruction",
    "FormatInstruction",
    "Example",
    "StrictFormatInstruction",
    "DateContextMixin",
    "DelegationExample",
    "EnhancedWorkerInstruction",
]
