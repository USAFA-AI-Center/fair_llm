"""
Prompt item value types for FAIR-LLM prompt construction.

This module contains the small, renderable objects that make up prompt sections.
Prompt builders live in fairlib.core.prompts.builders; schema-to-text rendering
lives in fairlib.core.prompts.schema_render; non-prompt concerns such as
conversation history and agent capabilities live on their own surfaces and are
re-exported from fairlib.core.prompts for backwards compatibility.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict

from pydantic import BaseModel

from fairlib.core.prompts.schema_render import render_schema_fields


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
        # Rendering walks the Pydantic schema's fields; the schema is a class
        # and the entry is immutable after construction, so the rendered
        # string is computed once, eagerly, right here. On a prepared builder
        # that lives across plan calls this removes the per-turn schema
        # introspection entirely, with no lazy branch to reason about.
        self._rendered: str = (
            f"- {self.name}: {self.description}\n"
            f"{render_schema_fields(self.input_schema)}"
        )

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


__all__ = [
    "PromptItem",
    "RoleDefinition",
    "ToolInstruction",
    "ToolCatalogEntry",
    "WorkerInstruction",
    "FormatInstruction",
    "Example",
    "DateContextMixin",
]
