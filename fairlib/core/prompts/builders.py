"""PromptBuilder: assembles the system prompt and the message list sent to the model."""

from __future__ import annotations

import copy
from typing import List, Optional

from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.message import Message
from fairlib.core.prompts.items import (
    DateContextMixin,
    Example,
    FormatInstruction,
    RoleDefinition,
    ToolCatalogEntry,
    ToolInstruction,
    WorkerInstruction,
)


class PromptBuilder:
    """Assembles a system prompt from its items and combines it with history into a message list."""

    def __init__(self):
        self.role_definition: Optional[RoleDefinition] = None
        self.tool_instructions: List[ToolInstruction] = []
        self.worker_instructions: List[WorkerInstruction] = []
        self.format_instructions: List[FormatInstruction] = []
        self.examples: List[Example] = []
        self.date_context: DateContextMixin = DateContextMixin()

    def clone(self) -> "PromptBuilder":
        """Return a deep copy of this builder."""
        return copy.deepcopy(self)

    def add_tool_registry(self, tool_registry: AbstractToolRegistry) -> None:
        """Add a ToolCatalogEntry for every registered tool, derived from its input schema."""
        for name, tool in tool_registry.get_all_tools().items():
            self.tool_instructions.append(
                ToolCatalogEntry(name, tool.description, tool.input_schema)
            )

    def render_tool_catalog(self) -> str:
        """Render the available-tools section from the configured tool entries."""
        return "\n".join(item.render() for item in self.tool_instructions)

    def get_date_context_line(self) -> str | None:
        """Return the run-scoped date line, or None when date context is disabled."""
        if not self.date_context:
            return None
        return self.date_context.get_current_date_context()["date_context"]

    def build_system_prompt_string(self, *, include_date_context: bool = True) -> str:
        """Build the system prompt string from all configured items.

        include_date_context=False leaves the date section out, which gives a
        stable string for export and comparison.
        """
        prompt_parts = []
        if self.role_definition:
            prompt_parts.append(
                f"# --- Role and Goal ---\n{self.role_definition.render()}"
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
        if self.format_instructions:
            rendered_formats = "\n".join(
                [item.render() for item in self.format_instructions]
            )
            prompt_parts.append(f"# --- Output Format ---\n{rendered_formats}")
        if self.examples:
            rendered_examples = "\n\n".join(
                [
                    f"--- Example {i + 1} ---\n{item.render()}"
                    for i, item in enumerate(self.examples)
                ]
            )
            prompt_parts.append(f"# --- Example Workflows ---\n{rendered_examples}")
        if include_date_context and self.date_context:
            # Only the date line, so prompt bytes stay stable within a day
            # for provider prompt caching. Set date_context to None to disable.
            date_line = self.get_date_context_line()
            if date_line:
                prompt_parts.append(f"# --- Current Date Information ---\n{date_line}")

        return "\n\n".join(prompt_parts)

    def build_message_list(
        self, history: List[Message], user_input: Optional[str]
    ) -> List[Message]:
        """Build the message list for the model: system prompt, history, then the user turn."""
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

        return messages


__all__ = ["PromptBuilder"]
