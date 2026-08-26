"""Prompt builder implementations for FAIR-LLM."""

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
    """
    Assembles a system prompt and combines it with conversation history
    to create a structured list of messages for a chat model.
    """

    def __init__(self):
        self.role_definition: Optional[RoleDefinition] = None
        self.tool_instructions: List[ToolInstruction] = []
        self.worker_instructions: List[WorkerInstruction] = []
        self.format_instructions: List[FormatInstruction] = []
        self.examples: List[Example] = []
        self.date_context: DateContextMixin = DateContextMixin()

    def clone(self) -> "PromptBuilder":
        """Creates a deep copy of this builder instance."""
        return copy.deepcopy(self)

    def add_tool_registry(self, tool_registry: AbstractToolRegistry) -> None:
        """Populate the tool catalog from a registry.

        Each entry is derived from the tool's input schema, so the field list the
        model sees stays in lockstep with the schema the executor enforces.
        """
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
        """
        Builds the static system prompt string from all configured items.
        This string contains the instructions for the agent.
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
            # Render the human-readable date line only: prompt bytes must be
            # stable across plan calls within a day (a per-call timestamp
            # defeats provider prompt caching and KV-cache reuse), and raw
            # dict repr does not belong in a prompt. Set date_context to
            # None to disable the section.
            date_line = self.get_date_context_line()
            if date_line:
                prompt_parts.append(f"# --- Current Date Information ---\n{date_line}")

        return "\n\n".join(prompt_parts)

    def build_message_list(
        self, history: List[Message], user_input: Optional[str]
    ) -> List[Message]:
        """
        Constructs the final list of messages to be sent to the LLM using the
        native chat format.
        """
        messages = []
        system_prompt_content = self.build_system_prompt_string()

        if system_prompt_content:
            messages.append(Message(role="system", content=system_prompt_content))

        messages.extend(history)

        # Falsy check, deliberately NOT an is-None check: None (the loop's
        # continuation signal) and an empty string both mean "no user
        # message this turn", so neither appends a user message and prompt
        # bytes do not depend on which one arrives.
        if user_input:
            message = Message(role="user", content=user_input)
            # Skip the append only when this turn is already the LAST
            # history entry (the validator path pre-commits the user turn
            # before building). The comparison is against the last entry
            # alone: matching anywhere in history would silently drop a
            # repeated message ("yes", "ok") as a false duplicate and
            # invoke the model with no current user turn.
            if not history or history[-1] != message:
                messages.append(message)

        return messages


__all__ = ["PromptBuilder"]
