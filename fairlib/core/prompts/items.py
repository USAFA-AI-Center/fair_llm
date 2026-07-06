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
from typing import TYPE_CHECKING, Dict, List

from pydantic import BaseModel

from fairlib.core.prompts.schema_render import render_schema_fields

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
        # string is computed once and reused. On a prepared builder that
        # lives across plan calls this removes the per-turn schema
        # introspection entirely.
        self._rendered: str | None = None

    def render(self) -> str:
        if self._rendered is None:
            self._rendered = (
                f"- {self.name}: {self.description}\n"
                f"{render_schema_fields(self.input_schema)}"
            )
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
    "WorkerInstruction",
    "FormatInstruction",
    "Example",
    "StrictFormatInstruction",
    "DateContextMixin",
    "DelegationExample",
    "EnhancedWorkerInstruction",
]
