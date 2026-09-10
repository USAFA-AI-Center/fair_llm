"""Agent capability value types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from fairlib.core.prompts.items import WorkerInstruction

_SEQUENCE_FIELDS = (
    "capabilities",
    "limitations",
    "example_tasks",
    "delegation_keywords",
    "tools",
)


@dataclass(frozen=True)
class AgentCapability:
    """Structured description of what an agent can do, used to build worker instructions and delegation guidance.

    Immutable; a list given for a sequence field is stored as a tuple.
    """

    name: str
    primary_function: str
    capabilities: Tuple[str, ...] = ()
    limitations: Tuple[str, ...] = ()
    input_format: str = ""
    output_format: str = ""
    example_tasks: Tuple[str, ...] = ()
    delegation_keywords: Tuple[str, ...] = ()
    tools: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Coerce to tuples so a list argument cannot be mutated after
        # construction, the way ToolCallBatch stores its actions.
        for name in _SEQUENCE_FIELDS:
            object.__setattr__(self, name, tuple(getattr(self, name)))

    def to_worker_instruction(self) -> WorkerInstruction:
        """Convert to a WorkerInstruction for use in prompts."""
        description = f"{self.primary_function}"
        if self.input_format:
            description += f" Input: {self.input_format}."
        if self.output_format:
            description += f" Output: {self.output_format}."
        return WorkerInstruction(self.name, description)

    def to_detailed_description(self) -> str:
        """Render the capability as a multi-line description block."""
        parts = [
            f"AGENT: {self.name}",
            f"PRIMARY FUNCTION: {self.primary_function}",
        ]

        if self.capabilities:
            parts.append("CAPABILITIES:")
            parts.extend([f"- {cap}" for cap in self.capabilities])

        if self.limitations:
            parts.append("LIMITATIONS:")
            parts.extend([f"- {lim}" for lim in self.limitations])

        if self.input_format:
            parts.append(f"INPUT FORMAT: {self.input_format}")

        if self.output_format:
            parts.append(f"OUTPUT FORMAT: {self.output_format}")

        if self.tools:
            parts.append(f"TOOLS: {', '.join(self.tools)}")

        if self.example_tasks:
            parts.append("EXAMPLE TASKS:")
            parts.extend([f"- {task}" for task in self.example_tasks])

        return "\n".join(parts)


__all__ = ["AgentCapability"]
