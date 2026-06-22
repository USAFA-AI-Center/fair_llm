"""Agent capability value types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from fairlib.core.prompts.items import WorkerInstruction


@dataclass
class AgentCapability:
    """
    Structured description of what an agent can do.

    This provides a standardized way to describe agent capabilities
    that can be used for:
    - Generating worker instructions
    - Creating delegation guidance
    - Building agent descriptions
    """

    name: str
    primary_function: str
    capabilities: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    input_format: str = ""
    output_format: str = ""
    example_tasks: List[str] = field(default_factory=list)
    delegation_keywords: List[str] = field(default_factory=list)
    tools: List[str] = field(default_factory=list)

    def to_worker_instruction(self) -> WorkerInstruction:
        """Convert to a WorkerInstruction for use in prompts."""
        description = f"{self.primary_function}"
        if self.input_format:
            description += f" Input: {self.input_format}."
        if self.output_format:
            description += f" Output: {self.output_format}."
        return WorkerInstruction(self.name, description)

    def to_detailed_description(self) -> str:
        """Generate a detailed description for the agent."""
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
