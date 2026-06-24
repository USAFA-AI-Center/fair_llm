"""Prompt builder implementations for FAIR-LLM."""

from __future__ import annotations

import copy
from typing import Dict, List, Optional

from fairlib.core.base_agent import BaseAgent
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.message import Message
from fairlib.core.prompts.items import (
    DateContextMixin,
    DelegationExample,
    Example,
    FormatInstruction,
    RoleDefinition,
    StrictFormatInstruction,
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

    def add_worker_dict(self, workers: Dict[str, BaseAgent]):
        """Helper to populate worker instructions from a dictionary."""
        for name, worker in workers.items():
            self.worker_instructions.append(WorkerInstruction(name, worker.role_description))

    def build_system_prompt_string(self) -> str:
        """
        Builds the static system prompt string from all configured items.
        This string contains the instructions for the agent.
        """
        prompt_parts = []
        if self.role_definition:
            prompt_parts.append(f"# --- Role and Goal ---\n{self.role_definition.render()}")
        if self.tool_instructions:
            prompt_parts.append(f"# --- Available Tools ---\n{self.render_tool_catalog()}")
        if self.worker_instructions:
            rendered_workers = "\n".join([item.render() for item in self.worker_instructions])
            prompt_parts.append(f"# --- Available Workers ---\n{rendered_workers}")
        if self.format_instructions:
            rendered_formats = "\n".join([item.render() for item in self.format_instructions])
            prompt_parts.append(f"# --- Output Format ---\n{rendered_formats}")
        if self.examples:
            rendered_examples = "\n\n".join(
                [f"--- Example {i + 1} ---\n{item.render()}" for i, item in enumerate(self.examples)]
            )
            prompt_parts.append(f"# --- Example Workflows ---\n{rendered_examples}")
        if self.date_context:
            prompt_parts.append(
                f"# --- Current Date Information ---\n{self.date_context.get_current_date_context()}"
            )

        return "\n\n".join(prompt_parts)

    def build_message_list(self, history: List[Message], user_input: str) -> List[Message]:
        """
        Constructs the final list of messages to be sent to the LLM using the
        native chat format.
        """
        messages = []
        system_prompt_content = self.build_system_prompt_string()

        if system_prompt_content:
            messages.append(Message(role="system", content=system_prompt_content))

        messages.extend(history)

        if user_input:
            message = Message(role="user", content=user_input)
            if message not in history:
                messages.append(message)

        return messages


class ManagerPromptBuilder(PromptBuilder):
    """
    Specialized PromptBuilder for manager agents with strict formatting.

    This builder is optimized for smaller models (3B-7B) that need very
    explicit formatting guidance. It includes:
    - Strict JSON format rules (no code fences, no nesting)
    - Single-turn examples (not multi-turn)
    - Explicit DO/DON'T instructions
    - Clear listing of valid actions

    Usage:
        builder = ManagerPromptBuilder(strict_mode=True)
        builder.set_role("You are a research team manager...")
        builder.set_workflow(["Researcher", "DataExtractor", "Summarizer"])
        builder.add_delegation_examples([...])
    """

    def __init__(self, strict_mode: bool = True):
        """
        Initialize the manager prompt builder.

        Args:
            strict_mode: If True, adds strict formatting rules for smaller models.
        """
        super().__init__()
        self.strict_mode = strict_mode
        self.workflow: List[str] = []

    def set_role(self, role_text: str):
        """Set the manager's role definition."""
        self.role_definition = RoleDefinition(role_text)
        return self

    def set_workflow(self, worker_order: List[str]):
        """
        Set the expected workflow order for workers.

        Args:
            worker_order: List of worker names in execution order.
                          e.g., ["Researcher", "DataExtractor", "Summarizer"]
        """
        self.workflow = worker_order
        return self

    def add_strict_format_rules(self):
        """Add strict formatting rules optimized for smaller models."""
        self.format_instructions.extend(
            [
                StrictFormatInstruction.json_output_rules(),
                StrictFormatInstruction.correct_format_example(),
            ]
        )

        if self.workflow:
            self.format_instructions.append(StrictFormatInstruction.delegation_rules(self.workflow))
        return self

    def add_workflow_guidance(self):
        """Add guidance about the expected workflow."""
        if self.workflow:
            workflow_str = " → ".join(self.workflow) + " → final_answer"
            self.format_instructions.append(
                FormatInstruction(
                    f"WORKFLOW ORDER:\n"
                    f"Always follow this order: {workflow_str}\n"
                    f"Complete each step before moving to the next."
                )
            )
        return self

    def add_delegation_example(
        self, context: str, thought: str, worker_name: str, task: str
    ):
        """Add a single-turn delegation example."""
        self.examples.append(
            DelegationExample(
                context=context,
                thought=thought,
                worker_name=worker_name,
                task=task,
            )
        )
        return self

    def add_final_answer_example(self, observation: str, thought: str, answer: str):
        """Add an example showing how to provide the final answer."""
        self.examples.append(
            DelegationExample.final_answer_example(
                observation=observation,
                thought=thought,
                answer=answer,
            )
        )
        return self

    def add_workflow_examples(self, user_request: str, workflow_steps: List[Dict[str, str]]):
        """
        Add examples for each step of a workflow.

        Args:
            user_request: The initial user request
            workflow_steps: List of dicts with keys:
                - thought: The reasoning
                - worker: Worker name (or None for final_answer)
                - task: The task or answer
                - observation: (optional) The observation that triggered this step
        """
        for i, step in enumerate(workflow_steps):
            if i == 0:
                context = f"User Request: {user_request}"
            else:
                context = f"Tool Observation: {step.get('observation', 'Result received.')}"

            if step.get("worker"):
                self.examples.append(
                    DelegationExample(
                        context=context,
                        thought=step["thought"],
                        worker_name=step["worker"],
                        task=step["task"],
                    )
                )
            else:
                self.examples.append(
                    DelegationExample(
                        context=context,
                        thought=step["thought"],
                        worker_name="",
                        task=step["task"],
                        is_final_answer=True,
                    )
                )
        return self

    def build_system_prompt_string(self) -> str:
        """Build the prompt, adding strict rules if enabled."""
        if self.strict_mode:
            has_strict_rules = any(
                isinstance(f, StrictFormatInstruction) for f in self.format_instructions
            )
            if not has_strict_rules:
                self.add_strict_format_rules()
                self.add_workflow_guidance()

        return super().build_system_prompt_string()


__all__ = ["PromptBuilder", "ManagerPromptBuilder"]
