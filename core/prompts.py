# core/prompts.py
"""
================================================================================
                    Core Prompt Engineering Infrastructure
================================================================================

**Purpose:**
This module provides a structured, object-oriented system for building complex
prompts for language models. It moves beyond static f-string templates to a
composable and maintainable approach, treating prompt engineering as a core part
of the application's architecture.

**Key Components:**
- **`PromptComponent`:** An abstract base class for any distinct part of a prompt
  (e.g., role definition, tool instructions, examples). Each component knows how
  to render itself as a string.

- **`PromptBuilder`:** A class that assembles a list of `PromptComponent` objects
  into a final, complete prompt string. This allows for dynamic and flexible
  construction of prompts tailored to specific agents or tasks.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any
from core.base_agent import BaseAgent
from core.interfaces.tools import AbstractToolRegistry

class PromptComponent(ABC):
    """
    An abstract base class for any component that makes up a part of a prompt.
    Each component is responsible for rendering its specific part of the text.
    """
    @abstractmethod
    def render(self, **kwargs: Any) -> str:
        """Renders the component into a string."""
        pass

class RoleDefinition(PromptComponent):
    """Defines the agent's role, goal, and overall purpose."""
    def __init__(self, text: str):
        self._template = f"# --- Role and Goal ---\n{text}"
    def render(self, **kwargs: Any) -> str:
        return self._template

class ToolInstructions(PromptComponent):
    """Dynamically lists the available tools and their descriptions."""
    _template = "# --- Available Tools ---\nYou have access to the following tools:\n{tool_descriptions}"
    def render(self, *, tool_registry: AbstractToolRegistry, **kwargs: Any) -> str:
        tool_descriptions = "\n".join(
            [f"- {name}: {tool.description}" for name, tool in tool_registry.get_all_tools().items()]
        )
        if not tool_descriptions:
            return "# --- Available Tools ---\nNo tools are available for this agent."
        return self._template.format(tool_descriptions=tool_descriptions)

class WorkerInstructions(PromptComponent):
    """Dynamically lists the available worker agents and their roles."""
    _template = "# --- Available Workers ---\nYou have the following worker agents on your team. Each has a specific role:\n{worker_descriptions}"

    def render(self, *, workers: Dict[str, BaseAgent], **kwargs: Any) -> str:
        """Renders the list of workers and their role_description attributes."""
        worker_descriptions = "\n".join(
            [f"- {name}: {worker.role_description}" for name, worker in workers.items()]
        )
        if not worker_descriptions:
            return "# --- Available Workers ---\nNo workers are available on your team."
        return self._template.format(worker_descriptions=worker_descriptions)

class FormatInstructions(PromptComponent):
    """Provides explicit instructions on how the LLM should format its response."""
    def __init__(self, text: str):
        self._template = f"# --- Output Format ---\n{text}"
    def render(self, **kwargs: Any) -> str:
        return self._template

class Examples(PromptComponent):
    """Provides one or more few-shot examples to guide the LLM's behavior."""
    def __init__(self, text: str):
        self._template = f"# --- Example Workflow ---\n{text}"
    def render(self, **kwargs: Any) -> str:
        return self._template

class History(PromptComponent):
    """Renders the conversation history."""
    _template = "# --- Conversation History ---\n{history}"
    def render(self, *, history: List[Dict[str, str]], **kwargs: Any) -> str:
        history_str = "\n".join([f"{msg.get('role', 'unknown')}: {msg.get('content', '')}" for msg in history])
        return self._template.format(history=history_str or "No history yet.")

class UserRequest(PromptComponent):
    """Renders the user's current, specific request."""
    _template = "# --- Current Request ---\nUser's Request: {user_input}\n\n# --- Your Response ---\nYour turn:"
    def render(self, *, user_input: str, **kwargs: Any) -> str:
        return self._template.format(user_input=user_input)

class PromptBuilder:
    """
    Assembles a list of PromptComponent objects into a final prompt string.
    """
    def __init__(self):
        self.components: List[PromptComponent] = []

    def add_component(self, component: PromptComponent) -> 'PromptBuilder':
        """Adds a component to the prompt structure."""
        self.components.append(component)
        return self

    def build(self, **kwargs: Any) -> str:
        """Builds the final prompt string by rendering all components."""
        prompt_parts = [comp.render(**kwargs) for comp in self.components]
        return "\n\n".join(prompt_parts)