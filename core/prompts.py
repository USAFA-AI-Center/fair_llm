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
- **PromptItem:** An abstract base class for any granular part of a prompt.
  Subclasses can be sorted and manipulated in lists.

- **PromptBuilder:** A flexible container for assembling PromptItem objects
  into a final prompt string. Its component lists (e.g., `tool_instructions`)
  are public attributes, allowing for direct access and manipulation.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import copy

# --- Mock Interfaces for Standalone Demo ---
# In the actual framework, these would be imported from core.interfaces
class AbstractTool(ABC):
    name: str
    description: str

class AbstractToolRegistry(ABC):
    @abstractmethod
    def get_all_tools(self) -> Dict[str, AbstractTool]: pass

class BaseAgent(ABC):
    role_description: str

class Message:
    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content

# --- Foundational PromptItem Class ---

class PromptItem(ABC):
    """
    An abstract base class for any granular component that makes up a part of a prompt.
    These items can be added to the PromptBuilder and are rendered into the final string.
    """
    @abstractmethod
    def render(self) -> str:
        """Renders the component's content into a string."""
        pass


# --- Granular Item Implementations ---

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

class History(PromptItem):
    """Renders the conversation history from a list of Message objects."""
    def __init__(self, history: List[Message]):
        self.history = history

    def render(self) -> str:
        """
        Renders the history, intelligently formatting tool messages as 'Observation'
        to match the pattern expected by the ReAct prompt examples. 
        TODO: this is "kind of" a fudge to be dealt with at another time
        """
        if not self.history:
            return "No history yet."

        rendered_parts = []
        for msg in self.history:
            # This is the key change: map the 'tool' role to the 'Observation:' prefix.
            # This ensures the actual history perfectly matches the few-shot examples.
            if msg.role == "tool":
                prefix = "Observation"
            else:
                prefix = msg.role

            rendered_parts.append(f"{prefix}: {msg.content}")

        return "\n".join(rendered_parts)
    

class UserRequest(PromptItem):
    """Renders the user's current, specific request."""
    def __init__(self, text: str):
        self.text = text
    def render(self) -> str:
        return f"User's Request: {self.text}"


# --- The Refactored, Flexible PromptBuilder ---

class PromptBuilder:
    """
    Assembles various PromptItem objects into a final, structured prompt string.

    This builder is designed for maximum flexibility. Its component lists
    (e.g., `tool_instructions`, `format_instructions`) are public attributes that can be
    directly accessed, enumerated, and manipulated (added to, removed from, sorted).
    This allows for dynamic, logic-driven prompt construction.

    Example of direct manipulation:
        builder = PromptBuilder()
        builder.tool_instructions.append(ToolInstruction("my_tool", "description"))
        builder.tool_instructions.sort(key=lambda tool: tool.name)
    """
    def __init__(self):
        # --- Public, Mutable Component Properties ---
        self.role_definition: Optional[RoleDefinition] = None
        self.tool_instructions: List[ToolInstruction] = []
        self.worker_instructions: List[WorkerInstruction] = []
        self.format_instructions: List[FormatInstruction] = []
        self.examples: List[Example] = []
        self.history: Optional[History] = None
        self.user_request: Optional[UserRequest] = None

    def add_tool_registry(self, tool_registry: AbstractToolRegistry):
        """Helper to populate tool instructions from a registry."""
        for name, tool in tool_registry.get_all_tools().items():
            self.tool_instructions.append(ToolInstruction(name, tool.description))

    def add_worker_dict(self, workers: Dict[str, BaseAgent]):
        """Helper to populate worker instructions from a dictionary."""
        for name, worker in workers.items():
            self.worker_instructions.append(WorkerInstruction(name, worker.role_description))

    def build(self) -> str:
        """
        Builds the final prompt string by rendering all components in a
        structured order. It respects the current state of the public component lists.
        """
        prompt_parts = []

        if self.role_definition:
            prompt_parts.append(f"# --- Role and Goal ---\n{self.role_definition.render()}")

        if self.tool_instructions:
            rendered_tools = "\n".join([item.render() for item in self.tool_instructions])
            prompt_parts.append(f"# --- Available Tools ---\nYou have access to the following tools:\n{rendered_tools}")

        if self.worker_instructions:
            rendered_workers = "\n".join([item.render() for item in self.worker_instructions])
            prompt_parts.append(f"# --- Available Workers ---\nYour team consists of the following specialists:\n{rendered_workers}")

        if self.format_instructions:
            rendered_formats = "\n".join([item.render() for item in self.format_instructions])
            prompt_parts.append(f"# --- Output Format ---\n{rendered_formats}")

        if self.examples:
            # Use enumerate to automatically number each example.
            rendered_examples = "\n\n".join(
                [f"--- Example {i+1} ---\n{item.render()}" for i, item in enumerate(self.examples)]
            )
            # Use a plural header now.
            prompt_parts.append(f"# --- Example Workflows ---\n{rendered_examples}")

        if self.history:
            prompt_parts.append(f"# --- Conversation History ---\n{self.history.render()}")

        if self.user_request:
            prompt_parts.append(f"# --- Current Request ---\n{self.user_request.render()}")

        prompt_parts.append("\n# --- Your Response ---\nYour turn:")

        return "\n\n".join(prompt_parts)
    
    def clone(self) -> 'PromptBuilder':
        """Creates a deep copy of this builder instance."""
        return copy.deepcopy(self)

# --- Standalone Demonstration ---
if __name__ == "__main__":
    # --- 1. Mock Objects for Demonstration ---
    # This allows us to run this script by itself to test the PromptBuilder.
    class MockTool(AbstractTool):
        def __init__(self, name, description):
            self.name = name
            self.description = description

    class MockToolRegistry(AbstractToolRegistry):
        def __init__(self):
            self._tools = {}
        def register_tool(self, tool: AbstractTool):
            self._tools[tool.name] = tool
        def get_all_tools(self) -> Dict[str, AbstractTool]:
            return self._tools

    # --- 2. Setup the Builder and Mock Data ---
    print("--- 🛠️ DEMONSTRATING PROMPT BUILDER 🛠️ ---")

    # Create a mock tool registry
    mock_registry = MockToolRegistry()
    mock_registry.register_tool(MockTool("safe_calculator", "Evaluates basic arithmetic expressions."))
    mock_registry.register_tool(MockTool("weather_tool", "Gets the current weather for a city."))

    # Instantiate the builder
    builder = PromptBuilder()

    # --- 3. Manipulating the Prompt Items ---

    # Set the role directly
    builder.role_definition = RoleDefinition("You are a helpful AI assistant.")

    # Use the helper to add tools from the registry
    builder.add_tool_registry(mock_registry)

    # **MANUALLY ADD a tool instruction** (your requested feature)
    # This is for the "final_answer" pseudo-tool which isn't in the registry.
    final_answer_tool = ToolInstruction(
        name="final_answer",
        description="Use this tool to provide the final, complete answer to the user and end the task."
    )
    builder.tool_instructions.append(final_answer_tool)
    print("\n✅ Manually added 'final_answer' to tool instructions.")

    # **ACCESS and ENUMERATE a list**
    print("\nIterating over current tool instructions:")
    for tool in builder.tool_instructions:
        print(f"  - Found tool: {tool.name}")

    # **SORT a list** (e.g., alphabetically by tool name)
    builder.tool_instructions.sort(key=lambda item: item.name)
    print("\n✅ Sorted tool instructions alphabetically.")

    # **REMOVE an item from a list**
    # Let's remove the weather tool.
    tool_to_remove = next((t for t in builder.tool_instructions if t.name == "weather_tool"), None)
    if tool_to_remove:
        builder.tool_instructions.remove(tool_to_remove)
        print(f"\n✅ Removed '{tool_to_remove.name}' from tool instructions.")

    # **MANUALLY ADD to other lists**
    builder.format_instructions.append(
        FormatInstruction("Your response must contain a 'Thought' and an 'Action' part.")
    )
    builder.format_instructions.append(
        FormatInstruction("The 'Action' part must be a single, valid JSON object.")
    )
    print("\n✅ Manually added two format instructions.")

    # Add other items
    builder.examples.append(Example("User: What is 2+2?\nThought: I should use the calculator.\nAction: {\"tool_name\": \"safe_calculator\", \"tool_input\": \"2+2\"}"))
    builder.history = History([Message("user", "Hello there!"), Message("assistant", "Hi! How can I help?")])
    builder.user_request = UserRequest("What is the capital of France?")


    # --- 4. Build and Print the Final Prompt ---
    final_prompt = builder.build()

    print("\n\n" + "="*50)
    print("      FINAL RENDERED PROMPT")
    print("="*50 + "\n")
    print(final_prompt)