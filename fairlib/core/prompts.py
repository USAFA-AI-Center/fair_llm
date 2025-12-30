# fairlib.core.prompts.py
"""
================================================================================
                    Core Prompt Engineering Infrastructure
================================================================================

**Purpose:**
This module provides a structured, object-oriented system for building complex
prompts for language models. It moves beyond static f-string templates to a
composable and maintainable approach, treating prompt engineering as a fairlib.core.part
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
import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass

from fairlib.core.base_agent import BaseAgent
from fairlib.core.message import Message
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry

# --- Foundational PromptItem Class ---

class PromptItem(ABC):
    """An abstract base class for any component of a system prompt."""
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
    
class DateContextMixin:
    """Mixin to add date context to any component"""
    
    @staticmethod
    def get_current_date_context() -> Dict[str, str]:
        """Get comprehensive date context"""
        now = datetime.now()
        return {
            "current_date": now.strftime("%Y-%m-%d"),
            "current_year": str(now.year),
            "current_month": now.strftime("%B"),
            "current_day": str(now.day),
            "date_context": f"Today is {now.strftime('%A, %B %d, %Y')}",
            "timestamp": now.isoformat()
        }
    
    def enhance_with_date(self, text: str) -> str:
        """Add date context to any text"""
        date_info = self.get_current_date_context()
        
        # Create a string with the current date information
        date_context = f" (Current date: {date_info['current_month']} {date_info['current_day']}, {date_info['current_year']})"
        
        # Append the date context to the original text
        enhanced = text + date_context
        return enhanced
    
@dataclass
class AgentCapability:
    """Structured description of what an agent can do"""
    name: str
    primary_function: str
    capabilities: List[str]
    limitations: List[str]
    input_format: str
    output_format: str
    example_tasks: List[str]
    delegation_keywords: List[str]  # Keywords that should trigger this agent
    tools: List[str]  # Names of tools this agent has access to

class History:
    """
    Renders the conversation history for inclusion in a prompt.

    This class plays a critical role in the ReAct loop by translating the
    agent's internal memory (a list of `Message` objects) into the specific
    textual format that the planner's Language Model is expecting to see.
    It deliberately formats certain message roles to match the patterns
    established in the planner's few-shot examples.
    """
    def __init__(self, history: List[Message]):
        """
        Initializes the History item.

        Args:
            history: A list of `Message` objects representing the conversation
                     and reasoning steps so far.
        """
        self.history = history

    def render(self) -> str:
        """
        Renders the list of messages into a single string.

        This method intelligently formats messages to align with the ReAct
        prompting style:
        - Messages with `role="user"` are prefixed with "User Request:".
        - Messages with `role="assistant"` are prefixed with "Thought:", as they
          represent the agent's internal reasoning.
        - Messages with `role="tool"` are prefixed with "Observation:", as they
          represent the result of an action.

        This explicit mapping is a deliberate design choice that is critical
        for ensuring the LLM can correctly parse the history and follow the
        Thought -> Action -> Observation pattern.

        Returns:
            A formatted string representing the conversation history, with each
            message on a new line, or a default string if the history is empty.
        """
        if not self.history:
            return "No history yet."

        rendered_parts = []
        for msg in self.history:
            if not hasattr(msg, 'role') or not hasattr(msg, 'content'):
                continue

            prefix = ""
            content = str(msg.content)

            # --- Remove the special case for role="tool" ---
            # The "Observation:" prefix is now added directly in the SimpleAgent.
            # We still map 'assistant' to 'Thought' for the SimpleReActPlanner's benefit.
            if msg.role == "user":
                prefix = "User Request:"
            elif msg.role == "assistant":
                # The assistant's messages contain either its thought or an observation.
                # We will now just use the raw content.
                rendered_parts.append(content)
                continue # Skip the generic prefix: content formatting
            
            if content.strip():
                 rendered_parts.append(f"{prefix} {content}")

        return "\n\n".join(rendered_parts)
    

class PromptBuilder:
    """
    Assembles a system prompt and combines it with conversation history
    to create a structured list of messages for a chat model.
    """
    def __init__(self, optimized_path: Optional[str] = None):
        self.role_definition: Optional[RoleDefinition] = None
        self.tool_instructions: List[ToolInstruction] = []
        self.worker_instructions: List[WorkerInstruction] = []
        self.format_instructions: List[FormatInstruction] = []
        self.examples: List[Example] = []
        self.date_context: DateContextMixin = DateContextMixin()

        # fair_prompt_optimzer interface

        # Config version
        self._version: str = "1.0"

        # Optimization Metadata
        self._optimized = False
        self._optimization_metadata: Dict[str, Any] = {}

        # Agent/model configuration (for full agent reconstruction)
        self._model_config: Optional[Dict[str, Any]] = None
        self._agent_config: Optional[Dict[str, Any]] = None

        # Store the raw config for any additional fields we might not explicitly handle
        self._raw_config: Optional[Dict[str, Any]] = None

        # automatically load optimized prompts if given by user
        if optimized_path:
            path = Path(optimized_path)
            if path.exists():
                self._load_from_file(path)
                print(f"Loaded {'optimized ' if self._optimized else ''}prompts from {path}")
            else:
                print(f"Optimized prompt file not found: {path}")


    def clone(self) -> 'PromptBuilder':
        """Creates a deep copy of this builder instance."""
        return copy.deepcopy(self)

    def add_tool_registry(self, tool_registry: AbstractToolRegistry):
        """Helper to populate tool instructions from a registry."""
        for name, tool in tool_registry.get_all_tools().items():
            self.tool_instructions.append(ToolInstruction(name, tool.description))

    def add_worker_dict(self, workers: Dict[str, BaseAgent]):
        """Helper to populate worker instructions from a dictionary."""
        for name, worker in workers.items():
            self.worker_instructions.append(WorkerInstruction(name, worker.role_description))
            
    def build_system_prompt_string(self) -> str:
        """
        Builds the static system prompt string from all configured items.
        This string contains the fairlib.core.instructions for the agent.
        """
        prompt_parts = []
        if self.role_definition:
            prompt_parts.append(f"# --- Role and Goal ---\n{self.role_definition.render()}")
        if self.tool_instructions:
            rendered_tools = "\n".join([item.render() for item in self.tool_instructions])
            prompt_parts.append(f"# --- Available Tools ---\n{rendered_tools}")
        if self.worker_instructions:
            rendered_workers = "\n".join([item.render() for item in self.worker_instructions])
            prompt_parts.append(f"# --- Available Workers ---\n{rendered_workers}")
        if self.format_instructions:
            rendered_formats = "\n".join([item.render() for item in self.format_instructions])
            prompt_parts.append(f"# --- Output Format ---\n{rendered_formats}")
        if self.examples:
            rendered_examples = "\n\n".join([f"--- Example {i+1} ---\n{item.render()}" for i, item in enumerate(self.examples)])
            prompt_parts.append(f"# --- Example Workflows ---\n{rendered_examples}")
        if self.date_context:
            prompt_parts.append(f"# --- Current Date Information ---\n{self.date_context.get_current_date_context()}")
            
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
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize the PromptBuilder state to a dictionary.
        
        This creates the JSON contract format that fair_prompt_optimizer expects.
        
        Returns:
            Dictionary representation of the PromptBuilder state
        """
        result = {
            "version": self._version,
            "role_definition": self.role_definition.text if self.role_definition else None,
            "tool_instructions": [
                {"name": t.name, "description": t.description}
                for t in self.tool_instructions
            ],
            "worker_instructions": [
                {"name": w.name, "role_description": w.role_description}
                for w in self.worker_instructions
            ],
            "format_instructions": [f.text for f in self.format_instructions],
            "examples": [e.text for e in self.examples],
        }
        
        if self._model_config:
            result["model"] = self._model_config
        
        if self._agent_config:
            result["agent"] = self._agent_config

        result["metadata"] = {
            "optimized": self._optimized,
            **self._optimization_metadata
        }
        
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PromptBuilder':
        """
        Create a PromptBuilder from a dictionary.
        
        Supports the full FAIRConfig format from fair_prompt_optimizer,
        preserving all data for agent reconstruction.
        """
        builder = cls()
        builder._load_from_dict(data)
        return builder
    
    def _load_from_dict(self, data: Dict[str, Any]) -> None:
        """Load state from a dictionary into this PromptBuilder instance."""
        # Store raw config for reference
        self._raw_config = data.copy()
        
        self._version = data.get("version", "1.0")
        
        if data.get("role_definition"):
            self.role_definition = RoleDefinition(data["role_definition"])
        
        if data.get("tool_instructions"):
            self.tool_instructions = [
                ToolInstruction(t["name"], t["description"])
                for t in data["tool_instructions"]
            ]
        
        if data.get("worker_instructions"):
            self.worker_instructions = [
                WorkerInstruction(w["name"], w["role_description"])
                for w in data["worker_instructions"]
            ]
        
        if data.get("format_instructions"):
            self.format_instructions = [
                FormatInstruction(f) for f in data["format_instructions"]
            ]
        
        if data.get("examples"):
            self.examples = [Example(e) for e in data["examples"]]
        
        if data.get("model"):
            self._model_config = data["model"]
        
        if data.get("agent"):
            self._agent_config = data["agent"]
        
        metadata = data.get("metadata", {})
        self._optimized = metadata.get("optimized", False)
        self._optimization_metadata = {
            k: v for k, v in metadata.items() if k != "optimized"
        }
    
    def _load_from_file(self, path: Path) -> None:
        """
        Load state from a JSON file into this PromptBuilder instance.
        
        Args:
            path: Path to the JSON file
        """
        with open(path, 'r') as f:
            data = json.load(f)
        self._load_from_dict(data)

    
    def save(self, path: str) -> None:
        """Save the PromptBuilder state to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        
        print(f"Saved PromptBuilder to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'PromptBuilder':
        """
        Load a PromptBuilder from a JSON file.
        
        Alternative to passing optimized_path to __init__.
        
        Args:
            path: Path to the JSON file
            
        Returns:
            New PromptBuilder instance with all loaded state
        """
        with open(path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    # =========================================================================
    # Properties for accessing configuration data
    # =========================================================================
    
    @property
    def version(self) -> str:
        """Get the config version."""
        return self._version
    
    @property
    def is_optimized(self) -> bool:
        """Check if this PromptBuilder is using optimized prompts."""
        return self._optimized
    
    @property
    def metadata(self) -> Dict[str, Any]:
        """
        Get the full optimization metadata.
        
        Returns:
            Dictionary with optimization info (optimizer, optimized_at, 
            num_training_examples, optimizer_config, etc.)
        """
        return {
            "optimized": self._optimized,
            **self._optimization_metadata
        }
    
    @property
    def optimization_info(self) -> Dict[str, Any]:
        """Alias for metadata property."""
        return self.metadata
    
    @property
    def model_config(self) -> Optional[Dict[str, Any]]:
        """
        Get the model configuration for agent reconstruction.
        
        Returns:
            Dictionary with model_name, adapter, adapter_kwargs, or None
            
        Example:
            {
                "model_name": "dolphin3-qwen25-3b",
                "adapter": "HuggingFaceAdapter",
                "adapter_kwargs": {"device": "cuda"}
            }
        """
        return self._model_config
    
    @property
    def agent_config(self) -> Optional[Dict[str, Any]]:
        """
        Get the agent configuration for agent reconstruction.
        
        Returns:
            Dictionary with agent_type, planner_type, max_steps, tools, or None
            
        Example:
            {
                "agent_type": "SimpleAgent",
                "planner_type": "SimpleReActPlanner", 
                "max_steps": 10,
                "tools": ["SafeCalculatorTool", "WebSearchTool"]
            }
        """
        return self._agent_config
    
    @property
    def raw_config(self) -> Optional[Dict[str, Any]]:
        """
        Get the raw config dictionary as loaded from file.
        
        Useful for accessing any fields not explicitly handled by PromptBuilder.
        
        Returns:
            The original dictionary loaded from the config file, or None
        """
        return self._raw_config
    
    # =========================================================================
    # Convenience properties for agent reconstruction
    # =========================================================================
    
    @property
    def model_name(self) -> Optional[str]:
        """Get the model name from model config."""
        if self._model_config:
            return self._model_config.get("model_name")
        return None
    
    @property
    def adapter(self) -> Optional[str]:
        """Get the adapter type from model config."""
        if self._model_config:
            return self._model_config.get("adapter")
        return None
    
    @property
    def adapter_kwargs(self) -> Dict[str, Any]:
        """Get the adapter kwargs from model config."""
        if self._model_config:
            return self._model_config.get("adapter_kwargs", {})
        return {}
    
    @property
    def agent_type(self) -> Optional[str]:
        """Get the agent type from agent config."""
        if self._agent_config:
            return self._agent_config.get("agent_type")
        return None
    
    @property
    def planner_type(self) -> Optional[str]:
        """Get the planner type from agent config."""
        if self._agent_config:
            return self._agent_config.get("planner_type")
        return None
    
    @property
    def max_steps(self) -> Optional[int]:
        """Get the max steps from agent config."""
        if self._agent_config:
            return self._agent_config.get("max_steps")
        return None
    
    @property
    def tools(self) -> List[str]:
        """Get the list of tool names from agent config."""
        if self._agent_config:
            return self._agent_config.get("tools", [])
        return []


# --- Standalone Demonstration ---
if __name__ == "__main__":
    # --- 1. Mock Objects for Demonstration ---
    # This allows us to run this script by itself to test the PromptBuilder.
    class MockTool(AbstractTool):

        def __init__(self, 
                     name: str = "Echo tool", 
                     description: str = "Just echos back user query"):
            self.name=name
            self.description=description

        def use(self, query: str) -> str:
            """
                echos back original query
            """

            # This is a hardcoded response for simulation purposes.
            # A real implementation would make an API call to a weather service here.
            return f"The mockup tool: {query}."

    class MockToolRegistry(AbstractToolRegistry):
        def __init__(self, name, description):
            self.name = name
            self.description = description

        """
        A concrete implementation of a tool registry that holds and manages a
        collection of tools for an agent.

        This implementation allows for tools to be dynamically registered, making it
        flexible for creating agents with different capabilities.
        """
        def __init__(self):
            """Initializes the ToolRegistry with an empty dictionary to store tools."""
            self._tools: Dict[str, AbstractTool] = {}

        def register_tool(self, tool: AbstractTool):
            """
            Adds a tool instance to the registry, making it available for use.

            The tool is stored using its `name` attribute as the key.

            Args:
                tool: An instance of a class that inherits from AbstractTool.
            """
            if not tool.name:
                raise ValueError("Tool must have a name attribute.")
            print(f"Registering tool: {tool.name}")
            self._tools[tool.name] = tool

        def get_tool(self, name: str) -> Optional[AbstractTool]:
            """
            Retrieves a single tool from the registry by its name.

            Args:
                name: The name of the tool to retrieve.

            Returns:
                The tool instance if found, otherwise None.
            """
            return self._tools.get(name)

        def get_all_tools(self) -> Dict[str, AbstractTool]:
            """
            Returns a dictionary of all tools currently in the registry.

            Returns:
                A dictionary where keys are tool names and values are the
                tool instances.
            """
            return self._tools

    # --- 2. Setup the Builder and Mock Data ---
    print("--- 🛠️ DEMONSTRATING PROMPT BUILDER 🛠️ ---")

    # Create a mock tool registry
    mock_registry = MockToolRegistry()
    mock_registry.register_tool(MockTool())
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
    builder.history = History([Message("user", "Hello there!"), Message("assistant", "Hi! How can I help?"), Message("user", "What is the capital of France?")])

    # --- 4. Build and Print the Final Prompt ---
    final_prompt = builder.build_system_prompt_string()

    print("\n\n" + "="*50)
    print("      FINAL RENDERED PROMPT")
    print("="*50 + "\n")
    print(final_prompt)