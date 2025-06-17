# core/message.py

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

# Defines the possible roles in a conversation, aligning with standards from models like GPT.
Role = Literal["user", "assistant", "system", "tool"]

@dataclass
class Message:
    """
    Represents a single message in a conversation, forming the core data structure
    for interaction with language models and tools.
    """

    role: Role
    """
    The role of the entity that produced the message.
    - 'system': Sets up the context or instructions for the assistant.
    - 'user': Represents a message from the end-user.
    - 'assistant': A response or action from the language model.
    - 'tool': The result of a tool execution.
    """

    content: str
    """
    The textual content of the message. For a 'tool' role, this holds the
    output or observation from the tool execution.
    """

    name: Optional[str] = None
    """
    The name of the tool that was called. This field should be populated only
    when the 'role' is 'tool', to identify which tool produced the 'content'.
    """
    
    tool_call_id: Optional[str] = None
    """
    A unique identifier for a tool call. When an assistant decides to use a
    tool, it can generate a `tool_call_id`. The subsequent 'tool' role message
    containing the result should use the same ID to link the request and the
    result. This is crucial for handling multiple tool calls in a single turn.
    """

    metadata: Dict[str, Any] = field(default_factory=dict)
    """
    An optional dictionary for any extra data or metadata associated with the
    message, such as timestamps, sources, or security logs.
    """

# --- ReAct Loop Data Structures ---
# The following classes provide a structured way to represent the internal
# state and decisions of an agent during a ReAct (Reason + Act) loop.

@dataclass
class Thought:
    """Represents the agent's internal reasoning or thought process."""
    text: str
    """The textual description of the agent's thought."""

@dataclass
class Action:
    """Represents the agent's decision to execute a specific tool."""
    tool_name: str
    """The name of the tool to be executed."""
    
    tool_input: str
    """The input parameter(s) to be passed to the tool."""

@dataclass
class Observation:
    """Represents the result or output obtained from executing a tool."""
    tool_name: str
    """The name of the tool that was executed."""

    tool_output: str
    """The string representation of the output from the tool."""

@dataclass
class FinalAnswer:
    """Represents the agent's conclusive response to the user's request."""
    text: str
    """The final, synthesized answer to be presented to the user."""
