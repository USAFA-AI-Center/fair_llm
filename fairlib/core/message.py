# fairlib.core.message.py
"""
Core data structures for the FAIR-LLM framework.

This module contains the fundamental data structures that represent the flow of
information and the internal state of an agent. These classes are used
consistently across all modules to ensure a common, predictable language for
communication and reasoning.

Key components:

1. Message dataclass — the primary data structure for all conversational turns.
   Used for communication between the user and the agent, between the agent and
   the language model, and between the agent and its tools. Standardizes the
   concept of a turn in a conversation, with clearly defined roles (user,
   assistant, system, tool).

2. ReAct loop dataclasses (Thought, Action, Observation, FinalAnswer):
   These classes represent the distinct stages of the Reason-Act cognitive
   cycle. They are internal data structures primarily created and used by the
   Planner and SimpleAgent modules to manage the agent's step-by-step
   reasoning process. They provide a structured way to handle the agent's
   internal monologue and decisions before a final Message is produced.
"""

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Literal, Optional, Tuple

from fairlib.core.errors import PlannerParseError

# Defines the possible roles in a conversation, aligning with standards from
# major language model providers like OpenAI and Anthropic.
Role = Literal["user", "assistant", "system", "tool"]

# The exact marker every framework observation message starts with, trailing
# space included. Planners write it (format_observation_for_memory) and memory
# sanitation keys call/observation pairing on it, so both sides must share one
# definition - a drifted copy silently hides observations from summarization.
OBSERVATION_PREFIX = "Observation: "

# Metadata key stamped on every observation Message by the planners'
# format_observation_for_memory. Memory sanitation and the summarization
# tail walk-back recognize observations STRUCTURALLY by this marker, so an
# observation stays recognizable whatever role it carries (role="system"
# text observations and role="tool" keyed observations alike). The bare
# role=system + OBSERVATION_PREFIX shape without the marker is also
# recognized, so saved histories that carry only the prefix stay
# recognizable.
OBSERVATION_MARKER_KEY = "fairlib.observation"

# Metadata key stamped on every post-compaction artifact re-ground Message.
# SummarizingMemory strips prior messages carrying this key before injecting
# a fresh refresh, so re-grounds replace rather than accumulate across
# successive compactions.
RE_GROUND_MARKER_KEY = "fairlib.re_grounded"

# Metadata key stamped on summary messages built by SummarizingMemory compaction.
# Prior-summary detection keys on this marker instead of content sniffing.
SUMMARY_MARKER_KEY = "fairlib.summary"

# Metadata key stamped only on the message carrying the compacted summary body
# (the banner-wrapped assistant/user summary text). Distinguishes it from the
# paired recap/acknowledgement user turn in multi-message summary exchanges.
SUMMARY_BODY_KEY = "fairlib.summary_body"

# The sentinel tool name a planner emits to declare the task complete. Every
# planner's parser routes on this one name; prompt text may show it to the
# model in examples, but code comparisons use this constant (case-insensitive,
# via the planner base) so the sentinel cannot drift per planner.
FINAL_ANSWER_TOOL = "final_answer"


@dataclass
class Message:
    """
    Represents a single message in a conversation. This is the fairlib.core.data object
    for all interactions that are stored in an agent's memory.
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

    tool_calls: Optional[List[Dict[str, Any]]] = None
    """
    Add the tool_calls attribute to support modern function/tool calling APIs.
    This field will hold the list of tools the model wants to call.
    """

    name: Optional[str] = None
    """
    Optional: The name of the tool that was called. This field should be populated only
    when the 'role' is 'tool', to identify which tool produced the 'content'.
    """

    tool_call_id: Optional[str] = None
    """
    Optional: A unique identifier for a tool call. When an assistant decides
    to use a tool, it can generate a `tool_call_id`. The subsequent 'tool'
    role message containing the result should use the same ID to link the
    request and the result. This is crucial for handling multiple tool calls
    in a single turn.
    """

    metadata: Dict[str, Any] = field(default_factory=dict)
    """
    An optional dictionary for any extra data or metadata associated with the
    message, such as timestamps, sources, or security logs. The `default_factory`
    ensures that a new empty dict is created for each instance if not provided.
    """

    importance: Literal["pinned", "normal"] = "normal"
    """
    Caller-controlled signal indicating whether this message must survive
    summarization verbatim. Honored by SummarizingMemory.aget_history (the
    async path); the synchronous SummarizingMemory.get_history fallback does
    NOT honor pinning and logs a warning when it triggers — agents driven
    through SimpleAgent.arun always go through aget_history, so the sync
    asymmetry only matters to consumers calling get_history directly.
    SummarizingMemory excludes pinned messages from the slice fed to the
    summarization LLM and reinserts them at their original positions in the
    returned history. Ignored by WorkingMemory, where simple FIFO trim is
    the design.

    Pinning is an explicit "this matters" signal from the caller. The framework
    does not police over-pinning; callers are responsible for keeping pinned
    message count well below max_history_length. SummarizingMemory emits a
    warning when pinned messages exceed 80 percent of max_history_length.
    """

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the Message object into a dictionary.

        This is a crucial utility method used by prompt builders and other
        components that need a plain Python dictionary representation of the
        message, for example, to format it into a prompt string. It is also the
        stable JSON shape used by session-store crash recovery.
        """
        # asdict recursively converts dataclass instances to dicts.
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """Rehydrate a Message from to_dict() output.

        Unknown keys are ignored for forward compatibility with older session
        files and provider-specific payloads. Missing optional keys get the
        dataclass defaults.
        """
        known = {
            "role",
            "content",
            "tool_calls",
            "name",
            "tool_call_id",
            "metadata",
            "importance",
        }
        payload = {k: v for k, v in dict(data).items() if k in known}
        payload.setdefault("metadata", {})
        payload.setdefault("importance", "normal")
        return cls(**payload)


# --- ReAct Loop Data Structures ---
# The following classes provide a structured way to represent the internal
# state and decisions of an agent during a ReAct (Reason + Act) loop.
# These classes are not typically stored in memory directly but are used as
# transient objects within the agent's reasoning loop to pass structured
# information between the planner and the executor.


@dataclass
class Thought:
    """
    Represents the agent's internal reasoning or thought process. This is the
    "Reason" part of the "Reason-Act" cycle. It's the agent's "inner monologue"
    explaining why it's about to take a certain action.
    """

    text: str


@dataclass
class Action:
    """
    Represents the agent's decision to execute a specific tool. This is the
    "Act" part of the "Reason-Act" cycle.
    """

    # The name of the tool to be executed, which must match a name in the ToolRegistry.
    tool_name: str

    # The input to be passed to the tool. This can be a simple string or a
    # more complex object (like a dictionary), depending on what the tool expects.
    tool_input: Any

    # Optional provider call id. A native tool-calling planner carries the
    # provider's tool_call_id here so the observation can round-trip as an
    # id-keyed tool_result. It must be copied from the provider's own
    # structured tool-call identifier, never parsed or derived from free-text
    # model or tool content. Text planners leave it None and nothing changes.
    call_id: Optional[str] = None


@dataclass
class Observation:
    """
    Represents the result or output obtained from executing a tool. This is the
    feedback the agent receives from its environment after taking an action.
    """

    # The name of the tool that was executed.
    tool_name: str

    # The string representation of the output from the tool.
    tool_output: str


@dataclass
class FinalAnswer:
    """
    Represents the agent's conclusive response to the user's request, signaling
    the end of a reasoning cycle.
    """

    # The final, synthesized answer to be presented to the user.
    text: str


@dataclass(frozen=True)
class ToolCallBatch:
    """The set of tool calls a planner issued for one turn, under one Thought.

    This is THE tool-calling arm of a planner's per-turn output, alongside
    FinalAnswer: every tool-calling turn is a batch, and a single-action
    turn is a batch of one. actions is an ordered tuple of at least one
    Action; the agent loop dispatches it through the executor's
    side-effect-aware batch path (read-only calls in parallel, mutating and
    external calls as sequential barriers) and commits exactly one
    observation per action in this same order, so the call/observation
    pairing stays balanced. Frozen so a batch a planner hands off cannot be
    rebound afterwards.
    """

    thought: Thought
    actions: Tuple[Action, ...]

    def __post_init__(self) -> None:
        # Coerce to tuple first: a producer passing a list (the natural type
        # out of JSON parsing) would otherwise hand off a mutable batch that
        # can be emptied after construction, defeating both the frozen
        # promise and the non-emptiness invariant below.
        object.__setattr__(self, "actions", tuple(self.actions))
        # Non-emptiness is enforced at the construction boundary so every
        # producer is covered, not just the planners this repo ships.
        if not self.actions:
            raise PlannerParseError(
                "ToolCallBatch requires at least one action; got an empty batch."
            )
