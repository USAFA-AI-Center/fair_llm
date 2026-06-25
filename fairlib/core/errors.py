"""Typed exceptions for the FAIR-LLM framework.

Single source of truth for the framework's error taxonomy. Consumers
catch these to route recovery distinctly. The framework raises them
instead of returning magic strings or untyped error messages, so caller
retry / fallback / escalation logic can respond appropriately to the
kind of failure that occurred.

Hierarchy:

    FairlibError
        PlannerParseError       - planner could not extract usable content
        AdapterError            - LLM adapter / provider failure
        ToolInvocationError     - tool executor raised during tool.acall()
            ToolInputValidationError - tool_input did not match the tool's
                                  input schema; rejected before dispatch
        MaxStepsExceeded        - agent reached max_steps without a FinalAnswer
        InvalidAgentInputError  - caller handed an agent entry-point a
                                  malformed input (e.g. wrong role on a
                                  pre-built user Message)
        ValidatorRejectedError  - arun(validator=) exhausted max_retries
                                  with all attempts rejected
        ValidatorError          - the consumer-supplied validator itself
                                  raised; the original cause is preserved
                                  via __cause__
        EventBusError           - the event bus API was misused (non-event
                                  type passed to subscribe, non-event value
                                  passed to emit)
        ConfigurationError      - configuration or required environment is
                                  missing or malformed (e.g. an absent API
                                  key, an unreadable settings value)
        DocumentProcessingError - a document or its content could not be
                                  read, parsed, or extracted
        ToolLookupError         - a tool-registry lookup could not be
                                  satisfied
            ToolNotFoundError   - no registered tool matches the requested
                                  type or name
            AmbiguousToolError  - more than one registered tool matches the
                                  requested type; disambiguate by name
            ToolGroupNotFoundError - no tool group is registered under the
                                  requested group name
"""

from typing import List, Optional

__all__ = [
    "FairlibError",
    "PlannerParseError",
    "AdapterError",
    "MCPError",
    "ToolInvocationError",
    "ToolInputValidationError",
    "MaxStepsExceeded",
    "InvalidAgentInputError",
    "ValidatorRejectedError",
    "ValidatorError",
    "EventBusError",
    "ConfigurationError",
    "DocumentProcessingError",
    "ToolLookupError",
    "ToolNotFoundError",
    "AmbiguousToolError",
    "ToolGroupNotFoundError",
]


class FairlibError(Exception):
    """Base class for all framework-raised errors.

    Catch this to handle any fairlib-raised failure uniformly.
    """


class PlannerParseError(FairlibError):
    """Raised when the planner cannot extract any usable content from the LLM response.

    Part of the planner contract: concrete planners should raise this
    (rather than returning a generic FinalAnswer) when the LLM response
    contains nothing usable, so the agent or runner can trigger its
    retry-with-corrective-message loop.

    Attributes:
        raw_output: The unparsed LLM response, preserved so callers can
            log it or feed it back as context on retry. None when the
            raiser did not pass one.
    """

    def __init__(self, message: str = "", *, raw_output: Optional[str] = None) -> None:
        super().__init__(message)
        self.raw_output = raw_output


class AdapterError(FairlibError):
    """Raised when an LLM adapter fails in a way the caller should know about.

    Examples: authentication failure, API timeout, quota exhaustion,
    structured-output retries exhausted, malformed provider response.

    Attributes:
        raw_output: The unparsed response text from the provider, if any,
            so callers can log or display it for debugging.
        provider: Short name of the adapter that raised (e.g. "openai",
            "anthropic", "huggingface"), for routing / observability.
    """

    def __init__(
        self,
        message: str,
        *,
        raw_output: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.raw_output = raw_output
        self.provider = provider


class MCPError(FairlibError):
    """Raised when communication with an MCP server fails.

    Covers the MCP transport and protocol: a connection that cannot be
    established or times out, a call issued while disconnected, or a tool
    invocation that times out. Typed so a consumer can catch MCP failures by
    type rather than a raw ConnectionError or TimeoutError, which would not
    carry the fairlib contract.
    """


class ToolInvocationError(FairlibError):
    """Raised when a tool's acall() method fails, or the executor cannot
    dispatch to it (missing tool, input that does not match the schema).

    The agent catches this so tool failures can surface as a typed
    observation rather than a silently stringified "Error: ..." message.

    Attributes:
        tool_name: Which tool raised, so the agent can include it in the
            observation it hands back to the planner.
        raw_output: The original exception text or partial output, for
            debugging.
    """

    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        raw_output: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.raw_output = raw_output


class ToolInputValidationError(ToolInvocationError):
    """Raised when tool_input does not match the tool's input schema.

    The executor validates the planner's tool_input against the tool's Pydantic
    input schema before dispatch; a mismatch is raised here rather than letting a
    pydantic ValidationError leak. It subclasses ToolInvocationError so existing
    handlers catch it unchanged, while callers that want to tell a bad-input
    rejection apart from a failure inside the tool can catch this specifically.

    Attributes:
        schema_hint: A rendered description of the tool's expected input fields,
            so the agent loop can echo the shape back to the model as a
            correction without re-deriving it from the schema. None when the
            executor had no schema to describe.
    """

    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        raw_output: Optional[str] = None,
        schema_hint: Optional[str] = None,
    ) -> None:
        super().__init__(message, tool_name=tool_name, raw_output=raw_output)
        self.schema_hint = schema_hint


class InvalidAgentInputError(FairlibError):
    """Raised when an agent's public entry point receives a malformed input.

    Today this is raised by SimpleAgent.arun when a caller passes a
    Message whose role is not "user". The agent's user-turn entry point
    is contractually a user message; any other role indicates a caller
    error that would otherwise corrupt memory silently.
    """


class MaxStepsExceeded(FairlibError):
    """Raised (or signalled) when the agent loop hits max_steps without
    arriving at a FinalAnswer.

    Attributes:
        max_steps: The configured limit that was reached.
        partial_history: The message list accumulated up to the point the
            limit was hit, so callers can inspect or resume.
    """

    def __init__(
        self,
        max_steps: int,
        *,
        partial_history: Optional[List] = None,
    ) -> None:
        super().__init__(
            f"Agent stopped after reaching max_steps={max_steps} without "
            f"producing a FinalAnswer."
        )
        self.max_steps = max_steps
        self.partial_history = partial_history


class ValidatorRejectedError(FairlibError):
    """Raised when SimpleAgent.arun(validator=) exhausts max_retries
    with every attempt rejected by the validator.

    Mirrors the MaxStepsExceeded precedent: failures raise; the public
    return contract of arun() is for success only. Callers catch this to
    drive their own fallback (a deterministic redirect, a user-facing
    error message, telemetry, etc.) and have access to the last response
    and feedback so the fallback can be informed by what the agent
    actually produced.

    Attributes:
        last_response: The most recent assistant response, the one that
            was rejected on the final attempt. Useful for trace logging
            even when the caller substitutes a fallback string. Treat
            this as potentially sensitive - it is the content the
            validator deemed unsafe and may contain answer text,
            confidential information, or other material the validator
            was specifically gating against. Loggers that emit the full
            exception attributes should redact it; the standard __str__
            rendering only includes last_feedback (the why), not
            last_response (the what).
        last_feedback: The validator's feedback on the final attempt.
            Empty when the validator returned Verdict.reject("").
        attempt_count: How many total attempts were made before raising.
            Equal to max_retries + 1 (the original attempt plus
            max_retries corrective retries).
    """

    def __init__(
        self,
        *,
        last_response: str,
        last_feedback: str,
        attempt_count: int,
    ) -> None:
        super().__init__(
            f"Validator rejected all {attempt_count} attempt(s); last "
            f"feedback: {last_feedback!r}."
        )
        self.last_response = last_response
        self.last_feedback = last_feedback
        self.attempt_count = attempt_count


class ValidatorError(FairlibError):
    """Raised when the consumer-supplied validator itself raises.

    The original exception is preserved on __cause__ via the standard
    raise-from chain. Aborts the retry loop without further attempts: a
    validator that raises is a consumer bug, not a signal to retry. The
    agent state (memory, tool observations) at the point of the raise is
    left consistent - no half-written validator-feedback message from a
    partial retry.

    Attributes:
        attempt: Which attempt the validator raised on. attempt=1 is the
            original validation; attempt=2 is the first corrective retry.
            Useful for telemetry and for handlers that want to surface
            different messaging depending on how far into the retry
            sequence the consumer bug appeared.
    """

    def __init__(self, message: str, *, attempt: int) -> None:
        super().__init__(message)
        self.attempt = attempt


class EventBusError(FairlibError):
    """Raised when the event bus API is misused.

    Two misuse paths raise this: subscribe() with an event_type that is
    not a FairlibEvent subclass, and emit() with a value that is not a
    FairlibEvent instance. Both indicate a wiring bug in the caller, not
    a runtime failure, but they stay inside the FairlibError taxonomy so
    every framework-raised error is catchable through one base class.
    """


class ConfigurationError(FairlibError):
    """Raised when configuration or the required environment is missing or malformed.

    Examples: a required API key or environment variable is absent, a
    settings value is unreadable or out of range, a tool or adapter was
    constructed without a value it needs. Distinct from AdapterError,
    which signals a provider call that failed at runtime; this signals a
    setup problem the caller must fix before a call can succeed.
    """


class DocumentProcessingError(FairlibError):
    """Raised when a document or its content cannot be read, parsed, or extracted.

    Examples: an unsupported file type, an unreadable or corrupt file, a
    parser that produced no usable text. Lets callers distinguish an
    input-document problem from a model or tool failure.
    """


class ToolLookupError(FairlibError):
    """Base for a tool-registry lookup that could not be satisfied.

    Catch this to handle any typed-lookup failure uniformly; catch the
    subclasses to distinguish "no such tool" from "more than one matches".
    Distinct from ToolInvocationError, which signals a tool that was found
    and dispatched but failed while running.
    """


class ToolNotFoundError(ToolLookupError):
    """Raised when no registered tool matches the requested type or name.

    Raised by AbstractToolRegistry.get (by type) and get_by_name (by name).
    The soft variants - try_get and a plain get_all_tools lookup - return
    None or an empty result instead of raising.
    """


class AmbiguousToolError(ToolLookupError):
    """Raised when a type lookup matches more than one registered tool.

    AbstractToolRegistry.get and try_get resolve a tool by type and require
    exactly one match. When several registered tools are instances of the
    requested type (for example two adapters of the same class, or a lookup
    by a shared base class), the type is not a unique key; look the tool up
    by name instead.
    """


class ToolGroupNotFoundError(ToolLookupError):
    """Raised when no tool group is registered under the requested name.

    A group names a subset of registered tools. Asking for a group that was
    never registered is distinct from asking for a missing tool, so it carries
    its own type; both share ToolLookupError for callers that catch broadly.
    """
