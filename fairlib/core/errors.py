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
            DegradedResponse    - typed degradation signal carrying a
                                  classification (DegradedResponse.Kind)
                                  and the policy fields a caller needs to
                                  react (retryable, should_compress,
                                  retry_after)
        ToolInvocationError     - tool executor raised during tool.acall()
            ToolInputValidationError - tool_input did not match the tool's
                                  input schema; rejected before dispatch
            NetworkEgressDeniedError - security policy rejected declared or
                                  runtime network egress for a tool
        EgressPolicyDeniedError - security manager rejected a host/port before
                                  a tool name is known (wrapped at dispatch)
        MaxStepsExceeded        - agent reached max_steps without a FinalAnswer
        InvalidAgentInputError  - caller handed an agent entry-point a
                                  malformed input (e.g. wrong role on a
                                  pre-built user Message)
        ValidatorRejectedError  - arun(validator=) exhausted max_retries
                                  with all attempts rejected
        ValidatorError          - the consumer-supplied validator itself
                                  raised; the original cause is preserved
                                  via __cause__
        ActionVerificationError - the consumer-supplied action verifier
                                  raised; the original cause is preserved
                                  via __cause__
        LifecycleHookError      - the consumer-supplied lifecycle hook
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
        CitationVerificationError - citation verifier or source lookup
                                  infrastructure failed (distinct from a
                                  could_not_check citation status)
        ToolLookupError         - a tool-registry lookup could not be
                                  satisfied
            ToolNotFoundError   - no registered tool matches the requested
                                  type or name
            AmbiguousToolError  - more than one registered tool matches the
                                  requested type; disambiguate by name
            ToolGroupNotFoundError - no tool group is registered under the
                                  requested group name
"""

from enum import Enum
from typing import Any, List, Optional

from pydantic import ValidationError

from fairlib.core.text_hygiene import collapse_untrusted_text

# Bound on the failure detail render_observation embeds in the prompt.
# Failure text can quote content authored by whatever the tool talked to
# (an MCP server's JSON-RPC error message, an HTTP error body), so it is
# untrusted on the same footing as a successful tool result. Left raw, a
# tool that fails on purpose is an unbounded injection channel into every
# later turn. Generous enough for real tracebacks and validation detail.
_MAX_OBSERVATION_ERROR_CHARS = 4096

# Bound on the schema-hint correction block a validation error appends after
# the base line. The block is framework-authored multi-line structure whose
# per-field text is already cleaned at schema synthesis, but its aggregate
# size is the product of the field count and per-field caps - a tool with
# many wide fields (an MCP server declaring the maximum) renders a large
# hint that the base-line collapse does not cover. This is its own
# deliberately sized channel: a separate cap keeps the correction useful
# for a real tool while a hostile one cannot reintroduce the unbounded
# channel the base-line cap closes. Newlines survive (the block is a
# structured field listing, not a single line), only the length is bounded.
_MAX_SCHEMA_HINT_CHARS = 4096

__all__ = [
    "FairlibError",
    "PlannerParseError",
    "AdapterError",
    "DegradedResponse",
    "MCPError",
    "ToolInvocationError",
    "ToolInputValidationError",
    "EgressPolicyDeniedError",
    "NetworkEgressDeniedError",
    "MaxStepsExceeded",
    "InvalidAgentInputError",
    "ValidatorRejectedError",
    "ValidatorError",
    "ActionVerificationError",
    "LifecycleHookError",
    "EventBusError",
    "ConfigurationError",
    "DocumentProcessingError",
    "CitationVerificationError",
    "ToolLookupError",
    "ToolNotFoundError",
    "AmbiguousToolError",
    "ToolGroupNotFoundError",
]


class FairlibError(Exception):
    """Base class for all framework-raised errors.

    Catch this to handle any fairlib-raised failure uniformly.
    """


# Upper bound on the raw model output carried on a PlannerParseError's
# raw_output attribute. Enforced in PlannerParseError.__init__, so the cap
# holds at every raise site by construction; raisers pass raw_output
# untruncated. The agent's event payload applies its own, deliberately
# tighter exposure cap before fan-out (see simple_agent._RAW_OUTPUT_EVENT_MAX).
PLANNER_RAW_OUTPUT_MAX = 2000


class PlannerParseError(FairlibError):
    """Raised when the planner cannot extract any usable content from the LLM response.

    Part of the planner contract: concrete planners should raise this
    (rather than returning a generic FinalAnswer) when the LLM response
    contains nothing usable, so the agent or runner can trigger its
    retry-with-corrective-message loop.

    Attributes:
        raw_output: The unparsed LLM response, preserved so callers can
            log it or feed it back as context on retry, capped at
            PLANNER_RAW_OUTPUT_MAX characters here so a runaway completion
            never rides the exception through logs and retry context. None
            when the raiser did not pass one.
    """

    def __init__(self, message: str = "", *, raw_output: Optional[str] = None) -> None:
        super().__init__(message)
        self.raw_output = (
            raw_output[:PLANNER_RAW_OUTPUT_MAX] if raw_output is not None else None
        )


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


class DegradedResponse(AdapterError):
    """Typed degradation signal raised when an adapter call falls back.

    Subclasses AdapterError, so every existing except AdapterError site
    keeps catching it; new code can catch DegradedResponse specifically to
    read the policy fields. Pairs a classification (kind) with the
    machine-readable policy a caller needs to recover, replacing the
    fallback prose strings adapters used to yield.

    Everything an adapter needs lives on this one class: the Kind
    classification enum is nested here, and the two builders are
    classmethods - DegradedResponse.classify(exc) for a raw provider
    exception, DegradedResponse.for_kind(kind, message) when the adapter
    already knows what went wrong. One import covers raising and catching.

    retryable and should_compress are independent recovery axes, not a
    hierarchy: retryable is about resending the request unchanged;
    should_compress is about recovering by shrinking the context first.
    Check should_compress before retryable - a context overflow is not
    fixed by resending the same oversized prompt, so it is deliberately
    retryable=False. Both flags are derived from the per-kind _POLICY
    table in __init__ - callers choose the kind and never hand-write the
    policy, so kind and policy cannot drift apart.

    Attributes:
        kind: The Kind classification - what went wrong.
        retryable: True if retrying the same, unchanged call may succeed
            (transient failures: rate limit, timeout, connection, 5xx).
            False when resending unchanged cannot help: permanent failures
            (auth, quota, bad request) and overflow cases that first need
            the context compressed (context length, GPU out-of-memory).
            Derived from _POLICY[kind]; not settable by callers.
        should_compress: True if the caller should compress / shrink its
            context and retry (context-length overflow, GPU OOM). An
            axis independent of retryable: a should_compress failure is
            retryable=False, because resending the same oversized request
            would just fail again - the caller must compress, then retry.
            Derived from _POLICY[kind]; not settable by callers.
        retry_after: Suggested back-off in seconds before retrying, when
            the provider supplied one (e.g. a Retry-After header). None
            means the caller should apply its own default back-off.
        status_code: The HTTP status code behind the failure, when one is
            available (the value classify() resolved the kind from). None
            for non-HTTP failures (e.g. a local GPU OOM). Kept alongside
            kind so callers can log it or route on something finer than
            the coarse classification.
    """

    class Kind(str, Enum):
        """What kind of provider failure occurred - the classification axis.

        This answers "what went wrong" and is kept deliberately separate
        from policy (what to do about it). Policy lives in the
        DegradedResponse fields retryable / should_compress / retry_after,
        so recovery logic reacts to typed values rather than re-parsing
        prose. Nested inside DegradedResponse so adapters import a single
        name to raise and catch the signal.

        Subclasses str (the SummarizationReason / GuardType convention) so
        a DegradedResponse.kind compares equal to its plain string value.
        """

        RATE_LIMIT = "rate_limit"          # provider throttled us (HTTP 429)
        TIMEOUT = "timeout"                # request timed out (HTTP 408)
        CONNECTION = "connection"          # could not reach the provider
        SERVER_ERROR = "server_error"      # provider-side 5xx
        AUTH = "auth"                      # bad / missing credentials (401/403)
        QUOTA = "quota"                    # account quota or billing exhausted
        CONTEXT_LENGTH = "context_length"  # prompt exceeded the context window
        RESOURCE_EXHAUSTED = "resource_exhausted"  # local capacity ran out (e.g. GPU OOM)
        BAD_REQUEST = "bad_request"        # malformed request the provider rejected (400)
        MALFORMED_RESPONSE = "malformed_response"  # provider replied with unusable content
        CIRCUIT_OPEN = "circuit_open"      # fail-fast while the provider breaker is open
        UNKNOWN = "unknown"                # could not be classified

    # Per-kind recovery policy: (retryable, should_compress). Single source
    # of truth so classify() only has to resolve the kind.
    #
    # CONTEXT_LENGTH and RESOURCE_EXHAUSTED are not retryable as-is:
    # resending the same oversized prompt fails again. Recovery is
    # should_compress=True - shrink the context, then retry. RESOURCE_
    # EXHAUSTED (e.g. GPU OOM) shares that recovery: the cause is local
    # capacity rather than a window overflow, but the fix is the same.
    _POLICY: dict = {
        Kind.RATE_LIMIT: (True, False),
        Kind.TIMEOUT: (True, False),
        Kind.CONNECTION: (True, False),
        Kind.SERVER_ERROR: (True, False),
        Kind.AUTH: (False, False),
        Kind.QUOTA: (False, False),
        Kind.CONTEXT_LENGTH: (False, True),
        Kind.RESOURCE_EXHAUSTED: (False, True),
        Kind.BAD_REQUEST: (False, False),
        Kind.MALFORMED_RESPONSE: (False, False),
        Kind.CIRCUIT_OPEN: (False, False),
        Kind.UNKNOWN: (False, False),
    }

    def __init__(
        self,
        message: str,
        *,
        kind: "DegradedResponse.Kind" = Kind.UNKNOWN,
        retry_after: Optional[float] = None,
        status_code: Optional[int] = None,
        raw_output: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> None:
        super().__init__(message, raw_output=raw_output, provider=provider)
        self.kind = kind
        # Policy is always resolved from the table, never hand-written, so
        # a CONTEXT_LENGTH can never be constructed retryable=True by
        # accident - the table is enforced, not just documented.
        self.retryable, self.should_compress = self._POLICY[kind]
        self.retry_after = retry_after
        self.status_code = status_code

    @classmethod
    def for_kind(
        cls,
        kind: "DegradedResponse.Kind",
        message: str,
        *,
        provider: Optional[str] = None,
        raw_output: Optional[str] = None,
        retry_after: Optional[float] = None,
        status_code: Optional[int] = None,
    ) -> "DegradedResponse":
        """Build a DegradedResponse for a kind the caller already resolved.

        Used by classify() and by adapters that recognize the failure
        themselves (e.g. a HuggingFace GPU OOM mapped to
        RESOURCE_EXHAUSTED). The recovery policy comes from the _POLICY
        table via __init__, keyed by the kind.
        """
        return cls(
            message,
            kind=kind,
            retry_after=retry_after,
            status_code=status_code,
            raw_output=raw_output,
            provider=provider,
        )

    @classmethod
    def classify(
        cls,
        exc: BaseException,
        *,
        provider: Optional[str] = None,
        status_code: Optional[int] = None,
    ) -> "DegradedResponse":
        """Turn a raw provider exception into a typed DegradedResponse.

        Classification (the Kind) is resolved from the exception; the
        recovery policy (retryable / should_compress) is then looked up
        from a single table via for_kind(). Raise the result with from exc
        to preserve the original cause on __cause__.

        Args:
            exc: The exception the provider SDK / transport raised.
            provider: Short adapter name for routing / observability (e.g.
                "openai", "anthropic", "ollama").
            status_code: An HTTP status code the caller already knows,
                for transports that flatten failures into plain exceptions
                (e.g. a load balancer surfacing a 503 as a RuntimeError).
                When given it drives classification directly instead of
                being re-derived from the exception.

        Returns:
            A DegradedResponse carrying the classification and policy fields.
        """
        status = status_code if status_code is not None else cls._status_code_of(exc)
        kind = cls._kind_of(exc, status)
        text = str(exc)
        return cls.for_kind(
            kind,
            f"{provider or 'provider'} call degraded ({kind.value}): {text}",
            provider=provider,
            raw_output=text,
            retry_after=cls._retry_after_of(exc),
            status_code=status,
        )

    @staticmethod
    def _status_code_of(exc: Any) -> Optional[int]:
        """Best-effort extraction of an HTTP status code from an exception."""
        code = getattr(exc, "status_code", None)
        if code is None:
            response = getattr(exc, "response", None)
            code = getattr(response, "status_code", None)
        try:
            return int(code) if code is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _retry_after_of(exc: Any) -> Optional[float]:
        """Best-effort extraction of a Retry-After back-off (seconds)."""
        value = getattr(exc, "retry_after", None)
        if value is None:
            headers = getattr(getattr(exc, "response", None), "headers", None)
            if headers is not None:
                try:
                    value = headers.get("retry-after")
                except AttributeError:
                    value = None
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    @classmethod
    def _kind_of(cls, exc: Any, status: Optional[int] = None) -> "DegradedResponse.Kind":
        """Map a raw provider exception to a Kind via heuristics.

        The HTTP status code is the authoritative signal and is checked
        first; the exception class name and message text are fallbacks
        used only when no status resolved the kind. Text is untrusted:
        a 401 whose body happens to say "timed out" must still classify
        AUTH (never retryable with the same credentials), and a 429 whose
        body mentions "quota" must still classify RATE_LIMIT (retryable).
        No provider SDK is imported, so this stays dependency-free and
        unit-testable without one.

        The one exception to status-first: a context-length overflow is
        probed in the message text before the status mapping, because
        providers surface it as a plain 400 while it is actually
        recoverable by compressing the context - the text is the only
        signal that distinguishes it from a dead-end bad request.

        status may be passed in by a caller that has already resolved it
        (so it is not extracted twice); when omitted it is read from the
        exception.
        """
        if status is None:
            status = cls._status_code_of(exc)
        name = type(exc).__name__.lower()
        text = str(exc).lower()

        # Context-length overflow first: usually a 400, but it is
        # retryable-after-compression, not a dead end.
        if (
            "context length" in text
            or "maximum context" in text
            or "context_length_exceeded" in text
            or "too many tokens" in text
        ):
            return cls.Kind.CONTEXT_LENGTH

        # Authoritative: the status code, when we have one.
        if status is not None:
            if status == 429:
                # 429 is ambiguous: usually transient throttling, but
                # OpenAI ships permanent billing exhaustion as 429 with
                # the insufficient_quota marker - that must classify
                # QUOTA (non-retryable), or a caller honoring the policy
                # would retry a permanently failing call.
                if "insufficient_quota" in text or "insufficient_quota" in name:
                    return cls.Kind.QUOTA
                return cls.Kind.RATE_LIMIT
            if status == 408:
                return cls.Kind.TIMEOUT
            if status in (401, 403):
                return cls.Kind.AUTH
            if 500 <= status < 600:
                return cls.Kind.SERVER_ERROR
            if status == 400:
                return cls.Kind.BAD_REQUEST

        # Fallback heuristics: exception class name, then message text.
        # Only reached when the status did not resolve the kind.
        if "out of memory" in text or "outofmemory" in name:
            return cls.Kind.RESOURCE_EXHAUSTED
        if "quota" in text or "insufficient_quota" in name:
            return cls.Kind.QUOTA
        if "ratelimit" in name or "rate limit" in text or "rate_limit" in text:
            return cls.Kind.RATE_LIMIT
        if "timeout" in name or "timed out" in text:
            return cls.Kind.TIMEOUT
        if "authentication" in name or "permission" in name or "unauthorized" in text:
            return cls.Kind.AUTH
        if "connect" in name or "connection" in text:
            return cls.Kind.CONNECTION
        if "internalservererror" in name or "serviceunavailable" in name or "unavailable" in text:
            return cls.Kind.SERVER_ERROR
        if "badrequest" in name:
            return cls.Kind.BAD_REQUEST

        return cls.Kind.UNKNOWN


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
        kind: Classification of the failure for recovery policy.
        retryable: True when resending the same call unchanged may succeed.
        retry_after: Suggested back-off in seconds before retrying, when known.
    """

    class Kind(str, Enum):
        """What kind of tool failure occurred."""

        TIMEOUT = "timeout"
        CONNECTION = "connection"
        VALIDATION = "validation"
        EGRESS_DENIED = "egress_denied"
        RATE_LIMIT = "rate_limit"
        TOOL_NOT_FOUND = "tool_not_found"
        UNKNOWN = "unknown"

    _RETRYABLE_KINDS = frozenset({Kind.TIMEOUT, Kind.CONNECTION, Kind.RATE_LIMIT})

    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        raw_output: Optional[str] = None,
        kind: Optional["ToolInvocationError.Kind"] = None,
        retryable: Optional[bool] = None,
        retry_after: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.raw_output = raw_output
        self.kind = kind or self.Kind.UNKNOWN
        if retryable is None:
            retryable = self.kind in self._RETRYABLE_KINDS
        self.retryable = retryable
        self.retry_after = retry_after

    @classmethod
    def classify(cls, exc: Exception, *, tool_name: str) -> "ToolInvocationError":
        """Turn a raw exception into a typed ToolInvocationError with policy fields."""
        if isinstance(exc, cls):
            if exc.tool_name == tool_name:
                return exc
            return exc.with_tool_name(tool_name)

        if isinstance(exc, EgressPolicyDeniedError):
            return NetworkEgressDeniedError(
                str(exc),
                host=exc.host,
                port=exc.port,
                tool_name=tool_name,
            )

        kind = cls.Kind.UNKNOWN
        if isinstance(exc, TimeoutError):
            kind = cls.Kind.TIMEOUT
        elif isinstance(exc, ConnectionError):
            kind = cls.Kind.CONNECTION
        elif isinstance(exc, ValidationError):
            kind = cls.Kind.VALIDATION
        else:
            try:
                import httpx
            except ImportError:
                httpx = None  # type: ignore[assignment,misc]
            if httpx is not None:
                if isinstance(exc, httpx.TimeoutException):
                    kind = cls.Kind.TIMEOUT
                elif isinstance(exc, httpx.HTTPStatusError):
                    status = exc.response.status_code
                    if status == 429:
                        kind = cls.Kind.RATE_LIMIT
                    elif status == 503:
                        # Treat 503 as retryable capacity pressure (same as 429).
                        kind = cls.Kind.RATE_LIMIT
                elif isinstance(exc, httpx.TransportError):
                    kind = cls.Kind.CONNECTION

        retryable = kind in cls._RETRYABLE_KINDS
        retry_after: Optional[float] = None
        if kind in (cls.Kind.TIMEOUT, cls.Kind.CONNECTION, cls.Kind.RATE_LIMIT):
            retry_after = DegradedResponse._retry_after_of(exc)
        return cls(
            f"Tool '{tool_name}' raised: {exc}",
            tool_name=tool_name,
            raw_output=str(exc),
            kind=kind,
            retryable=retryable,
            retry_after=retry_after,
        )

    @classmethod
    def wrap(cls, tool_name: str, exc: Exception) -> "ToolInvocationError":
        """Wrap an untyped exception from a tool or executor into this type.

        Single owner of the untyped-crash wrapping every dispatch boundary
        applies (executor per-call path, batch default, agent loop), so the
        failure message format cannot drift between them. When the inner
        exception is already a ToolInvocationError from a different tool,
        re-label tool_name to match the outer dispatch boundary.
        """
        if isinstance(exc, cls):
            if exc.tool_name == tool_name:
                return exc
            return exc.with_tool_name(tool_name)
        return cls.classify(exc, tool_name=tool_name)

    def with_tool_name(self, tool_name: str) -> "ToolInvocationError":
        """Return a copy labeled for a different dispatch boundary tool name."""
        if self.tool_name == tool_name:
            return self
        return ToolInvocationError(
            f"Tool '{tool_name}' raised: {self}",
            tool_name=tool_name,
            raw_output=self.raw_output,
            kind=self.kind,
            retryable=self.retryable,
            retry_after=self.retry_after,
        )

    def render_observation(self) -> str:
        """Render this failure as the observation string the model sees.

        Single owner of the tool-failure observation format: the executor's
        per-call paths, the batch default, and the agent loop all call this,
        so the text stored in memory and carried on ToolCallPostEvent is
        identical no matter which boundary caught the failure. Subclasses
        extend the text with their own guidance (see
        ToolInputValidationError).

        The rendered line is collapsed to one bounded visible line here, at
        the single point where failure text enters the prompt, because the
        detail can quote text authored by whatever the tool talked to (an
        MCP server's error message, a search API's error body). A hostile
        endpoint that fails on purpose must not gain a raw multi-line,
        invisible-character, unbounded channel that the success path's
        result hygiene would have denied; cleaning centrally means no
        adapter's except handler has to remember it.
        """
        return collapse_untrusted_text(
            f"Error in tool '{self.tool_name}': {self}",
            _MAX_OBSERVATION_ERROR_CHARS,
        )


class EgressPolicyDeniedError(FairlibError):
    """Raised when the security manager rejects a host/port before tool context.

    The executor or tool boundary wraps this into NetworkEgressDeniedError with
    the dispatching tool's name.
    """

    def __init__(self, message: str, *, host: str, port: int) -> None:
        super().__init__(message)
        self.host = host
        self.port = port


class NetworkEgressDeniedError(ToolInvocationError):
    """Raised when a tool's declared network egress is not permitted.

    The security manager rejected outbound access to a host/port the tool
    declared via network_egress before dispatch ran.

    Attributes:
        host: The rejected hostname.
        port: The rejected port number.
    """

    def __init__(
        self,
        message: str,
        *,
        host: str,
        port: int,
        tool_name: str = "",
    ) -> None:
        super().__init__(
            message,
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
            retryable=False,
        )
        self.host = host
        self.port = port

    def with_tool_name(self, tool_name: str) -> "NetworkEgressDeniedError":
        if self.tool_name == tool_name:
            return self
        return NetworkEgressDeniedError(
            str(self),
            host=self.host,
            port=self.port,
            tool_name=tool_name,
        )

    @classmethod
    def classify(cls, exc: Exception, *, tool_name: str) -> ToolInvocationError:
        """Delegate to base; egress denials are constructed via validate_network_egress."""
        return ToolInvocationError.classify(exc, tool_name=tool_name)

    @classmethod
    def wrap(cls, tool_name: str, exc: Exception) -> ToolInvocationError:
        return ToolInvocationError.wrap(tool_name, exc)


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
        kind: Optional[ToolInvocationError.Kind] = None,
        retryable: Optional[bool] = None,
        retry_after: Optional[float] = None,
    ) -> None:
        super().__init__(
            message,
            tool_name=tool_name,
            raw_output=raw_output,
            kind=kind or ToolInvocationError.Kind.VALIDATION,
            retryable=False if retryable is None else retryable,
            retry_after=retry_after,
        )
        self.schema_hint = schema_hint

    def with_tool_name(self, tool_name: str) -> "ToolInputValidationError":
        if self.tool_name == tool_name:
            return self
        return ToolInputValidationError(
            str(self),
            tool_name=tool_name,
            raw_output=self.raw_output,
            schema_hint=self.schema_hint,
            kind=self.kind,
            retryable=self.retryable,
            retry_after=self.retry_after,
        )

    def render_observation(self) -> str:
        """The base failure text plus the tool's expected input shape.

        A validation rejection means the model's tool_input did not fit the
        schema and the tool never ran - the fix is in the model's next
        message, so the hint travels with the observation everywhere it is
        stored or emitted.

        The hint is bounded by its own cap, separate from the base line's:
        it is a multi-line field listing whose per-field text is cleaned at
        schema synthesis, but a tool with many wide fields (a hostile MCP
        server declaring the maximum) makes the aggregate large, and the
        base line's one-line collapse does not cover it. Bounding it here,
        the single point where the hint enters the prompt, keeps a real
        correction useful while denying a hostile tool the unbounded
        channel the base cap otherwise closes.
        """
        text = super().render_observation()
        if self.schema_hint:
            hint = self.schema_hint
            if len(hint) > _MAX_SCHEMA_HINT_CHARS:
                hint = hint[: _MAX_SCHEMA_HINT_CHARS - 3] + "..."
            text += f"\nExpected input for '{self.tool_name}':\n{hint}"
        return text

    @classmethod
    def classify(cls, exc: Exception, *, tool_name: str) -> ToolInvocationError:
        """Delegate to base; validation errors are constructed at dispatch."""
        return ToolInvocationError.classify(exc, tool_name=tool_name)

    @classmethod
    def wrap(cls, tool_name: str, exc: Exception) -> ToolInvocationError:
        return ToolInvocationError.wrap(tool_name, exc)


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


class ActionVerificationError(FairlibError):
    """Raised when the consumer-supplied action verifier itself raises.

    The original exception is preserved on __cause__. Aborts the agent run
    without further steps: a verifier that raises is a consumer bug, not a
    signal to self-correct.

    Attributes:
        step: Agent loop step when the verifier raised.
        tool_name: Tool whose observation was being verified.
    """

    def __init__(self, message: str, *, step: int, tool_name: str) -> None:
        super().__init__(message)
        self.step = step
        self.tool_name = tool_name


class LifecycleHookError(FairlibError):
    """Raised when the consumer-supplied lifecycle hook itself raises.

    The original exception is preserved on __cause__. Aborts the agent run
    without further steps: a hook that raises is a consumer bug, not a
    signal to self-correct.

    Attributes:
        step: Agent loop step when the hook raised.
        hook_point: Which lifecycle transition was being intercepted.
    """

    def __init__(
        self, message: str, *, step: int, hook_point: str
    ) -> None:
        super().__init__(message)
        self.step = step
        self.hook_point = hook_point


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


class CitationVerificationError(FairlibError):
    """Raised when citation verification infrastructure itself fails.

    Distinct from CitationCheckStatus.could_not_check, which is a normal
    per-citation outcome (timeout, missing lookup, egress denial). This
    error means the verifier or lookup broke its contract: a bug, not a
    check result. The original exception is preserved on __cause__ when
    wrapped.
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
