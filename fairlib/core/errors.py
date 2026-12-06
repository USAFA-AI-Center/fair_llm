# fairlib/core/errors.py
"""Typed exceptions for the framework.

Every failure that crosses a fairlib boundary is a FairlibError subclass so
callers can route recovery by type. Each class docstring below says when it
is raised.

Hierarchy:

    FairlibError
        PlannerParseError
            NoJsonValueError
        AdapterError
            DegradedResponse
        MCPError
        ToolInvocationError
            ToolInputValidationError
            NetworkEgressDeniedError
            ResourceExhaustedError
        InputRequired
        EgressPolicyDeniedError
        ResourceBoundExceededError
        SandboxWorkerError
        CapabilityDeniedError
        MaxStepsExceeded
        LoopGuardStoppedError
        InvalidAgentInputError
            PauseRefused
        ValidatorRejectedError
        ValidatorError
        ActionVerificationError
        LifecycleHookError
        EventBusError
        ConfigurationError
            CapabilityAttenuationError
            SandboxUnavailableError
            PromptConfigurationUnsupportedError
        DocumentProcessingError
        CitationVerificationError
        ToolLookupError
            ToolNotFoundError
            AmbiguousToolError
            ToolGroupNotFoundError
"""

import math
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)

from pydantic import ValidationError

from fairlib.core.limits import (
    _EXCEPTION_TEXT_CHARS,
    bounded,
    exact_isinstance,
    exception_text,
    exception_type_name,
    limit,
    object_text,
    type_name,
)
from fairlib.core.text_hygiene import collapse_untrusted_text

if TYPE_CHECKING:
    from fairlib.core.budget import BudgetScope
    from fairlib.core.message import Usage
    from fairlib.core.sandbox import Bound, IsolationLevel, JsonValue
    from fairlib.core.session_records import InputRequest

__all__ = [
    "FairlibError",
    "PlannerParseError",
    "NoJsonValueError",
    "AdapterError",
    "DegradedResponse",
    "MCPError",
    "ToolInvocationError",
    "ToolInputValidationError",
    "InputRequired",
    "EgressPolicyDeniedError",
    "NetworkEgressDeniedError",
    "ResourceBoundExceededError",
    "ResourceExhaustedError",
    "SandboxWorkerError",
    "SandboxUnavailableError",
    "BudgetExceededError",
    "LeaseLostError",
    "DuplicateJobError",
    "WorkQueueBusyError",
    "PositionConflict",
    "JobConflict",
    "CapabilityDeniedError",
    "GrantKind",
    "CapabilityAttenuationError",
    "AuthorizationDeniedError",
    "MaxStepsExceeded",
    "LoopGuardStoppedError",
    "InvalidAgentInputError",
    "PauseRefused",
    "ValidatorRejectedError",
    "ValidatorError",
    "ActionVerificationError",
    "LifecycleHookError",
    "ContextProviderError",
    "EventBusError",
    "ConfigurationError",
    "PromptConfigurationUnsupportedError",
    "DayLedgerBusyError",
    "DocumentProcessingError",
    "CitationVerificationError",
    "ToolLookupError",
    "ToolNotFoundError",
    "AmbiguousToolError",
    "ToolGroupNotFoundError",
]


class FairlibError(Exception):
    """Base class for all framework-raised errors.

    Rendering never raises an Exception. The message can come from a tool
    or a plugin, and a message whose string conversion raises or lies would otherwise
    turn a typed error into an untyped one at the first f-string or log
    line that formats it; the result is always an exact str.
    """

    def __str__(self) -> str:
        try:
            return str.__str__(super().__str__())
        except Exception:  # a hostile message must not break the error itself
            return f"<unrenderable {exception_type_name(self)} message>"


class PlannerParseError(FairlibError):
    """Raised when the planner cannot extract usable content from the model response.

    Planners raise this instead of returning a generic FinalAnswer so the
    agent can run its corrective-reprompt retry. The message is the
    correction the model reads on that retry, so a planner writes it in its
    own format's terms: what was wrong and what the reply must be instead.

    Attributes:
        raw_output: The unparsed LLM response, preserved so callers can
            log it or feed it back as context on retry. Bounded by
            limits.planner.max_raw_output_chars when set. None when the
            raiser did not pass one.
        usage: The Usage record of the model call whose text failed to
            parse, when the raiser had one. A done_reason of LENGTH is the
            typed signal that the text was cut off by the output budget,
            which the agent's retry treats as a truncation rather than a
            format failure. None when the raiser did not pass one.
    """

    def __init__(
        self,
        message: str = "",
        *,
        raw_output: Optional[str] = None,
        usage: Optional["Usage"] = None,
    ) -> None:
        super().__init__(message)
        self.raw_output = (
            bounded(raw_output, limit("limits", "planner", "max_raw_output_chars"))
            if raw_output is not None
            else None
        )
        self.usage = usage


class NoJsonValueError(PlannerParseError):
    """Raised by a JSON reader when the text holds no JSON value to read.

    It is the PlannerParseError for text that does not start with a JSON
    value that parses, as against a value the decoder read and refused (a
    repeated key, nesting too deep, a number too long), which is a plain
    PlannerParseError. A caller that treats "no JSON here" as a normal
    outcome catches this type; the decoder's json.JSONDecodeError is its
    cause.
    """


class AdapterError(FairlibError):
    """Raised when an LLM adapter or provider call fails.

    Attributes:
        raw_output: The unparsed provider response text, if any.
        provider: Short adapter name such as "openai", for routing and observability.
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
    """Typed degradation signal raised when a provider call fails in a classifiable way.

    Subclasses AdapterError so existing handlers keep catching it. Build a new
    one for each failure, with classify(exc) for a raw provider exception or
    for_kind(kind, message) when the adapter already knows what went wrong.

    retryable and should_compress are independent axes: retryable means
    resending the unchanged request may succeed, should_compress means the
    context must shrink first (such failures are retryable=False). Both come
    from the kind, never from the caller.

    Attributes:
        kind: The Kind classification.
        retryable: True for transient failures (rate limit, timeout, connection, 5xx).
        should_compress: True for context-length overflow and local resource exhaustion.
        retry_after: Provider-suggested back-off in seconds, when supplied.
        status_code: The HTTP status behind the failure, when available.
        usage: What the call's cost budget charges for this failure: the Usage
            record of a reply the provider billed and the adapter refused (a
            strict-mode refusal, a reply with no text), or when the raiser passed
            none the call's last UsageDelta, which ChatModel fills in. When neither
            exists, a Usage with no token count on a stream a budget charged its
            reservation after a chunk reached its caller, and otherwise None, which
            under a budget means the call was released uncharged.
    """

    class Kind(Enum):
        """What went wrong; the recovery policy is looked up from it.

        Compare against the member; .value is the plain string for the wire.
        """

        RATE_LIMIT = "rate_limit"  # HTTP 429
        TIMEOUT = "timeout"  # HTTP 408 or a transport timeout
        CONNECTION = "connection"  # could not reach the provider
        SERVER_ERROR = "server_error"  # provider-side 5xx
        AUTH = "auth"  # HTTP 401/403
        QUOTA = "quota"  # account quota or billing exhausted
        CONTEXT_LENGTH = "context_length"  # prompt exceeded the context window
        RESOURCE_EXHAUSTED = "resource_exhausted"  # local capacity such as GPU memory
        BAD_REQUEST = "bad_request"  # HTTP 400, 409, 413, 422
        NOT_FOUND = "not_found"  # HTTP 404: no such model, tag or endpoint
        MALFORMED_RESPONSE = (
            "malformed_response"  # provider replied with unusable content
        )
        CIRCUIT_OPEN = "circuit_open"  # fail-fast while the provider breaker is open
        UNKNOWN = "unknown"  # could not be classified

    # Per-kind recovery policy: (retryable, should_compress). CONTEXT_LENGTH
    # and RESOURCE_EXHAUSTED are not retryable as-is; the fix is to shrink
    # the context and then retry.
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
        Kind.NOT_FOUND: (False, False),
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
        usage: Optional["Usage"] = None,
    ) -> None:
        super().__init__(message, raw_output=raw_output, provider=provider)
        self.kind = kind
        self.retryable, self.should_compress = self._POLICY[kind]
        self.retry_after = retry_after
        self.status_code = status_code
        self.usage = usage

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
        usage: Optional["Usage"] = None,
    ) -> "DegradedResponse":
        """Build a DegradedResponse for a kind the caller already resolved.

        usage is the billed reply's record when the failure is a reply the
        adapter refused; a raw provider exception (classify) carries none.
        """
        return cls(
            message,
            kind=kind,
            retry_after=retry_after,
            status_code=status_code,
            raw_output=raw_output,
            provider=provider,
            usage=usage,
        )

    def retyped(self, kind: "DegradedResponse.Kind") -> "DegradedResponse":
        """This failure under the kind a provider's own wording states.

        A provider may send a bad key or an overlong prompt as a plain 400, whose status
        says less than its text; the provider's adapter knows that wording. The message
        is the classified one, followed by the kind the wording states. It keeps the
        provider, raw output, retry_after and status, and takes retryable and
        should_compress from the new kind.
        """
        return DegradedResponse.for_kind(
            kind,
            f"{self} (read as {kind.value})",
            provider=self.provider,
            raw_output=self.raw_output,
            retry_after=self.retry_after,
            status_code=self.status_code,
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

        Raise the result with "from exc" to keep the original cause.

        Args:
            exc: The exception the provider SDK or transport raised.
            provider: Short adapter name for routing and observability.
            status_code: An HTTP status the caller already knows; when given
                it drives classification instead of being read from exc.

        Returns:
            A DegradedResponse carrying the classification and policy fields.
        """
        status = status_code if status_code is not None else cls._status_code_of(exc)
        kind = cls._kind_of(exc, status)
        text = exception_text(exc)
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
        """Best-effort extraction of an HTTP status code from an exception.

        The attributes are the provider's; a property that raises reads as
        no status, the same as a missing one.
        """
        try:
            code = getattr(exc, "status_code", None)
            if code is None:
                response = getattr(exc, "response", None)
                code = getattr(response, "status_code", None)
            return int(code) if code is not None else None
        except Exception:
            return None

    @staticmethod
    def _retry_after_of(exc: Any) -> Optional[float]:
        """Best-effort extraction of a Retry-After back-off (seconds).

        The attributes are the provider's; anything that raises, is not a
        finite number, or is negative reads as no back-off.
        """
        try:
            value = getattr(exc, "retry_after", None)
            if value is None:
                headers = getattr(getattr(exc, "response", None), "headers", None)
                if headers is not None:
                    value = headers.get("retry-after")
            if value is None:
                return None
            parsed = float(value)
            if not math.isfinite(parsed) or parsed < 0:
                return None
            return parsed
        except Exception:
            return None

    @classmethod
    def _kind_of(
        cls, exc: Any, status: Optional[int] = None
    ) -> "DegradedResponse.Kind":
        """Map a raw provider exception to a Kind without importing any provider SDK.

        The HTTP status is authoritative; the exception class name and
        message text are fallbacks used only when no status resolved the
        kind. The one exception is context-length overflow, probed in the
        text first because providers report it as a plain 400.
        """
        if status is None:
            status = cls._status_code_of(exc)
        name = exception_type_name(exc).lower()
        text = exception_text(exc).lower()

        if (
            "context length" in text
            or "maximum context" in text
            or "context_length_exceeded" in text
            or "too many tokens" in text
        ):
            return cls.Kind.CONTEXT_LENGTH

        if status is not None:
            if status == 429:
                # OpenAI reports permanent billing exhaustion as a 429 with
                # the insufficient_quota marker; that is QUOTA, not a retry.
                if "insufficient_quota" in text or "insufficient_quota" in name:
                    return cls.Kind.QUOTA
                return cls.Kind.RATE_LIMIT
            if status == 408:
                return cls.Kind.TIMEOUT
            if status in (401, 403):
                return cls.Kind.AUTH
            if 500 <= status < 600:
                return cls.Kind.SERVER_ERROR
            if status == 404:
                return cls.Kind.NOT_FOUND
            # A context-length overflow reported as a 413 was classified above
            # from its text; any other 400, 409, 413 or 422 is a request the
            # provider refused as sent.
            if status in (400, 409, 413, 422):
                return cls.Kind.BAD_REQUEST

        # Fallbacks: exception class name, then message text.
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
        if (
            "internalservererror" in name
            or "serviceunavailable" in name
            or "unavailable" in text
        ):
            return cls.Kind.SERVER_ERROR
        if "badrequest" in name:
            return cls.Kind.BAD_REQUEST

        return cls.Kind.UNKNOWN


class MCPError(FairlibError):
    """Raised when MCP transport or protocol communication fails: connect, timeout, or a call while disconnected."""


class ToolInvocationError(FairlibError):
    """Raised when a tool's acall fails or the executor cannot dispatch to it.

    A call can fail in two ways. It is refused when a check decided it may
    not run as asked: its input did not validate, no tool has its name, the
    capability bag, the egress policy, the external call budget, the
    input screen on tool input or an authorizer refused it, or the
    isolation it needs cannot be given here. Every other failure is a call
    that ran and failed. The kind says which (refused), and the observation
    the model reads is framed to match (failure_text).

    Attributes:
        tool_name: The tool that raised.
        raw_output: The original exception text or partial output.
        kind: Classification of the failure for recovery policy.
        retryable: True when resending the same call unchanged may succeed.
        retry_after: Suggested back-off in seconds before retrying, when known.
    """

    class Kind(Enum):
        """What kind of tool failure occurred.

        VALIDATION, CAPABILITY_DENIED, EGRESS_DENIED, TOOL_NOT_FOUND and
        REFUSED are refusals; REFUSED names a refusal no narrower kind
        names: an authorizer's Deny, the external call budget, the security
        screen on tool input, or a dispatch whose isolation cannot be given.
        SANDBOX_FAILED is a call that ran and failed because the separate
        process it ran in failed for a reason that is not a resource bound;
        its SandboxWorkerError cause names which part. PAUSED is neither: the
        call waits for a person's input, and its ToolCallResult holds the
        pause.
        """

        TIMEOUT = "timeout"
        CONNECTION = "connection"
        VALIDATION = "validation"
        EGRESS_DENIED = "egress_denied"
        CAPABILITY_DENIED = "capability_denied"
        RATE_LIMIT = "rate_limit"
        RESOURCE_EXHAUSTED = "resource_exhausted"
        TOOL_NOT_FOUND = "tool_not_found"
        REFUSED = "refused"
        SANDBOX_FAILED = "sandbox_failed"
        PAUSED = "paused"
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

    @property
    def refused(self) -> bool:
        """Whether a check refused the call, rather than the call running and failing."""
        return self.kind in _REFUSAL_KINDS

    @classmethod
    def classify(cls, exc: Exception, *, tool_name: str) -> "ToolInvocationError":
        """Turn a raw exception into a typed ToolInvocationError with policy fields.

        A DegradedResponse (a model call the tool made failed) keeps its
        retryability and back-off, and its kind where a tool kind has the
        same name (RATE_LIMIT, TIMEOUT, CONNECTION, RESOURCE_EXHAUSTED);
        every other model kind is UNKNOWN with the DegradedResponse's own
        retryability, so a SERVER_ERROR is UNKNOWN and retryable.
        """
        if exact_isinstance(exc, cls):
            if exc.tool_name == tool_name:
                return exc
            return exc.with_tool_name(tool_name)

        if exact_isinstance(exc, EgressPolicyDeniedError):
            return NetworkEgressDeniedError(
                str(exc),
                host=exc.host,
                port=exc.port,
                tool_name=tool_name,
            )

        if exact_isinstance(exc, CapabilityDeniedError):
            return ToolInvocationError(
                str(exc),
                tool_name=tool_name,
                kind=cls.Kind.CAPABILITY_DENIED,
                retryable=False,
            )

        if exact_isinstance(exc, ResourceBoundExceededError):
            return ResourceExhaustedError(
                str(exc),
                bound=exc.bound,
                limit=exc.limit,
                tool_name=tool_name,
                stdout=exc.stdout,
                stderr=exc.stderr,
            )

        if exact_isinstance(exc, SandboxUnavailableError):
            # The dispatch was refused before any child ran. The error's own
            # text tells the developer what to bind or declare; the model
            # reads only what cannot be done, and the error stays the cause.
            return cls(
                f"Tool '{tool_name}' must run in a separate process at the "
                f"{exc.required.value} level, and none can be started for it here.",
                tool_name=tool_name,
                kind=cls.Kind.REFUSED,
                retryable=False,
            )

        if exact_isinstance(exc, SandboxWorkerError):
            # A bounded child that died or could not start may run when the
            # call is sent again; every other worker failure would fail alike.
            text = exception_text(exc)
            return cls(
                f"Running tool '{tool_name}' in a separate process failed: {text}",
                tool_name=tool_name,
                raw_output=text,
                kind=cls.Kind.SANDBOX_FAILED,
                retryable=exc.kind in _RETRYABLE_SANDBOX_KINDS,
            )

        if exact_isinstance(exc, DegradedResponse):
            # A model call inside the tool failed typed: its kind keeps its
            # name where the tool kinds have it, and its retryability and
            # back-off are its own policy, not recomputed from the tool kind.
            text = exception_text(exc)
            return cls(
                f"Tool '{tool_name}' raised: {text}",
                tool_name=tool_name,
                raw_output=text,
                kind=_TOOL_KIND_OF_MODEL_KIND.get(exc.kind, cls.Kind.UNKNOWN),
                retryable=exc.retryable,
                retry_after=exc.retry_after,
            )

        kind = cls.Kind.UNKNOWN
        if exact_isinstance(exc, TimeoutError):
            kind = cls.Kind.TIMEOUT
        elif exact_isinstance(exc, ConnectionError):
            kind = cls.Kind.CONNECTION
        elif exact_isinstance(exc, ValidationError):
            kind = cls.Kind.VALIDATION
        else:
            try:
                import httpx
            except ImportError:
                httpx = None  # type: ignore[assignment,misc]
            if httpx is not None:
                if exact_isinstance(exc, httpx.TimeoutException):
                    kind = cls.Kind.TIMEOUT
                elif exact_isinstance(exc, httpx.HTTPStatusError):
                    # The response object is the tool's; a status that
                    # cannot be read is no status.
                    try:
                        status = int(exc.response.status_code)
                    except Exception:
                        status = None
                    if status == 429:
                        kind = cls.Kind.RATE_LIMIT
                    elif status == 503:
                        # 503 is retryable capacity pressure, like 429.
                        kind = cls.Kind.RATE_LIMIT
                elif exact_isinstance(exc, httpx.TransportError):
                    kind = cls.Kind.CONNECTION

        retryable = kind in cls._RETRYABLE_KINDS
        retry_after: Optional[float] = None
        if kind in (cls.Kind.TIMEOUT, cls.Kind.CONNECTION, cls.Kind.RATE_LIMIT):
            retry_after = DegradedResponse._retry_after_of(exc)
        text = exception_text(exc)
        return cls(
            f"Tool '{tool_name}' raised: {text}",
            tool_name=tool_name,
            raw_output=text,
            kind=kind,
            retryable=retryable,
            retry_after=retry_after,
        )

    @classmethod
    def wrap(cls, tool_name: str, exc: Exception) -> "ToolInvocationError":
        """Wrap an untyped exception into this type; every dispatch boundary uses this one path.

        A ToolInvocationError from a different tool is re-labeled with the
        outer boundary's tool_name.
        """
        if exact_isinstance(exc, cls):
            if exc.tool_name == tool_name:
                return exc
            return exc.with_tool_name(tool_name)
        return cls.classify(exc, tool_name=tool_name)

    def with_tool_name(self, tool_name: str) -> "ToolInvocationError":
        """Return a copy labeled for a different dispatch boundary tool name, its message kept."""
        if self.tool_name == tool_name:
            return self
        return ToolInvocationError(
            str(self),
            tool_name=tool_name,
            raw_output=self.raw_output,
            kind=self.kind,
            retryable=self.retryable,
            retry_after=self.retry_after,
        )

    def failure_text(self) -> str:
        """Render this failure as the observation string the model sees.

        Single owner of the tool-failure observation format: the executor's
        per-call paths, the batch default, and the agent loop all call this,
        so the text stored in the session log and carried on ToolCallPostEvent
        is identical no matter which boundary caught the failure. A refusal
        (refused) reads "The call to tool 'x' was refused: " and its reason,
        then that it has no result and the same call will be refused again, so
        a model reading it changes the call or its plan instead of resending
        it. A failure names the tool and the failure, then says the call did
        not work and there is no result from it, so a model reading it neither
        reports a result nor treats the call as done. The closing sentence
        follows the message after a space when the message ends with '.', '!'
        or '?' (trailing whitespace aside). A one-line message that does not
        gets a period first, so the sentence starts a sentence of its own. A
        message of several lines whose last line does not, such as one that
        ends with a shown line of a file, gets no period, and the sentence
        starts on a line of its own, so nothing is added to the text the
        message shows. A refusal with no message reads "was refused." A
        paused call (PAUSED) reads "The call to tool 'x' is waiting for a
        person's input: " and the message, then that it has no result until
        the person answers. Subclasses extend the text with their own guidance
        after that line (see ToolInputValidationError).

        The detail can quote text from whatever the tool talked to (an MCP
        server's error message, an HTTP error body), so when
        text_hygiene.collapse_untrusted is on the message is collapsed to one
        visible line here first, and so takes the one-line rule.
        Length is bounded by the executor, not here.
        """
        detail = collapse_untrusted_text(str(self), None).rstrip()
        gap = " "
        if detail and not detail.endswith((".", "!", "?")):
            if "\n" in detail:
                gap = "\n"
            else:
                detail += "."
        if self.kind is self.Kind.PAUSED:
            head = (
                f"The call to tool '{self.tool_name}' is waiting for a person's "
                f"input: {detail}{gap}"
                if detail
                else f"The call to tool '{self.tool_name}' is waiting for a "
                "person's input. "
            )
            return collapse_untrusted_text(
                f"{head}It has no result until the person answers.", None
            )
        if not self.refused:
            return collapse_untrusted_text(
                f"Error in tool '{self.tool_name}': {detail}{gap}The call did not "
                "work, and there is no result from it.",
                None,
            )
        head = (
            f"The call to tool '{self.tool_name}' was refused: {detail}{gap}"
            if detail
            else f"The call to tool '{self.tool_name}' was refused. "
        )
        return collapse_untrusted_text(
            f"{head}It has no result, and the same call will be refused again.",
            None,
        )


# The kinds a check gives a call it refused; every other kind is a call that
# ran and failed.
_REFUSAL_KINDS = frozenset(
    {
        ToolInvocationError.Kind.VALIDATION,
        ToolInvocationError.Kind.CAPABILITY_DENIED,
        ToolInvocationError.Kind.EGRESS_DENIED,
        ToolInvocationError.Kind.TOOL_NOT_FOUND,
        ToolInvocationError.Kind.REFUSED,
    }
)


# The model failure kinds a tool kind names; ToolInvocationError.classify
# gives every other DegradedResponse kind UNKNOWN.
_TOOL_KIND_OF_MODEL_KIND: Mapping[DegradedResponse.Kind, ToolInvocationError.Kind] = {
    DegradedResponse.Kind.RATE_LIMIT: ToolInvocationError.Kind.RATE_LIMIT,
    DegradedResponse.Kind.TIMEOUT: ToolInvocationError.Kind.TIMEOUT,
    DegradedResponse.Kind.CONNECTION: ToolInvocationError.Kind.CONNECTION,
    DegradedResponse.Kind.RESOURCE_EXHAUSTED: (
        ToolInvocationError.Kind.RESOURCE_EXHAUSTED
    ),
}


class InputRequired(FairlibError):
    """Raised by a tool's acall to ask a person for input before the call can finish.

    The executor settles the call as paused, a ToolCallResult whose pause
    holds the requests, and calls the tool again once every request is
    answered, with the answers in context.responses and state in
    context.state. It holds what the tool gave, unchecked: the executor
    checks it, so a raise with no request, a request id the run already
    knows, or a state that is not JSON settles as a typed failed call.

    Attributes:
        requests: One InputRequest per question the tool asks.
        state: JSON the tool wants back on the re-call, or None.
    """

    def __init__(
        self, requests: Sequence["InputRequest"], state: "JsonValue" = None
    ) -> None:
        super().__init__("A tool asked for a person's input.")
        self.requests = requests
        self.state = state


class EgressPolicyDeniedError(FairlibError):
    """Raised when the security manager rejects a host/port before a tool name is known.

    The dispatch boundary wraps it into NetworkEgressDeniedError with the tool's name.
    """

    def __init__(self, message: str, *, host: str, port: int) -> None:
        super().__init__(message)
        self.host = host
        self.port = port


class ResourceBoundExceededError(FairlibError):
    """Raised by a security manager when a bounded run reaches one of its resource bounds.

    This is the manager-side error: it is raised before any tool name is
    known. The dispatch boundary wraps it into the tool-side
    ResourceExhaustedError with the tool's name.

    Attributes:
        bound: Which bound stopped the run (a Bound member).
        limit: The configured value of that bound: seconds for the CPU and
            wall-clock bounds, bytes for the memory, output and file size
            bounds.
        stdout: What the run wrote to its standard output before the bound
            stopped it, or None when it was not captured. A named run, a
            code tool's or a tool's run in fairlib's child, has one output
            stream: its stdout is empty and what it printed is in stderr.
        stderr: The same for its standard error.

    The partial output is never part of the message. Each stream is cut
    to as many characters as output_bytes when that is set (the run's
    limits.compute.output_bytes; the cap counts characters of the decoded
    text, so multi-byte characters can hold more bytes than it), and
    otherwise to the 16384-character ceiling exception_text uses, so an
    error never carries an unbounded copy of a child's output; the cut is
    marked with an ellipsis.

    Args:
        message: The error text.
        bound: The Bound member that stopped the run.
        limit: The configured value of that bound.
        stdout: The partial standard output, or None when not captured.
        stderr: The partial standard error, or None when not captured.
        output_bytes: The run's limits.compute.output_bytes, applied as a
            count of characters; 0 (the default) cuts each stream at the
            16384-character ceiling.
    """

    def __init__(
        self,
        message: str,
        *,
        bound: "Bound",
        limit: float,
        stdout: Optional[str] = None,
        stderr: Optional[str] = None,
        output_bytes: int = 0,
    ) -> None:
        super().__init__(message)
        self.bound = _checked_bound(bound)
        self.limit = limit
        cap = output_bytes if exact_isinstance(output_bytes, int) else 0
        self.stdout: Optional[str] = _partial_output(
            stdout, cap or _EXCEPTION_TEXT_CHARS
        )
        self.stderr: Optional[str] = _partial_output(
            stderr, cap or _EXCEPTION_TEXT_CHARS
        )


def _partial_output(value: object, cap: Optional[int]) -> Optional[str]:
    """A stream's partial output as an exact str cut to cap, None when not captured."""
    if value is None:
        return None
    return bounded(object_text(value), cap)


def _checked_bound(bound: object) -> "Bound":
    """Return bound when it is a Bound member; refuse anything else at construction.

    The import is local because core.sandbox imports this module.
    """
    from fairlib.core.sandbox import Bound

    if type(bound) is not Bound:
        raise ConfigurationError(
            f"bound must be a Bound member, not a {type_name(bound)}."
        )
    return bound


class SandboxWorkerError(FairlibError):
    """Raised when a bounded child fails for a reason that is not a resource bound.

    The child could not be spawned, its entry point could not be imported
    or is not registered, its reply is missing, malformed or oversized, or
    it died without replying. kind says which, so a caller routes recovery
    by the member rather than by the text.

    Attributes:
        kind: What failed (a SandboxWorkerError.Kind member; UNKNOWN when
            the raiser named none). A failure of kind DIED or START may
            succeed when the same call is sent again, so
            ToolInvocationError.classify marks it retryable; REQUEST,
            ENTRY_POINT, BAD_REPLY, CHILD_STATUS, INTERNAL, CANCELLED and
            UNKNOWN are not.
    """

    class Kind(Enum):
        """Which part of a bounded run failed.

        REQUEST: the request cannot be sent (arguments that are not plain
        JSON data or over the request cap, a malformed tool or bag) or the
        child reported it bad. ENTRY_POINT: the entry point is malformed,
        cannot be found or imported, or is not registered. START: the child
        could not be started or reached (a pipe, its work directory or
        files, the spawn, the I/O with it). INTERNAL: fairlib's runner or
        the child's worker failed in itself. CANCELLED: the caller
        cancelled the run. DIED: the child died, or was stopped, without a
        usable result. BAD_REPLY: the child's reply broke the protocol and
        was refused. CHILD_STATUS: the child reported a failure status of
        its own. UNKNOWN: no kind was named.
        """

        REQUEST = "request"
        ENTRY_POINT = "entry_point"
        START = "start"
        INTERNAL = "internal"
        CANCELLED = "cancelled"
        DIED = "died"
        BAD_REPLY = "bad_reply"
        CHILD_STATUS = "child_status"
        UNKNOWN = "unknown"

    def __init__(
        self, message: str, *, kind: "SandboxWorkerError.Kind" = Kind.UNKNOWN
    ) -> None:
        super().__init__(message)
        if type(kind) is not SandboxWorkerError.Kind:
            raise ConfigurationError(
                "kind must be a SandboxWorkerError.Kind member, not a "
                f"{type_name(kind)}."
            )
        self.kind = kind


_RETRYABLE_SANDBOX_KINDS = frozenset(
    {SandboxWorkerError.Kind.DIED, SandboxWorkerError.Kind.START}
)


class GrantKind(Enum):
    """Closed taxonomy for capability-bag denial axes.

    DeniedGrant.grant_kind is the member; CapabilityDeniedError.grant_kind
    and CapabilityDeniedEvent.grant_kind carry its value (compare with
    GrantKind.PATH.value).
    """

    TOOL = "tool"
    PATH = "path"
    HOST = "host"
    MODEL = "model"


class BudgetExceededError(FairlibError):
    """Raised when a spend or EXTERNAL tool-call ceiling would be crossed.

    Attributes:
        scope: Which ceiling failed (BudgetScope member).
        limit: The configured ceiling: USD (a float) for SESSION and DAY, a
            call count (an int) for EXTERNAL_TOOL.
        observed: Spend or call count already recorded, in the same unit.
        estimate: Estimated additional cost of the refused call, or
            None when the refusal is a hard count (EXTERNAL tools).
    """

    def __init__(
        self,
        message: str,
        *,
        scope: "BudgetScope",
        limit: Union[int, float],
        observed: Union[int, float],
        estimate: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.scope = scope
        self.limit = limit
        self.observed = observed
        self.estimate = estimate


class LeaseLostError(FairlibError):
    """Raised when a worker no longer holds the live claim generation.

    Catch this to stop side effects after reclaim, stale renew, or a
    fencing check fails.

    Attributes:
        job_id: The job whose lease is no longer held by this worker.
    """

    def __init__(self, message: str, *, job_id: str) -> None:
        super().__init__(message)
        self.job_id = job_id


class DuplicateJobError(FairlibError):
    """Raised when a job store's add, or WorkQueue.enqueue, names a job_id the store holds."""

    def __init__(self, message: str, *, job_id: str) -> None:
        super().__init__(message)
        self.job_id = job_id


class WorkQueueBusyError(FairlibError):
    """Raised when FileJobStore cannot take its flock within the wait bound."""


class JobConflict(FairlibError):
    """Raised by a job store's swap when it holds no record of the job at the revision named.

    Nothing was written. Another writer swapped first, or the store holds no
    such job; the caller reads the record again and decides.

    Attributes:
        job_id: The job the swap named.
        revision: The revision the swap expected the held record to be at.
    """

    def __init__(self, job_id: str, revision: int) -> None:
        super().__init__(
            f"Job {job_id!r} is not held at revision {revision}; nothing was written."
        )
        self.job_id = job_id
        self.revision = revision


class PositionConflict(FairlibError):
    """Raised by a session store's append when the session is not at the position expected.

    Nothing was written. A second writer appended first, or the caller's view
    of the session is stale; the caller reads the session again and decides.

    Attributes:
        session_id: The session the append named.
        expected: The next position the caller expected.
        actual: The session's next position, as the store holds it.
    """

    def __init__(self, session_id: str, expected: int, actual: int) -> None:
        super().__init__(
            f"Session {session_id!r} is at position {actual}, not {expected}; "
            "nothing was written."
        )
        self.session_id = session_id
        self.expected = expected
        self.actual = actual


class CapabilityDeniedError(FairlibError):
    """Raised when a capability bag denies a tool, path, host, or model.

    The executor wraps this into ToolInvocationError(kind=CAPABILITY_DENIED)
    once the dispatching tool name is known. A model's capability guard
    publishes its denial as a CapabilityDeniedEvent on every bus bound to
    the model before it raises, and records those buses on the error, so a
    dispatcher that catches it publishes only on a bus the model did not.

    Attributes:
        grant_kind: The denied axis as a GrantKind value string ("tool",
            "path", "host" or "model"); a GrantKind passed in is stored as
            its value, so compare with GrantKind.PATH.value.
        resource: The denied tool name, path, host:port or model.
    """

    def __init__(
        self,
        message: str,
        *,
        grant_kind: Union[str, GrantKind],
        resource: str,
    ) -> None:
        super().__init__(message)
        self.grant_kind = (
            grant_kind.value if isinstance(grant_kind, GrantKind) else grant_kind
        )
        self.resource = resource
        # Identities of the buses this denial was already published on;
        # never part of the message.
        self._published_bus_ids: frozenset[int] = frozenset()

    def record_published(self, buses: Iterable[object]) -> None:
        """Record buses this denial was published on."""
        self._published_bus_ids = self.__dict__.get(
            "_published_bus_ids", frozenset()
        ) | frozenset(id(bus) for bus in buses)

    def published_on(self, bus: object) -> bool:
        """Whether this denial was already published on bus.

        A subclass that never ran this class's constructor has published
        nowhere.
        """
        return id(bus) in self.__dict__.get("_published_bus_ids", frozenset())


class NetworkEgressDeniedError(ToolInvocationError):
    """Raised when the security manager rejects a tool's declared network egress before dispatch.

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
        """Delegate to the base classifier; egress denials are constructed at the security check."""
        return ToolInvocationError.classify(exc, tool_name=tool_name)

    @classmethod
    def wrap(cls, tool_name: str, exc: Exception) -> ToolInvocationError:
        return ToolInvocationError.wrap(tool_name, exc)


class ResourceExhaustedError(ToolInvocationError):
    """Raised at a tool boundary when the tool's bounded run reached a resource bound.

    This is the tool-side error: the dispatch boundary builds it from the
    manager-side ResourceBoundExceededError once the tool's name is known.
    It is never retryable, a wall-clock overrun included: the same call
    under the same bounds reaches the same bound again, where a TIMEOUT
    means a wait that may succeed later.

    Attributes:
        bound: Which bound stopped the run (a Bound member).
        stdout: What the run wrote to its standard output before the bound
            stopped it, carried from the ResourceBoundExceededError the
            boundary classified (already bounded there), or None when it
            was not captured. Never part of the message. For a tool run in
            fairlib's child it is empty and what the run printed is in
            stderr.
        stderr: The same for its standard error.

    Args:
        message: The error text.
        bound: The Bound member that stopped the run.
        limit: The configured value of that bound.
        tool_name: The tool whose run was stopped.
        stdout: The partial standard output, already bounded by the
            manager-side error, or None when not captured.
        stderr: The same for the standard error.
    """

    def __init__(
        self,
        message: str,
        *,
        bound: "Bound",
        limit: float = 0.0,
        tool_name: str = "",
        stdout: Optional[str] = None,
        stderr: Optional[str] = None,
    ) -> None:
        super().__init__(
            message,
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.RESOURCE_EXHAUSTED,
            retryable=False,
        )
        self.bound = _checked_bound(bound)
        self.limit = limit
        self.stdout: Optional[str] = _partial_output(stdout, None)
        self.stderr: Optional[str] = _partial_output(stderr, None)

    def with_tool_name(self, tool_name: str) -> "ResourceExhaustedError":
        if self.tool_name == tool_name:
            return self
        return ResourceExhaustedError(
            str(self),
            bound=self.bound,
            limit=self.limit,
            tool_name=tool_name,
            stdout=self.stdout,
            stderr=self.stderr,
        )

    def failure_text(self) -> str:
        """The base failure text, the partial output, and the bound that stopped the run.

        The model reads what the run wrote before it stopped, which bound it
        was, and that resending the same call reaches it again, so its next
        step can be a different one.
        """
        text = super().failure_text()
        for name, output in (("stdout", self.stdout), ("stderr", self.stderr)):
            if output:
                shown = collapse_untrusted_text(output, None)
                text += f"\nPartial {name} before the bound:\n{shown}"
        text += (
            f"\nThe run was stopped at its '{self.bound.value}' resource bound. "
            "The same call will reach that bound again; change the input or "
            "take a different approach."
        )
        return text

    @classmethod
    def classify(cls, exc: Exception, *, tool_name: str) -> ToolInvocationError:
        """Delegate to the base classifier; the base maps a manager-side bound error to this type."""
        return ToolInvocationError.classify(exc, tool_name=tool_name)

    @classmethod
    def wrap(cls, tool_name: str, exc: Exception) -> ToolInvocationError:
        return ToolInvocationError.wrap(tool_name, exc)


class ToolInputValidationError(ToolInvocationError):
    """Raised when tool_input fails validation against the tool's input schema before dispatch.

    The executor raises it before the tool runs. A tool whose schema is an
    open bag (extra="allow", such as an MCP tool whose server schema could
    not be synthesized) decides on the keys it takes itself, and may raise
    it from acall for a key it refuses.

    Attributes:
        schema_hint: Rendered description of the expected input fields, echoed
            back to the model as a correction; None when no schema was available.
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

    def failure_text(self) -> str:
        """The base failure text plus the tool's expected input shape.

        A validation rejection means the model's tool_input did not fit the
        schema and the tool never ran - the fix is in the model's next
        message, so the hint travels with the observation everywhere it is
        stored or emitted.

        The hint keeps its newlines (it is a field listing). Its length is
        bounded by limits.observation.max_schema_hint_chars when set.
        """
        text = super().failure_text()
        if self.schema_hint:
            hint = bounded(
                self.schema_hint,
                limit("limits", "observation", "max_schema_hint_chars"),
            )
            text += f"\nExpected input for '{self.tool_name}':\n{hint}"
        return text

    @classmethod
    def classify(cls, exc: Exception, *, tool_name: str) -> ToolInvocationError:
        """Delegate to the base classifier; validation errors are constructed at dispatch."""
        return ToolInvocationError.classify(exc, tool_name=tool_name)

    @classmethod
    def wrap(cls, tool_name: str, exc: Exception) -> ToolInvocationError:
        return ToolInvocationError.wrap(tool_name, exc)


class InvalidAgentInputError(FairlibError):
    """Raised when an agent entry point or a session log receives malformed input, such as a Message whose role is not user."""


class PauseRefused(InvalidAgentInputError):
    """Raised when answers to a paused run are refused, with nothing written.

    An answer to no request, one that conflicts with an answer given, two
    rewrites of one call that differ, a rewrite that does not validate against
    its tool's schema, or answers to a log with nothing unfinished. The caller
    reads session_log.pending and answers again.
    """


class MaxStepsExceeded(FairlibError):
    """Raised when the agent loop reaches max_steps without a FinalAnswer.

    Attributes:
        max_steps: The configured limit that was reached.
        partial_history: The messages accumulated up to that point.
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


class LoopGuardStoppedError(FairlibError):
    """Raised when SimpleAgent's loop guard trips and agent.loop_guard.stop_on_trip is on.

    The guard trips on a call the model asked for whose tool, input and
    result equal an earlier call of the run, once that call has been made
    threshold times, a refused call counting the same as one that ran. Its
    LoopGuardTrippedEvent fires first; the run then stops at that first trip
    with this error, after the turn that made the repeated call
    is committed with no note. It is not a MaxStepsExceeded: the run ended
    early by policy, not at its step ceiling.

    Attributes:
        threshold: The configured trip threshold, which is also the times
            the repeated call had been made, since the run stops at the
            first trip.
        step: The agent step at which the guard tripped.
        partial_history: The messages accumulated up to that point.
    """

    def __init__(
        self,
        *,
        threshold: int,
        step: int,
        partial_history: Optional[List] = None,
    ) -> None:
        super().__init__(
            f"Agent stopped at step {step}: the repeated-call loop guard "
            f"tripped because a call was made {threshold} times with the same "
            "tool, input and result, and agent.loop_guard.stop_on_trip is on."
        )
        self.threshold = threshold
        self.step = step
        self.partial_history = partial_history


class ValidatorRejectedError(FairlibError):
    """Raised when SimpleAgent.arun(validator=) exhausts max_retries with every attempt rejected.

    Attributes:
        last_response: The response rejected on the final attempt. It is the
            content the validator gated against, so treat it as sensitive.
            The error's message carries last_feedback, never last_response.
        last_feedback: The validator's feedback on the final attempt.
        attempt_count: Total attempts made, equal to max_retries + 1.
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

    The exception the validator raised is its cause. The retry loop aborts
    because a raising validator is a consumer bug, not a signal to retry.

    Attributes:
        attempt: The attempt the validator raised on; 1 is the original validation.
    """

    def __init__(self, message: str, *, attempt: int) -> None:
        super().__init__(message)
        self.attempt = attempt


class ActionVerificationError(FairlibError):
    """Raised when the consumer-supplied action verifier itself raises.

    The exception the verifier raised is its cause, and the run aborts.

    Attributes:
        step: Agent loop step when the verifier raised.
        tool_name: Tool whose observation was being verified.
    """

    def __init__(self, message: str, *, step: int, tool_name: str) -> None:
        super().__init__(message)
        self.step = step
        self.tool_name = tool_name


class LifecycleHookError(FairlibError):
    """Raised when a lifecycle hook fails.

    A hook fails when it raises anything but a FairlibError, or answers what its
    point does not allow. A raised exception is its cause.

    It ends the run; a FairlibError the hook raises ends it too, as raised. A
    post-tool hook's fault ends it before the step commits, so the session log
    holds no record of the step's calls, which took effect.

    Attributes:
        step: Agent loop step when the hook raised.
        hook_point: Which lifecycle transition was being intercepted.
    """

    def __init__(self, message: str, *, step: int, hook_point: str) -> None:
        super().__init__(message)
        self.step = step
        self.hook_point = hook_point


class ContextProviderError(FairlibError):
    """Raised when a context provider raises anything but a FairlibError.

    The exception the provider raised is its cause, and the run aborts.

    Attributes:
        provider_id: The id of the provider that raised.
    """

    def __init__(self, message: str, *, provider_id: str) -> None:
        super().__init__(message)
        self.provider_id = provider_id


class EventBusError(FairlibError):
    """Raised on misuse of the event types or the bus.

    Subscribe raises it for a non-event type or FairlibEvent itself, emit for a
    non-event value, and a class subclassing an event other than FairlibEvent
    raises it where it is defined.
    """


class ConfigurationError(FairlibError):
    """Raised when configuration or the required environment is missing or malformed.

    A setup problem the caller must fix before a call can succeed, as
    opposed to AdapterError, which is a runtime provider failure.
    """


class PromptConfigurationUnsupportedError(ConfigurationError):
    """Raised by a planner that has no prompt configuration to capture or apply.

    AbstractPlanner's capture_prompt_configuration and
    apply_prompt_configuration refuse with it by default, so a caller can
    tell a planner without prompt configuration from one whose
    configuration is broken (any other ConfigurationError).
    """


class DayLedgerBusyError(FairlibError):
    """A cost ledger is temporarily unavailable and nothing took effect.

    The message says why. CostBudget refuses a reserve with it, and on a settle
    or release keeps the spend and writes it with its next ledger call.
    """


class CapabilityAttenuationError(ConfigurationError):
    """Raised when a capability bag would widen the bag it must lie inside.

    A child bag that widens its parent's grants (a worker delegation, a team
    built under a manager's bag), and a security manager bound
    (set_security_manager, security_manager_scope, or a run or dispatch
    under its executor's manager) that carries no bag, or a wider one, under
    a bound manager that carries a bag. parent is the bag that is the
    ceiling, requested the bag that exceeds it (None for no bag). A call
    refused so settles in a batch as a failed result read through
    ToolCallResult.security_refusal.
    """

    def __init__(
        self,
        message: str,
        *,
        parent: Any = None,
        requested: Any = None,
    ) -> None:
        super().__init__(message)
        self.parent = parent
        self.requested = requested


class AuthorizationDeniedError(FairlibError):
    """Raised when an authorizer denies a tool call with Deny(reason, ends_run=True).

    The executor marks it as a security refusal and settles the call with it
    as its error's cause (ToolCallResult.security_refusal), so the run
    ends with it, the model never reads it, and a worker's refusal ends the
    run that delegated to the worker.

    Attributes:
        reason: The Deny's reason.
        authorizer: The name of the authorizer that denied.
        tool_name: The tool the denied call named.
    """

    def __init__(self, reason: str, *, authorizer: str, tool_name: str) -> None:
        super().__init__(
            f"Authorizer '{authorizer}' denied a call of tool '{tool_name}' "
            f"and ended the run: {reason}"
        )
        self.reason = reason
        self.authorizer = authorizer
        self.tool_name = tool_name


class SandboxUnavailableError(ConfigurationError):
    """Raised when a bounded run is asked for a guarantee that cannot be given here.

    The platform cannot enforce bounded runs, the required isolation level is
    not one the manager's workspace reaches, an isolated child could not confine itself before its
    entry point was imported, a child at any level could not mark its
    inherited descriptors close-on-exec before its entry point was imported,
    a task bound has no user systemd session to hold it, or a run's result
    reports a level weaker than the one required. The run is refused; it
    never degrades to a weaker guarantee or to an unbounded call.

    Attributes:
        required: The IsolationLevel the caller asked for.
        available: The IsolationLevel members this refusal found reachable,
            as a frozenset; empty when none is. It can be narrower than the
            manager's available_levels(): an isolated child that could not
            confine itself leaves out ISOLATED, while a child that could not
            mark its descriptors close-on-exec and a task bound with no
            scope to hold it reach no level. Levels are unordered, so this
            is a set and not a single highest level.
    """

    def __init__(
        self,
        message: str,
        *,
        required: "IsolationLevel",
        available: Iterable["IsolationLevel"] = (),
    ) -> None:
        super().__init__(message)
        self.required = required
        self.available: "frozenset[IsolationLevel]" = frozenset(available)


class DocumentProcessingError(FairlibError):
    """Raised when a document cannot be read, parsed, or extracted."""


class CitationVerificationError(FairlibError):
    """Raised when the citation verifier or source lookup itself breaks its contract.

    Distinct from the could_not_check citation status, which is a normal
    per-citation outcome.
    """


class ToolLookupError(FairlibError):
    """Base for a tool-registry lookup that could not be satisfied.

    Distinct from ToolInvocationError, which signals a tool that was found
    and dispatched but failed while running.
    """


class ToolNotFoundError(ToolLookupError):
    """Raised by registry get and get_by_name when no registered tool matches; try_get returns None instead."""


class AmbiguousToolError(ToolLookupError):
    """Raised when a lookup by type matches more than one registered tool; look up by name instead."""


class ToolGroupNotFoundError(ToolLookupError):
    """Raised when no tool group is registered under the requested name."""
