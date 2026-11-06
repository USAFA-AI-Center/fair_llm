# <NOT_REVIEWED>
"""Per-call accounting for model calls.

ModelInvocation is what ChatModel wraps around one call, an ainvoke or a
stream: it times the call, digests the request, and emits exactly one
ModelInvocationEvent on exit when given an emit target, which a call on a model
with a bound bus is.
With no target it costs nothing beyond a clock read and resolves nothing, so a
model used outside an agent never pays for observability it did not ask for. The
run's CostBudget reserves against the exact transported messages on enter and
settles via consume_reservation on exit. A failure or a cancellation releases,
unless the failure carries a billed reply's usage, which settles. Once a chunk has
reached a stream's caller the stream settles however it ends: the usage its failure
carries, else the last usage its chunks carried, else its reservation, since the
provider has billed what it sent. The bus event is telemetry after settle.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import (
    TYPE_CHECKING,
    Callable,
    List,
    Optional,
    Sequence,
    Tuple,
)

from fairlib.core.budget import CostBudget, require_cost_budget
from fairlib.core.errors import ConfigurationError, DegradedResponse, FairlibError
from fairlib.core.events import (
    FairlibEvent,
    ModelInvocationEvent,
    ModelInvocationOutcome,
)
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Usage
from fairlib.core.types import ModelDescription

if TYPE_CHECKING:
    from fairlib.core.chat_model import ChatModel

__all__ = [
    "DIGEST_UNAVAILABLE",
    "ModelIdentity",
    "ModelInvocation",
    "failure_usage",
    "reply_usage",
    "request_digest",
    "resolve_model_identity",
    "response_schema_digest",
    "stream_charge",
]

logger = get_logger(__name__)

_DIGEST_BYTES = 16

DIGEST_UNAVAILABLE = "unavailable"
"""The request_digest of a request that cannot be serialized or was never built."""


def request_digest(messages: Sequence[Message]) -> str:
    """Return a stable hex digest of the request messages, never their text.

    Two requests with the same roles, content blocks, metadata, importance,
    usage, and provenance share a digest, so a subscriber can correlate
    repeated calls; the digest cannot be reversed into the request. The
    digest is accounting, so it never fails the call it describes: a request
    that cannot be serialized (a metadata value that cannot be rendered, or
    one that refers to itself) digests to DIGEST_UNAVAILABLE.
    """
    try:
        payload = json.dumps(
            [message.to_dict() for message in messages],
            sort_keys=True,
            ensure_ascii=True,
            default=repr,
        )
        return hashlib.blake2b(
            exact_str(payload).encode("utf-8"), digest_size=_DIGEST_BYTES
        ).hexdigest()
    except Exception:  # noqa: BLE001 - message metadata is caller data
        return DIGEST_UNAVAILABLE


def response_schema_digest(schema: object) -> str:
    """Return a stable hex digest of a response_schema, never the schema.

    The schema is written as canonical JSON (sorted keys, no spaces), so two
    equal schemas share a digest whatever their key order. Like
    request_digest it never fails the call it describes: a schema that
    cannot be written digests to DIGEST_UNAVAILABLE.
    """
    try:
        payload = json.dumps(
            schema,
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.blake2b(
            exact_str(payload).encode("utf-8"), digest_size=_DIGEST_BYTES
        ).hexdigest()
    except Exception:  # noqa: BLE001 - the schema is caller data
        return DIGEST_UNAVAILABLE


ModelIdentity = Tuple[str, str]
"""(model_name, provider), resolved once from describe_config when a bus is bound."""


def resolve_model_identity(describe: Callable[[], ModelDescription]) -> ModelIdentity:
    """Resolve (model_name, provider) from an adapter's describe_config.

    The one place the model identity is resolved: the accounting identity
    a model takes when its event bus is bound, a stream's start event and
    the constrained-decoding decline event all come through here, so every
    consumer validates a description the same way.

    Raises:
        ConfigurationError: When describe_config raises something that is
            not a fairlib error or returns anything but a ModelDescription
            whose fields are non-empty strings; an adapter that cannot describe itself
            has a defect of its own, surfaced where the bus is bound or the
            event is built rather than in the middle of a model call.
    """
    try:
        described = describe()
        if not exact_isinstance(described, ModelDescription):
            raise ConfigurationError(
                "describe_config() must return a ModelDescription; got "
                f"{type_name(described)}."
            )
        # The field reads are inside the boundary too: a description whose
        # attribute access raises is the same defect as one that cannot
        # be produced.
        model_name = described.model_name
        provider = described.provider
    except FairlibError:
        raise
    except Exception as exc:  # noqa: BLE001 - adapter code is untrusted
        raise ConfigurationError(
            f"describe_config() failed: {exception_type_name(exc)}: "
            f"{exception_text(exc)}"
        ) from exc
    # Emptiness is read from the base str, never through a subclass's own
    # __len__ or __bool__, so the description is not trusted to describe itself.
    name_text = exact_str(model_name) if exact_isinstance(model_name, str) else ""
    provider_text = exact_str(provider) if exact_isinstance(provider, str) else ""
    if not name_text:
        raise ConfigurationError(
            "describe_config() must report a non-empty str model_name."
        )
    if not provider_text:
        raise ConfigurationError(
            "describe_config() must report a non-empty str provider."
        )
    return name_text, provider_text


def reply_usage(reply: object) -> Optional[Usage]:
    """Read the usage record off an adapter reply or stream chunk, once, totally.

    The one reader of usage on adapter data: the accounting event, the
    stream consumer and the planner's stored turn all come through here.
    """
    if not exact_isinstance(reply, Message):
        return None
    usage = reply.usage
    return usage if exact_isinstance(usage, Usage) else None


def failure_usage(exc: object) -> Optional[Usage]:
    """Read what a call's failure is charged, once, totally.

    A DegradedResponse whose usage is set stands for what the provider billed:
    a reply the adapter refused (a strict-mode refusal, a reply with no text), or
    the running total of a call that then failed, or, with no token count, a stream
    charged its reservation. ModelInvocation charges it as it charges a completed
    reply. Any other failure, and a usage that is not a Usage, is None: it states no
    charge. The read never fails the error path it sits on.
    """
    if exact_isinstance(exc, DegradedResponse):
        try:
            usage = exc.usage
        except Exception:  # noqa: BLE001 - the failure may be a plugin's subclass
            return None
        return usage if exact_isinstance(usage, Usage) else None
    return None


def stream_charge(usage: Optional[Usage], *, budgeted: bool) -> Optional[Usage]:
    """What a stream that ended after a first chunk is charged.

    The last usage the stream delivered; with none, a usage with no token
    count when a budget is in force, which stands for the reserve floor (a
    charge of 0 where the budget's hold was 0), or None when none is.
    """
    if usage is None and budgeted:
        return Usage()
    return usage


def _carry_usage(failure: object, usage: Optional[Usage]) -> None:
    """Write usage onto a DegradedResponse that states no charge of its own.

    The write failure_usage reads. Like that read it never fails the error path it
    sits on: a plugin's subclass that refuses it is still the failure that reaches
    the caller, and what the call is charged does not depend on the write.
    """
    if exact_isinstance(failure, DegradedResponse) and failure_usage(failure) is None:
        try:
            failure.usage = usage
        except Exception as exc:  # noqa: BLE001 - the failure may be a plugin's subclass
            logger.warning(
                "%s refused the usage it is charged: %s",
                type_name(failure),
                exception_text(exc),
            )


class ModelInvocation:
    """Async context manager timing one model call and emitting its accounting event.

    The caller passes the reply through completed() so its usage record rides on
    the event, and a stream passes each chunk through delivering(). An exception
    leaving the block is recorded as a FAILED outcome with its type name and
    re-raised; a stream a chunk reached records what it was charged.

    Accounting never fails or masks the call it describes, by
    construction: every read of caller or adapter data (the request
    messages, the reply) happens at entry or in completed(), through a
    total helper that yields a sentinel or None on any failure, and
    __aexit__ reads only values already materialized as base
    types, then publishes the event in a finally with one guarded emit. With
    no emit target the block costs one clock read. measured is the request's
    digest and message count when the caller already took them, and the block
    then does not walk the messages for either.
    started is the clock reading the call began at, when it began before the block
    opened, so the event's duration covers the time before it.

    Construction refuses a non-None budget outside the CostBudget hierarchy
    with ConfigurationError, before any reservation or provider call.
    """

    def __init__(
        self,
        emit: Optional[Callable[[FairlibEvent], None]],
        *,
        identity: Optional[ModelIdentity],
        messages: List[Message],
        budget: Optional["CostBudget"] = None,
        llm: Optional["ChatModel"] = None,
        measured: Optional[Tuple[str, int]] = None,
        started: Optional[float] = None,
    ) -> None:
        budget = require_cost_budget(budget)
        if emit is not None and identity is None:
            # Loud at construction, before any transport call: a caller built
            # the block by hand with an emit target and no resolved identity.
            raise ConfigurationError(
                "an emit target is set but the model identity was never "
                "resolved; bind the model to a bus with bind_event_bus, which "
                "resolves it."
            )
        self._emit = emit
        self._identity = identity
        self._messages = messages
        self._measured = measured
        self._budget = budget
        self._llm = llm
        self._reserved_usd = 0.0
        self._started = started
        self._start = 0.0
        self._digest = DIGEST_UNAVAILABLE
        self._message_count = 0
        self._usage: Optional[Usage] = None
        self._delivering = False

    def _begin(self) -> None:
        self._start = time.monotonic() if self._started is None else self._started
        if self._emit is not None:
            self._digest, self._message_count = (
                self._measured
                if self._measured is not None
                else _materialize_request(self._messages)
            )

    def completed(self, reply: Message) -> Message:
        """Record the reply the adapter is about to return; returns it unchanged."""
        self._usage = reply_usage(reply)
        return reply

    def delivering(self, chunk: Message) -> None:
        """Record the chunk a stream is about to yield, and any usage it carries.

        From here the stream charges rather than releases, however it ends.
        """
        self._delivering = True
        usage = reply_usage(chunk)
        if usage is not None:
            self._usage = usage

    async def __aenter__(self) -> "ModelInvocation":
        """Open the block and reserve; a cancelled reserve hands its hold back."""
        self._begin()
        await self._reserve_budget()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        error = exc if isinstance(exc, BaseException) else None
        if self._delivering and self._budget is not None:
            _carry_usage(error, stream_charge(self._usage, budgeted=True))
        billed = failure_usage(error) if error is not None else None
        try:
            await self._account(error is not None and not self._delivering, billed)
        finally:
            self._publish(error, billed)

    async def _account(self, failed: bool, billed: Optional[Usage]) -> None:
        # Keep the reserve until settle on success so concurrent callers still
        # see the hold. Failure releases without charging, except a failure
        # carrying the usage of a reply the provider billed (failure_usage),
        # which settles that usage as a completed reply would. A stream that
        # delivered a chunk is not failed here, however it ended: it settles the
        # usage known so far, or with none the reserve. Settle here, not in a bus
        # subscriber, so the charge is made before the caller holds the outcome.
        budget = self._budget
        reserved = self._reserved_usd
        self._reserved_usd = 0.0
        if budget is None:
            return
        if failed and billed is None:
            if reserved > 0.0:
                await budget.release_reservation(reserved)
            return
        if billed is not None:
            self._usage = billed
        if reserved > 0.0 or self._usage is not None:
            await budget.consume_reservation(reserved, self._usage)

    def _publish(self, error: Optional[BaseException], billed: Optional[Usage]) -> None:
        if self._emit is None or self._identity is None:
            return
        try:
            duration_ms = (time.monotonic() - self._start) * 1000.0
            model_name, provider = self._identity
            if error is not None:
                outcome = ModelInvocationOutcome.FAILED
                error_type: Optional[str] = exception_type_name(error)
                # The billed reply's usage, settled above, or None. A stream a
                # chunk reached was charged however it ended, so it states that
                # charge, with a usage of no token count for its reservation.
                usage: Optional[Usage] = billed
                if usage is None and self._delivering:
                    usage = stream_charge(
                        self._usage, budgeted=self._budget is not None
                    )
            else:
                outcome = ModelInvocationOutcome.COMPLETED
                error_type = None
                usage = self._usage
            # Already settled or released above; zero so the bus subscriber
            # does not double-charge.
            reserved_usd = 0.0
            self._emit(
                ModelInvocationEvent(
                    model_name=model_name,
                    provider=provider,
                    duration_ms=duration_ms,
                    outcome=outcome,
                    request_digest=self._digest,
                    message_count=self._message_count,
                    usage=usage,
                    error_type=error_type,
                    reserved_usd=reserved_usd,
                )
            )
        except Exception as exc_emit:  # noqa: BLE001 - a bus is consumer code
            logger.warning(
                "ModelInvocationEvent was not delivered: %s: %s",
                exception_type_name(exc_emit),
                exception_text(exc_emit),
            )

    async def _reserve_budget(self) -> None:
        budget = self._budget
        llm = self._llm
        if budget is None or llm is None:
            return
        self._reserved_usd = await budget.reserve_before_model(llm, self._messages)


def _materialize_request(messages: List[Message]) -> Tuple[str, int]:
    """Return (digest, count) of the request, totally.

    The list is snapshotted once, so the digest and the count describe the
    same messages, and the count is read through the base tuple so a list
    subclass cannot lie about it or raise. A request that cannot be walked
    yields the sentinel digest and a count of zero; one that walks but
    cannot be serialized keeps its true count with the sentinel digest.
    """
    try:
        # A list is walked through the base type's iterator, so a subclass
        # cannot lie about its length (the tuple constructor asks for one)
        # or raise from its own __iter__.
        items = (
            list.__iter__(messages) if exact_isinstance(messages, list) else messages
        )
        snapshot = tuple(items)
        return request_digest(snapshot), tuple.__len__(snapshot)
    except Exception:  # noqa: BLE001 - the messages list is caller data
        return DIGEST_UNAVAILABLE, 0
