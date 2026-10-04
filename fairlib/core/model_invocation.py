"""Per-call accounting for one-shot model calls.

ModelInvocation is the base-class seam every adapter wraps around its
transport call for invoke and ainvoke: it times the call, digests the
request, and emits exactly one ModelInvocationEvent on exit when an event
bus is bound. With no bus bound it costs nothing beyond a clock read and
resolves nothing, so an adapter used outside an agent never pays for
observability it did not ask for. A bound CostBudget reserves against the
exact transported messages on enter and settles via consume_reservation on
exit (failure releases, unless it carries a billed reply's usage, which
settles); the bus event is telemetry after settle.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Callable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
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
    optional_float,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Usage

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription

__all__ = [
    "DIGEST_UNAVAILABLE",
    "HoldOwner",
    "ModelIdentity",
    "ModelInvocation",
    "StreamBudgetHold",
    "budget_step_off_loop",
    "failure_usage",
    "reply_usage",
    "request_digest",
    "reserved_usd",
    "resolve_model_identity",
    "response_schema_digest",
    "stream_budget_scope",
]

logger = get_logger(__name__)

_DIGEST_BYTES = 16

DIGEST_UNAVAILABLE = "unavailable"
"""The request_digest of a request that cannot be serialized."""


def request_digest(messages: Sequence[Message]) -> str:
    """Return a stable hex digest of the request messages, never their text.

    Two requests with the same roles, content, images, and metadata share a
    digest, so a subscriber can correlate repeated calls; the digest cannot
    be reversed into the request. The digest is accounting, so it never
    fails the call it describes: a request that cannot be serialized (a
    metadata value that cannot be rendered, or one that refers to itself)
    digests to DIGEST_UNAVAILABLE.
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


def resolve_model_identity(describe: Callable[[], "ModelDescription"]) -> ModelIdentity:
    """Resolve (model_name, provider) from an adapter's describe_config.

    The one place the model identity is resolved: the planner's provider
    label and the accounting event's identity both come through here, so
    both consumers validate a description the same way.

    Raises:
        ConfigurationError: When describe_config raises something that is
            not a fairlib error or returns a description whose fields are
            not non-empty strings; an adapter that cannot describe itself
            has a defect of its own, surfaced where the planner is built or
            the bus is bound rather than in the middle of a model call.
    """
    try:
        described = describe()
        # The field reads are inside the boundary too: a description whose
        # attribute access raises is the same defect as one that cannot
        # be produced.
        model_name = getattr(described, "model_name", None)
        provider = getattr(described, "provider", None)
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


def reserved_usd(answer: object) -> float:
    """Return the USD a budget's reserve_before_model says it reserved.

    A CostBudget subclass may override that method, so its answer is read by
    its identity and its real type alone, never through its own truth test or
    its own conversion (optional_float converts through the base type and
    hands back an exact float): None and a real zero reserve nothing, a negative amount counts as zero, and
    anything that is not a finite real number is a ConfigurationError, because
    a reservation read as zero would let the call spend against a budget that
    never held room for it. Room a budget took before giving an answer that
    is refused stays with that budget: no amount was stated, so there is none
    to hand back.
    """
    if answer is None:
        return 0.0
    amount = optional_float(answer)
    if amount is None:
        raise ConfigurationError(
            "reserve_before_model must return a finite number of USD; got "
            f"{type_name(answer)}."
        )
    return max(0.0, amount)


def reply_usage(reply: object) -> Optional[Usage]:
    """Read the usage record off an adapter reply or stream chunk, once, totally.

    The one reader of usage on adapter data: the accounting event, the
    stream consumer and the planner's stored turn all come through here.
    The reply is adapter data: a subclass whose attribute access raises or
    answers differently on a second read cannot fail the call or put a
    non-Usage on the event, the stream result or the stored turn.
    """
    try:
        if not exact_isinstance(reply, Message):
            return None
        usage = reply.usage
    except Exception:  # noqa: BLE001 - the reply is adapter data
        return None
    return usage if exact_isinstance(usage, Usage) else None


def failure_usage(exc: object) -> Optional[Usage]:
    """Read the usage of a billed reply off a call's failure, once, totally.

    A DegradedResponse whose usage is set stands for a reply the provider
    billed and the adapter refused (a strict-mode refusal, a reply with no
    text); the one-shot and stream accounting seams charge it as they
    charge a completed reply. Any other failure, and a usage that is not a
    Usage, is None: that call is released uncharged. The read never fails
    the error path it sits on.
    """
    try:
        if not exact_isinstance(exc, DegradedResponse):
            return None
        usage = exc.usage
    except Exception:  # noqa: BLE001 - the failure may be a plugin's subclass
        return None
    return usage if exact_isinstance(usage, Usage) else None


class HoldOwner(Enum):
    """Who owns a StreamBudgetHold's reservation at a point in its life.

    A hold is a single-owner token: exactly one party owns the reservation,
    and every transfer moves the owner. STREAM is the stream consumer that
    reserved, the only state a claim is offered from; INVOCATION is a
    ModelInvocation inside the stream that adopted it; RETIRED is a hold
    whose amount the stream took back, which nothing may adopt.
    """

    STREAM = "stream"
    INVOCATION = "invocation"
    RETIRED = "retired"


class StreamBudgetHold:
    """The reservation a stream consumer holds for one request, owned by one party.

    consume_model_stream reserves before it drives an adapter's astream. An
    adapter that builds its stream on its own one-shot call opens a
    ModelInvocation for the same request inside that stream; the invocation
    claims the hold, adopts the stream's reservation as its own and settles
    it, and the stream consumer then neither consumes nor settles, so the
    budget is charged once per provider call however an adapter composes
    astream with invoke. The reservation moves without being released, so a
    concurrent caller on the same budget never sees its room free up. A
    claim needs the same budget object and the same request digest; a
    ModelInvocation for any other request accounts for itself and leaves
    the streamed call to the stream.

    The owner is the whole state: take and claim each move it under one
    lock, so a cancelled stream and a claimant still running in a worker
    thread never both own the amount, and a hold the stream has taken back
    offers nothing to a call opened later in the same scope. The amount is
    what the owner holds, never who owns it; a hold whose reservation
    priced at zero is still the stream's to hand over.
    """

    def __init__(
        self, budget: Optional["CostBudget"], amount: float, digest: str
    ) -> None:
        self._budget = budget
        self._amount = amount
        self._digest = digest
        self._owner = HoldOwner.STREAM
        self._lock = threading.Lock()

    @property
    def owner(self) -> HoldOwner:
        """Who owns the reservation now."""
        with self._lock:
            return self._owner

    @property
    def claimed(self) -> bool:
        """True once a ModelInvocation inside the stream owns the call's accounting."""
        with self._lock:
            return self._owner is HoldOwner.INVOCATION

    def take(self) -> float:
        """Return the amount the stream still holds and retire the hold.

        The caller releases or consumes what it is given. Retiring is part
        of the same move: the stream has taken its reservation back, so a
        ModelInvocation opened afterwards in the scope has nothing to adopt
        and reserves and is gated for its own call. A hold already adopted
        or retired yields zero and keeps its owner.
        """
        with self._lock:
            if self._owner is not HoldOwner.STREAM:
                return 0.0
            self._owner = HoldOwner.RETIRED
            amount, self._amount = self._amount, 0.0
            return amount

    def claim(self, budget: "CostBudget", digest: str) -> Optional[float]:
        """Claim the request for an invocation on budget and return the amount it adopts.

        A claim that succeeds returns the amount adopted, which is zero when
        the stream's reservation for the request priced at zero; the
        claimant owns the stream's gate decision and does not reserve
        again. None means the hold is not this invocation's to adopt - it
        belongs to another budget or another request, the request digest is
        unavailable, or the stream already handed it to someone else or
        took it back - and that invocation reserves for its own call.
        """
        with self._lock:
            if (
                self._owner is not HoldOwner.STREAM
                or budget is not self._budget
                or digest == DIGEST_UNAVAILABLE
                or digest != self._digest
            ):
                return None
            self._owner = HoldOwner.INVOCATION
            amount, self._amount = self._amount, 0.0
            return amount


_STREAM_BUDGET_HOLD: ContextVar[Optional[StreamBudgetHold]] = ContextVar(
    "fairlib_stream_budget_hold", default=None
)


@contextmanager
def stream_budget_scope(hold: StreamBudgetHold) -> Iterator[None]:
    """Publish hold to every ModelInvocation opened while the with-block runs.

    The binding is a context variable, so it reaches a one-shot call the
    adapter runs in a worker thread through asyncio.to_thread.
    """
    token = _STREAM_BUDGET_HOLD.set(hold)
    try:
        yield
    finally:
        _STREAM_BUDGET_HOLD.reset(token)


_T = TypeVar("_T")


async def budget_step_off_loop(
    step: Callable[[], _T], *, undo: Optional[Callable[[_T], None]] = None
) -> _T:
    """Run one CostBudget step in a worker thread and return what it returns.

    The async paths that charge a budget (ModelInvocation under async with,
    and consume_model_stream) run every reserve, settle and release through
    here, so the day ledger's read, write and fsync never block the event
    loop; the budget's own locks keep concurrent charges from losing an
    update. The step runs to its end once started: a cancellation that
    arrives meanwhile waits for it, then undo (when given) runs on the
    step's result, off the loop too, and the cancellation propagates, so a
    reservation the caller never received is handed back. An exception the
    step raises propagates unless a cancellation arrived.
    """
    task = asyncio.ensure_future(asyncio.to_thread(step))
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    if not cancelled:
        return task.result()
    if task.cancelled() or task.exception() is not None:
        raise asyncio.CancelledError
    if undo is not None:
        result = task.result()
        await budget_step_off_loop(lambda: undo(result))
    raise asyncio.CancelledError


class ModelInvocation:
    """Context manager timing one model call and emitting its accounting event.

    A sync adapter body opens it as a with-block and an async one as an
    async with-block, whose budget steps run in a worker thread (see
    budget_step_off_loop); the adapter passes the returned reply through
    completed() so the reply's usage record rides on the event. An exception leaving the block
    is recorded as a FAILED outcome with its type name and re-raised.

    Accounting never fails or masks the call it describes, by
    construction: every read of caller or adapter data (the request
    messages, the reply) happens at entry or in completed(), through a
    total helper that yields a sentinel or None on any failure, and
    __exit__ reads only values already materialized as base types plus
    one guarded emit. With no emit target the block costs one clock read.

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
        llm: Optional["AbstractChatModel"] = None,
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
        self._budget = budget
        self._llm = llm
        self._reserved_usd = 0.0
        self._start = 0.0
        self._digest = DIGEST_UNAVAILABLE
        self._message_count = 0
        self._usage: Optional[Usage] = None

    def __enter__(self) -> "ModelInvocation":
        self._begin()
        self._reserve_budget()
        return self

    def _begin(self) -> None:
        self._start = time.monotonic()
        if self._emit is not None:
            self._digest, self._message_count = _materialize_request(self._messages)

    def completed(self, reply: Message) -> Message:
        """Record the reply the adapter is about to return; returns it unchanged."""
        self._usage = reply_usage(reply)
        return reply

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        error = exc if isinstance(exc, BaseException) else None
        billed = failure_usage(error) if error is not None else None
        self._account(error is not None, billed)
        self._publish(error, billed)

    async def __aenter__(self) -> "ModelInvocation":
        """Open the block in an async adapter body; the budget steps run off the loop.

        The reservation (and the day-ledger read, write and fsync it makes)
        runs in a worker thread through budget_step_off_loop, so the event
        loop never waits on the ledger. A cancellation that lands while it
        runs hands the reservation back before it propagates.
        """
        self._begin()
        if self._budget is not None and self._llm is not None:
            await budget_step_off_loop(
                self._reserve_budget, undo=lambda _: self._safe_release_budget()
            )
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        error = exc if isinstance(exc, BaseException) else None
        billed = failure_usage(error) if error is not None else None
        failed = error is not None
        try:
            if self._budget is not None:
                await budget_step_off_loop(lambda: self._account(failed, billed))
            else:
                self._account(failed, billed)
        finally:
            self._publish(error, billed)

    def _account(self, failed: bool, billed: Optional[Usage]) -> None:
        # Keep the reserve until settle on success so concurrent callers still
        # see the hold. Failure releases without charging, except a failure
        # carrying the usage of a reply the provider billed (failure_usage),
        # which settles that usage as a completed reply would. Settle here
        # (not in a bus subscriber) so BudgetExceededError reaches the caller.
        # Ledger I/O failures at settle/release must not discard a paid reply
        # or mask the original provider exception.
        if failed and billed is None:
            self._safe_release_budget()
        else:
            if billed is not None:
                self._usage = billed
            reserved_for_event = self._reserved_usd
            self._reserved_usd = 0.0
            self._safe_settle_budget(reserved_for_event)

    def _publish(self, error: Optional[BaseException], billed: Optional[Usage]) -> None:
        if self._emit is None or self._identity is None:
            return
        try:
            duration_ms = (time.monotonic() - self._start) * 1000.0
            model_name, provider = self._identity
            if error is not None:
                outcome = ModelInvocationOutcome.FAILED
                error_type: Optional[str] = exception_type_name(error)
                # The billed reply's usage, settled above, or None.
                usage: Optional[Usage] = billed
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

    def _settle_budget(self, reserved_usd: float) -> None:
        budget = self._budget
        if budget is None:
            return
        if reserved_usd <= 0.0 and self._usage is None:
            return
        # BudgetExceededError from pre-call reserve must reach the caller;
        # post-spend hard-stop is deferred so paid replies are not discarded.
        budget.consume_reservation(reserved_usd, self._usage)

    def _safe_settle_budget(self, reserved_usd: float) -> None:
        budget = self._budget
        if budget is None:
            return
        with budget.ledger_fail_soft("settle"):
            self._settle_budget(reserved_usd)

    def _reserve_budget(self) -> None:
        budget = self._budget
        llm = self._llm
        if budget is None or llm is None:
            return
        # Inside a stream built on this one-shot call, the stream's
        # reservation for the same request becomes this call's, with no
        # release that would free the room for a concurrent caller.
        hold = _STREAM_BUDGET_HOLD.get()
        if hold is not None:
            digest = (
                self._digest
                if self._emit is not None
                else _materialize_request(self._messages)[0]
            )
            adopted = hold.claim(budget, digest)
            if adopted is not None:
                # A claim that succeeded adopts the stream's gate decision
                # too, so a zero-priced reservation is adopted rather than
                # gated a second time.
                self._reserved_usd = adopted
                return
        reserved = budget.reserve_before_model(llm, self._messages)
        self._reserved_usd = reserved_usd(reserved)

    def _release_budget(self) -> None:
        budget = self._budget
        amount = self._reserved_usd
        self._reserved_usd = 0.0
        if budget is None or amount <= 0.0:
            return
        budget.release_reservation(amount)

    def _safe_release_budget(self) -> None:
        budget = self._budget
        if budget is None:
            self._reserved_usd = 0.0
            return
        with budget.ledger_fail_soft("release"):
            self._release_budget()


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
