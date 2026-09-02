"""Per-call accounting for one-shot model calls.

ModelInvocation is the base-class seam every adapter wraps around its
transport call for invoke and ainvoke: it times the call, digests the
request, and emits exactly one ModelInvocationEvent on exit when an event
bus is bound. With no bus bound it costs nothing beyond a clock read and
resolves nothing, so an adapter used outside an agent never pays for
observability it did not ask for. Cross-cutting concerns wire through
events, not direct calls: the budget gate, a cost harness, or a downstream
provenance record subscribe to the event instead of wrapping the adapter.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome
from fairlib.core.limits import exact_isinstance, exact_str, exception_type_name
from fairlib.core.message import Message, Usage

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus
    from fairlib.core.interfaces.llm import ModelDescription

__all__ = [
    "ModelIdentity",
    "ModelInvocation",
    "request_digest",
    "resolve_model_identity",
]

_DIGEST_BYTES = 16


def request_digest(messages: List[Message]) -> str:
    """Return a stable hex digest of the request messages, never their text.

    Two requests with the same roles, content, images, and metadata share a
    digest, so a subscriber can correlate repeated calls; the digest cannot
    be reversed into the request.
    """
    payload = json.dumps(
        [message.to_dict() for message in messages],
        sort_keys=True,
        ensure_ascii=True,
        default=repr,
    )
    return hashlib.blake2b(
        exact_str(payload).encode("utf-8"), digest_size=_DIGEST_BYTES
    ).hexdigest()


ModelIdentity = Tuple[str, str]
"""(model_name, provider), resolved once from describe_config when a bus is bound."""


def resolve_model_identity(describe: Callable[[], "ModelDescription"]) -> ModelIdentity:
    """Resolve (model_name, provider) from an adapter's describe_config.

    Raises:
        ConfigurationError: When describe_config raises something that is
            not a fairlib error or returns a description whose fields are
            not non-empty strings; an adapter that cannot describe itself
            has a defect of its own, surfaced where the bus is bound rather
            than in the middle of a model call.
    """
    try:
        described = describe()
    except FairlibError:
        raise
    except Exception as exc:  # noqa: BLE001 - adapter code is untrusted
        raise ConfigurationError(
            "describe_config raised while resolving the model identity "
            f"for ModelInvocationEvent: {exception_type_name(exc)}"
        ) from exc
    model_name = getattr(described, "model_name", None)
    provider = getattr(described, "provider", None)
    if not exact_isinstance(model_name, str) or not model_name:
        raise ConfigurationError(
            "describe_config returned no model_name; ModelInvocationEvent "
            "needs the model identity."
        )
    if not exact_isinstance(provider, str) or not provider:
        raise ConfigurationError(
            "describe_config returned no provider; ModelInvocationEvent "
            "needs the provider label."
        )
    return exact_str(model_name), exact_str(provider)


class ModelInvocation:
    """Context manager timing one model call and emitting its accounting event.

    Used as a plain with-block inside sync and async adapter bodies alike;
    the adapter passes the returned reply through completed() so the
    reply's usage record rides on the event. An exception leaving the block
    is recorded as a FAILED outcome with its type name and re-raised. The
    body never touches the adapter: identity was resolved when the bus was
    bound, so a call costs one clock read when no bus is bound.
    """

    def __init__(
        self,
        bus: Optional["AbstractEventBus"],
        *,
        identity: Optional[ModelIdentity],
        messages: List[Message],
    ) -> None:
        self._bus = bus
        self._identity = identity
        self._messages = messages
        self._reply: Optional[Message] = None
        self._start = 0.0

    def __enter__(self) -> "ModelInvocation":
        self._start = time.monotonic()
        return self

    def completed(self, reply: Message) -> Message:
        """Record the reply the adapter is about to return; returns it unchanged."""
        self._reply = reply
        return reply

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if self._bus is None:
            return False
        if self._identity is None:
            raise ConfigurationError(
                "a bus is bound but the model identity was never resolved; "
                "an adapter overriding bind_event_bus calls the base "
                "implementation first."
            )
        duration_ms = (time.monotonic() - self._start) * 1000.0
        model_name, provider = self._identity
        usage: Optional[Usage] = None
        error_type: Optional[str] = None
        if isinstance(exc, BaseException):
            outcome = ModelInvocationOutcome.FAILED
            error_type = exception_type_name(exc)
        else:
            outcome = ModelInvocationOutcome.COMPLETED
            reply = self._reply
            if exact_isinstance(reply, Message) and exact_isinstance(
                reply.usage, Usage
            ):
                usage = reply.usage
        self._bus.emit(
            ModelInvocationEvent(
                model_name=model_name,
                provider=provider,
                duration_ms=duration_ms,
                outcome=outcome,
                request_digest=request_digest(self._messages),
                message_count=len(self._messages),
                usage=usage,
                error_type=error_type,
            )
        )
        return False
