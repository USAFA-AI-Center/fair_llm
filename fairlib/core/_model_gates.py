# <NOT_REVIEWED>
"""The checks every model call passes before it reaches a provider, on its adapter.

ChatModel runs them on each of its entries, with the option rule of _model_options
and the control-token gate of _control_texts: the context-window warning, the
capability gate, the message roles and tool turns, and the media. Each function takes
the adapter whose declarations it reads, so a refusal names the class the adopter
wrote, and nothing here reaches the public surface.
"""

from typing import TYPE_CHECKING, Callable, Dict, List, Sequence, Tuple

from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    FairlibError,
)
from fairlib.core.events import CapabilityDeniedEvent, FairlibEvent
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import (
    ROLE_VOCABULARY,
    MediaBlock,
    Message,
    ToolCallBlock,
    tool_turn_violation,
)
from fairlib.core.security_context import enforce_model_capability_for_llm
from fairlib.core.types import ModelCapabilities

if TYPE_CHECKING:
    from fairlib.core.chat_model import ChatModel
    from fairlib.core.event_bus import AgentEventBus

logger = get_logger(__name__)


def declared_capabilities(adapter: AbstractModelAdapter) -> ModelCapabilities:
    """The adapter's capability record: the one read of that declaration.

    A ModelCapabilities is frozen and checks its own fields when it is built, so
    whoever holds what this returns reads a field and checks nothing.

    Raises:
        ConfigurationError: When the answer is not a ModelCapabilities or the
            adapter's method fails with a raw exception, naming the adapter's
            class. A FairlibError it raises passes as raised.
    """
    try:
        record = adapter.get_model_capabilities()
    except Exception as exc:  # noqa: BLE001 - a declaration is adapter code
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(
            f"{type_name(adapter)}.get_model_capabilities raised "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    if not exact_isinstance(record, ModelCapabilities):
        raise ConfigurationError(
            f"{type_name(adapter)}.get_model_capabilities returned a "
            f"{type_name(record)}, not a ModelCapabilities."
        )
    return record


def enforce_model_capability(
    model: "ChatModel",
    bound_buses: Dict[int, Tuple["AgentEventBus", int]],
    emit: Callable[[FairlibEvent], None],
) -> None:
    """Deny the call when the bound capability bag does not grant this model.

    It runs at the start of ainvoke and astream so every LLM
    entry point (planner, agent rewrite, summarizer, grading tools, direct
    acall) shares one seam. A denial is published
    as one CapabilityDeniedEvent (tool_name "") on every bus bound to
    this model, inside an agent run or outside one, and then raised; the
    error records those buses, so a dispatcher that catches it publishes
    only on a bus the model did not.
    """
    try:
        enforce_model_capability_for_llm(model)
    except CapabilityDeniedError as exc:
        buses = [bus for bus, _count in list(bound_buses.values())]
        if buses:
            emit(
                CapabilityDeniedEvent(
                    grant_kind=exact_str(exc.grant_kind),
                    resource=exact_str(exc.resource),
                    tool_name="",
                    reason=exception_text(exc),
                )
            )
            exc._record_published(buses)
        raise


def refuse_undeclared_media(
    model: AbstractModelAdapter, messages: Sequence[Message]
) -> None:
    """Raise when a message carries media the model's input_media does not name.

    Media a model cannot deliver is refused on the typed channel, never dropped.

    Raises:
        ConfigurationError: Naming the adapter and the media type. The caller
            fixes the setup: a model that carries that media, or messages
            without it.
    """
    declared = declared_capabilities(model).input_media
    for message in messages:
        for block in message.content:
            if exact_isinstance(block, MediaBlock) and (
                block.media_type not in declared
            ):
                raise ConfigurationError(
                    f"{type_name(model)} received a message carrying "
                    f"{bounded(block.media_type, 80)} media, which its "
                    "input_media does not declare; use a model that "
                    "carries it or send messages without it."
                )


def _carries_tool_calls(message: Message) -> bool:
    return any(exact_isinstance(block, ToolCallBlock) for block in message.content)


def checked_messages(
    model: AbstractModelAdapter, messages: Sequence[Message]
) -> Sequence[Message]:
    """Return messages unchanged when they keep the message-role contract, or refuse them.

    It runs on every entry, before any transport call. In order: every role is one of
    fairlib's Role names; only an assistant message carries tool_calls,
    so tool_calls on any other role is refused whatever the capabilities
    declare; system messages form a leading run only, so a system message
    after any non-system message is refused, never moved or sent in
    place; and the tool-turn rule of the model's capabilities holds.

    A model whose tool_results is False or None refuses every role "tool"
    message and every assistant message carrying tool_calls, and the
    refusal says which of the two it is; a model that declares it True
    refuses what tool_turn_violation reports (an
    unkeyed or unpaired tool turn, a malformed tool_calls entry).
    Nothing is reordered, merged or dropped. Adjacent same-role turns, a
    history ending on an assistant turn and an assistant call left
    unanswered are not refused here; the provider or the template
    refuses those, and the adapter types that refusal.

    Raises:
        ConfigurationError: Naming the adapter class, the index of the
            offending message and the rule. The caller fixes the request:
            system text mid-conversation goes in a user turn, and a tool
            result for a model without tool_results goes in a user turn.
    """
    adapter = type_name(model)
    began = False
    tool_messages_seen = False
    for index, message in enumerate(messages):
        role = message.role
        if type(role) is not str or role not in ROLE_VOCABULARY:
            raise ConfigurationError(
                f"{adapter} refused message {index}: its role is not one of "
                f"{', '.join(sorted(ROLE_VOCABULARY))}."
            )
        if role != "assistant" and _carries_tool_calls(message):
            raise ConfigurationError(
                f"{adapter} refused message {index}: a {role} message carrying "
                "tool_calls; only an assistant message carries tool_calls, "
                "whatever the model declares."
            )
        if role == "system":
            if began:
                raise ConfigurationError(
                    f"{adapter} refused message {index}: a system message after "
                    "a non-system message; system messages form a leading run "
                    "only, so send this text as a user turn."
                )
            continue
        began = True
        if role == "tool" or (role == "assistant" and _carries_tool_calls(message)):
            tool_messages_seen = True
    if not tool_messages_seen:
        return messages
    declared = declared_capabilities(model).tool_results
    if declared is not True:
        stated = (
            "has not yet stated whether it carries tool results, so until it "
            "does it takes"
            if declared is None
            else "does not declare the tool_results capability, so it carries"
        )
        for index, message in enumerate(messages):
            if message.role == "tool" or (
                message.role == "assistant" and _carries_tool_calls(message)
            ):
                raise ConfigurationError(
                    f"{adapter} refused message {index}: the model {stated} "
                    "no role 'tool' message and no assistant tool_calls; send "
                    "the result as user text."
                )
    violation = tool_turn_violation(messages)
    if violation is not None:
        raise ConfigurationError(f"{adapter} refused {violation}.")
    return messages


# The share of the context window at or above which a call logs a warning.
_WINDOW_WARNING_SHARE = 0.5


def check_context_window_usage(
    model: AbstractModelAdapter, messages: List[Message]
) -> None:
    """Log a warning when the messages take half or more of the model's context window."""
    max_context = declared_capabilities(model).max_context_window
    if max_context is None:
        return

    total_tokens = sum(model.estimate_token_count(msg.text or "") for msg in messages)

    usage_ratio = total_tokens / max_context
    if usage_ratio < _WINDOW_WARNING_SHARE:
        return

    pct = usage_ratio * 100
    warning = (
        f"Context window usage is high: ~{total_tokens} tokens of "
        f"{max_context} ({pct:.1f}%)."
    )

    system_tokens = sum(
        model.estimate_token_count(msg.text or "")
        for msg in messages
        if msg.role == "system"
    )
    if system_tokens:
        sys_pct = (system_tokens / max_context) * 100
        warning += (
            f" System prompt accounts for ~{system_tokens} tokens "
            f"({sys_pct:.1f}% of context window)."
        )

    logger.warning(warning)
