# <NOT_REVIEWED>
# fairlib/conformance/communicators.py
"""The communicator conformance suite.

Each check gets a fresh communicator, so no check sees another's mail, and
holds it to what AbstractCommunicator states. Mail is told apart by its text
everywhere but message_unchanged, the one row that compares every field.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from typing import Awaitable, List, Optional, cast

from fairlib.conformance._report import ConformanceFinding, failed
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Members,
    Suite,
    Wrong,
    answered,
    body_check,
    bound,
    members_cooperate,
    members_give_awaitables,
    started_call,
    touch,
    typed_refusal,
)
from fairlib.conformance._with_partners import GOAL, delegated, partners_row
from fairlib.conformance.partners import MinimalAgent
from fairlib.core.errors import FairlibError
from fairlib.core.interfaces.communicator import AbstractCommunicator
from fairlib.core.limits import exact_isinstance, exact_str, type_name
from fairlib.core.message import Message, TextBlock

_DUTY_REGISTER = "AbstractCommunicator.aregister_agent"
_DUTY_SEND = "AbstractCommunicator.asend_message"
_DUTY_RECEIVE = "AbstractCommunicator.areceive_message"
_DUTY_BROADCAST = "AbstractCommunicator.abroadcast"

_ALICE = "suite_alice"
_BOB = "suite_bob"
_CAROL = "suite_carol"
_NOBODY = "suite_nobody"
_CONCURRENT_SENDS = 24
_UNCHANGED_MESSAGES = (
    Message(
        role="user",
        content=(TextBlock("the first block"), TextBlock("the second block")),
        metadata={"topic": "suite", "count": 3, "nested": {"flag": True}},
        importance="pinned",
    ),
    # The shape fairlib posts: a tool's result, answering no call.
    Message.tool_result(
        None,
        "a summary",
        name="a_worker",
        metadata={"delegation_id": "d1", "sender_id": "a_worker"},
    ),
)


class _NotAMessage(FairlibError):
    """What a receive answered is neither a Message nor None."""


@dataclass(frozen=True, kw_only=True)
class CommunicatorCase(ConformanceCase[AbstractCommunicator]):
    """A communicator to check.

    make takes no arguments and returns a fresh communicator with no mail, so
    a backend over a shared server scopes each one to its own channel.
    """


async def _register(
    case: CommunicatorCase, communicator: AbstractCommunicator, *agent_ids: str
) -> None:
    for agent_id in agent_ids:
        await answered(case, lambda given=agent_id: communicator.aregister_agent(given))


async def _send(
    case: CommunicatorCase,
    communicator: AbstractCommunicator,
    recipient: str,
    message: Message,
) -> None:
    await answered(case, lambda: communicator.asend_message(recipient, message))


async def _broadcast(
    case: CommunicatorCase,
    communicator: AbstractCommunicator,
    message: Message,
    sender_id: str,
) -> None:
    await answered(case, lambda: communicator.abroadcast(message, sender_id=sender_id))


async def _received(
    case: CommunicatorCase, communicator: AbstractCommunicator, agent_id: str
) -> Optional[Message]:
    answer = await answered(case, lambda: communicator.areceive_message(agent_id))
    if answer is None:
        return None
    if not exact_isinstance(answer, Message):
        raise _NotAMessage(f"a receive answered a {type_name(answer)}, not a Message")
    return answer


async def _received_text(
    case: CommunicatorCase, communicator: AbstractCommunicator, agent_id: str
) -> Optional[str]:
    message = await _received(case, communicator, agent_id)
    if message is None:
        return None
    return await touch(case, lambda: exact_str(message.text))


async def _next_mail(
    case: CommunicatorCase,
    communicator: AbstractCommunicator,
    agent_id: str,
    wanted: Optional[str],
) -> str:
    """What agent_id's next receive gave; Wrong when it is not wanted."""
    got = await _received_text(case, communicator, agent_id)
    if got != wanted:
        raise Wrong(f"the next receive for {agent_id} gave {got!r}, not {wanted!r}")
    return f"the next receive for {agent_id} gave {got!r}"


async def _next_mails(
    case: CommunicatorCase,
    communicator: AbstractCommunicator,
    agent_id: str,
    *wanted: Optional[str],
) -> str:
    """What agent_id's next receives gave, in order; Wrong when one is not wanted."""
    for text in wanted:
        await _next_mail(case, communicator, agent_id, text)
    return f"the next receives for {agent_id} gave {list(wanted)!r}"


def _members(communicator: AbstractCommunicator) -> Members:
    """Every member once, so each finds what it needs: the sender here is registered."""
    message = Message.user("a letter to every member")
    return (
        ("aregister_agent", lambda: communicator.aregister_agent(_ALICE)),
        ("asend_message", lambda: communicator.asend_message(_ALICE, message)),
        ("areceive_message", lambda: communicator.areceive_message(_ALICE)),
        ("abroadcast", lambda: communicator.abroadcast(message, sender_id=_ALICE)),
    )


async def _members_give_awaitables(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    return await members_give_awaitables(case, _members(communicator))


async def _cooperates(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> ConformanceFinding:
    return await members_cooperate(case, "members_cooperate", _members(communicator))


async def _register_then_deliver(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    """An id registering after mail has begun to flow is a recipient too."""
    await _register(case, communicator, _ALICE)
    await _send(case, communicator, _ALICE, Message.user("delivered"))
    first = await _next_mail(case, communicator, _ALICE, "delivered")
    await _register(case, communicator, _BOB)
    await _send(case, communicator, _BOB, Message.user("delivered later"))
    return f"{first}; {await _next_mail(case, communicator, _BOB, 'delivered later')}"


async def _fifo_per_recipient(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    await _register(case, communicator, _ALICE, _BOB)
    for recipient, text in (
        (_ALICE, "alice one"),
        (_BOB, "bob one"),
        (_ALICE, "alice two"),
        (_BOB, "bob two"),
        (_ALICE, "alice three"),
    ):
        await _send(case, communicator, recipient, Message.user(text))
    alice = await _next_mails(
        case, communicator, _ALICE, "alice one", "alice two", "alice three"
    )
    return (
        f"{alice}; {await _next_mails(case, communicator, _BOB, 'bob one', 'bob two')}"
    )


async def _at_most_once(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    await _register(case, communicator, _ALICE)
    await _send(case, communicator, _ALICE, Message.user("once"))
    return await _next_mails(case, communicator, _ALICE, "once", None)


async def _empty_receive_is_none(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    await _register(case, communicator, _ALICE)
    alice = await _next_mail(case, communicator, _ALICE, None)
    return f"{alice}; {await _next_mail(case, communicator, _NOBODY, None)}"


async def _other_agents_see_nothing(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    await _register(case, communicator, _ALICE, _BOB)
    await _send(case, communicator, _ALICE, Message.user("for alice"))
    bob = await _next_mail(case, communicator, _BOB, None)
    return f"{bob}; {await _next_mail(case, communicator, _ALICE, 'for alice')}"


async def _message_unchanged(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    await _register(case, communicator, _ALICE)
    for sent in _UNCHANGED_MESSAGES:
        await _send(case, communicator, _ALICE, sent)
        delivered = await _received(case, communicator, _ALICE)
        if not await touch(case, lambda given=delivered: given == sent):
            raise Wrong("a delivered message does not hold the fields of the one sent")
    return (
        f"each of {len(_UNCHANGED_MESSAGES)} messages came back holding the fields sent"
    )


async def _broadcast_reaches_every_registered(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    await _register(case, communicator, _ALICE, _BOB, _CAROL)
    await _broadcast(case, communicator, Message.user("to all"), _NOBODY)
    for agent_id in (_ALICE, _BOB, _CAROL):
        await _next_mail(case, communicator, agent_id, "to all")
    return f"the next receive for each of {_ALICE}, {_BOB} and {_CAROL} gave 'to all'"


async def _broadcast_excludes_the_sender(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    """The message's own metadata names someone else: the argument is the sender."""
    await _register(case, communicator, _ALICE, _BOB)
    message = Message.user("from alice", metadata={"sender_id": _BOB})
    await _broadcast(case, communicator, message, _ALICE)
    alice = await _next_mail(case, communicator, _ALICE, None)
    return f"{alice}; {await _next_mail(case, communicator, _BOB, 'from alice')}"


async def _unregistered_recipient_is_refused(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> ConformanceFinding:
    check = "unregistered_recipient_is_refused"
    try:
        await _register(case, communicator, _ALICE)
        await _send(case, communicator, _NOBODY, Message.user("to nobody"))
    except Exception as exc:
        return await typed_refusal(case, check, "asend_message", exc)
    return failed(check, "asend_message to an unregistered id answered")


async def _register_twice_is_once(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    """A second registration doubles no delivery and loses no waiting mail."""
    await _register(case, communicator, _ALICE, _ALICE, _BOB, _BOB)
    await _broadcast(case, communicator, Message.user("to all"), _BOB)
    await _next_mails(case, communicator, _ALICE, "to all", None)
    await _send(case, communicator, _ALICE, Message.user("sent once"))
    await _next_mails(case, communicator, _ALICE, "sent once", None)
    await _send(case, communicator, _ALICE, Message.user("waiting"))
    await _register(case, communicator, _ALICE)
    await _next_mail(case, communicator, _ALICE, "waiting")
    return "registered twice, each mail came once and the waiting mail stayed"


async def _concurrent_sends_lost_none(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    """Every send is begun before any is awaited, so they overlap on the loop."""
    await _register(case, communicator, _ALICE)
    texts = [f"letter {index}" for index in range(_CONCURRENT_SENDS)]
    sends: List[Awaitable[object]] = []
    for text in texts:
        message = Message.user(text)
        started = await started_call(
            case, lambda given=message: communicator.asend_message(_ALICE, given)
        )
        if started is not None:
            sends.append(bound(case, started))
    # Every send ends before the first failure is raised, so none outlives the row.
    for answer in await asyncio.gather(*sends, return_exceptions=True):
        if exact_isinstance(answer, BaseException):
            raise cast(BaseException, answer)
    drained = [
        await _received_text(case, communicator, _ALICE) for _ in range(len(texts))
    ]
    if Counter(drained) != Counter(texts):
        count = sum(1 for text in drained if text is not None)
        raise Wrong(
            f"{len(texts)} sends at once delivered {count} messages, "
            f"{len(set(drained) - {None})} of them distinct"
        )
    return f"{len(texts)} sends at once delivered {len(texts)} distinct messages"


async def _runs_with_partners(
    case: CommunicatorCase, communicator: AbstractCommunicator
) -> str:
    """A manager's run that delegates once gets the worker's summary on the communicator."""
    post = await delegated(case, MinimalAgent(), GOAL, communicator)
    if not post.succeeded:
        raise Wrong(f"the delegation failed: {post.observation}")
    # The id build_worker_manager gives the manager by default.
    summary = await bound(case, communicator.areceive_message("manager"))
    if summary is None:
        raise Wrong("the manager received no worker summary")
    return "the delegation succeeded and the manager received the worker summary"


SUITE: Suite[CommunicatorCase, AbstractCommunicator] = Suite(
    interface="AbstractCommunicator",
    checks=(
        body_check("members_give_awaitables", _DUTY_SEND, _members_give_awaitables),
        Check(name="members_cooperate", duty=_DUTY_SEND, run=_cooperates),
        body_check("register_then_deliver", _DUTY_REGISTER, _register_then_deliver),
        body_check("fifo_per_recipient", _DUTY_RECEIVE, _fifo_per_recipient),
        body_check("at_most_once", _DUTY_RECEIVE, _at_most_once),
        body_check("empty_receive_is_none", _DUTY_RECEIVE, _empty_receive_is_none),
        body_check(
            "other_agents_see_nothing", _DUTY_RECEIVE, _other_agents_see_nothing
        ),
        body_check("message_unchanged", _DUTY_SEND, _message_unchanged),
        body_check(
            "broadcast_reaches_every_registered",
            _DUTY_BROADCAST,
            _broadcast_reaches_every_registered,
        ),
        body_check(
            "broadcast_excludes_the_sender",
            _DUTY_BROADCAST,
            _broadcast_excludes_the_sender,
        ),
        Check(
            name="unregistered_recipient_is_refused",
            duty=_DUTY_SEND,
            run=_unregistered_recipient_is_refused,
        ),
        body_check("register_twice_is_once", _DUTY_REGISTER, _register_twice_is_once),
        body_check(
            "concurrent_sends_lost_none", _DUTY_SEND, _concurrent_sends_lost_none
        ),
        partners_row(_DUTY_SEND, _runs_with_partners),
    ),
    subject_type=AbstractCommunicator,
)


__all__ = ["CommunicatorCase"]
