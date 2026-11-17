# tests/conformance/test_communicator_conformance.py
"""The communicator conformance suite, its minimal partner, and what makes each row fail."""

import asyncio
import inspect
import json
import time
from dataclasses import replace

import pytest

import fairlib
from fairlib import AbstractCommunicator, CommunicatorCase, check_conformance
from fairlib.conformance import CheckStatus
from fairlib.conformance.communicators import SUITE
from fairlib.conformance.partners import MinimalCommunicator
from fairlib.core.errors import ConfigurationError
from fairlib.core.message import Message


def _check(case: CommunicatorCase):
    return asyncio.run(check_conformance(case))


def _failed_rows(report) -> set:
    return {finding.check for finding in report.failures}


def test_the_minimal_communicator_passes_every_row() -> None:
    report = _check(CommunicatorCase(make=MinimalCommunicator))
    assert report.interface == "AbstractCommunicator"
    assert report.subject == "MinimalCommunicator"
    assert report.ok, report.render()
    assert not report.not_observed


class _OverTheWire(MinimalCommunicator):
    """A networked backend's shape: what is delivered is rebuilt from its JSON text."""

    async def asend_message(self, recipient_agent_id, message):
        text = json.dumps(message.to_dict())
        await super().asend_message(recipient_agent_id, text)  # pyright: ignore[reportArgumentType]

    async def areceive_message(self, agent_id):
        text = await super().areceive_message(agent_id)
        return None if text is None else Message.from_dict(json.loads(text))  # pyright: ignore[reportArgumentType]

    async def abroadcast(self, message, *, sender_id):
        await super().abroadcast(
            json.dumps(message.to_dict()),  # pyright: ignore[reportArgumentType]
            sender_id=sender_id,
        )


def test_a_backend_that_delivers_equal_fields_passes() -> None:
    """A delivered message need not be the object that was sent."""
    report = _check(CommunicatorCase(make=_OverTheWire))
    assert report.ok, report.render()


class _SyncMember(MinimalCommunicator):
    def asend_message(self, recipient_agent_id, message):  # pyright: ignore[reportIncompatibleMethodOverride]
        if recipient_agent_id not in self._queues:
            raise ConfigurationError(f"{recipient_agent_id} is not registered")
        self._queues[recipient_agent_id].append(message)


class _Blocks(MinimalCommunicator):
    """Holds the loop on its first registration, past the budget the suite allows."""

    blocked = False

    async def aregister_agent(self, agent_id):
        if not self.blocked:
            self.blocked = True
            time.sleep(0.25)
        await super().aregister_agent(agent_id)


class _RegistrationClosesAtFirstSend(MinimalCommunicator):
    """An id that registers after mail has begun to flow is never a recipient."""

    def __init__(self) -> None:
        super().__init__()
        self._closed = False

    async def aregister_agent(self, agent_id):
        if not self._closed:
            await super().aregister_agent(agent_id)

    async def asend_message(self, recipient_agent_id, message):
        self._closed = True
        await super().asend_message(recipient_agent_id, message)


class _Lifo(MinimalCommunicator):
    async def areceive_message(self, agent_id):
        queue = self._queues.get(agent_id)
        return queue.pop() if queue else None


class _RedeliversTheLast(MinimalCommunicator):
    """At least once: the last message comes round a second time."""

    def __init__(self) -> None:
        super().__init__()
        self._last = {}

    async def areceive_message(self, agent_id):
        message = await super().areceive_message(agent_id)
        if message is None:
            return self._last.pop(agent_id, None)
        self._last[agent_id] = message
        return message


class _WaitsForAnUnknownId(MinimalCommunicator):
    async def areceive_message(self, agent_id):
        if agent_id not in self._queues:
            await asyncio.Event().wait()
        return await super().areceive_message(agent_id)


class _RawForAnUnknownId(MinimalCommunicator):
    async def areceive_message(self, agent_id):
        if agent_id not in self._queues:
            raise KeyError(agent_id)
        return await super().areceive_message(agent_id)


class _LeaksToEveryone(MinimalCommunicator):
    async def asend_message(self, recipient_agent_id, message):
        await super().asend_message(recipient_agent_id, message)
        for agent_id, queue in self._queues.items():
            if agent_id != recipient_agent_id:
                queue.append(message)


class _DropsMetadata(MinimalCommunicator):
    async def asend_message(self, recipient_agent_id, message):
        await super().asend_message(recipient_agent_id, replace(message, metadata={}))


class _DropsTheSender(MinimalCommunicator):
    async def asend_message(self, recipient_agent_id, message):
        kept = {
            key: value for key, value in message.metadata.items() if key != "sender_id"
        }
        await super().asend_message(recipient_agent_id, replace(message, metadata=kept))


class _ReachesOne(MinimalCommunicator):
    async def abroadcast(self, message, *, sender_id):
        for agent_id, queue in self._queues.items():
            if agent_id != sender_id:
                queue.append(message)
                return


class _SenderMustBeRegistered(MinimalCommunicator):
    async def abroadcast(self, message, *, sender_id):
        if sender_id not in self._queues:
            raise ConfigurationError(f"{sender_id} is not registered")
        await super().abroadcast(message, sender_id=sender_id)


class _NoExclusion(MinimalCommunicator):
    async def abroadcast(self, message, *, sender_id):
        for queue in self._queues.values():
            queue.append(message)


class _ExcludesByMetadata(MinimalCommunicator):
    """Skips who the message says sent it, and never reads the explicit argument."""

    async def abroadcast(self, message, *, sender_id):
        sender = message.metadata.get("sender_id", "unknown")
        for agent_id, queue in self._queues.items():
            if agent_id != sender:
                queue.append(message)


class _QueuesForAnyone(MinimalCommunicator):
    async def asend_message(self, recipient_agent_id, message):
        self._queues.setdefault(recipient_agent_id, []).append(message)


class _RawRefusal(MinimalCommunicator):
    async def asend_message(self, recipient_agent_id, message):
        if recipient_agent_id not in self._queues:
            raise ValueError("no such agent")
        await super().asend_message(recipient_agent_id, message)


class _SecondRegistrationDoublesSends(MinimalCommunicator):
    def __init__(self) -> None:
        super().__init__()
        self._times = {}

    async def aregister_agent(self, agent_id):
        self._times[agent_id] = self._times.get(agent_id, 0) + 1
        await super().aregister_agent(agent_id)

    async def asend_message(self, recipient_agent_id, message):
        for _ in range(self._times.get(recipient_agent_id, 1)):
            await super().asend_message(recipient_agent_id, message)


class _SecondRegistrationDoublesBroadcasts(MinimalCommunicator):
    def __init__(self) -> None:
        super().__init__()
        self._registered = []

    async def aregister_agent(self, agent_id):
        self._registered.append(agent_id)
        await super().aregister_agent(agent_id)

    async def abroadcast(self, message, *, sender_id):
        for agent_id in self._registered:
            if agent_id != sender_id:
                self._queues[agent_id].append(message)


class _RegistrationWipesTheMail(MinimalCommunicator):
    async def aregister_agent(self, agent_id):
        self._queues[agent_id] = []


class _LosesConcurrentSends(MinimalCommunicator):
    """Reads the queue, yields, and writes back what it read, so overlapping sends lose."""

    async def asend_message(self, recipient_agent_id, message):
        if recipient_agent_id not in self._queues:
            await super().asend_message(recipient_agent_id, message)
        before = list(self._queues[recipient_agent_id])
        await asyncio.sleep(0)
        self._queues[recipient_agent_id] = [*before, message]


@pytest.mark.parametrize(
    ("planted", "rows"),
    [
        (_SyncMember, {"members_give_awaitables"}),
        (_Blocks, {"members_cooperate"}),
        (_RegistrationClosesAtFirstSend, {"register_then_deliver"}),
        # A peek is a redelivery of every message; this one repeats only the last,
        # so order and concurrent delivery are not in question.
        (_RedeliversTheLast, {"at_most_once", "register_twice_is_once"}),
        (_Lifo, {"fifo_per_recipient"}),
        (_WaitsForAnUnknownId, {"empty_receive_is_none"}),
        (_RawForAnUnknownId, {"empty_receive_is_none"}),
        # Mail leaked to a neighbour is also out of its place in that neighbour's order.
        (_LeaksToEveryone, {"other_agents_see_nothing", "fifo_per_recipient"}),
        (_DropsMetadata, {"message_unchanged"}),
        (_DropsTheSender, {"message_unchanged"}),
        (_ReachesOne, {"broadcast_reaches_every_registered"}),
        (_SenderMustBeRegistered, {"broadcast_reaches_every_registered"}),
        (_NoExclusion, {"broadcast_excludes_the_sender"}),
        (_ExcludesByMetadata, {"broadcast_excludes_the_sender"}),
        (_QueuesForAnyone, {"unregistered_recipient_is_refused"}),
        (_RawRefusal, {"unregistered_recipient_is_refused"}),
        (_SecondRegistrationDoublesSends, {"register_twice_is_once"}),
        (_SecondRegistrationDoublesBroadcasts, {"register_twice_is_once"}),
        (_RegistrationWipesTheMail, {"register_twice_is_once"}),
        (_LosesConcurrentSends, {"concurrent_sends_lost_none"}),
    ],
)
def test_each_planted_breach_fails_exactly_its_row(planted, rows) -> None:
    report = _check(CommunicatorCase(make=planted, name="lax", timeout_seconds=0.5))
    assert _failed_rows(report) == rows, report.render()


class _RegistersNobody(MinimalCommunicator):
    async def aregister_agent(self, agent_id):
        return None


def test_a_registration_that_makes_no_recipient_fails_the_rows_that_read_mail() -> None:
    """Delivery rests on registration, so only the rows that need no mail still pass."""
    report = _check(CommunicatorCase(make=_RegistersNobody))
    assert "register_then_deliver" in _failed_rows(report)
    passing = {check.name for check in SUITE.checks} - _failed_rows(report)
    assert passing == {"empty_receive_is_none", "unregistered_recipient_is_refused"}


class _ReceiveWaits(MinimalCommunicator):
    async def areceive_message(self, agent_id):
        while not self._queues.get(agent_id):
            await asyncio.Event().wait()
        return await super().areceive_message(agent_id)


def test_a_receive_that_waits_is_a_failed_row_and_never_a_stuck_suite() -> None:
    started = time.perf_counter()
    report = _check(CommunicatorCase(make=_ReceiveWaits, timeout_seconds=0.1))
    assert time.perf_counter() - started < 20
    (row,) = [f for f in report.findings if f.check == "empty_receive_is_none"]
    assert row.status is CheckStatus.FAILED
    assert "timeout" in row.detail


class _AnswersAString(MinimalCommunicator):
    async def areceive_message(self, agent_id):  # pyright: ignore[reportIncompatibleMethodOverride]
        return "not a message"


def test_a_receive_that_answers_no_message_fails_with_what_it_answered() -> None:
    report = _check(CommunicatorCase(make=_AnswersAString))
    assert "fifo_per_recipient" in _failed_rows(report)
    assert "not a Message" in report.render()


def test_a_shared_communicator_is_refused_since_rows_would_see_each_others_mail() -> (
    None
):
    shared = MinimalCommunicator()
    report = _check(CommunicatorCase(make=lambda: shared))
    assert not report.ok
    assert "same object twice" in report.render()


def test_the_rows_of_the_table() -> None:
    assert [check.name for check in SUITE.checks] == [
        "members_give_awaitables",
        "members_cooperate",
        "register_then_deliver",
        "fifo_per_recipient",
        "at_most_once",
        "empty_receive_is_none",
        "other_agents_see_nothing",
        "message_unchanged",
        "broadcast_reaches_every_registered",
        "broadcast_excludes_the_sender",
        "unregistered_recipient_is_refused",
        "register_twice_is_once",
        "concurrent_sends_lost_none",
        "runs_with_partners",
    ]


def test_the_cooperate_row_names_the_gap_and_the_member() -> None:
    report = _check(CommunicatorCase(make=MinimalCommunicator))
    (row,) = [f for f in report.findings if f.check == "members_cooperate"]
    assert "the loop's largest gap was" in row.detail
    assert "during a" in row.detail


def test_the_contract_is_async_only() -> None:
    assert AbstractCommunicator.__abstractmethods__ == {
        "aregister_agent",
        "asend_message",
        "areceive_message",
        "abroadcast",
    }
    for member in AbstractCommunicator.__abstractmethods__:
        assert inspect.iscoroutinefunction(getattr(AbstractCommunicator, member))
    for retired in ("send_message", "receive_message", "broadcast", "register_agent"):
        assert not hasattr(AbstractCommunicator, retired)


def test_a_broadcast_names_its_sender_by_keyword() -> None:
    sender = inspect.signature(AbstractCommunicator.abroadcast).parameters["sender_id"]
    assert sender.kind is inspect.Parameter.KEYWORD_ONLY
    assert sender.default is inspect.Parameter.empty


def test_the_root_exports_the_case() -> None:
    assert fairlib.CommunicatorCase is CommunicatorCase
