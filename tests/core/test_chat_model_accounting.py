# tests/core/test_chat_model_accounting.py
"""What ChatModel publishes and charges for a call, over fake adapters.

An adapter holds no event or budget code, so every event and every charge below
comes from ChatModel. The refusals themselves are in test_chat_model_gates.py;
here is what a refusal leaves behind.
"""

import asyncio
import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from pathlib import Path
from typing import Any, AsyncIterator, Callable, List, Optional, Tuple

import pytest

import fairlib.core.file_cost_ledger as ledger_module
from fairlib import (
    AgentEventBus,
    ChatModel,
    ConfigurationError,
    DegradedResponse,
    Message,
    ModelCapabilities,
    ModelEvent,
    ModelFinished,
    ModelInvocationEvent,
    ModelRequest,
    ModelRequestEvent,
    PreparedRequest,
    TextDelta,
    Usage,
    UsageDelta,
)
from fairlib.conformance.model_adapters import ConcurrencyGate
from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import CapabilityDeniedError
from fairlib.core.events import ModelInvocationOutcome, StreamSource
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.message import DoneReason, MediaBlock, ToolCallBlock
from fairlib.core.model_invocation import request_digest
from fairlib.core.security_context import security_manager_scope
from fairlib.core.security_manager import SecurityManager
from fairlib.core.streaming import consume_model_stream
from fairlib.modules.security.local_workspace import LocalWorkspace

ENTRIES = ["ainvoke", "astream"]
HELLO = [Message.system("Be brief."), Message.user("Hello")]
# A call's bound, so a gate that wedges fails its test rather than the run.
BOUND_SECONDS = 10
USAGE = Usage(prompt_tokens=3, completion_tokens=2, done_reason=DoneReason.STOP)
SO_FAR = Usage(prompt_tokens=3, completion_tokens=1)
USAGE_USD = 5.0
RATES = CostRates(usd_per_prompt_token=1.0, usd_per_completion_token=1.0)


def _finish() -> ModelFinished:
    return ModelFinished(Message.assistant("Hello"), USAGE)


def _billed() -> DegradedResponse:
    return DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE,
        "refused",
        provider="scripted",
        usage=USAGE,
    )


class _Yields(ScriptedAdapter):
    """Yields its steps on every call, raises any exception among them, counts the calls."""

    def __init__(self, *steps: Any, **capabilities: Any) -> None:
        declared = (
            ModelCapabilities(
                **{
                    "streaming": True,
                    "tool_calling": False,
                    "max_context_window": None,
                    "generation_options": frozenset(),
                    "tool_results": False,
                    "max_stop_sequences": None,
                    "guaranteed_concurrent_calls": None,
                    **capabilities,
                }
            )
            if capabilities
            else None
        )
        super().__init__([], capabilities=declared)
        self.steps = steps or (_finish(),)
        self.generated = 0

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        self.generated += 1
        for step in self.steps:
            if isinstance(step, BaseException):
                raise step
            yield step


async def _drain(model: ChatModel, messages: List[Message], **options: Any) -> None:
    async for _ in model.astream(messages, **options):
        pass


def _call(entry: str, model: ChatModel, messages: List[Message], **options: Any) -> Any:
    """Run one call to its end through one entry, the async ones under the bound."""
    if entry == "ainvoke":
        return asyncio.run(
            asyncio.wait_for(model.ainvoke(messages, **options), BOUND_SECONDS)
        )
    if entry == "astream":
        return asyncio.run(
            asyncio.wait_for(_drain(model, messages, **options), BOUND_SECONDS)
        )


def _consume(model: ChatModel, messages: List[Message], **options: Any) -> Any:
    """Consume a stream the way an agent does, which is what charges it."""
    return asyncio.run(
        asyncio.wait_for(
            consume_model_stream(
                model,
                messages,
                events=None,
                source=StreamSource.PLANNER,
                generation_options=options,
            ),
            BOUND_SECONDS,
        )
    )


class _Heard:
    """A bus bound to a model, with what it heard."""

    def __init__(self, model: ChatModel) -> None:
        self.bus = AgentEventBus()
        self.requests: List[ModelRequestEvent] = []
        self.invocations: List[ModelInvocationEvent] = []
        self.all: List[Any] = []
        self.bus.subscribe(ModelRequestEvent, self.requests.append)
        self.bus.subscribe(ModelInvocationEvent, self.invocations.append)
        self.bus.subscribe(ModelRequestEvent, self.all.append)
        self.bus.subscribe(ModelInvocationEvent, self.all.append)
        model.bind_event_bus(self.bus)


class _RecordingBudget(CostBudget):
    """A budget that notes each step a call asks of it, over a file or its own ledger."""

    def __init__(self, ledger: Optional[Path] = None) -> None:
        super().__init__(
            pricing=RATES,
            ledger=None if ledger is None else FileCostLedger(ledger),
        )
        self.steps: List[str] = []

    async def reserve_before_model(self, *args: Any, **kwargs: Any) -> float:
        self.steps.append("reserve")
        return await super().reserve_before_model(*args, **kwargs)

    async def consume_reservation(
        self, reserved_usd: float, usage: Optional[Usage]
    ) -> None:
        self.steps.append("settle")
        await super().consume_reservation(reserved_usd, usage)

    async def release_reservation(self, estimated_usd: float) -> None:
        self.steps.append("release")
        await super().release_reservation(estimated_usd)

    def settled_once(self, usd: float) -> bool:
        return self.session_spent_usd == usd and self.reserved_usd == 0.0


class TestOneInvocationEvent:
    def test_a_reply_publishes_one_with_the_replys_usage(self) -> None:
        model = ChatModel(_Yields())
        heard = _Heard(model)
        reply = _call("ainvoke", model, HELLO)
        (event,) = heard.invocations
        assert event.outcome is ModelInvocationOutcome.COMPLETED
        assert event.usage == reply.usage == USAGE
        assert event.message_count == len(HELLO)
        assert (event.provider, event.model_name) == ("scripted", "scripted")
        assert event.error_type is None

    def test_a_reply_with_no_usage_publishes_none(self) -> None:
        model = ChatModel(_Yields(ModelFinished(Message.assistant("Hello"))))
        heard = _Heard(model)
        _call("ainvoke", model, HELLO)
        (event,) = heard.invocations
        assert event.outcome is ModelInvocationOutcome.COMPLETED
        assert event.usage is None

    def test_a_failure_publishes_one_failed_naming_its_type(self) -> None:
        model = ChatModel(_Yields(ConnectionError("down")))
        heard = _Heard(model)
        with pytest.raises(DegradedResponse):
            _call("ainvoke", model, HELLO)
        (event,) = heard.invocations
        assert event.outcome is ModelInvocationOutcome.FAILED
        assert event.error_type == "DegradedResponse"
        assert event.usage is None

    def test_a_billed_failure_publishes_its_usage(self) -> None:
        model = ChatModel(_Yields(_billed()))
        heard = _Heard(model)
        with pytest.raises(DegradedResponse):
            _call("ainvoke", model, HELLO)
        (event,) = heard.invocations
        assert event.outcome is ModelInvocationOutcome.FAILED
        assert event.usage == USAGE

    @pytest.mark.parametrize("entry", ENTRIES)
    @pytest.mark.parametrize(
        "messages",
        [
            [Message.user("a"), Message.system("late")],
            [Message.user("a"), Message.tool_result("c1", "out")],
        ],
        ids=["a late system message", "a tool turn"],
    )
    def test_a_refused_message_publishes_none(
        self, entry: str, messages: List[Message]
    ) -> None:
        adapter = _Yields()
        model = ChatModel(adapter)
        heard = _Heard(model)
        with pytest.raises(ConfigurationError):
            _call(entry, model, messages)
        assert heard.invocations == []
        assert heard.requests == []
        assert adapter.generated == 0

    def test_a_reply_whose_usage_read_raises_still_publishes_one(self) -> None:
        class _HostileReply(Message):
            def __getattribute__(self, name: str) -> Any:
                if name == "usage":
                    raise RuntimeError("hostile usage")
                return super().__getattribute__(name)

        model = ChatModel(_Yields(ModelFinished(_HostileReply.assistant("Hello"))))
        heard = _Heard(model)
        with pytest.raises(DegradedResponse):
            _call("ainvoke", model, HELLO)
        (event,) = heard.invocations
        assert event.outcome is ModelInvocationOutcome.FAILED


class TestOneRequestEvent:
    @pytest.mark.parametrize("entry", ENTRIES)
    def test_it_states_the_callers_digest_and_the_models_identity(
        self, entry: str
    ) -> None:
        model = ChatModel(_Yields())
        heard = _Heard(model)
        _call(entry, model, HELLO)
        (event,) = heard.requests
        assert event.request_digest == request_digest(HELLO)
        assert (event.provider, event.model_name) == ("scripted", "scripted")
        assert event.rendered is None
        assert event.response_schema_digest is None

    def test_it_joins_its_invocation_on_a_reply(self) -> None:
        model = ChatModel(_Yields())
        heard = _Heard(model)
        _call("ainvoke", model, HELLO)
        (request,) = heard.requests
        (invocation,) = heard.invocations
        assert request.request_digest == invocation.request_digest
        assert (request.provider, request.model_name) == (
            invocation.provider,
            invocation.model_name,
        )

    @pytest.mark.parametrize(
        "steps",
        [
            (ConnectionError("down"),),
            (TextDelta("a"), ConnectionError("down")),
        ],
        ids=["before its first event", "after its first event"],
    )
    def test_it_joins_its_invocation_on_a_failure(self, steps: Tuple[Any, ...]) -> None:
        model = ChatModel(_Yields(*steps))
        heard = _Heard(model)
        with pytest.raises(DegradedResponse):
            _call("ainvoke", model, HELLO)
        (request,) = heard.requests
        (invocation,) = heard.invocations
        assert invocation.outcome is ModelInvocationOutcome.FAILED
        assert request.request_digest == invocation.request_digest
        assert request.request_digest == request_digest(HELLO)

    @pytest.mark.parametrize("entry", ENTRIES)
    @pytest.mark.parametrize(
        "messages",
        [
            [
                Message.system("s"),
                Message.user("a"),
                Message.assistant("b"),
                Message.user("c"),
            ],
            [Message.system("s"), Message.system("t"), Message.user("a")],
            [
                Message.user("a"),
                Message(
                    role="assistant", content=(ToolCallBlock("c1", "t", {"x": 1}),)
                ),
                Message.tool_result("c1", "out"),
                Message.user("b"),
            ],
        ],
        ids=["each turn in place", "a leading run of system", "a paired tool turn"],
    )
    def test_its_roles_are_the_requests_in_order(
        self, entry: str, messages: List[Message]
    ) -> None:
        model = ChatModel(_Yields(tool_results=True))
        heard = _Heard(model)
        _call(entry, model, messages)
        (event,) = heard.requests
        assert event.roles == tuple(message.role for message in messages)

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_roles_outside_the_vocabulary_reach_no_transport_and_no_event(
        self, entry: str
    ) -> None:
        class _ForeignRoles(_Yields):
            def prepare(
                self, request: ModelRequest, *, stream: bool
            ) -> PreparedRequest:
                return PreparedRequest(request, ("human",))  # pyright: ignore[reportArgumentType]

        adapter = _ForeignRoles()
        model = ChatModel(adapter)
        heard = _Heard(model)
        with pytest.raises(ConfigurationError, match="Role vocabulary"):
            _call(entry, model, HELLO)
        assert heard.requests == []
        assert adapter.generated == 0

    def test_with_capture_on_it_carries_the_rendered_text(self) -> None:
        model = ChatModel(_Yields(), capture_rendered_prompt=True)
        heard = _Heard(model)
        _call("ainvoke", model, HELLO)
        (event,) = heard.requests
        assert isinstance(event.rendered, str)


class TestEveryBoundBus:
    @pytest.mark.parametrize("entry", ENTRIES)
    def test_each_hears_the_same_events_each_once(self, entry: str) -> None:
        model = ChatModel(_Yields())
        first, second = _Heard(model), _Heard(model)
        _call(entry, model, HELLO)
        assert first.all
        assert [id(event) for event in first.all] == [id(e) for e in second.all]
        assert len({id(event) for event in first.all}) == len(first.all)

    def test_a_bus_bound_twice_hears_each_event_once(self) -> None:
        model = ChatModel(_Yields())
        heard = _Heard(model)
        model.bind_event_bus(heard.bus)
        _call("ainvoke", model, HELLO)
        assert len(heard.requests) == 1
        assert len(heard.invocations) == 1

    def test_a_bus_bound_twice_and_unbound_once_hears_each_event_once(self) -> None:
        model = ChatModel(_Yields())
        heard = _Heard(model)
        model.bind_event_bus(heard.bus)
        model.unbind_event_bus(heard.bus)
        _call("ainvoke", model, HELLO)
        assert len(heard.requests) == 1
        assert len(heard.invocations) == 1

    def test_a_bus_bound_twice_is_unbound_by_two_unbinds(self) -> None:
        model = ChatModel(_Yields())
        heard = _Heard(model)
        model.bind_event_bus(heard.bus)
        model.unbind_event_bus(heard.bus)
        model.unbind_event_bus(heard.bus)
        _call("ainvoke", model, HELLO)
        assert heard.all == []

    def test_an_unbound_bus_hears_nothing_and_the_other_still_hears(self) -> None:
        model = ChatModel(_Yields())
        kept, left = _Heard(model), _Heard(model)
        model.unbind_event_bus(left.bus)
        _call("ainvoke", model, HELLO)
        assert left.all == []
        assert len(kept.all) == 2

    def test_a_bus_that_raises_keeps_no_event_from_the_next(self) -> None:
        class _Raises(AgentEventBus):
            def emit(self, event: Any) -> None:
                raise RuntimeError("no delivery today")

        model = ChatModel(_Yields())
        model.bind_event_bus(_Raises())
        heard = _Heard(model)
        _call("ainvoke", model, HELLO)
        assert len(heard.all) == 2

    def test_unbinding_a_bus_never_bound_does_nothing(self) -> None:
        model = ChatModel(_Yields())
        heard = _Heard(model)
        model.unbind_event_bus(AgentEventBus())
        _call("ainvoke", model, HELLO)
        assert len(heard.all) == 2


def _denying() -> SecurityManager:
    return SecurityManager(
        LocalWorkspace(),
        capability_bag=CapabilityBag.from_grants(models=["another-model"]),
    )


# Each refusal: the messages and the call's options.
REFUSED = {
    "a late system message": ([Message.user("a"), Message.system("b")], {}),
    "a transport setting": (HELLO, {"timeout": 1}),
    "an option not declared": (HELLO, {"temperature": 0.1}),
    "a schema not declared": (HELLO, {"response_schema": {"type": "object"}}),
    "images with no input_media": (
        [Message(role="user", content=(MediaBlock("image/png", b"bytes"),))],
        {},
    ),
}


class TestARefusalReservesNothing:
    @pytest.mark.parametrize("entry", ENTRIES)
    @pytest.mark.parametrize("name", list(REFUSED))
    def test_a_gate_refusal(self, entry: str, name: str) -> None:
        messages, options = REFUSED[name]
        budget = _RecordingBudget()
        adapter = _Yields()
        with cost_budget_scope(budget), pytest.raises(ConfigurationError):
            _call(entry, ChatModel(adapter), messages, **options)
        assert budget.steps == []
        assert budget.settled_once(0.0)
        assert adapter.generated == 0

    @pytest.mark.parametrize("entry", ENTRIES)
    def test_a_capability_refusal(self, entry: str) -> None:
        budget = _RecordingBudget()
        adapter = _Yields()
        with cost_budget_scope(budget), security_manager_scope(_denying()):
            with pytest.raises(CapabilityDeniedError):
                _call(entry, ChatModel(adapter), HELLO)
        assert budget.steps == []
        assert adapter.generated == 0

    @pytest.mark.parametrize("name", list(REFUSED))
    def test_a_consumed_stream_that_is_refused_reserves_nothing(
        self, name: str
    ) -> None:
        messages, options = REFUSED[name]
        budget = _RecordingBudget()
        adapter = _Yields()
        with cost_budget_scope(budget), pytest.raises(ConfigurationError):
            _consume(ChatModel(adapter), messages, **options)
        assert budget.steps == []
        assert budget.settled_once(0.0)
        assert adapter.generated == 0


class TestABilledRefusalIsChargedOnce:
    def test_on_a_reply(self) -> None:
        budget = _RecordingBudget()
        with cost_budget_scope(budget), pytest.raises(DegradedResponse) as caught:
            _call("ainvoke", ChatModel(_Yields(_billed())), HELLO)
        assert caught.value.usage == USAGE
        assert budget.settled_once(USAGE_USD)

    @pytest.mark.parametrize(
        "steps",
        [
            (_billed(),),
            (TextDelta("a"), _billed()),
            (UsageDelta(SO_FAR), _billed()),
        ],
        ids=[
            "before its first chunk",
            "after a chunk",
            "over a running total, never added to it",
        ],
    )
    def test_on_a_stream(self, steps: Tuple[Any, ...]) -> None:
        budget = _RecordingBudget()
        with cost_budget_scope(budget), pytest.raises(DegradedResponse):
            _consume(ChatModel(_Yields(*steps)), HELLO)
        assert budget.settled_once(USAGE_USD)


def _on_the_loop(
    work: Callable[[], Any], budget: _RecordingBudget
) -> Tuple[int, Optional[BaseException]]:
    """Run an async call under budget; the loop's thread, and what the call raised."""
    caught: List[BaseException] = []

    async def main() -> int:
        with cost_budget_scope(budget):
            try:
                await asyncio.wait_for(work(), BOUND_SECONDS)
            except DegradedResponse as exc:
                caught.append(exc)
        return threading.get_ident()

    loop_thread = asyncio.run(main())
    return loop_thread, caught[0] if caught else None


def _note_ledger_write_threads(monkeypatch: pytest.MonkeyPatch) -> List[int]:
    """The thread of every write of a file ledger, in order."""
    threads: List[int] = []
    real = ledger_module.write_text_atomic

    def noted(*args: Any, **kwargs: Any) -> Path:
        threads.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(ledger_module, "write_text_atomic", noted)
    return threads


class TestLedgerWorkIsOffTheLoop:
    @pytest.mark.parametrize(
        "steps, expected",
        [
            ((_finish(),), {"reserve", "settle"}),
            ((ConnectionError("down"),), {"reserve", "release"}),
            ((_billed(),), {"reserve", "settle"}),
        ],
        ids=["a reply", "a failure", "a billed refusal"],
    )
    def test_on_ainvoke(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        steps: Tuple[Any, ...],
        expected: set,
    ) -> None:
        writes = _note_ledger_write_threads(monkeypatch)
        budget = _RecordingBudget(tmp_path / "day.json")
        model = ChatModel(_Yields(*steps))
        loop_thread, _ = _on_the_loop(lambda: model.ainvoke(HELLO), budget)
        assert set(budget.steps) == expected
        assert len(writes) == len(expected)
        assert loop_thread not in writes

    @pytest.mark.parametrize(
        "steps, expected",
        [
            ((_finish(),), {"reserve", "settle"}),
            ((ConnectionError("down"),), {"reserve", "release"}),
            ((UsageDelta(SO_FAR), ConnectionError("down")), {"reserve", "settle"}),
        ],
        ids=["a reply", "a failure", "a failure after a running total"],
    )
    def test_on_a_consumed_stream(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        steps: Tuple[Any, ...],
        expected: set,
    ) -> None:
        writes = _note_ledger_write_threads(monkeypatch)
        budget = _RecordingBudget(tmp_path / "day.json")
        model = ChatModel(_Yields(*steps))

        def work() -> Any:
            return consume_model_stream(
                model, HELLO, events=None, source=StreamSource.PLANNER
            )

        loop_thread, _ = _on_the_loop(work, budget)
        assert set(budget.steps) == expected
        assert len(writes) == len(expected)
        assert loop_thread not in writes


class _Held(ScriptedAdapter):
    """Holds every reply in a gate, then answers with the request's last turn."""

    def __init__(self, gate: ConcurrencyGate) -> None:
        super().__init__([])
        self.gate = gate

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        assert isinstance(payload, ModelRequest)
        async with self.gate.ahold():
            yield ModelFinished(Message.assistant(payload.messages[-1].text), USAGE)


class TestConcurrentCalls:
    COUNT = 16

    def _requests(self) -> List[List[Message]]:
        return [[Message.user(f"call {index}")] for index in range(self.COUNT)]

    def _check(
        self,
        replies: List[Message],
        requests: List[List[Message]],
        heard: _Heard,
        budget: _RecordingBudget,
        gate: ConcurrencyGate,
    ) -> None:
        assert [reply.text for reply in replies] == [r[0].text for r in requests]
        digests = sorted(request_digest(request) for request in requests)
        assert sorted(e.request_digest for e in heard.invocations) == digests
        assert sorted(e.request_digest for e in heard.requests) == digests
        assert budget.settled_once(self.COUNT * USAGE_USD)
        assert gate.opened

    def test_on_ainvoke_each_has_its_event_and_its_charge(self) -> None:
        gate = ConcurrencyGate(self.COUNT, wait_seconds=BOUND_SECONDS)
        model = ChatModel(_Held(gate))
        heard = _Heard(model)
        budget = _RecordingBudget()
        requests = self._requests()

        async def main() -> List[Message]:
            calls = [model.ainvoke(request) for request in requests]
            return list(await asyncio.gather(*calls))

        with cost_budget_scope(budget):
            replies = asyncio.run(asyncio.wait_for(main(), BOUND_SECONDS * 2))
        self._check(replies, requests, heard, budget, gate)

    def test_from_threads_each_has_its_event_and_its_charge(self) -> None:
        gate = ConcurrencyGate(self.COUNT, wait_seconds=BOUND_SECONDS)
        model = ChatModel(_Held(gate))
        heard = _Heard(model)
        budget = _RecordingBudget()
        requests = self._requests()
        with cost_budget_scope(budget):
            with ThreadPoolExecutor(max_workers=self.COUNT) as pool:
                futures = [
                    pool.submit(
                        contextvars.copy_context().run,
                        asyncio.run,
                        model.ainvoke(request),
                    )
                    for request in requests
                ]
                replies = [
                    future.result(timeout=BOUND_SECONDS * 2) for future in futures
                ]
        self._check(replies, requests, heard, budget, gate)


class _HangsAfter(_Yields):
    """Yields its steps, then waits until its call is cancelled or closed."""

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        self.generated += 1
        for step in self.steps:
            yield step
        await asyncio.Event().wait()
        yield _finish()


_DELIVERED = [
    pytest.param((TextDelta("a"),), None, id="a chunk with no usage"),
    pytest.param((TextDelta("a"), UsageDelta(SO_FAR)), SO_FAR, id="a usage so far"),
]


def _closed_after(model: ChatModel, chunks: int) -> None:
    """Iterate a bare astream for chunks chunks, then close it."""

    async def main() -> None:
        stream = model.astream(HELLO)
        async with aclosing(stream):
            seen = 0
            async for _ in stream:
                seen += 1
                if seen == chunks:
                    break

    asyncio.run(asyncio.wait_for(main(), BOUND_SECONDS))


def _cancelled_after(model: ChatModel, chunks: int) -> None:
    """Iterate a bare astream in a task for chunks chunks, then cancel the task."""

    async def main() -> None:
        reached = asyncio.Event()

        async def drain() -> None:
            seen = 0
            async for _ in model.astream(HELLO):
                seen += 1
                if seen == chunks:
                    reached.set()

        task = asyncio.ensure_future(drain())
        await asyncio.wait_for(reached.wait(), BOUND_SECONDS)
        task.cancel()
        await asyncio.wait({task}, timeout=BOUND_SECONDS)
        assert task.cancelled()

    asyncio.run(asyncio.wait_for(main(), BOUND_SECONDS * 2))


def _charged(budget: CostBudget, model: ChatModel, usage: Optional[Usage]) -> float:
    """What a record carrying usage says the budget charged for HELLO."""

    async def price() -> float:
        floor = await budget.estimate_call_usd(model, HELLO)
        return await budget.cost_usd(usage, floor_usd=floor)

    return asyncio.run(price())


class TestAStreamPublishesOneInvocationEvent:
    def test_a_completed_stream_publishes_one_with_its_usage(self) -> None:
        model = ChatModel(_Yields(TextDelta("Hel"), TextDelta("lo"), _finish()))
        heard = _Heard(model)
        _call("astream", model, HELLO)
        (event,) = heard.invocations
        (request,) = heard.requests
        assert event.outcome is ModelInvocationOutcome.COMPLETED
        assert event.usage == USAGE
        assert event.error_type is None
        assert event.request_digest == request.request_digest
        assert event.message_count == len(HELLO)
        assert (event.provider, event.model_name) == ("scripted", "scripted")

    def test_a_consumed_stream_publishes_one_and_nothing_more(self) -> None:
        model = ChatModel(_Yields(TextDelta("Hel"), _finish()))
        heard = _Heard(model)
        asyncio.run(
            asyncio.wait_for(
                consume_model_stream(
                    model, HELLO, events=heard.bus, source=StreamSource.PLANNER
                ),
                BOUND_SECONDS,
            )
        )
        (event,) = heard.invocations
        assert event.outcome is ModelInvocationOutcome.COMPLETED
        assert event.usage == USAGE

    def test_a_failure_before_a_chunk_publishes_one_failed_with_no_usage(
        self,
    ) -> None:
        budget = _RecordingBudget()
        model = ChatModel(_Yields(ConnectionError("down")))
        heard = _Heard(model)
        with cost_budget_scope(budget), pytest.raises(DegradedResponse):
            _call("astream", model, HELLO)
        (event,) = heard.invocations
        assert event.outcome is ModelInvocationOutcome.FAILED
        assert event.error_type == "DegradedResponse"
        assert event.usage is None
        assert budget.settled_once(0.0)

    @pytest.mark.parametrize("steps, so_far", _DELIVERED)
    def test_a_failure_after_a_chunk_states_what_it_was_charged(
        self, steps: Tuple[Any, ...], so_far: Optional[Usage]
    ) -> None:
        budget = _RecordingBudget()
        model = ChatModel(_Yields(*steps, ConnectionError("down")))
        heard = _Heard(model)
        with cost_budget_scope(budget), pytest.raises(DegradedResponse):
            _call("astream", model, HELLO)
        (event,) = heard.invocations
        assert event.outcome is ModelInvocationOutcome.FAILED
        assert event.usage == (so_far or Usage())
        assert _charged(budget, model, event.usage) == budget.session_spent_usd

    @pytest.mark.parametrize("steps, so_far", _DELIVERED)
    @pytest.mark.parametrize("budgeted", [True, False], ids=["budget", "no budget"])
    def test_a_stream_closed_after_a_chunk_states_what_it_was_charged(
        self, steps: Tuple[Any, ...], so_far: Optional[Usage], budgeted: bool
    ) -> None:
        budget = _RecordingBudget()
        model = ChatModel(_HangsAfter(*steps))
        heard = _Heard(model)
        with cost_budget_scope(budget if budgeted else None):
            _closed_after(model, len(steps))
        (event,) = heard.invocations
        assert event.outcome is ModelInvocationOutcome.FAILED
        assert event.error_type == "GeneratorExit"
        if budgeted:
            assert event.usage == (so_far or Usage())
            assert _charged(budget, model, event.usage) == budget.session_spent_usd
            assert budget.reserved_usd == 0.0
        else:
            assert event.usage == so_far

    @pytest.mark.parametrize("steps, so_far", _DELIVERED)
    @pytest.mark.parametrize("budgeted", [True, False], ids=["budget", "no budget"])
    def test_a_stream_cancelled_after_a_chunk_states_what_it_was_charged(
        self, steps: Tuple[Any, ...], so_far: Optional[Usage], budgeted: bool
    ) -> None:
        budget = _RecordingBudget()
        model = ChatModel(_HangsAfter(*steps))
        heard = _Heard(model)
        with cost_budget_scope(budget if budgeted else None):
            _cancelled_after(model, len(steps))
        (event,) = heard.invocations
        assert event.outcome is ModelInvocationOutcome.FAILED
        assert event.error_type == "CancelledError"
        if budgeted:
            assert event.usage == (so_far or Usage())
            assert _charged(budget, model, event.usage) == budget.session_spent_usd
            assert budget.reserved_usd == 0.0
        else:
            assert event.usage == so_far

    def test_concurrent_streams_each_have_their_event_and_their_charge(
        self,
    ) -> None:
        count = TestConcurrentCalls.COUNT
        gate = ConcurrencyGate(count, wait_seconds=BOUND_SECONDS)
        model = ChatModel(_Held(gate))
        heard = _Heard(model)
        budget = _RecordingBudget()
        requests = [[Message.user(f"call {index}")] for index in range(count)]

        async def text(request: List[Message]) -> Message:
            parts = [chunk.text async for chunk in model.astream(request)]
            return Message.assistant("".join(parts))

        async def main() -> List[Message]:
            return list(await asyncio.gather(*(text(r) for r in requests)))

        with cost_budget_scope(budget):
            replies = asyncio.run(asyncio.wait_for(main(), BOUND_SECONDS * 2))
        TestConcurrentCalls()._check(replies, requests, heard, budget, gate)
