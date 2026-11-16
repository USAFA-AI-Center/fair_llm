# tests/core/test_chat_model_stream_budget.py
"""What ChatModel.astream charges, and what consume_model_stream publishes.

A stream holds its budget in ChatModel, so a bare async for over astream is charged
as an agent's stream is. consume_model_stream only drives the iterator and publishes.
"""

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator, List, Optional, Tuple

import pytest

from fairlib.core import streaming
from fairlib.core.budget import (
    BudgetScope,
    CostBudget,
    CostRates,
    cost_budget_scope,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.config import settings
from fairlib.core.errors import (
    AdapterError,
    BudgetExceededError,
    ConfigurationError,
    DegradedResponse,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelInvocationEvent,
    ModelRequestEvent,
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.message import Message, Usage
from fairlib.core.model_events import (
    ModelFinished,
    TextDelta,
    ThinkingDelta,
    ToolCallDelta,
    UsageDelta,
)
from fairlib.core.streaming import consume_model_stream
from tests.core.ledger_gate import gated_ledger_write
from tests.fake_adapter import FakeAdapter

BOUND_SECONDS = 10
RATES = CostRates(usd_per_prompt_token=1.0, usd_per_completion_token=1.0)
# Six tokens by the fake's estimate, which is the reservation at these rates.
HELLO = [Message.user("Hello there, my good friend")]
ESTIMATE_USD = 6.0
USAGE = Usage(prompt_tokens=3, completion_tokens=2)
USAGE_USD = 5.0
SO_FAR = Usage(prompt_tokens=1, completion_tokens=1)
SO_FAR_USD = 2.0


def _failure(usage: Optional[Usage] = None) -> DegradedResponse:
    return DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE,
        "the call failed",
        provider="fake",
        usage=usage,
    )


def _reply() -> Tuple[Any, ...]:
    return (
        TextDelta("Hel"),
        TextDelta("lo"),
        ModelFinished(Message.assistant(""), USAGE),
    )


class _Counted(CostBudget):
    """A budget that counts each step it takes on a reservation."""

    def __init__(
        self, ledger: Optional[Path] = None, *, session_usd_ceiling: float = 0.0
    ) -> None:
        super().__init__(
            session_usd_ceiling=session_usd_ceiling,
            pricing=RATES,
            ledger=FileCostLedger(ledger) if ledger is not None else None,
        )
        self.reserves = 0
        self.charges = 0
        self.releases = 0

    async def reserve_before_model(self, *args: Any, **kwargs: Any) -> float:
        self.reserves += 1
        return await super().reserve_before_model(*args, **kwargs)

    async def consume_reservation(
        self, reserved_usd: float, usage: Optional[Usage]
    ) -> None:
        self.charges += 1
        await super().consume_reservation(reserved_usd, usage)

    async def settle_usage(
        self, usage: Optional[Usage], *, floor_usd: float = 0.0
    ) -> None:
        self.charges += 1
        await super().settle_usage(usage, floor_usd=floor_usd)

    async def release_reservation(self, estimated_usd: float) -> None:
        self.releases += 1
        await super().release_reservation(estimated_usd)


class _FailedSettle(FakeAdapter):
    """The adapter's settle fails as a transport does."""

    async def settle(self) -> None:
        raise ConnectionError("down")


class _Hangs(FakeAdapter):
    """Yields the events it is given, says so, and waits for ever."""

    def __init__(self, *events: Any) -> None:
        super().__init__()
        self._events = events
        self.yielded = asyncio.Event()

    async def generate(self, payload: object) -> AsyncIterator[Any]:
        for event in self._events:
            yield event
        self.yielded.set()
        await asyncio.Event().wait()


class _CancelsItself(FakeAdapter):
    """Yields the events it is given and raises a CancelledError of its own."""

    def __init__(self, *events: Any) -> None:
        super().__init__()
        self._events = events

    async def generate(self, payload: object) -> AsyncIterator[Any]:
        for event in self._events:
            yield event
        raise asyncio.CancelledError()


async def _drain(model: ChatModel, **options: Any) -> List[Message]:
    return [chunk async for chunk in model.astream(HELLO, **options)]


def _bare(model: ChatModel, budget: CostBudget, **options: Any) -> List[Message]:
    """A stream iterated by hand under a scope, with no helper around it."""

    async def run() -> List[Message]:
        with cost_budget_scope(budget):
            return await asyncio.wait_for(_drain(model, **options), BOUND_SECONDS)

    return asyncio.run(run())


class _Heard:
    """A bus for a consumed stream and its model, with the events it heard."""

    def __init__(self) -> None:
        self.bus = AgentEventBus()
        self.starts: List[ModelStreamStartEvent] = []
        self.ends: List[ModelStreamEndEvent] = []
        self.records: List[ModelInvocationEvent] = []
        self.bus.subscribe(ModelStreamStartEvent, self.starts.append)
        self.bus.subscribe(ModelStreamEndEvent, self.ends.append)
        self.bus.subscribe(ModelInvocationEvent, self.records.append)


class _Interrupt(BaseException):
    """What a subscriber lets escape past the stream's handlers."""


class _RaisesOnStart(AgentEventBus):
    """A bus whose delivery of a start event raises."""

    def __init__(self, raised: Any) -> None:
        super().__init__()
        self._raised = raised

    def emit(self, event: Any) -> None:
        if isinstance(event, ModelStreamStartEvent):
            raise self._raised("the start event was not delivered")
        super().emit(event)


class _RaisesOnAChunk(AgentEventBus):
    """A bus whose delivery of a chunk event raises."""

    def emit(self, event: Any) -> None:
        if isinstance(event, ModelStreamChunkEvent):
            raise ValueError("the chunk event was not delivered")
        super().emit(event)


def _consume(
    model: ChatModel, budget: Optional[CostBudget], heard: _Heard, **options: Any
) -> streaming.StreamResult:
    model.bind_event_bus(heard.bus)

    async def run() -> streaming.StreamResult:
        with cost_budget_scope(budget):
            return await asyncio.wait_for(
                consume_model_stream(
                    model,
                    HELLO,
                    events=heard.bus,
                    source=StreamSource.PLANNER,
                    generation_options=options,
                ),
                BOUND_SECONDS,
            )

    return asyncio.run(run())


def _day_total(ledger: Path) -> float:
    return asyncio.run(CostBudget(ledger=FileCostLedger(ledger)).day_spent_usd())


class TestABareStreamIsCharged:
    def test_its_usage_with_no_helper_called(self) -> None:
        budget = _Counted()
        chunks = _bare(ChatModel(FakeAdapter(_reply())), budget)
        assert "".join(chunk.text for chunk in chunks) == "Hello"
        assert budget.session_spent_usd == USAGE_USD
        assert budget.reserved_usd == 0.0
        assert (budget.reserves, budget.charges, budget.releases) == (1, 1, 0)

    def test_on_a_day_ledger_too(self, tmp_path: Path) -> None:
        ledger = tmp_path / "day.json"
        _bare(ChatModel(FakeAdapter(_reply())), _Counted(ledger))
        assert _day_total(ledger) == USAGE_USD

    def test_it_holds_its_estimate_while_it_runs(self) -> None:
        budget = _Counted()
        model = ChatModel(FakeAdapter(_reply()))
        held: List[float] = []

        async def run() -> None:
            with cost_budget_scope(budget):
                async for _ in model.astream(HELLO):
                    held.append(budget.reserved_usd)

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert held and all(amount == ESTIMATE_USD for amount in held)
        assert budget.reserved_usd == 0.0

    def test_with_no_usage_it_is_charged_its_estimate(self) -> None:
        budget = _Counted()
        _bare(ChatModel(FakeAdapter("Hello")), budget)
        assert budget.session_spent_usd == ESTIMATE_USD
        assert budget.reserved_usd == 0.0

    def test_no_budget_in_force_is_charged_nothing(self) -> None:
        chunks = asyncio.run(
            asyncio.wait_for(_drain(ChatModel(FakeAdapter(_reply()))), BOUND_SECONDS)
        )
        assert "".join(chunk.text for chunk in chunks) == "Hello"

    def test_a_consumed_stream_is_charged_the_same_and_once(self) -> None:
        budget = _Counted()
        result = _consume(ChatModel(FakeAdapter(_reply())), budget, _Heard())
        assert result.usage == USAGE
        assert budget.session_spent_usd == USAGE_USD
        assert budget.reserved_usd == 0.0
        assert (budget.reserves, budget.charges, budget.releases) == (1, 1, 0)

    def test_a_resent_stream_holds_one_reservation_and_takes_one_charge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.llm, "retry_backoff_seconds", 0.001)
        budget = _Counted()
        retryable = DegradedResponse.for_kind(
            DegradedResponse.Kind.SERVER_ERROR, "the call failed", provider="fake"
        )
        adapter = FakeAdapter([retryable, _reply()])
        chunks = _bare(ChatModel(adapter, max_retries=1), budget)
        assert "".join(chunk.text for chunk in chunks) == "Hello"
        assert len(adapter.requests) == 2
        assert (budget.reserves, budget.charges, budget.releases) == (1, 1, 0)
        assert budget.session_spent_usd == USAGE_USD
        assert budget.reserved_usd == 0.0

    def test_two_at_once_each_take_their_own_charge(self) -> None:
        budget = _Counted()
        model = ChatModel(FakeAdapter(_reply()))

        async def run() -> None:
            with cost_budget_scope(budget):
                await asyncio.gather(_drain(model), _drain(model))

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert budget.session_spent_usd == 2 * USAGE_USD
        assert budget.reserved_usd == 0.0


class TestAStreamTheGatesRefuseHoldsNothing:
    def test_a_refused_request_reserves_nothing(self) -> None:
        budget = _Counted()
        model = ChatModel(FakeAdapter(_reply()))
        with pytest.raises(ConfigurationError):
            _bare(model, budget, not_an_option=1)
        assert budget.reserves == 0
        assert budget.reserved_usd == 0.0

    def test_a_request_both_over_budget_and_refused_is_refused_for_the_request(
        self,
    ) -> None:
        budget = _Counted(session_usd_ceiling=0.5)
        model = ChatModel(FakeAdapter(_reply()))
        with pytest.raises(ConfigurationError, match="not_an_option"):
            _bare(model, budget, not_an_option=1)
        assert budget.reserves == 0

    def test_a_request_only_over_budget_is_refused_before_the_transport(self) -> None:
        budget = _Counted(session_usd_ceiling=0.5)
        adapter = FakeAdapter(_reply())
        with pytest.raises(BudgetExceededError):
            _bare(ChatModel(adapter), budget)
        assert adapter.requests == []
        assert budget.reserved_usd == 0.0

    def test_a_failed_settle_reserves_nothing_and_an_empty_budget_hides_it_not(
        self,
    ) -> None:
        budget = _Counted(session_usd_ceiling=0.5)
        with pytest.raises(DegradedResponse):
            _bare(ChatModel(_FailedSettle(_reply())), budget)
        assert budget.reserves == 0


class TestAFailedStream:
    @pytest.mark.parametrize(
        "steps",
        [(_failure(USAGE),), (TextDelta("Hel"), _failure(USAGE))],
        ids=["before a chunk", "after a chunk"],
    )
    def test_carrying_a_usage_is_charged_it_once(self, steps: Tuple[Any, ...]) -> None:
        budget = _Counted()
        with pytest.raises(DegradedResponse):
            _bare(ChatModel(FakeAdapter(steps)), budget)
        assert budget.session_spent_usd == USAGE_USD
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)

    def test_after_a_usage_delta_carries_it_and_is_charged_it(self) -> None:
        budget = _Counted()
        failure = _failure()
        steps = (TextDelta("Hel"), UsageDelta(SO_FAR), failure)
        with pytest.raises(DegradedResponse) as caught:
            _bare(ChatModel(FakeAdapter(steps)), budget)
        assert caught.value is failure
        assert caught.value.usage == SO_FAR
        assert budget.session_spent_usd == SO_FAR_USD
        assert budget.reserved_usd == 0.0

    def test_keeps_a_usage_of_its_own_over_a_usage_delta(self) -> None:
        budget = _Counted()
        steps = (UsageDelta(SO_FAR), _failure(USAGE))
        with pytest.raises(DegradedResponse) as caught:
            _bare(ChatModel(FakeAdapter(steps)), budget)
        assert caught.value.usage == USAGE
        assert budget.session_spent_usd == USAGE_USD


def _raw() -> ConnectionError:
    return ConnectionError("down")


def _retryable() -> DegradedResponse:
    return DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "the call failed", provider="fake"
    )


class _RefusesAWrite(DegradedResponse):
    """A plugin's failure whose usage cannot be written once it is built."""

    def __init__(self) -> None:
        self._built = False
        super().__init__("the call failed", provider="fake")
        self._built = True

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "usage" and self._built:
            raise PermissionError("usage cannot be written")
        super().__setattr__(name, value)


class _RefusesARead(DegradedResponse):
    """A plugin's failure whose usage cannot be read."""

    @property
    def usage(self) -> Optional[Usage]:
        raise PermissionError("usage cannot be read")

    @usage.setter
    def usage(self, value: Optional[Usage]) -> None:
        pass


class _RefusesThatUsage:
    """A pricing that prices the estimate and refuses SO_FAR with what it is given."""

    def __init__(self, refusal: Exception) -> None:
        self._refusal = refusal

    async def __call__(self, usage: Usage) -> float:
        if usage == SO_FAR:
            raise self._refusal
        return await RATES(usage)


def _caught(
    model: ChatModel, budget: Optional[CostBudget], kind: Any = DegradedResponse
) -> Any:
    """The failure a bare stream raises under budget."""

    async def run() -> None:
        with cost_budget_scope(budget):
            await asyncio.wait_for(_drain(model), BOUND_SECONDS)

    with pytest.raises(kind) as caught:
        asyncio.run(run())
    return caught.value


# Each row builds its failure anew, since a call writes on the failure it raises.
_AFTER_A_CHUNK = [
    pytest.param(
        lambda: (TextDelta("Hel"), _failure()),
        ESTIMATE_USD,
        Usage(),
        None,
        id="a text chunk and no usage",
    ),
    pytest.param(
        lambda: (ThinkingDelta("Hm"), _failure()),
        ESTIMATE_USD,
        Usage(),
        None,
        id="a thinking chunk and no usage",
    ),
    pytest.param(
        lambda: (TextDelta("Hel"), _raw()),
        ESTIMATE_USD,
        Usage(),
        None,
        id="a raw failure classified",
    ),
    pytest.param(
        lambda: (TextDelta("Hel"), UsageDelta(SO_FAR), _failure()),
        SO_FAR_USD,
        SO_FAR,
        SO_FAR,
        id="a usage delta",
    ),
    pytest.param(
        lambda: (UsageDelta(SO_FAR), _failure()),
        SO_FAR_USD,
        SO_FAR,
        SO_FAR,
        id="only a usage delta",
    ),
    pytest.param(
        lambda: (UsageDelta(SO_FAR), _raw()),
        SO_FAR_USD,
        SO_FAR,
        SO_FAR,
        id="a usage delta and a raw failure",
    ),
    pytest.param(
        lambda: (TextDelta("Hel"), _failure(USAGE)),
        USAGE_USD,
        USAGE,
        USAGE,
        id="a usage of its own",
    ),
]

_BEFORE_A_CHUNK = [
    pytest.param(lambda: (_failure(),), id="a failure"),
    pytest.param(lambda: (_raw(),), id="a raw failure classified"),
    pytest.param(lambda: (TextDelta(""), _failure()), id="an empty delta, no chunk"),
    pytest.param(
        lambda: (ToolCallDelta("c1", "tool", "{"), _failure()),
        id="a tool call fragment, no chunk",
    ),
]

_BREAKS_AFTER_A_CHUNK = [
    pytest.param(
        (TextDelta("Hel"),), ESTIMATE_USD, Usage(), None, id="no finish and no usage"
    ),
    pytest.param(
        (TextDelta("Hel"), UsageDelta(SO_FAR)),
        SO_FAR_USD,
        SO_FAR,
        SO_FAR,
        id="no finish and a usage",
    ),
    pytest.param(
        (ThinkingDelta("Hm"), ModelFinished(Message.assistant("")), TextDelta("x")),
        ESTIMATE_USD,
        Usage(),
        None,
        id="a delta after the finish",
    ),
    pytest.param(
        (
            TextDelta("Hel"),
            ToolCallDelta("c1", "tool", "{"),
            ModelFinished(Message.assistant("")),
        ),
        ESTIMATE_USD,
        Usage(),
        None,
        id="a finish it refused",
    ),
]


class TestAStreamThatFailsAfterAChunk:
    @pytest.mark.parametrize("ledgered", [False, True], ids=["no ledger", "a ledger"])
    @pytest.mark.parametrize("steps, charged, usage, _", _AFTER_A_CHUNK)
    def test_is_charged_once_and_its_failure_says_what(
        self,
        tmp_path: Path,
        ledgered: bool,
        steps: Any,
        charged: float,
        usage: Usage,
        _: Any,
    ) -> None:
        ledger = tmp_path / "day.json" if ledgered else None
        budget = _Counted(ledger)
        failure = _caught(ChatModel(FakeAdapter(steps())), budget)
        assert failure.usage == usage
        assert budget.session_spent_usd == charged
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)
        if ledger is not None:
            assert _day_total(ledger) == charged

    @pytest.mark.parametrize("steps, _, __, usage", _AFTER_A_CHUNK)
    def test_with_no_budget_in_force_its_failure_says_what_the_chunks_said(
        self, steps: Any, _: Any, __: Any, usage: Optional[Usage]
    ) -> None:
        failure = _caught(ChatModel(FakeAdapter(steps())), None)
        assert failure.usage == usage

    @pytest.mark.parametrize("steps, charged, usage, _", _AFTER_A_CHUNK)
    def test_a_consumed_one_records_what_it_was_charged(
        self, steps: Any, charged: float, usage: Usage, _: Any
    ) -> None:
        heard = _Heard()
        budget = _Counted()
        with pytest.raises(DegradedResponse):
            _consume(ChatModel(FakeAdapter(steps())), budget, heard)
        (end,) = heard.ends
        (record,) = heard.records
        assert end.finish_reason is StreamFinishReason.DEGRADED
        assert record.usage == usage
        assert budget.session_spent_usd == charged
        assert (
            asyncio.run(budget.cost_usd(record.usage, floor_usd=ESTIMATE_USD))
            == charged
        )
        assert (budget.charges, budget.releases) == (1, 0)

    @pytest.mark.parametrize("steps, _, __, usage", _AFTER_A_CHUNK)
    def test_a_consumed_one_with_no_budget_records_what_the_chunks_said(
        self, steps: Any, _: Any, __: Any, usage: Optional[Usage]
    ) -> None:
        heard = _Heard()
        with pytest.raises(DegradedResponse):
            _consume(ChatModel(FakeAdapter(steps())), None, heard)
        (end,) = heard.ends
        (record,) = heard.records
        assert end.finish_reason is StreamFinishReason.DEGRADED
        assert record.usage == usage

    @pytest.mark.parametrize(
        "events, charged, usage",
        [
            ((TextDelta("Hel"),), ESTIMATE_USD, Usage()),
            ((TextDelta("Hel"), UsageDelta(SO_FAR)), SO_FAR_USD, SO_FAR),
        ],
        ids=["no usage", "a usage"],
    )
    @pytest.mark.parametrize("ledgered", [False, True], ids=["no ledger", "a ledger"])
    def test_by_its_timeout_is_charged_once(
        self,
        tmp_path: Path,
        ledgered: bool,
        events: Tuple[Any, ...],
        charged: float,
        usage: Usage,
    ) -> None:
        ledger = tmp_path / "day.json" if ledgered else None
        budget = _Counted(ledger)
        failure = _caught(ChatModel(_Hangs(*events), timeout=0.05), budget)
        assert failure.kind is DegradedResponse.Kind.TIMEOUT
        assert failure.usage == usage
        assert budget.session_spent_usd == charged
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)
        if ledger is not None:
            assert _day_total(ledger) == charged

    def test_by_its_timeout_with_no_budget_says_no_hold_was_charged(self) -> None:
        heard = _Heard()
        model = ChatModel(_Hangs(TextDelta("Hel")), timeout=0.05)
        with pytest.raises(DegradedResponse) as caught:
            _consume(model, None, heard)
        assert caught.value.usage is None
        (end,) = heard.ends
        (record,) = heard.records
        assert record.usage is None

    @pytest.mark.parametrize("ledgered", [False, True], ids=["no ledger", "a ledger"])
    def test_by_its_timeout_again_and_again_is_refused_at_a_ceiling(
        self, tmp_path: Path, ledgered: bool
    ) -> None:
        ledger = tmp_path / "day.json" if ledgered else None
        budget = _Counted(ledger, session_usd_ceiling=15.0)
        model = ChatModel(_Hangs(TextDelta("Hel")), timeout=0.02)
        served: List[int] = []

        async def run() -> None:
            with cost_budget_scope(budget), pytest.raises(BudgetExceededError):
                for number in range(50):
                    with pytest.raises(DegradedResponse):
                        await _drain(model)
                    served.append(number)

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert len(served) == 2
        assert budget.session_spent_usd == 2 * ESTIMATE_USD
        assert budget.reserved_usd == 0.0
        if ledger is not None:
            assert _day_total(ledger) == 2 * ESTIMATE_USD

    @pytest.mark.parametrize("ledgered", [False, True], ids=["no ledger", "a ledger"])
    @pytest.mark.parametrize("steps, charged, _, __", _BREAKS_AFTER_A_CHUNK)
    def test_by_a_contract_break_is_charged_once(
        self,
        tmp_path: Path,
        ledgered: bool,
        steps: Tuple[Any, ...],
        charged: float,
        _: Any,
        __: Any,
    ) -> None:
        ledger = tmp_path / "day.json" if ledgered else None
        budget = _Counted(ledger)
        failure = _caught(ChatModel(FakeAdapter(steps)), budget, AdapterError)
        assert type(failure) is AdapterError
        assert budget.session_spent_usd == charged
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)
        if ledger is not None:
            assert _day_total(ledger) == charged

    @pytest.mark.parametrize("steps, charged, usage, bare", _BREAKS_AFTER_A_CHUNK)
    @pytest.mark.parametrize("budgeted", [True, False], ids=["a budget", "no budget"])
    def test_by_a_contract_break_consumed_records_what_it_was_charged(
        self,
        budgeted: bool,
        steps: Tuple[Any, ...],
        charged: float,
        usage: Usage,
        bare: Optional[Usage],
    ) -> None:
        heard = _Heard()
        budget = _Counted() if budgeted else None
        with pytest.raises(AdapterError):
            _consume(ChatModel(FakeAdapter(steps)), budget, heard)
        (end,) = heard.ends
        (record,) = heard.records
        assert end.finish_reason is StreamFinishReason.ERROR
        assert record.usage == (usage if budgeted else bare)
        if budget is not None:
            assert budget.session_spent_usd == charged
            assert (budget.charges, budget.releases) == (1, 0)

    def test_after_a_chunk_is_not_resent(self) -> None:
        budget = _Counted()
        adapter = FakeAdapter([(TextDelta("Hel"), _retryable()), _reply()])
        failure = _caught(ChatModel(adapter, max_retries=3), budget)
        assert failure.usage == Usage()
        assert len(adapter.requests) == 1
        assert budget.session_spent_usd == ESTIMATE_USD
        assert (budget.reserves, budget.charges, budget.releases) == (1, 1, 0)

    def test_after_only_a_usage_chunk_is_not_resent(self) -> None:
        budget = _Counted()
        adapter = FakeAdapter([(UsageDelta(SO_FAR), _retryable()), _reply()])
        failure = _caught(ChatModel(adapter, max_retries=3), budget)
        assert failure.usage == SO_FAR
        assert len(adapter.requests) == 1
        assert budget.session_spent_usd == SO_FAR_USD
        assert (budget.reserves, budget.charges, budget.releases) == (1, 1, 0)

    @pytest.mark.parametrize(
        "refused", [_RefusesAWrite, _RefusesARead], ids=["a write", "a read"]
    )
    @pytest.mark.parametrize("budgeted", [True, False], ids=["a budget", "no budget"])
    def test_a_plugins_failure_that_refuses_its_usage_is_still_what_reaches_the_caller(
        self, refused: Any, budgeted: bool
    ) -> None:
        budget = _Counted() if budgeted else None
        raised = refused("the call failed") if refused is _RefusesARead else refused()
        steps = (TextDelta("Hel"), raised)
        failure = _caught(ChatModel(FakeAdapter(steps)), budget)
        assert failure is raised
        if budget is not None:
            assert budget.session_spent_usd == ESTIMATE_USD
            assert budget.reserved_usd == 0.0
            assert (budget.charges, budget.releases) == (1, 0)

    def test_a_plugins_failure_that_refuses_a_write_before_a_chunk_is_released(
        self,
    ) -> None:
        budget = _Counted()
        raised = _RefusesAWrite()
        failure = _caught(ChatModel(FakeAdapter((raised,))), budget)
        assert failure is raised
        assert budget.session_spent_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)

    def test_a_retryable_plugin_failure_that_refuses_a_read_is_what_a_stream_raises(
        self,
    ) -> None:
        budget = _Counted()
        raised = _RefusesARead("the call failed", kind=DegradedResponse.Kind.TIMEOUT)
        failure = _caught(ChatModel(FakeAdapter((raised,)), max_retries=0), budget)
        assert failure is raised
        assert budget.session_spent_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)

    def test_a_retryable_plugin_failure_that_refuses_a_read_is_what_ainvoke_raises(
        self,
    ) -> None:
        budget = _Counted()
        raised = _RefusesARead("the call failed", kind=DegradedResponse.Kind.TIMEOUT)

        async def run() -> None:
            with cost_budget_scope(budget):
                await ChatModel(FakeAdapter((raised,)), max_retries=0).ainvoke(HELLO)

        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert caught.value is raised
        assert budget.session_spent_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)

    def test_a_retryable_plugin_failure_that_refuses_a_read_states_no_charge_so_is_resent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.llm, "retry_backoff_seconds", 0.001)
        budget = _Counted()
        last = _RefusesARead("the last failed", kind=DegradedResponse.Kind.TIMEOUT)
        adapter = FakeAdapter(
            [
                _RefusesARead("the first failed", kind=DegradedResponse.Kind.TIMEOUT),
                last,
            ]
        )
        failure = _caught(ChatModel(adapter, max_retries=1), budget)
        assert failure is last
        assert len(adapter.requests) == 2
        assert budget.session_spent_usd == 0.0

    @pytest.mark.parametrize(
        "refusal",
        [
            ValueError("no rate"),
            BudgetExceededError(
                "no room",
                scope=BudgetScope.SESSION,
                limit=1.0,
                observed=2.0,
            ),
        ],
        ids=["an error", "a budget refusal"],
    )
    def test_a_pricing_failure_on_the_charge_takes_the_floor_under_its_failure(
        self, refusal: Exception
    ) -> None:
        budget = CostBudget(pricing=_RefusesThatUsage(refusal))
        raised = _failure()
        steps = (UsageDelta(SO_FAR), raised)
        failure = _caught(ChatModel(FakeAdapter(steps)), budget)
        assert failure is raised
        assert budget.session_spent_usd == ESTIMATE_USD
        assert budget.reserved_usd == 0.0

    def test_a_charge_past_a_ceiling_leaves_its_failure_and_refuses_the_next(
        self,
    ) -> None:
        budget = _Counted(session_usd_ceiling=ESTIMATE_USD)
        raised = _failure()
        large = Usage(prompt_tokens=10, completion_tokens=10)
        model = ChatModel(FakeAdapter((TextDelta("Hel"), UsageDelta(large), raised)))
        failure = _caught(model, budget)
        assert failure is raised
        assert budget.session_spent_usd == 20.0
        _caught(model, budget, BudgetExceededError)


class TestAStreamThatFailsBeforeAChunk:
    @pytest.mark.parametrize("ledgered", [False, True], ids=["no ledger", "a ledger"])
    @pytest.mark.parametrize("steps", _BEFORE_A_CHUNK)
    def test_hands_its_hold_back(
        self, tmp_path: Path, ledgered: bool, steps: Any
    ) -> None:
        ledger = tmp_path / "day.json" if ledgered else None
        budget = _Counted(ledger)
        failure = _caught(ChatModel(FakeAdapter(steps())), budget)
        assert failure.usage is None
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)
        if ledger is not None:
            assert _day_total(ledger) == 0.0

    @pytest.mark.parametrize("steps", _BEFORE_A_CHUNK)
    def test_a_consumed_one_records_nothing(self, steps: Any) -> None:
        heard = _Heard()
        budget = _Counted()
        with pytest.raises(DegradedResponse):
            _consume(ChatModel(FakeAdapter(steps())), budget, heard)
        (end,) = heard.ends
        (record,) = heard.records
        assert end.finish_reason is StreamFinishReason.DEGRADED
        assert end.chunk_count == 0
        assert record.usage is None
        assert budget.session_spent_usd == 0.0

    def test_by_its_timeout_hands_its_hold_back(self) -> None:
        budget = _Counted()
        failure = _caught(ChatModel(_Hangs(), timeout=0.05), budget)
        assert failure.kind is DegradedResponse.Kind.TIMEOUT
        assert failure.usage is None
        assert budget.session_spent_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)

    def test_by_a_contract_break_hands_its_hold_back(self) -> None:
        heard = _Heard()
        budget = _Counted()
        with pytest.raises(AdapterError):
            _consume(ChatModel(FakeAdapter(())), budget, heard)
        assert heard.ends == []
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)

    def test_and_is_resent_is_charged_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.llm, "retry_backoff_seconds", 0.001)
        budget = _Counted()
        adapter = FakeAdapter([(TextDelta(""), _retryable()), _reply()])
        chunks = _bare(ChatModel(adapter, max_retries=1), budget)
        assert "".join(chunk.text for chunk in chunks) == "Hello"
        assert len(adapter.requests) == 2
        assert (budget.reserves, budget.charges, budget.releases) == (1, 1, 0)
        assert budget.session_spent_usd == USAGE_USD


class TestAnAinvokeThatFails:
    """A one-shot call delivers nothing, so no failure of it charges a hold."""

    @pytest.mark.parametrize(
        "steps",
        [
            pytest.param(lambda: (TextDelta("Hel"), _failure()), id="a failure"),
            pytest.param(lambda: (TextDelta("Hel"), _raw()), id="a raw failure"),
        ],
    )
    def test_after_a_partial_reply_hands_its_hold_back(self, steps: Any) -> None:
        budget = _Counted()

        async def run() -> None:
            with cost_budget_scope(budget):
                await ChatModel(FakeAdapter(steps())).ainvoke(HELLO)

        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert caught.value.usage is None
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)

    def test_by_its_timeout_after_a_partial_reply_hands_its_hold_back(self) -> None:
        budget = _Counted()

        async def run() -> None:
            with cost_budget_scope(budget):
                await ChatModel(_Hangs(TextDelta("Hel")), timeout=0.05).ainvoke(HELLO)

        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert caught.value.kind is DegradedResponse.Kind.TIMEOUT
        assert caught.value.usage is None
        assert budget.session_spent_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)

    def test_after_a_usage_delta_is_charged_it(self) -> None:
        budget = _Counted()

        async def run() -> None:
            with cost_budget_scope(budget):
                await ChatModel(
                    FakeAdapter((TextDelta("Hel"), UsageDelta(SO_FAR), _failure()))
                ).ainvoke(HELLO)

        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert caught.value.usage == SO_FAR
        assert budget.session_spent_usd == SO_FAR_USD
        assert (budget.charges, budget.releases) == (1, 0)

    def test_after_a_partial_reply_is_still_resent_and_charged_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.llm, "retry_backoff_seconds", 0.001)
        budget = _Counted()
        adapter = FakeAdapter([(TextDelta("Hel"), _retryable()), _reply()])

        async def run() -> Message:
            with cost_budget_scope(budget):
                return await ChatModel(adapter, max_retries=1).ainvoke(HELLO)

        reply = asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert reply.text == "Hello"
        assert len(adapter.requests) == 2
        assert (budget.reserves, budget.charges, budget.releases) == (1, 1, 0)
        assert budget.session_spent_usd == USAGE_USD


def _closed_after(budget: CostBudget, steps: Tuple[Any, ...], pulls: int) -> None:
    """Pull a bare stream pulls times and close it, under the budget's scope."""

    async def run() -> None:
        with cost_budget_scope(budget):
            stream = ChatModel(FakeAdapter(steps)).astream(HELLO)
            for _ in range(pulls):
                await stream.__anext__()
            await stream.aclose()

    asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))


def _cancelled_while_pulling(adapter: _Hangs, budget: CostBudget) -> None:
    """Cancel a bare stream while it waits on the adapter."""

    async def run() -> None:
        with cost_budget_scope(budget):
            task = asyncio.create_task(_drain(ChatModel(adapter)))
            await asyncio.wait_for(adapter.yielded.wait(), BOUND_SECONDS)
            assert budget.reserved_usd == ESTIMATE_USD
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, BOUND_SECONDS)

    asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS * 2))


class TestAStreamItsCallerEnds:
    @pytest.mark.parametrize(
        "steps, pulls, charged",
        [
            (_reply(), 1, ESTIMATE_USD),
            (_reply(), 2, ESTIMATE_USD),
            (_reply(), 3, USAGE_USD),
            ((TextDelta("Hel"), UsageDelta(SO_FAR), TextDelta("lo")), 1, ESTIMATE_USD),
            ((TextDelta("Hel"), UsageDelta(SO_FAR), TextDelta("lo")), 2, SO_FAR_USD),
            ((TextDelta("Hel"), UsageDelta(SO_FAR), TextDelta("lo")), 3, SO_FAR_USD),
            ((UsageDelta(SO_FAR), TextDelta("Hel")), 1, SO_FAR_USD),
            ((UsageDelta(SO_FAR), UsageDelta(USAGE), TextDelta("Hel")), 2, USAGE_USD),
            ((UsageDelta(Usage(prompt_tokens=-1)), TextDelta("Hel")), 1, ESTIMATE_USD),
        ],
        ids=[
            "one chunk and no usage takes the hold",
            "the last word and no usage takes the hold",
            "the closing chunk takes the finish's usage",
            "a usage not yet reached takes the hold",
            "the chunk carrying a usage takes it",
            "a later chunk keeps the last usage",
            "a usage chunk first takes it",
            "the last of two usages",
            "a usage that cannot be priced takes the hold",
        ],
    )
    def test_by_a_close_is_charged_once(
        self, steps: Tuple[Any, ...], pulls: int, charged: float, tmp_path: Path
    ) -> None:
        ledger = tmp_path / "day.json"
        budget = _Counted(ledger)
        _closed_after(budget, steps, pulls)
        assert budget.session_spent_usd == charged
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)
        assert _day_total(ledger) == charged

    @pytest.mark.parametrize(
        "events, charged",
        [
            ((TextDelta("Hel"),), ESTIMATE_USD),
            ((TextDelta("Hel"), UsageDelta(SO_FAR)), SO_FAR_USD),
            ((UsageDelta(SO_FAR),), SO_FAR_USD),
        ],
        ids=["no usage takes the hold", "a usage after text", "a usage chunk alone"],
    )
    def test_by_a_cancel_while_it_pulls_is_charged_once(
        self, events: Tuple[Any, ...], charged: float, tmp_path: Path
    ) -> None:
        ledger = tmp_path / "day.json"
        budget = _Counted(ledger)
        _cancelled_while_pulling(_Hangs(*events), budget)
        assert budget.session_spent_usd == charged
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)
        assert _day_total(ledger) == charged

    def test_by_a_cancel_during_its_first_pull_hands_its_hold_back(
        self, tmp_path: Path
    ) -> None:
        ledger = tmp_path / "day.json"
        budget = _Counted(ledger)
        _cancelled_while_pulling(_Hangs(), budget)
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)
        assert _day_total(ledger) == 0.0

    @pytest.mark.parametrize(
        "events, charged, steps",
        [
            ((TextDelta("Hel"),), ESTIMATE_USD, (1, 0)),
            ((), 0.0, (0, 1)),
        ],
        ids=["after a chunk is charged", "before any chunk is released"],
    )
    def test_by_a_cancel_the_adapter_raises_itself_is_taken_as_a_cancel(
        self, events: Tuple[Any, ...], charged: float, steps: Tuple[int, int]
    ) -> None:
        budget = _Counted()

        async def run() -> None:
            with cost_budget_scope(budget), pytest.raises(asyncio.CancelledError):
                await _drain(ChatModel(_CancelsItself(*events)))

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert budget.session_spent_usd == charged
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == steps

    @pytest.mark.parametrize(
        "events, charged, steps",
        [
            ((TextDelta("Hel"),), ESTIMATE_USD, (1, 0)),
            ((), 0.0, (0, 1)),
        ],
        ids=["after a chunk is charged", "before any chunk is released"],
    )
    def test_by_the_callers_timeout_is_taken_as_a_cancel(
        self, events: Tuple[Any, ...], charged: float, steps: Tuple[int, int]
    ) -> None:
        budget = _Counted()
        adapter = _Hangs(*events)

        async def expire(deadline: asyncio.Timeout) -> None:
            await asyncio.wait_for(adapter.yielded.wait(), BOUND_SECONDS)
            deadline.reschedule(asyncio.get_running_loop().time())

        async def run() -> None:
            expiring: Optional[asyncio.Task[None]] = None
            with cost_budget_scope(budget), pytest.raises(TimeoutError):
                async with asyncio.timeout(None) as deadline:
                    expiring = asyncio.create_task(expire(deadline))
                    await _drain(ChatModel(adapter))
            assert expiring is not None
            await expiring

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert budget.session_spent_usd == charged
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == steps

    def test_by_a_close_before_its_first_pull_takes_no_step(self) -> None:
        budget = _Counted()
        _closed_after(budget, _reply(), 0)
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.reserves, budget.charges, budget.releases) == (0, 0, 0)

    def test_by_a_break_the_loop_collects_is_charged_once(self) -> None:
        budget = _Counted()

        async def run() -> None:
            with cost_budget_scope(budget):
                async for _ in ChatModel(FakeAdapter(_reply())).astream(HELLO):
                    break
            while budget.reserved_usd != 0.0:
                await asyncio.sleep(0)

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert budget.session_spent_usd == ESTIMATE_USD
        assert (budget.charges, budget.releases) == (1, 0)

    def test_by_a_break_the_loops_shutdown_collects_is_charged_once(
        self, tmp_path: Path
    ) -> None:
        ledger = tmp_path / "day.json"
        budget = _Counted(ledger)
        held: List[Any] = []

        async def run() -> None:
            with cost_budget_scope(budget):
                held.append(ChatModel(FakeAdapter(_reply())).astream(HELLO))
                async for _ in held[0]:
                    break

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert budget.session_spent_usd == ESTIMATE_USD
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)
        assert _day_total(ledger) == ESTIMATE_USD

    def test_again_and_again_fills_a_ceiling(self) -> None:
        budget = _Counted(session_usd_ceiling=50.0)
        model = ChatModel(FakeAdapter(_reply()))
        served: List[int] = []

        async def run() -> None:
            with cost_budget_scope(budget), pytest.raises(BudgetExceededError):
                for number in range(200):
                    stream = model.astream(HELLO)
                    async for chunk in stream:
                        if chunk.text == "lo":
                            break
                    await stream.aclose()
                    served.append(number)

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert len(served) == 8
        assert budget.session_spent_usd == 8 * ESTIMATE_USD
        assert budget.reserved_usd == 0.0

    def test_with_no_budget_in_force_takes_no_step(self) -> None:
        async def run() -> None:
            stream = ChatModel(FakeAdapter(_reply())).astream(HELLO)
            chunk = await stream.__anext__()
            await stream.aclose()
            assert chunk.text == "Hel"

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))

    @pytest.mark.parametrize(
        "thrown",
        [ValueError, _Interrupt],
        ids=["an error", "a BaseException that is no close or cancel"],
    )
    def test_by_anything_else_thrown_into_it_is_charged_once(self, thrown: Any) -> None:
        budget = _Counted()

        async def run() -> None:
            with cost_budget_scope(budget):
                stream = ChatModel(FakeAdapter(_reply())).astream(HELLO)
                await stream.__anext__()
                with pytest.raises(thrown):
                    await stream.athrow(thrown("thrown in"))

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert budget.session_spent_usd == ESTIMATE_USD
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)

    def test_a_cancelled_ainvoke_hands_its_hold_back_after_a_delta(self) -> None:
        budget = _Counted()
        adapter = _Hangs(TextDelta("Hel"), UsageDelta(SO_FAR))

        async def run() -> None:
            with cost_budget_scope(budget):
                task = asyncio.create_task(ChatModel(adapter).ainvoke(HELLO))
                await asyncio.wait_for(adapter.yielded.wait(), BOUND_SECONDS)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, BOUND_SECONDS)

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS * 2))
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)


class TestACancellationWhileAStepRuns:
    def _cancel_at(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        at: int,
        close_early: bool = False,
        steps: Optional[Tuple[Any, ...]] = None,
    ) -> Tuple[_Counted, Path]:
        ledger = tmp_path / "day.json"
        budget = _Counted(ledger)
        model = ChatModel(FakeAdapter(_reply() if steps is None else steps))
        entered, proceed = gated_ledger_write(monkeypatch, at)

        async def consumer() -> None:
            with cost_budget_scope(budget):
                stream = model.astream(HELLO)
                if close_early:
                    await stream.__anext__()
                    await stream.aclose()
                else:
                    async for _ in stream:
                        pass

        async def run() -> None:
            task = asyncio.create_task(consumer())
            waited = await asyncio.to_thread(entered.wait, BOUND_SECONDS)
            assert waited
            task.cancel()
            await asyncio.sleep(0)
            proceed.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, BOUND_SECONDS)

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS * 2))
        return budget, ledger

    def test_during_its_reserve_hands_the_hold_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        budget, ledger = self._cancel_at(tmp_path, monkeypatch, 1)
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert _day_total(ledger) == 0.0

    def test_during_its_charge_is_charged_once_and_releases_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        budget, ledger = self._cancel_at(tmp_path, monkeypatch, 2)
        assert budget.session_spent_usd == USAGE_USD
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)
        assert _day_total(ledger) == USAGE_USD

    def test_during_the_charge_of_a_close_is_charged_once_and_releases_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        budget, ledger = self._cancel_at(
            tmp_path,
            monkeypatch,
            2,
            close_early=True,
            steps=(UsageDelta(SO_FAR), TextDelta("Hel")),
        )
        assert budget.session_spent_usd == SO_FAR_USD
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)
        assert _day_total(ledger) == SO_FAR_USD

    def test_during_the_charge_of_a_failure_is_charged_once_and_releases_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        budget, ledger = self._cancel_at(
            tmp_path, monkeypatch, 2, steps=(UsageDelta(SO_FAR), _failure())
        )
        assert budget.session_spent_usd == SO_FAR_USD
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (1, 0)
        assert _day_total(ledger) == SO_FAR_USD

    def test_during_its_release_hands_the_hold_back_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        budget, ledger = self._cancel_at(tmp_path, monkeypatch, 2, steps=(_failure(),))
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)
        assert _day_total(ledger) == 0.0


class TestWhatAConsumedStreamPublishes:
    @pytest.mark.parametrize(
        "failing, usage",
        [
            (lambda: FakeAdapter((_failure(),)), None),
            (lambda: FakeAdapter((_failure(USAGE),)), USAGE),
            (lambda: _FailedSettle(_reply()), None),
        ],
        ids=["a transport failure", "a billed refusal", "a failed settle"],
    )
    def test_a_degraded_first_pull_publishes_a_start_and_a_degraded_end(
        self, failing: Any, usage: Optional[Usage]
    ) -> None:
        heard = _Heard()
        with pytest.raises(DegradedResponse):
            _consume(ChatModel(failing()), _Counted(), heard)
        (start,) = heard.starts
        (end,) = heard.ends
        (record,) = heard.records
        assert end.stream_id == start.stream_id
        assert end.finish_reason is StreamFinishReason.DEGRADED
        assert end.chunk_count == 0
        assert end.total_chars == 0
        assert record.usage == usage

    @pytest.mark.parametrize(
        "model, budget, options, raised",
        [
            (
                lambda: FakeAdapter(_reply()),
                lambda: _Counted(),
                {"not_an_option": 1},
                ConfigurationError,
            ),
            (
                lambda: FakeAdapter(_reply()),
                lambda: _Counted(session_usd_ceiling=0.5),
                {},
                BudgetExceededError,
            ),
            (
                lambda: FakeAdapter((AdapterError("refused", provider="fake"),)),
                lambda: _Counted(),
                {},
                AdapterError,
            ),
        ],
        ids=["a gate refusal", "a budget refusal", "another fairlib error"],
    )
    def test_anything_else_before_the_first_chunk_publishes_no_stream_event(
        self, model: Any, budget: Any, options: Any, raised: Any
    ) -> None:
        heard = _Heard()
        with pytest.raises(raised):
            _consume(ChatModel(model()), budget(), heard, **options)
        assert heard.starts == []
        assert heard.ends == []

    def test_a_close_that_fails_does_not_mask_what_ended_the_stream(self) -> None:
        class _ChargeFails(_Counted):
            async def consume_reservation(
                self, reserved_usd: float, usage: Optional[Usage]
            ) -> None:
                raise ConfigurationError("the charge failed")

        async def run() -> None:
            with cost_budget_scope(_ChargeFails()), pytest.raises(ValueError):
                await consume_model_stream(
                    ChatModel(FakeAdapter(_reply())),
                    HELLO,
                    events=_RaisesOnStart(ValueError),
                    source=StreamSource.PLANNER,
                )

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))

    def test_a_cancel_during_the_close_reaches_the_caller(self) -> None:
        class _ChargeWaits(_Counted):
            def __init__(self) -> None:
                super().__init__()
                self.charging = asyncio.Event()

            async def consume_reservation(
                self, reserved_usd: float, usage: Optional[Usage]
            ) -> None:
                self.charging.set()
                await asyncio.Event().wait()

        budget = _ChargeWaits()
        bus = _RaisesOnStart(ValueError)
        heard: List[ModelStreamEndEvent] = []
        bus.subscribe(ModelStreamEndEvent, heard.append)

        async def stream() -> None:
            with cost_budget_scope(budget):
                await consume_model_stream(
                    ChatModel(FakeAdapter(_reply())),
                    HELLO,
                    events=bus,
                    source=StreamSource.PLANNER,
                )

        async def run() -> asyncio.Task[None]:
            task = asyncio.create_task(stream())
            await asyncio.wait_for(budget.charging.wait(), BOUND_SECONDS)
            task.cancel()
            await asyncio.wait([task], timeout=BOUND_SECONDS)
            return task

        task = asyncio.run(asyncio.wait_for(run(), 2 * BOUND_SECONDS + 1))
        assert task.cancelled(), repr(task)
        assert [end.finish_reason for end in heard] == [StreamFinishReason.CANCELLED]

    @pytest.mark.parametrize(
        "raised, ends",
        [(_Interrupt, 0), (ValueError, 1)],
        ids=["an interrupt", "a raw error"],
    )
    def test_a_start_event_that_raises_closes_the_stream_and_charges_its_hold(
        self, raised: Any, ends: int
    ) -> None:
        budget = _Counted()
        bus = _RaisesOnStart(raised)
        heard: List[ModelStreamEndEvent] = []
        bus.subscribe(ModelStreamEndEvent, heard.append)

        async def run() -> None:
            with cost_budget_scope(budget), pytest.raises(raised):
                await consume_model_stream(
                    ChatModel(FakeAdapter(_reply())),
                    HELLO,
                    events=bus,
                    source=StreamSource.PLANNER,
                )
            # Read here, while the loop runs, since its shutdown closes any stream.
            assert budget.reserved_usd == 0.0

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert (budget.charges, budget.releases) == (1, 0)
        assert budget.session_spent_usd == ESTIMATE_USD
        assert len(heard) == ends

    @pytest.mark.parametrize(
        "raised",
        [_Interrupt, asyncio.CancelledError],
        ids=["an interrupt", "a cancel"],
    )
    def test_a_subscriber_that_lets_it_escape_from_the_end_stops_those_after_it(
        self, raised: Any
    ) -> None:
        def raises(event: ModelStreamEndEvent) -> None:
            raise raised("from a subscriber")

        before: List[ModelStreamEndEvent] = []
        after: List[ModelStreamEndEvent] = []
        bus = AgentEventBus()
        bus.subscribe(ModelStreamEndEvent, before.append)
        bus.subscribe(ModelStreamEndEvent, raises)
        bus.subscribe(ModelStreamEndEvent, after.append)

        async def run() -> None:
            with pytest.raises(raised):
                await consume_model_stream(
                    ChatModel(FakeAdapter(_reply())),
                    HELLO,
                    events=bus,
                    source=StreamSource.PLANNER,
                )

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert (len(before), len(after)) == (1, 0)

    @pytest.mark.parametrize(
        "raised",
        [_Interrupt, asyncio.CancelledError],
        ids=["an interrupt", "a cancel"],
    )
    def test_a_start_that_raises_on_a_failed_first_pull_leaves_no_end(
        self, raised: Any
    ) -> None:
        bus = _RaisesOnStart(raised)
        heard: List[ModelStreamEndEvent] = []
        bus.subscribe(ModelStreamEndEvent, heard.append)

        async def run() -> None:
            with pytest.raises(raised):
                await consume_model_stream(
                    ChatModel(FakeAdapter((_failure(),))),
                    HELLO,
                    events=bus,
                    source=StreamSource.PLANNER,
                )

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert heard == []

    def _cancelled(
        self, adapter: _Hangs, budget: Optional[CostBudget], heard: _Heard
    ) -> None:
        model = ChatModel(adapter)
        model.bind_event_bus(heard.bus)

        async def run() -> None:
            with cost_budget_scope(budget):
                task = asyncio.create_task(
                    consume_model_stream(
                        model,
                        HELLO,
                        events=heard.bus,
                        source=StreamSource.PLANNER,
                    )
                )
                await asyncio.wait_for(adapter.yielded.wait(), BOUND_SECONDS)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, BOUND_SECONDS)

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS * 2))

    @pytest.mark.parametrize(
        "events, usage, charged",
        [
            ((TextDelta("Hel"),), Usage(), ESTIMATE_USD),
            ((TextDelta("Hel"), UsageDelta(SO_FAR)), SO_FAR, SO_FAR_USD),
        ],
        ids=["a charge at the hold", "a charge at a usage"],
    )
    def test_a_cancelled_stream_records_what_it_was_charged(
        self, events: Tuple[Any, ...], usage: Usage, charged: float
    ) -> None:
        heard = _Heard()
        budget = _Counted()
        self._cancelled(_Hangs(*events), budget, heard)
        (end,) = heard.ends
        (record,) = heard.records
        assert end.finish_reason is StreamFinishReason.CANCELLED
        assert record.usage == usage
        assert budget.session_spent_usd == charged
        assert (budget.charges, budget.releases) == (1, 0)
        assert (
            asyncio.run(budget.cost_usd(record.usage, floor_usd=ESTIMATE_USD))
            == charged
        )

    @pytest.mark.parametrize(
        "events, usage",
        [((TextDelta("Hel"),), None), ((TextDelta("Hel"), UsageDelta(SO_FAR)), SO_FAR)],
        ids=["no usage seen", "a usage seen"],
    )
    def test_a_cancelled_stream_with_no_budget_in_force_records_no_hold(
        self, events: Tuple[Any, ...], usage: Optional[Usage]
    ) -> None:
        heard = _Heard()
        self._cancelled(_Hangs(*events), None, heard)
        (end,) = heard.ends
        (record,) = heard.records
        assert end.finish_reason is StreamFinishReason.CANCELLED
        assert record.usage == usage

    def test_a_cancelled_stream_where_the_hold_was_0_records_a_charge_of_0(
        self,
    ) -> None:
        budget = CostBudget()
        heard = _Heard()
        self._cancelled(_Hangs(TextDelta("Hel")), budget, heard)
        (end,) = heard.ends
        (record,) = heard.records
        assert record.usage == Usage()
        assert budget.session_spent_usd == 0.0

    def test_a_cancel_during_the_first_pull_publishes_no_stream_event(self) -> None:
        heard = _Heard()
        budget = _Counted()
        self._cancelled(_Hangs(), budget, heard)
        assert heard.starts == []
        assert heard.ends == []
        assert (budget.charges, budget.releases) == (0, 1)

    @pytest.mark.parametrize(
        "bus, steps, usage, charged",
        [
            (
                lambda: _RaisesOnAChunk(),
                (TextDelta("Hel"), TextDelta("lo")),
                Usage(),
                ESTIMATE_USD,
            ),
            (
                lambda: _RaisesOnAChunk(),
                (UsageDelta(SO_FAR), TextDelta("Hel")),
                SO_FAR,
                SO_FAR_USD,
            ),
            (
                lambda: _RaisesOnStart(ValueError),
                (TextDelta("Hel"), UsageDelta(SO_FAR)),
                Usage(),
                ESTIMATE_USD,
            ),
            (
                lambda: _RaisesOnStart(ValueError),
                (UsageDelta(SO_FAR), TextDelta("Hel")),
                SO_FAR,
                SO_FAR_USD,
            ),
            (
                lambda: _RaisesOnStart(ValueError),
                (ModelFinished(Message.assistant("")),),
                None,
                ESTIMATE_USD,
            ),
        ],
        ids=[
            "a chunk event at the hold",
            "a chunk event at a usage",
            "a start event at the hold",
            "a start event at a usage",
            "a start event after a stream that completed with no chunk",
        ],
    )
    def test_an_error_on_the_consumers_side_records_what_it_was_charged(
        self, bus: Any, steps: Tuple[Any, ...], usage: Optional[Usage], charged: float
    ) -> None:
        budget = _Counted()
        raising = bus()
        heard: List[ModelStreamEndEvent] = []
        records: List[ModelInvocationEvent] = []
        raising.subscribe(ModelStreamEndEvent, heard.append)
        raising.subscribe(ModelInvocationEvent, records.append)
        model = ChatModel(FakeAdapter(steps))
        model.bind_event_bus(raising)

        async def run() -> None:
            with cost_budget_scope(budget), pytest.raises(ValueError):
                await consume_model_stream(
                    model,
                    HELLO,
                    events=raising,
                    source=StreamSource.PLANNER,
                )

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        (end,) = heard
        (record,) = records
        assert end.finish_reason is StreamFinishReason.ERROR
        assert record.usage == usage
        assert budget.session_spent_usd == charged
        assert (
            asyncio.run(budget.cost_usd(record.usage, floor_usd=ESTIMATE_USD))
            == charged
        )
        assert (budget.charges, budget.releases) == (1, 0)

    def test_a_failure_after_a_usage_delta_records_what_it_was_charged(
        self,
    ) -> None:
        heard = _Heard()
        budget = _Counted()
        steps = (TextDelta("Hel"), UsageDelta(SO_FAR), _failure())
        with pytest.raises(DegradedResponse):
            _consume(ChatModel(FakeAdapter(steps)), budget, heard)
        (end,) = heard.ends
        (record,) = heard.records
        assert end.finish_reason is StreamFinishReason.DEGRADED
        assert record.usage == SO_FAR
        assert budget.session_spent_usd == SO_FAR_USD

    def test_its_digest_equals_the_calls_request_event(self) -> None:
        heard = _Heard()
        model = ChatModel(FakeAdapter(_reply()))
        requests: List[ModelRequestEvent] = []
        bus = AgentEventBus()
        bus.subscribe(ModelRequestEvent, requests.append)
        model.bind_event_bus(bus)
        _consume(model, None, heard)
        (request,) = requests
        (start,) = heard.starts
        (end,) = heard.ends
        assert start.request_digest == request.request_digest
        assert end.request_digest == request.request_digest
