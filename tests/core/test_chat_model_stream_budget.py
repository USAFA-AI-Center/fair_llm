# <NOT_REVIEWED>
"""What ChatModel.astream charges, and what consume_model_stream publishes.

A stream holds its budget in ChatModel, so a bare async for over astream is charged
as an agent's stream is. consume_model_stream only drives the iterator and publishes.
"""

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator, List, Optional, Tuple

import pytest

from fairlib.core import streaming
from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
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
    ModelRequestEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.message import Message, Usage
from fairlib.core.model_events import ModelFinished, TextDelta, UsageDelta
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

    def __init__(self, ledger: Optional[Path] = None, **ceilings: float) -> None:
        super().__init__(
            pricing=RATES,
            ledger=FileCostLedger(ledger) if ledger is not None else None,
            **ceilings,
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
    """Yields one chunk, says so, and waits for ever."""

    def __init__(self) -> None:
        super().__init__()
        self.yielded = asyncio.Event()

    async def generate(self, payload: object) -> AsyncIterator[Any]:
        yield TextDelta("Hel")
        self.yielded.set()
        await asyncio.Event().wait()


async def _drain(model: ChatModel, **options: Any) -> List[Message]:
    return [chunk async for chunk in model.astream(HELLO, **options)]


def _bare(model: ChatModel, budget: CostBudget, **options: Any) -> List[Message]:
    """A stream iterated by hand under a scope, with no helper around it."""

    async def run() -> List[Message]:
        with cost_budget_scope(budget):
            return await asyncio.wait_for(_drain(model, **options), BOUND_SECONDS)

    return asyncio.run(run())


class _Heard:
    """A bus for a consumed stream, with the events it heard."""

    def __init__(self) -> None:
        self.bus = AgentEventBus()
        self.starts: List[ModelStreamStartEvent] = []
        self.ends: List[ModelStreamEndEvent] = []
        self.bus.subscribe(ModelStreamStartEvent, self.starts.append)
        self.bus.subscribe(ModelStreamEndEvent, self.ends.append)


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


def _consume(
    model: ChatModel, budget: Optional[CostBudget], heard: _Heard, **options: Any
) -> streaming.StreamResult:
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
        [(_failure(),), (TextDelta("Hel"), _failure())],
        ids=["before a chunk", "after a chunk"],
    )
    def test_with_no_usage_hands_its_hold_back(self, steps: Tuple[Any, ...]) -> None:
        budget = _Counted()
        with pytest.raises(DegradedResponse):
            _bare(ChatModel(FakeAdapter(steps)), budget)
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)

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

    def test_that_breaks_the_contract_hands_its_hold_back(self) -> None:
        budget = _Counted()
        with pytest.raises(AdapterError):
            _bare(ChatModel(FakeAdapter((TextDelta("Hel"),))), budget)
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)


class TestAStreamThatDoesNotEnd:
    def test_a_cancellation_hands_its_hold_back_and_charges_nothing(
        self, tmp_path: Path
    ) -> None:
        ledger = tmp_path / "day.json"
        budget = _Counted(ledger)
        adapter = _Hangs()

        async def run() -> None:
            with cost_budget_scope(budget):
                task = asyncio.create_task(_drain(ChatModel(adapter)))
                await asyncio.wait_for(adapter.yielded.wait(), BOUND_SECONDS)
                assert budget.reserved_usd == ESTIMATE_USD
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, BOUND_SECONDS)

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)
        assert _day_total(ledger) == 0.0

    def test_a_close_before_the_end_hands_its_hold_back_and_charges_nothing(
        self, tmp_path: Path
    ) -> None:
        ledger = tmp_path / "day.json"
        budget = _Counted(ledger)

        async def run() -> None:
            with cost_budget_scope(budget):
                stream = ChatModel(FakeAdapter(_reply())).astream(HELLO)
                await stream.__anext__()
                assert budget.reserved_usd == ESTIMATE_USD
                await stream.aclose()

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)
        assert _day_total(ledger) == 0.0

    def test_a_consumer_that_closes_after_the_last_chunk_is_charged_nothing(
        self,
    ) -> None:
        budget = _Counted()

        async def run() -> None:
            with cost_budget_scope(budget):
                stream = ChatModel(FakeAdapter(_reply())).astream(HELLO)
                async for chunk in stream:
                    if chunk.usage is not None:
                        break
                await stream.aclose()

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)

    def test_a_break_with_no_close_hands_its_hold_back_once_the_loop_collects_it(
        self,
    ) -> None:
        budget = _Counted()

        async def run() -> None:
            with cost_budget_scope(budget):
                async for _ in ChatModel(FakeAdapter(_reply())).astream(HELLO):
                    break
            while budget.reserved_usd != 0.0:
                await asyncio.sleep(0)

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))
        assert budget.session_spent_usd == 0.0
        assert (budget.charges, budget.releases) == (0, 1)


class TestACancellationWhileAStepRuns:
    def _cancel_at(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        at: int,
        close_early: bool = False,
    ) -> Tuple[_Counted, Path]:
        ledger = tmp_path / "day.json"
        budget = _Counted(ledger)
        model = ChatModel(FakeAdapter(_reply()))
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

    def test_during_its_release_hands_the_hold_back_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        budget, ledger = self._cancel_at(tmp_path, monkeypatch, 2, close_early=True)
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
        assert end.stream_id == start.stream_id
        assert end.finish_reason is StreamFinishReason.DEGRADED
        assert end.chunk_count == 0
        assert end.total_chars == 0
        assert end.usage == usage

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
        class _ReleaseFails(_Counted):
            async def release_reservation(self, estimated_usd: float) -> None:
                raise ConfigurationError("the release failed")

        async def run() -> None:
            with cost_budget_scope(_ReleaseFails()), pytest.raises(ValueError):
                await consume_model_stream(
                    ChatModel(FakeAdapter(_reply())),
                    HELLO,
                    events=_RaisesOnStart(ValueError),
                    source=StreamSource.PLANNER,
                )

        asyncio.run(asyncio.wait_for(run(), BOUND_SECONDS))

    def test_a_cancel_during_the_close_reaches_the_caller(self) -> None:
        class _ReleaseWaits(_Counted):
            def __init__(self) -> None:
                super().__init__()
                self.releasing = asyncio.Event()

            async def release_reservation(self, estimated_usd: float) -> None:
                self.releasing.set()
                await asyncio.Event().wait()

        budget = _ReleaseWaits()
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
            await asyncio.wait_for(budget.releasing.wait(), BOUND_SECONDS)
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
    def test_a_start_event_that_raises_closes_the_stream_and_hands_its_hold_back(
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
        assert (budget.charges, budget.releases) == (0, 1)
        assert len(heard) == ends

    def test_a_failure_after_a_usage_delta_ends_carrying_what_it_was_charged(
        self,
    ) -> None:
        heard = _Heard()
        budget = _Counted()
        steps = (TextDelta("Hel"), UsageDelta(SO_FAR), _failure())
        with pytest.raises(DegradedResponse):
            _consume(ChatModel(FakeAdapter(steps)), budget, heard)
        (end,) = heard.ends
        assert end.finish_reason is StreamFinishReason.DEGRADED
        assert end.usage == SO_FAR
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
