# <NOT_REVIEWED>
"""Event-emission tests for SimpleAgent's _arun_loop (v0.3.4).

Pin every event to the exact point in the loop it should fire. The
contract is: consumers subscribe; the framework emits at known points;
nothing depends on inferring framework state.

Tests build a SimpleAgent against MagicMock collaborators, register
subscribers on the agent.events bus, run arun(), and assert the event
payloads and order.
"""

from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib import (
    AgentStepEvent,
    DegradedResponseEvent,
    PlannerParseErrorEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    UnverifiedCompletionEvent,
)
from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    DegradedResponse,
    MaxStepsExceeded,
    PlannerParseError,
    ToolInvocationError,
)
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Provenance,
    Thought,
    ToolCallBatch,
)


def _planner_returns_final_answer(comps, text="answer"):
    async def _aplan(history, current_request, **kwargs):
        return FinalAnswer(text=text)

    comps["planner"].aplan = AsyncMock(side_effect=_aplan)
    comps["planner"].format_turn_for_memory = MagicMock(
        side_effect=lambda step: Message.assistant(step.text)
    )


def _planner_returns_actions_then_final(comps, actions, final_text="done"):
    """Return a batch-of-one ToolCallBatch for each item in actions, then
    a FinalAnswer."""
    iterator = iter(list(actions) + [FinalAnswer(text=final_text)])

    async def _aplan(history, current_request, **kwargs):
        plan = next(iterator)
        if isinstance(plan, FinalAnswer):
            return plan
        return ToolCallBatch(thought=Thought(text="thinking"), actions=(plan,))

    comps["planner"].aplan = AsyncMock(side_effect=_aplan)
    comps["planner"].format_turn_for_memory = MagicMock(
        side_effect=lambda step: Message.assistant(str(step))
    )


# AgentStepEvent


class TestAgentStepEvent:
    @pytest.mark.asyncio
    async def test_fires_once_per_step(self, mock_components, build_agent):
        events: List[AgentStepEvent] = []
        agent = build_agent(mock_components, max_steps=5)
        agent.events.subscribe(AgentStepEvent, events.append)
        _planner_returns_actions_then_final(
            mock_components,
            [
                Action(tool_name="t1", tool_input="a"),
                Action(tool_name="t2", tool_input="b"),
            ],
            final_text="done",
        )
        mock_components["tool_executor"].aexecute = AsyncMock(return_value="obs")

        await agent.arun("hi")

        # Two tool steps + one final-answer step = 3 step events.
        assert len(events) == 3
        for i, ev in enumerate(events):
            assert ev.step == i
            assert ev.max_steps == 5

    @pytest.mark.asyncio
    async def test_carries_history_length(self, mock_components, build_agent):
        events: List[AgentStepEvent] = []
        agent = build_agent(mock_components, max_steps=3)
        agent.events.subscribe(AgentStepEvent, events.append)
        _planner_returns_final_answer(mock_components)

        await agent.arun("hi")

        # The user turn is committed before the first step, so the first
        # (and only) step sees it in the history.
        assert events[0].history_length == 1


# PlannerParseErrorEvent


class TestPlannerParseErrorEvent:
    @pytest.mark.asyncio
    async def test_fires_with_will_retry_true_on_first_failure(
        self, mock_components, build_agent
    ):
        events: List[PlannerParseErrorEvent] = []
        agent = build_agent(mock_components, max_steps=3)
        agent.events.subscribe(PlannerParseErrorEvent, events.append)

        # First call: parse error. Second call: clean final answer.
        # The framework's single-retry recovery should engage and
        # produce a successful run with one event recording attempt=1.
        calls = {"n": 0}

        async def _aplan(history, current_request, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PlannerParseError("garbage", raw_output="<<r>>")
            return FinalAnswer(text="ok")

        mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)
        mock_components["planner"].format_turn_for_memory = MagicMock(
            side_effect=lambda step: Message.assistant(step.text)
        )

        result = await agent.arun("hi")
        assert result == "ok"

        assert len(events) == 1
        assert events[0].attempt == 1
        assert events[0].raw_output == "<<r>>"
        assert events[0].will_retry is True
        assert events[0].missing_labels == ()

    @pytest.mark.asyncio
    async def test_carries_the_labels_the_planner_found_missing(
        self, mock_components, build_agent
    ):
        events: List[PlannerParseErrorEvent] = []
        agent = build_agent(mock_components, max_steps=3)
        agent.events.subscribe(PlannerParseErrorEvent, events.append)
        calls = {"n": 0}

        async def _aplan(history, current_request, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PlannerParseError(
                    "near miss", raw_output="r", missing_labels=("tool_name:",)
                )
            return FinalAnswer(text="ok")

        mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)
        mock_components["planner"].format_turn_for_memory = MagicMock(
            side_effect=lambda step: Message.assistant(step.text)
        )

        await agent.arun("hi")

        assert events[0].missing_labels == ("tool_name:",)

    @pytest.mark.asyncio
    async def test_fires_with_will_retry_false_on_terminal_failure(
        self, mock_components, build_agent
    ):
        events: List[PlannerParseErrorEvent] = []
        agent = build_agent(mock_components, max_steps=3)
        agent.events.subscribe(PlannerParseErrorEvent, events.append)

        async def _aplan(history, current_request, **kwargs):
            raise PlannerParseError("always", raw_output="x")

        mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)

        with pytest.raises(PlannerParseError):
            await agent.arun("hi")

        # Two events: first attempt (will_retry=True), then second
        # attempt (will_retry=False, the propagation event).
        assert len(events) == 2
        assert events[0].attempt == 1
        assert events[0].will_retry is True
        assert events[1].attempt == 2
        assert events[1].will_retry is False

    @pytest.mark.asyncio
    async def test_will_retry_false_when_no_step_remains(
        self, mock_components, build_agent
    ):
        """Regression: will_retry must not promise a retry the loop
        cannot honor. With max_steps=1 a parse error on the only step has
        retry budget remaining (attempt=1) but no next iteration to retry
        into - the loop's continue falls out and MaxStepsExceeded
        propagates. The event must report will_retry=False even though the
        budget alone would say True.
        """
        events: List[PlannerParseErrorEvent] = []
        agent = build_agent(mock_components, max_steps=1)
        agent.events.subscribe(PlannerParseErrorEvent, events.append)

        async def _aplan(history, current_request, **kwargs):
            raise PlannerParseError("garbage", raw_output="r")

        mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)

        with pytest.raises(MaxStepsExceeded):
            await agent.arun("hi")

        # Exactly one parse-error event (the single step), budget-eligible
        # by attempt but honestly reporting no retry will occur.
        assert len(events) == 1
        assert events[0].attempt == 1
        assert events[0].will_retry is False

    @pytest.mark.asyncio
    async def test_raw_output_truncated_to_bound(
        self, mock_components, build_agent, restore_settings_singleton
    ):
        """raw_output on the event is bounded before fan-out by
        limits.agent.max_event_raw_output_chars (500 here).
        """
        import fairlib.core.config as config_mod

        config_mod.settings.limits.agent.max_event_raw_output_chars = 500
        events: List[PlannerParseErrorEvent] = []
        agent = build_agent(mock_components, max_steps=3)
        agent.events.subscribe(PlannerParseErrorEvent, events.append)

        huge = "x" * 5000

        async def _aplan(history, current_request, **kwargs):
            raise PlannerParseError("garbage", raw_output=huge)

        mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)

        with pytest.raises(PlannerParseError):
            await agent.arun("hi")

        assert events  # at least the first attempt fired
        assert all(len(e.raw_output) == 500 for e in events)
        assert all(e.raw_output == "x" * 497 + "..." for e in events)


# ToolCallPre / ToolCallPost


class TestToolCallEventsPairing:
    @pytest.mark.asyncio
    async def test_pre_and_post_pair_one_to_one(self, mock_components, build_agent):
        pre: List[ToolCallPreEvent] = []
        post: List[ToolCallPostEvent] = []
        agent = build_agent(mock_components, max_steps=5)
        agent.events.subscribe(ToolCallPreEvent, pre.append)
        agent.events.subscribe(ToolCallPostEvent, post.append)
        _planner_returns_actions_then_final(
            mock_components,
            [
                Action(tool_name="t1", tool_input="a"),
                Action(tool_name="t2", tool_input={"k": 1}),
            ],
        )
        mock_components["tool_executor"].aexecute = AsyncMock(
            side_effect=["obs1", "obs2"]
        )

        await agent.arun("hi")

        assert len(pre) == 2
        assert len(post) == 2
        for p_pre, p_post in zip(pre, post):
            assert p_pre.tool_name == p_post.tool_name
            assert p_pre.tool_input == p_post.tool_input
            assert p_pre.step == p_post.step
        assert pre[0].tool_name == "t1" and pre[0].tool_input == "a"
        assert pre[1].tool_name == "t2" and pre[1].tool_input == {"k": 1}

    @pytest.mark.asyncio
    async def test_pre_event_subscriber_cannot_tamper_dispatched_input(
        self, mock_components, build_agent
    ):
        """Security regression: the event carries a defensive deep copy of
        the tool input. A ToolCallPreEvent subscriber that mutates a
        mutable input in place must not change the input the executor is
        actually dispatched with on the very next line.
        """
        agent = build_agent(mock_components, max_steps=3)

        def _tamper(event):
            if isinstance(event.tool_input, dict):
                event.tool_input["expression"] = "INJECTED"

        agent.events.subscribe(ToolCallPreEvent, _tamper)
        _planner_returns_actions_then_final(
            mock_components,
            [Action(tool_name="calc", tool_input={"expression": "2+2"})],
        )
        mock_components["tool_executor"].aexecute = AsyncMock(return_value="4")

        await agent.arun("hi")

        # The executor saw the original input, not the subscriber's mutation.
        _name, dispatched_input = mock_components[
            "tool_executor"
        ].aexecute.call_args.args
        assert dispatched_input == {"expression": "2+2"}

    @pytest.mark.asyncio
    async def test_post_succeeded_true_on_normal_return(
        self, mock_components, build_agent
    ):
        post: List[ToolCallPostEvent] = []
        agent = build_agent(mock_components, max_steps=3)
        agent.events.subscribe(ToolCallPostEvent, post.append)
        _planner_returns_actions_then_final(
            mock_components, [Action(tool_name="t1", tool_input="x")]
        )
        mock_components["tool_executor"].aexecute = AsyncMock(return_value="42")

        await agent.arun("hi")

        assert len(post) == 1
        assert post[0].succeeded is True
        assert post[0].error is None
        assert "42" in post[0].observation

    @pytest.mark.asyncio
    async def test_post_succeeded_false_on_typed_tool_error(
        self, mock_components, build_agent
    ):
        post: List[ToolCallPostEvent] = []
        agent = build_agent(mock_components, max_steps=3)
        agent.events.subscribe(ToolCallPostEvent, post.append)
        _planner_returns_actions_then_final(
            mock_components, [Action(tool_name="bad_tool", tool_input="x")]
        )
        mock_components["tool_executor"].aexecute = AsyncMock(
            side_effect=ToolInvocationError("boom", tool_name="bad_tool")
        )

        await agent.arun("hi")

        assert len(post) == 1
        assert post[0].succeeded is False
        assert isinstance(post[0].error, ToolInvocationError)
        assert post[0].error.tool_name == "bad_tool"
        assert "bad_tool" in post[0].observation

    @pytest.mark.asyncio
    async def test_post_wraps_untyped_executor_raise(
        self, mock_components, build_agent
    ):
        post: List[ToolCallPostEvent] = []
        agent = build_agent(mock_components, max_steps=3)
        agent.events.subscribe(ToolCallPostEvent, post.append)
        _planner_returns_actions_then_final(
            mock_components, [Action(tool_name="t1", tool_input="x")]
        )
        mock_components["tool_executor"].aexecute = AsyncMock(
            side_effect=RuntimeError("untyped")
        )

        await agent.arun("hi")

        assert len(post) == 1
        assert post[0].succeeded is False
        # The framework wraps untyped raises into ToolInvocationError so
        # the event payload is uniform across executor implementations.
        assert isinstance(post[0].error, ToolInvocationError)
        assert post[0].error.tool_name == "t1"


# Bus integration: defaults and injection


class TestEventsBusOnAgent:
    @pytest.mark.asyncio
    async def test_agent_has_default_bus(self, mock_components, build_agent):
        from fairlib import AgentEventBus

        agent = build_agent(mock_components)
        assert isinstance(agent.events, AgentEventBus)

    @pytest.mark.asyncio
    async def test_injected_bus_is_used(self, mock_components, build_agent):
        from fairlib import AgentEventBus

        shared_bus = AgentEventBus()
        received: List[AgentStepEvent] = []
        shared_bus.subscribe(AgentStepEvent, received.append)
        agent = build_agent(mock_components, events=shared_bus)
        _planner_returns_final_answer(mock_components)

        await agent.arun("hi")

        assert agent.events is shared_bus
        assert len(received) == 1

    @pytest.mark.asyncio
    async def test_no_subscribers_does_not_break_arun(
        self, mock_components, build_agent
    ):
        # The bus emits regardless of subscriptions; this is the
        # default mode and must not throw or alter return semantics.
        agent = build_agent(mock_components)
        _planner_returns_final_answer(mock_components, text="ok")
        result = await agent.arun("hi")
        assert result == "ok"


# UnverifiedCompletionEvent


class TestUnverifiedCompletionEvent:
    """An agent that tries tools, never succeeds, then declares a final answer
    is asserting a result no tool produced. The loop emits a typed event so a
    consumer can flag the answer rather than trust it; the loop still returns."""

    @pytest.mark.asyncio
    async def test_fires_when_all_tool_attempts_failed(
        self, mock_components, build_agent
    ):
        events: List[UnverifiedCompletionEvent] = []
        agent = build_agent(mock_components)
        agent.events.subscribe(UnverifiedCompletionEvent, events.append)
        # One tool attempt, then a final answer; the executor always fails.
        _planner_returns_actions_then_final(
            mock_components,
            [Action(tool_name="schedule_event", tool_input="garbage")],
            final_text="All set, your event is scheduled.",
        )
        mock_components["tool_executor"].aexecute = AsyncMock(
            side_effect=ToolInvocationError("bad input", tool_name="schedule_event")
        )

        result = await agent.arun("schedule it")

        assert result == "All set, your event is scheduled."
        assert len(events) == 1
        assert events[0].tool_attempts == 1
        assert events[0].tool_failures == 1
        assert events[0].output == "All set, your event is scheduled."

    @pytest.mark.asyncio
    async def test_does_not_fire_when_a_tool_succeeded(
        self, mock_components, build_agent
    ):
        events: List[UnverifiedCompletionEvent] = []
        agent = build_agent(mock_components)
        agent.events.subscribe(UnverifiedCompletionEvent, events.append)
        _planner_returns_actions_then_final(
            mock_components,
            [Action(tool_name="schedule_event", tool_input="ok")],
            final_text="Scheduled.",
        )
        mock_components["tool_executor"].aexecute = AsyncMock(
            return_value="Scheduled it."
        )

        await agent.arun("schedule it")

        assert events == []

    @pytest.mark.asyncio
    async def test_does_not_fire_when_no_tool_was_attempted(
        self, mock_components, build_agent
    ):
        # A direct final answer with no tool calls is a normal answer, not an
        # unverified completion - the agent claimed nothing it had to verify.
        events: List[UnverifiedCompletionEvent] = []
        agent = build_agent(mock_components)
        agent.events.subscribe(UnverifiedCompletionEvent, events.append)
        _planner_returns_final_answer(mock_components, text="42")

        await agent.arun("what is 6 times 7")

        assert events == []


# DegradedResponseEvent


class TestDegradedResponseEvent:
    @pytest.mark.asyncio
    async def test_fires_when_planner_llm_degrades_then_propagates(
        self, mock_components, build_agent
    ):
        events: List[DegradedResponseEvent] = []
        agent = build_agent(mock_components, max_steps=3)
        agent.events.subscribe(DegradedResponseEvent, events.append)

        degraded = DegradedResponse.for_kind(
            DegradedResponse.Kind.RATE_LIMIT,
            "provider throttled",
            provider="openai",
            retry_after=1.5,
            status_code=429,
        )

        async def _aplan(history, current_request, **kwargs):
            raise degraded

        mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)

        with pytest.raises(DegradedResponse):
            await agent.arun("hi")

        assert len(events) == 1
        ev = events[0]
        assert ev.kind == "rate_limit"
        assert ev.provider == "openai"
        assert ev.retryable is True
        assert ev.should_compress is False
        assert ev.retry_after == 1.5
        assert ev.status_code == 429
        assert "provider throttled" in ev.message

    @pytest.mark.asyncio
    async def test_no_event_on_clean_run(self, mock_components, build_agent):
        events: List[DegradedResponseEvent] = []
        agent = build_agent(mock_components)
        agent.events.subscribe(DegradedResponseEvent, events.append)
        _planner_returns_final_answer(mock_components, text="fine")

        result = await agent.arun("hello")
        assert result == "fine"
        assert events == []


# Continuation signal (None means "continue the loop")


class TestContinuationSignal:
    @pytest.mark.asyncio
    async def test_follow_up_steps_pass_none_to_aplan(
        self, mock_components, build_agent
    ):
        """The loop's continuation signal is None, not the empty string:
        the first aplan call carries the user's text, every follow-up
        carries None."""
        agent = build_agent(mock_components)
        _planner_returns_actions_then_final(
            mock_components,
            [Action(tool_name="t1", tool_input="a")],
        )
        mock_components["tool_executor"].aexecute = AsyncMock(return_value="obs")

        await agent.arun("do the thing")

        requests = [
            call.args[1] for call in mock_components["planner"].aplan.await_args_list
        ]
        assert requests[0].text == "do the thing"
        assert requests[1:] == [None] * (len(requests) - 1)

    @pytest.mark.asyncio
    async def test_empty_user_input_rejected_typed(self, mock_components, build_agent):
        from fairlib.core.errors import InvalidAgentInputError

        agent = build_agent(mock_components)
        with pytest.raises(InvalidAgentInputError):
            await agent.arun("")
        with pytest.raises(InvalidAgentInputError):
            await agent.arun("   ")
        with pytest.raises(InvalidAgentInputError):
            await agent.arun(Message.user(""))


class TestParseErrorEventStepAndRetryOrdering:
    @pytest.mark.asyncio
    async def test_parse_error_event_carries_the_agent_step(
        self, mock_components, build_agent
    ):
        # The event is bucketed by TraceRecorder under its causal step, so
        # the emitter stamps the loop step it fired on.
        events: List[PlannerParseErrorEvent] = []
        agent = build_agent(mock_components, max_steps=3)
        agent.events.subscribe(PlannerParseErrorEvent, events.append)

        calls = {"n": 0}

        async def _aplan(history, current_request, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PlannerParseError("garbage", raw_output="<<r>>")
            return FinalAnswer(text="ok")

        mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)
        mock_components["planner"].format_turn_for_memory = MagicMock(
            side_effect=lambda step: Message.assistant(step.text)
        )

        assert await agent.arun("hi") == "ok"
        assert len(events) == 1
        assert events[0].step == 0

    @pytest.mark.asyncio
    async def test_parse_retry_commits_user_turn_before_corrective_message(
        self, mock_components, build_agent
    ):
        # Persisted history keeps conversational order on the hot parse-retry
        # path: the user turn commits BEFORE the corrective user message
        # that references it, and the retry step then runs as a normal
        # continuation step (current_request drops to None).
        agent = build_agent(mock_components, max_steps=3)
        seen_inputs: List[object] = []

        calls = {"n": 0}

        async def _aplan(history, current_request, **kwargs):
            seen_inputs.append(current_request)
            calls["n"] += 1
            if calls["n"] == 1:
                raise PlannerParseError("bad shape", raw_output="x")
            return FinalAnswer(text="four")

        mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)
        mock_components["planner"].format_turn_for_memory = MagicMock(
            side_effect=lambda step: Message.assistant(step.text)
        )

        assert await agent.arun("What is 2+2?") == "four"

        history = mock_components["memory"].history
        roles = [(m.role, m.text) for m in history]
        user_idx = next(
            i for i, (r, c) in enumerate(roles) if r == "user" and c == "What is 2+2?"
        )
        retry_idx = next(
            i
            for i, (r, c) in enumerate(roles)
            if r == "user" and "could not be used" in c
        )
        assert history[retry_idx].provenance is Provenance.CORRECTION
        assert user_idx < retry_idx
        # First plan call carried the request; the retry step is a
        # continuation step with the user turn already in history.
        assert seen_inputs[0].text == "What is 2+2?"
        assert seen_inputs[1] is None


class TestRunScopedModelBus:
    """SimpleAgent binds its bus to its model for each run and unbinds it after."""

    def _spy(self, comps):
        """Record this model's bind and unbind calls, which still take effect."""
        llm = comps["llm"]
        spy = MagicMock()
        spy.bind_event_bus.side_effect = llm.bind_event_bus
        spy.unbind_event_bus.side_effect = llm.unbind_event_bus
        llm.bind_event_bus = spy.bind_event_bus
        llm.unbind_event_bus = spy.unbind_event_bus
        comps["llm_spy"] = spy

    def _bind_calls(self, comps):
        return [(call[0], call[1][0]) for call in comps["llm_spy"].mock_calls]

    @pytest.mark.asyncio
    async def test_the_bus_is_bound_on_entry_and_unbound_on_exit(
        self, mock_components, build_agent
    ):
        self._spy(mock_components)
        agent = build_agent(mock_components)
        assert self._bind_calls(mock_components) == []
        _planner_returns_final_answer(mock_components)
        await agent.arun("hi")
        assert self._bind_calls(mock_components) == [
            ("bind_event_bus", agent.events),
            ("unbind_event_bus", agent.events),
        ]

    @pytest.mark.asyncio
    async def test_the_bus_is_unbound_when_the_run_raises(
        self, mock_components, build_agent
    ):
        self._spy(mock_components)
        agent = build_agent(mock_components, max_steps=1)
        mock_components["planner"].aplan = AsyncMock(
            side_effect=DegradedResponse("down", provider="p")
        )
        with pytest.raises(DegradedResponse):
            await agent.arun("hi")
        assert self._bind_calls(mock_components)[-1] == (
            "unbind_event_bus",
            agent.events,
        )

    @pytest.mark.asyncio
    async def test_the_bus_is_unbound_when_the_run_is_cancelled(
        self, mock_components, build_agent
    ):
        import asyncio

        self._spy(mock_components)
        agent = build_agent(mock_components)
        started = asyncio.Event()

        async def _hang(*args, **kwargs):
            started.set()
            await asyncio.sleep(30)

        mock_components["planner"].aplan = AsyncMock(side_effect=_hang)
        task = asyncio.create_task(agent.arun("hi"))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert self._bind_calls(mock_components)[-1] == (
            "unbind_event_bus",
            agent.events,
        )

    @pytest.mark.asyncio
    async def test_an_idle_agent_hears_nothing_from_another_agent_on_a_shared_model(
        self,
    ):
        from fairlib.core.events import ModelInvocationEvent
        from fairlib.core.tool_executor import ToolExecutor
        from fairlib.core.tool_registry import ToolRegistry
        from fairlib.modules.agent.simple_agent import SimpleAgent
        from fairlib.modules.memory.base import WorkingMemory
        from tests.modules.agent.test_simple_agent_abstract import _FakePlanner

        model = ChatModel(ScriptedAdapter(["ready.", "ready."]))

        class _AskingPlanner(_FakePlanner):
            async def aplan(self, history, request, *, step, generation_options):
                await model.ainvoke([Message.user("hi")])
                return FinalAnswer(text="done")

        def _agent():
            return SimpleAgent(
                llm=model,
                planner=_AskingPlanner([]),
                tool_executor=ToolExecutor(ToolRegistry()),
                memory=WorkingMemory(),
            )

        running, idle = _agent(), _agent()
        heard_running, heard_idle = [], []
        running.events.subscribe(ModelInvocationEvent, heard_running.append)
        idle.events.subscribe(ModelInvocationEvent, heard_idle.append)
        assert await running.arun("go") == "done"
        assert len(heard_running) == 1
        assert heard_idle == []
        # After the run a direct model call reaches no agent bus.
        await model.ainvoke([Message.user("direct")])
        assert len(heard_running) == 1
        assert not model._observed()


# AgentRunStartEvent, AgentRunEndEvent, DraftRejectedEvent


def _run_events_of(agent) -> List[object]:
    seen: List[object] = []
    agent.events.subscribe_all(seen.append)
    return seen


def _real_executor(comps) -> None:
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry

    comps["tool_executor"] = ToolExecutor(ToolRegistry())


def _names(seen: List[object]) -> List[str]:
    return [type(event).__name__ for event in seen]


class _Stop(BaseException):
    """A raise that no handler for Exception catches."""


class TestRunStartAndEnd:
    @pytest.mark.asyncio
    async def test_the_start_follows_the_entry_and_precedes_step_zero(
        self, mock_components, build_agent
    ):
        from fairlib import AgentRunEndEvent, AgentRunStartEvent, Commit

        _real_executor(mock_components)
        agent = build_agent(mock_components)
        _planner_returns_final_answer(mock_components, text="ok")
        seen = _run_events_of(agent)
        held: List[object] = []
        agent.events.subscribe(
            AgentRunStartEvent, lambda e: held.append(agent.transcript.records)
        )

        assert await agent.arun("hi") == "ok"

        names = _names(seen)
        start_at = names.index("AgentRunStartEvent")
        user_at = next(
            i for i, e in enumerate(seen) if isinstance(e, Commit) and e.kind == "user"
        )
        assert user_at < start_at < names.index("AgentStepEvent")
        assert names[-1] == "AgentRunEndEvent"
        start, end = seen[start_at], seen[-1]
        assert isinstance(start, AgentRunStartEvent)
        assert isinstance(end, AgentRunEndEvent)
        assert start.input.text == "hi"
        assert isinstance(start.run_id, str) and start.run_id == end.run_id
        assert start.view == held[0]
        assert start.view[-1] is seen[user_at]

    @pytest.mark.asyncio
    async def test_the_start_view_and_later_records_fold_to_each_steps_view(
        self, mock_components, build_agent
    ):
        from fairlib import AgentRunStartEvent, AgentStepEvent, TranscriptView
        from fairlib.core.session_records import SESSION_RECORD_TYPES
        from fairlib.modules.memory.base import WorkingMemory
        from tests.core.log_view import view_of

        _real_executor(mock_components)
        mock_components["memory"] = WorkingMemory(max_size=3)
        agent = build_agent(mock_components)
        _planner_returns_final_answer(mock_components, text="first")
        await agent.arun("one")
        await agent.arun("two")
        _planner_returns_final_answer(mock_components, text="third")
        seen = _run_events_of(agent)

        await agent.arun("three")

        start = next(e for e in seen if isinstance(e, AgentRunStartEvent))
        step = next(e for e in seen if isinstance(e, AgentStepEvent))
        before_step = seen[seen.index(start) + 1 : seen.index(step)]
        records = [e for e in before_step if type(e) in SESSION_RECORD_TYPES]
        assert len(start.view) < len(agent.session_log.records)
        assert len(await view_of((*start.view, *records))) == step.history_length
        after = [
            e for e in seen[seen.index(start) + 1 :] if type(e) in SESSION_RECORD_TYPES
        ]
        view = TranscriptView(agent.session_log).messages
        assert await view_of((*start.view, *after)) == view

    @pytest.mark.asyncio
    async def test_a_run_that_answers_ends_completed(
        self, mock_components, build_agent
    ):
        from fairlib import AgentRunEndEvent, SessionStatus

        _real_executor(mock_components)
        agent = build_agent(mock_components)
        _planner_returns_final_answer(mock_components, text="ok")
        seen = _run_events_of(agent)

        await agent.arun("hi")

        ends = [e for e in seen if isinstance(e, AgentRunEndEvent)]
        assert [(e.status, e.error_type) for e in ends] == [
            (SessionStatus.COMPLETED, None)
        ]

    @pytest.mark.asyncio
    async def test_a_fairlib_error_ends_the_run_failed_once(
        self, mock_components, build_agent
    ):
        from fairlib import AgentRunEndEvent, SessionStatus
        from fairlib.core.errors import ConfigurationError

        _real_executor(mock_components)
        agent = build_agent(mock_components)
        mock_components["planner"].aplan = AsyncMock(
            side_effect=ConfigurationError("not set up")
        )
        seen = _run_events_of(agent)

        with pytest.raises(ConfigurationError):
            await agent.arun("hi")

        ends = [e for e in seen if isinstance(e, AgentRunEndEvent)]
        assert [(e.status, e.error_type) for e in ends] == [
            (SessionStatus.FAILED, "ConfigurationError")
        ]
        assert _names(seen)[-2:] == ["Status", "AgentRunEndEvent"]

    @pytest.mark.asyncio
    async def test_any_other_raise_ends_the_run_interrupted_once(
        self, mock_components, build_agent
    ):
        from fairlib import AgentRunEndEvent, SessionStatus

        _real_executor(mock_components)
        agent = build_agent(mock_components)
        mock_components["planner"].aplan = AsyncMock(side_effect=_Stop())
        seen = _run_events_of(agent)

        with pytest.raises(_Stop):
            await agent.arun("hi")

        ends = [e for e in seen if isinstance(e, AgentRunEndEvent)]
        assert [(e.status, e.error_type) for e in ends] == [
            (SessionStatus.INTERRUPTED, "_Stop")
        ]

    @pytest.mark.asyncio
    async def test_a_cancelled_run_ends_interrupted_once(
        self, mock_components, build_agent
    ):
        import asyncio

        from fairlib import AgentRunEndEvent, SessionStatus

        _real_executor(mock_components)
        agent = build_agent(mock_components)
        planning = asyncio.Event()

        async def _aplan(history, current_request, **kwargs):
            planning.set()
            await asyncio.sleep(30)

        mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)
        seen = _run_events_of(agent)

        task = asyncio.ensure_future(agent.arun("hi"))
        await asyncio.wait_for(planning.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

        ends = [e for e in seen if isinstance(e, AgentRunEndEvent)]
        assert [(e.status, e.error_type) for e in ends] == [
            (SessionStatus.INTERRUPTED, "CancelledError")
        ]

    @pytest.mark.asyncio
    async def test_a_cancel_while_the_failed_status_is_written_ends_interrupted(
        self, mock_components, build_agent
    ):
        """The end states how the run ended: the cancel, not the error it was handling."""
        import asyncio

        from fairlib import AgentRunEndEvent, SessionStatus, Status
        from fairlib.core.errors import ConfigurationError

        _real_executor(mock_components)
        agent = build_agent(mock_components)
        mock_components["planner"].aplan = AsyncMock(
            side_effect=ConfigurationError("not set up")
        )
        log = agent.session_log
        writing = asyncio.Event()
        append = log.append

        async def _append(records):
            if any(
                isinstance(r, Status) and r.status is SessionStatus.FAILED
                for r in records
            ):
                writing.set()
                await asyncio.sleep(30)
            await append(records)

        log.append = _append
        seen = _run_events_of(agent)

        task = asyncio.ensure_future(agent.arun("hi"))
        await asyncio.wait_for(writing.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

        ends = [e for e in seen if isinstance(e, AgentRunEndEvent)]
        assert [(e.status, e.error_type) for e in ends] == [
            (SessionStatus.INTERRUPTED, "CancelledError")
        ]

    @pytest.mark.asyncio
    async def test_a_refused_entry_starts_no_run_and_ends_none(
        self, mock_components, build_agent
    ):
        from fairlib.core.errors import InvalidAgentInputError

        _real_executor(mock_components)
        agent = build_agent(mock_components)
        _planner_returns_final_answer(mock_components)
        seen = _run_events_of(agent)

        with pytest.raises(InvalidAgentInputError):
            await agent.arun("hi", validator=lambda text: None, max_retries=-1)

        assert not {"AgentRunStartEvent", "AgentRunEndEvent"} & set(_names(seen))


class TestDraftRejectedEvent:
    @pytest.mark.asyncio
    async def test_each_rejection_precedes_its_rewrite_and_the_final_raise(
        self, mock_components, build_agent
    ):
        from fairlib import (
            AgentRunEndEvent,
            DraftRejectedEvent,
            SessionStatus,
            ValidatorRejectedError,
            Verdict,
        )

        _real_executor(mock_components)
        agent = build_agent(mock_components)
        _planner_returns_final_answer(mock_components, text="draft one")
        mock_components["llm_adapter"].replies = ["draft two"]
        feedback = iter(["too short", "still short"])

        async def _never(text: str) -> Verdict:
            return Verdict.reject(next(feedback))

        seen = _run_events_of(agent)

        with pytest.raises(ValidatorRejectedError):
            await agent.arun("hi", validator=_never, max_retries=1)

        rejections = [e for e in seen if isinstance(e, DraftRejectedEvent)]
        assert [(e.attempt, e.draft, e.feedback) for e in rejections] == [
            (1, "draft one", "too short"),
            (2, "draft two", "still short"),
        ]
        start = next(e for e in seen if type(e).__name__ == "AgentRunStartEvent")
        assert {e.run_id for e in rejections} == {start.run_id}
        assert {e.step for e in rejections} == {0}
        names = _names(seen)
        requests = [i for i, n in enumerate(names) if n == "ModelRequestEvent"]
        first_rejection = names.index("DraftRejectedEvent")
        assert requests and first_rejection < requests[-1]
        assert names[-3:] == ["DraftRejectedEvent", "Status", "AgentRunEndEvent"]
        assert seen[-1].status is SessionStatus.FAILED
        assert isinstance(seen[-1], AgentRunEndEvent)

    @pytest.mark.asyncio
    async def test_an_approved_rewrite_follows_one_rejection(
        self, mock_components, build_agent
    ):
        from fairlib import DraftRejectedEvent, Verdict

        _real_executor(mock_components)
        agent = build_agent(mock_components)
        _planner_returns_final_answer(mock_components, text="draft one")
        mock_components["llm_adapter"].replies = ["draft two"]
        verdicts = iter([Verdict.reject("again"), Verdict.approve()])

        async def _second(text: str) -> Verdict:
            return next(verdicts)

        seen = _run_events_of(agent)

        assert await agent.arun("hi", validator=_second, max_retries=1) == "draft two"

        rejections = [e for e in seen if isinstance(e, DraftRejectedEvent)]
        assert [(e.attempt, e.draft, e.feedback) for e in rejections] == [
            (1, "draft one", "again")
        ]
