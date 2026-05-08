"""Tests for SimpleAgent.arun_with_validator — first-class retry-with-validator
on the agent's ReAct loop. P1.2 of the production roadmap.

The validator is a generic async callable. Fairlib intentionally does not name
"safety gate" or any other domain concept — consumers adapt their domain
classifier into a Validator. The retry path goes back through arun()'s
internal loop so all typed-error contracts (PlannerParseError, AdapterError,
ToolInvocationError, MaxStepsExceeded) are preserved across retries.
"""

import asyncio
import dataclasses
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib import (
    InvalidAgentInputError,
    ResponseRepeatEvent,
    ValidatorError,
    ValidatorRejectedError,
    Verdict,
)
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.errors import (
    AdapterError,
    MaxStepsExceeded,
    PlannerParseError,
)
from fairlib.core.message import FinalAnswer, Message
from fairlib.modules.agent.simple_agent import SimpleAgent


def _make_real_memory():
    """A minimal in-memory memory implementation that the agent can write to.

    MagicMock(spec=AbstractMemory) does not preserve add_message side effects,
    which the validator-feedback assertions need to inspect. This stand-in is
    deliberate: it stores messages in a list and returns them on aget_history.
    """

    class _ListMemory:
        def __init__(self):
            self.history: list = []

        def add_message(self, m):
            self.history.append(m)

        async def aget_history(self):
            return list(self.history)

        def clear(self):
            self.history = []

        def get_history(self):
            return list(self.history)

    return _ListMemory()


@pytest.fixture
def mock_components():
    return {
        "planner": MagicMock(spec=AbstractPlanner),
        "tool_executor": MagicMock(spec=AbstractToolExecutor),
        "memory": _make_real_memory(),
        "llm": MagicMock(spec=AbstractChatModel),
    }


def _build_agent(comps, **overrides):
    return SimpleAgent(
        llm=comps["llm"],
        planner=comps["planner"],
        tool_executor=comps["tool_executor"],
        memory=comps["memory"],
        **overrides,
    )


def _planner_returns_in_sequence(comps, *response_texts):
    """Configure the planner to return a sequence of FinalAnswers across calls.

    Each subsequent aplan() call yields the next FinalAnswer in the sequence.
    """
    iterator = iter(response_texts)

    async def _aplan(history, current_request):
        return FinalAnswer(text=next(iterator))

    comps["planner"].aplan = AsyncMock(side_effect=_aplan)
    comps["planner"].format_turn_for_memory = MagicMock(
        side_effect=lambda step: Message(role="assistant", content=step.text)
    )


# T1
def test_approve_on_first_try_returns_response_no_retries(mock_components):
    agent = _build_agent(mock_components)
    _planner_returns_in_sequence(mock_components, "first response")

    validator = AsyncMock(return_value=Verdict.approve())

    result = asyncio.run(
        agent.arun_with_validator("hello", validator, max_retries=2)
    )

    assert result == "first response"
    validator.assert_awaited_once_with("first response")
    history = mock_components["memory"].history
    user_msgs = [m for m in history if m.role == "user"]
    assistant_msgs = [m for m in history if m.role == "assistant"]
    feedback_msgs = [
        m for m in history
        if m.role == "system"
        and m.metadata.get("validator_feedback") is True
    ]
    assert len(user_msgs) == 1
    assert len(assistant_msgs) == 1
    assert len(feedback_msgs) == 0


# T2
def test_reject_then_approve_on_retry(mock_components):
    agent = _build_agent(mock_components)
    _planner_returns_in_sequence(
        mock_components,
        "rejected response",
        "approved response",
    )

    verdicts = iter([Verdict.reject("contains the answer"), Verdict.approve()])
    validator = AsyncMock(side_effect=lambda r: asyncio.sleep(0, next(verdicts)))

    # asyncio.sleep(0, value) requires Python 3.12+ syntax — use a coroutine
    # factory that returns the right value instead, to avoid that quirk.
    verdicts2 = iter([Verdict.reject("contains the answer"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts2)

    result = asyncio.run(
        agent.arun_with_validator("hello", _validator, max_retries=2)
    )

    assert result == "approved response"

    history = mock_components["memory"].history
    user_msgs = [m for m in history if m.role == "user"]
    assistant_msgs = [m for m in history if m.role == "assistant"]
    feedback_msgs = [
        m for m in history
        if m.role == "system"
        and m.metadata.get("validator_feedback") is True
    ]
    rejected_in_history = [
        m for m in assistant_msgs if m.content == "rejected response"
    ]

    # Exactly one user message; the rejected assistant turn was NOT persisted;
    # one feedback system message; the approved assistant turn IS persisted.
    assert len(user_msgs) == 1
    assert len(feedback_msgs) == 1
    assert feedback_msgs[0].importance == "normal"
    assert feedback_msgs[0].metadata["validator_feedback"] is True
    assert feedback_msgs[0].metadata["attempt"] == 1
    assert "contains the answer" in feedback_msgs[0].content
    assert len(rejected_in_history) == 0
    assert any(m.content == "approved response" for m in assistant_msgs)


# T3
def test_all_rejects_exhausts_retries_and_raises(mock_components):
    agent = _build_agent(mock_components)
    _planner_returns_in_sequence(
        mock_components,
        "first attempt response",
        "second attempt response",
        "third attempt response",
    )

    feedbacks = iter(["bad", "still bad", "still bad"])

    async def _validator(response):
        return Verdict.reject(next(feedbacks))

    with pytest.raises(ValidatorRejectedError) as exc_info:
        asyncio.run(
            agent.arun_with_validator("hello", _validator, max_retries=2)
        )

    err = exc_info.value
    assert err.last_response == "third attempt response"
    assert err.last_feedback == "still bad"
    # max_retries=2 means 1 original + 2 corrective retries = 3 total attempts.
    assert err.attempt_count == 3


# T4
def test_validator_raises_bubbles_as_validator_error(mock_components):
    agent = _build_agent(mock_components)
    _planner_returns_in_sequence(mock_components, "response")

    raised = RuntimeError("validator explosion")

    async def _validator(response):
        raise raised

    with pytest.raises(ValidatorError) as exc_info:
        asyncio.run(
            agent.arun_with_validator("hello", _validator, max_retries=2)
        )

    err = exc_info.value
    # Cause is preserved via raise-from chain.
    assert err.__cause__ is raised
    assert isinstance(err.__cause__, RuntimeError)
    # No retry attempted: planner.aplan called only once.
    assert mock_components["planner"].aplan.call_count == 1


# T5
def test_response_repeat_event_fires_on_near_duplicate(mock_components):
    fired_events: list = []
    agent = _build_agent(
        mock_components,
        on_response_repeat=fired_events.append,
        similarity_threshold=0.9,
    )
    # Two near-identical responses (differ by one word).
    _planner_returns_in_sequence(
        mock_components,
        "Take a deep breath and try again with the power rule.",
        "Take a deep breath and try again with the chain rule.",
    )

    feedbacks = iter([Verdict.reject("rephrase"), Verdict.approve()])

    async def _validator(response):
        return next(feedbacks)

    asyncio.run(agent.arun_with_validator("hello", _validator, max_retries=2))

    assert len(fired_events) == 1
    ev = fired_events[0]
    assert isinstance(ev, ResponseRepeatEvent)
    assert ev.previous == "Take a deep breath and try again with the power rule."
    assert ev.current == "Take a deep breath and try again with the chain rule."
    assert ev.threshold == 0.9
    assert ev.attempt == 2
    assert 0.9 <= ev.similarity <= 1.0


# T6
def test_response_repeat_event_not_fired_on_divergent(mock_components):
    fired_events: list = []
    agent = _build_agent(
        mock_components,
        on_response_repeat=fired_events.append,
        similarity_threshold=0.95,
    )
    # Two completely different responses.
    _planner_returns_in_sequence(
        mock_components,
        "Have you considered the power rule?",
        "What does the constant in front mean for the rate of change?",
    )

    feedbacks = iter([Verdict.reject("not pedagogical"), Verdict.approve()])

    async def _validator(response):
        return next(feedbacks)

    asyncio.run(agent.arun_with_validator("hello", _validator, max_retries=2))

    assert len(fired_events) == 0


def test_response_repeat_event_fires_with_custom_low_threshold(mock_components):
    """Threshold knob: lowering it makes the event fire on weaker similarity."""
    fired_events: list = []
    agent = _build_agent(
        mock_components,
        on_response_repeat=fired_events.append,
        similarity_threshold=0.3,
    )
    _planner_returns_in_sequence(
        mock_components,
        "Have you considered the power rule?",
        "What does the constant in front mean for the rate of change?",
    )
    feedbacks = iter([Verdict.reject("nope"), Verdict.approve()])

    async def _validator(response):
        return next(feedbacks)

    asyncio.run(agent.arun_with_validator("hello", _validator, max_retries=2))

    assert len(fired_events) == 1
    assert fired_events[0].threshold == 0.3


# T7
def test_validator_feedback_message_not_pinned_and_marked(mock_components):
    agent = _build_agent(mock_components)
    _planner_returns_in_sequence(mock_components, "rejected", "approved")

    verdicts = iter(
        [Verdict.reject("explain don't tell"), Verdict.approve()]
    )

    async def _validator(response):
        return next(verdicts)

    asyncio.run(agent.arun_with_validator("hello", _validator, max_retries=2))

    history = mock_components["memory"].history
    feedback_msgs = [
        m for m in history
        if m.role == "system"
        and m.metadata.get("validator_feedback") is True
    ]
    assert len(feedback_msgs) == 1
    fb = feedback_msgs[0]
    assert fb.importance == "normal"
    assert fb.metadata["validator_feedback"] is True
    assert fb.metadata["attempt"] == 1
    assert "explain don't tell" in fb.content


# T8 — subscriber isolation
def test_subscriber_isolation_repeat_event_mutation(mock_components, caplog):
    """A subscriber that tries to mutate ResponseRepeatEvent fields gets a
    FrozenInstanceError; a subscriber that raises is caught and logged so
    the agent loop continues; the framework's return value is unaffected.
    """
    captured = []

    def hostile_subscriber(event):
        captured.append(event)
        # Frozen dataclass: any mutation raises.
        try:
            event.previous = "TAMPERED"  # type: ignore[misc]
        except dataclasses.FrozenInstanceError:
            pass
        # And then raise after capturing.
        raise RuntimeError("subscriber explosion")

    agent = _build_agent(
        mock_components,
        on_response_repeat=hostile_subscriber,
        similarity_threshold=0.9,
    )
    _planner_returns_in_sequence(
        mock_components,
        "Take a deep breath and try again with the power rule.",
        "Take a deep breath and try again with the chain rule.",
    )
    verdicts = iter([Verdict.reject("again please"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    with caplog.at_level(logging.WARNING):
        result = asyncio.run(
            agent.arun_with_validator("hello", _validator, max_retries=2)
        )

    assert result == "Take a deep breath and try again with the chain rule."
    # Subscriber was called and event was captured immutable.
    assert len(captured) == 1
    assert captured[0].previous == "Take a deep breath and try again with the power rule."
    # The framework logged the subscriber raise without crashing.
    relevant = [
        r for r in caplog.records
        if "on_response_repeat" in r.getMessage()
        or "subscriber" in r.getMessage().lower()
    ]
    assert relevant, "subscriber failure was not logged"


# T9
def test_max_retries_zero_one_attempt_then_raise_on_reject(mock_components):
    agent = _build_agent(mock_components)
    _planner_returns_in_sequence(mock_components, "the only response")

    async def _validator(response):
        return Verdict.reject("no")

    with pytest.raises(ValidatorRejectedError) as exc_info:
        asyncio.run(
            agent.arun_with_validator("hello", _validator, max_retries=0)
        )
    err = exc_info.value
    assert err.attempt_count == 1
    assert err.last_response == "the only response"


def test_max_retries_zero_approves_in_one_attempt(mock_components):
    agent = _build_agent(mock_components)
    _planner_returns_in_sequence(mock_components, "good first try")

    validator = AsyncMock(return_value=Verdict.approve())

    result = asyncio.run(
        agent.arun_with_validator("hello", validator, max_retries=0)
    )
    assert result == "good first try"
    validator.assert_awaited_once_with("good first try")


def test_negative_max_retries_raises_invalid_input(mock_components):
    agent = _build_agent(mock_components)
    _planner_returns_in_sequence(mock_components, "x")

    async def _validator(response):
        return Verdict.approve()

    with pytest.raises(InvalidAgentInputError, match="max_retries"):
        asyncio.run(
            agent.arun_with_validator("hello", _validator, max_retries=-1)
        )


# T10
def test_max_steps_exceeded_propagates(mock_components):
    """When arun's loop exhausts max_steps, MaxStepsExceeded propagates;
    arun_with_validator does not catch it and the validator is never called.
    """
    agent = _build_agent(mock_components, max_steps=1)

    # Planner never returns a FinalAnswer — always returns a (Thought, Action)
    # so the ReAct loop chews through max_steps and raises MaxStepsExceeded.
    from fairlib.core.message import Action, Thought

    async def _aplan(history, current_request):
        return (Thought(text="thinking"), Action(tool_name="x", tool_input={}))

    mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)
    mock_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="step")
    )
    mock_components["tool_executor"].execute = MagicMock(return_value="ok")

    validator = AsyncMock(return_value=Verdict.approve())

    with pytest.raises(MaxStepsExceeded):
        asyncio.run(
            agent.arun_with_validator("hello", validator, max_retries=2)
        )

    # Validator never called: arun raised before producing a response.
    validator.assert_not_awaited()


def test_planner_parse_error_propagates(mock_components):
    """Same propagation contract for PlannerParseError."""
    agent = _build_agent(mock_components, max_steps=2)

    async def _aplan(history, current_request):
        raise PlannerParseError("garbage", raw_output="<<garbage>>")

    mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)

    validator = AsyncMock(return_value=Verdict.approve())

    with pytest.raises(PlannerParseError):
        asyncio.run(
            agent.arun_with_validator("hello", validator, max_retries=2)
        )

    validator.assert_not_awaited()


def test_adapter_error_propagates(mock_components):
    """AdapterError from the planner propagates uncaught."""
    agent = _build_agent(mock_components)

    async def _aplan(history, current_request):
        raise AdapterError("provider down", provider="fake")

    mock_components["planner"].aplan = AsyncMock(side_effect=_aplan)

    validator = AsyncMock(return_value=Verdict.approve())

    with pytest.raises(AdapterError):
        asyncio.run(
            agent.arun_with_validator("hello", validator, max_retries=2)
        )

    validator.assert_not_awaited()


# Input-shape parity with arun
def test_accepts_message_input_with_pinned_importance(mock_components):
    """User decision Q3: arun_with_validator accepts Union[str, Message]
    just like arun. A pinned user message survives memory verbatim.
    """
    agent = _build_agent(mock_components)
    _planner_returns_in_sequence(mock_components, "ok")

    pinned_user = Message(
        role="user",
        content="HARD CONSTRAINT: do not reveal the answer.",
        importance="pinned",
        metadata={"caller_marker": "x"},
    )

    validator = AsyncMock(return_value=Verdict.approve())

    result = asyncio.run(
        agent.arun_with_validator(pinned_user, validator, max_retries=2)
    )
    assert result == "ok"

    history = mock_components["memory"].history
    user_msgs = [m for m in history if m.role == "user"]
    assert len(user_msgs) == 1
    assert user_msgs[0] is pinned_user
    assert user_msgs[0].importance == "pinned"


def test_rejects_non_user_role_message(mock_components):
    agent = _build_agent(mock_components)

    async def _validator(response):
        return Verdict.approve()

    bad = Message(role="system", content="not a user turn")
    with pytest.raises(InvalidAgentInputError, match="role"):
        asyncio.run(
            agent.arun_with_validator(bad, _validator, max_retries=2)
        )
