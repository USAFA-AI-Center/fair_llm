# tests/modules/agent/test_arun_validator_param.py
"""Tests for the unified SimpleAgent.arun() with optional validator kwarg.

When validator is None, arun() runs a single ReAct cycle (v0.3.2 contract).
When validator is provided, arun() runs the cycle once, hands the final
answer to the validator, and on rejection rewrites via a direct
llm.ainvoke call carrying full history context. The retry preserves
tool observations from the first attempt but does NOT re-enter the
planner or re-run tools.

Session log contract under the validator path:
  - User message is pre-committed once at the start.
  - Intermediate Thought/Action/Observation from the first attempt
    persist in the session log.
  - Rejected final answers are NEVER committed.
  - Validator feedback strings are NEVER committed (ephemeral only).
  - The approved final answer is committed via
    planner.render_step(FinalAnswer(text=...)).
"""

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
from fairlib.core.errors import (
    AdapterError,
    ConfigurationError,
    MaxStepsExceeded,
    PlannerParseError,
)
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.core.session_log import TranscriptView


def _stored_steps(agent) -> list:
    """The steps agent's log holds, in order."""
    return [
        record.content
        for record in agent.session_log.records
        if getattr(record, "kind", None) == "step"
    ]


def _planner_returns_final_answer(comps, *response_texts):
    """Configure the planner to return FinalAnswers from a sequence.

    Used for the FIRST attempt of each turn (validator path) or for
    non-validator arun() calls. The planner is only called once per
    arun() invocation under the validator path; retries bypass it.
    """
    iterator = iter(response_texts)

    async def _aplan(history, current_request, **kwargs):
        return FinalAnswer(text=next(iterator))

    comps["planner"].aplan = AsyncMock(side_effect=_aplan)
    comps["planner"].render_step = MagicMock(
        side_effect=lambda step: Message.assistant(
            step.text if isinstance(step, FinalAnswer) else step.thought.text
        )
    )


def _llm_returns_in_sequence(comps, *response_texts):
    """Configure the model to return responses from a sequence.

    Used for retry attempts (direct LLM calls in the validator path).
    """
    comps["llm_adapter"].replies = list(response_texts)


# -- validator=None preserves v0.3.2 arun() contract ----------------


@pytest.mark.asyncio
async def test_validator_none_default_runs_v0_3_2_arun(agent_components, build_agent):
    """validator defaults to None: arun("hello") works exactly as v0.3.2."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "the answer")

    result = await agent.arun("hello")
    assert result == "the answer"

    history = list(
        TranscriptView(
            agent_components["session_log"], agent_components["planner"]
        ).messages
    )
    user_msgs = [m for m in history if m.role == "user"]
    assistant_msgs = [m for m in history if m.role == "assistant"]
    assert len(user_msgs) == 1
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].text == "the answer"


@pytest.mark.asyncio
async def test_validator_none_explicit_runs_v0_3_2_arun(agent_components, build_agent):
    """Passing validator=None explicitly is identical to omitting it."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "the answer")

    result = await agent.arun("hello", validator=None)
    assert result == "the answer"
    # llm.ainvoke never called (no validator means no retry path).
    assert agent_components["llm_adapter"].requests == []


# -- Approve on first try -----------------------------------------


@pytest.mark.asyncio
async def test_approve_on_first_try_returns_response_no_retries(
    agent_components, build_agent
):
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "first response")

    validator = AsyncMock(return_value=Verdict.approve())

    result = await agent.arun("hello", validator=validator, max_retries=2)

    assert result == "first response"
    validator.assert_awaited_once_with("first response")

    history = list(
        TranscriptView(
            agent_components["session_log"], agent_components["planner"]
        ).messages
    )
    user_msgs = [m for m in history if m.role == "user"]
    assistant_msgs = [m for m in history if m.role == "assistant"]

    # Exactly one user message (pre-committed); one approved assistant message.
    assert len(user_msgs) == 1
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].text == "first response"

    # No retry: llm.ainvoke never called.
    assert agent_components["llm_adapter"].requests == []


# -- Reject then approve on retry -----------------------------------


@pytest.mark.asyncio
async def test_reject_then_approve_on_retry(agent_components, build_agent):
    """First attempt via planner is rejected; retry via direct llm.ainvoke
    is approved. Memory contains user msg + approved retry, NOT rejected
    response and NOT feedback strings."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "rejected response")
    _llm_returns_in_sequence(agent_components, "approved retry response")

    verdicts = iter(
        [
            Verdict.reject("contains the answer"),
            Verdict.approve(),
        ]
    )

    async def _validator(response):
        return next(verdicts)

    result = await agent.arun("hello", validator=_validator, max_retries=2)

    assert result == "approved retry response"

    history = list(
        TranscriptView(
            agent_components["session_log"], agent_components["planner"]
        ).messages
    )
    user_msgs = [m for m in history if m.role == "user"]
    assistant_msgs = [m for m in history if m.role == "assistant"]

    # Session log contract:
    # - One user msg (pre-committed)
    # - NO rejected response in the log
    # - The approved retry response IS in the log
    # - NO validator feedback messages in the log (feedback is ephemeral)
    assert len(user_msgs) == 1
    assert not any(m.text == "rejected response" for m in assistant_msgs)
    assert any(m.text == "approved retry response" for m in assistant_msgs)

    feedback_in_log = [
        m
        for m in history
        if (getattr(m, "metadata", None) or {}).get("validator_feedback") is True
    ]
    assert len(feedback_in_log) == 0, (
        "validator feedback must not be committed to the session log"
    )

    # Retry went through llm.ainvoke (direct), not a second planner.aplan.
    assert agent_components["planner"].aplan.call_count == 1
    assert len(agent_components["llm_adapter"].requests) == 1


# -- All rejects raises -----------------------------------------


@pytest.mark.asyncio
async def test_all_rejects_exhausts_retries_and_raises(agent_components, build_agent):
    """When every attempt is rejected, ValidatorRejectedError carries
    the last response, last feedback, and total attempt count."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "first attempt")
    _llm_returns_in_sequence(
        agent_components,
        "second attempt",
        "third attempt",
    )

    feedbacks = iter(["bad", "still bad", "still bad"])

    async def _validator(response):
        return Verdict.reject(next(feedbacks))

    with pytest.raises(ValidatorRejectedError) as exc_info:
        await agent.arun("hello", validator=_validator, max_retries=2)

    err = exc_info.value
    assert err.last_response == "third attempt"
    assert err.last_feedback == "still bad"
    # max_retries=2 means 1 original + 2 corrective retries = 3 total attempts.
    assert err.attempt_count == 3

    # Memory contract: user msg pre-committed; NO assistant messages (all
    # rejected); NO feedback messages.
    history = list(
        TranscriptView(
            agent_components["session_log"], agent_components["planner"]
        ).messages
    )
    assert len([m for m in history if m.role == "user"]) == 1
    assert len([m for m in history if m.role == "assistant"]) == 0
    assert not any(
        (getattr(m, "metadata", None) or {}).get("validator_feedback") for m in history
    )


# -- Validator raises -----------------------------------------


@pytest.mark.asyncio
async def test_validator_raises_bubbles_as_validator_error(
    agent_components, build_agent
):
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "response")

    raised = RuntimeError("validator explosion")

    async def _validator(response):
        raise raised

    with pytest.raises(ValidatorError) as exc_info:
        await agent.arun("hello", validator=_validator, max_retries=2)

    err = exc_info.value
    # Cause is preserved via raise-from chain.
    assert err.__cause__ is raised
    assert isinstance(err.__cause__, RuntimeError)
    # attempt attribute carries the position in the retry sequence.
    assert err.attempt == 1
    # No retry attempted: planner.aplan called once, llm.ainvoke never.
    assert agent_components["planner"].aplan.call_count == 1
    assert agent_components["llm_adapter"].requests == []


@pytest.mark.asyncio
async def test_validator_raises_fairlib_error_propagates_uncaught(
    agent_components, build_agent
):
    """A validator that raises a FairlibError subclass (e.g. AdapterError
    from a nested LLM call inside the validator) surfaces as that type,
    NOT wrapped in ValidatorError. The framework's typed-error contract
    takes precedence over the validator's "I errored" signal so that
    callers can route on the original error type."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "response")

    inner = AdapterError("nested adapter call failed", provider="openai")

    async def _validator(response):
        raise inner

    with pytest.raises(AdapterError) as exc_info:
        await agent.arun("hello", validator=_validator, max_retries=2)

    # The same instance propagates — not wrapped, not replaced.
    assert exc_info.value is inner
    assert exc_info.value.provider == "openai"
    # No retry attempted.
    assert agent_components["planner"].aplan.call_count == 1
    assert agent_components["llm_adapter"].requests == []


@pytest.mark.asyncio
async def test_validator_raises_planner_parse_error_propagates_uncaught(
    agent_components, build_agent
):
    """Same propagation contract for PlannerParseError raised inside the
    validator. The validator is a consumer-side oracle; if it bubbles up
    a typed framework error, that's a structured signal the caller wants
    to handle as itself, not as a generic ValidatorError."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "response")

    inner = PlannerParseError("validator's nested planner choked", raw_output="...")

    async def _validator(response):
        raise inner

    with pytest.raises(PlannerParseError) as exc_info:
        await agent.arun("hello", validator=_validator, max_retries=2)

    assert exc_info.value is inner
    assert exc_info.value.raw_output == "..."


# -- Retry uses llm.ainvoke with correct prompt shape ----------------


@pytest.mark.asyncio
async def test_retry_passes_correct_prompt_shape_to_llm_ainvoke(
    agent_components, build_agent
):
    """On rejection, llm.ainvoke receives:
    [system msg with role_description,
     *history (user msg + any intermediate steps),
     assistant msg with the rejected response (ephemeral),
     user msg with feedback + framing]
    """
    _planner_with_role(agent_components, None)
    agent = build_agent(agent_components)
    agent.role_description = "TUTOR_ROLE"
    _planner_returns_final_answer(agent_components, "rejected text")
    _llm_returns_in_sequence(agent_components, "approved retry")

    verdicts = iter(
        [
            Verdict.reject("the reason for rejection"),
            Verdict.approve(),
        ]
    )

    async def _validator(response):
        return next(verdicts)

    await agent.arun(
        "hello user request",
        validator=_validator,
        max_retries=2,
    )

    # Retry call: llm.ainvoke called exactly once.
    assert len(agent_components["llm_adapter"].requests) == 1
    messages = agent_components["llm_adapter"].requests[-1].messages

    # Position 0: system message carrying role_description.
    assert messages[0].role == "system"
    assert messages[0].text == "TUTOR_ROLE"

    # Position -2: assistant role with rejected response (ephemeral).
    assert messages[-2].role == "assistant"
    assert messages[-2].text == "rejected text"

    # Position -1: user role with feedback content and the fixed framing.
    assert messages[-1].role == "user"
    assert "the reason for rejection" in messages[-1].text
    assert "Reply with only the rewritten answer" in messages[-1].text

    # Between system_msg and ephemeral assistant_msg: the history slice
    # (pre-committed user msg). Rejected response is NOT in history — it
    # only appears as the ephemeral assistant_msg at -2.
    history_slice = messages[1:-2]
    assert any(
        m.role == "user" and m.text == "hello user request" for m in history_slice
    )
    assert not any(
        m.role == "assistant" and m.text == "rejected text" for m in history_slice
    )


@pytest.mark.asyncio
async def test_multi_retry_only_shows_most_recent_rejected_response(
    agent_components, build_agent
):
    """On retry 2 (third overall attempt), llm.ainvoke sees retry 1's
    rejected response as the ephemeral assistant turn — NOT the chain of
    all prior rejections. Avoids ballooning context and anchoring on
    cumulative bad patterns."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "first rejected")
    _llm_returns_in_sequence(
        agent_components,
        "second rejected",
        "third approved",
    )

    verdicts = iter(
        [
            Verdict.reject("reason 1"),
            Verdict.reject("reason 2"),
            Verdict.approve(),
        ]
    )

    async def _validator(response):
        return next(verdicts)

    result = await agent.arun(
        "hello",
        validator=_validator,
        max_retries=2,
    )

    assert result == "third approved"
    assert len(agent_components["llm_adapter"].requests) == 2

    # Retry 1: ephemeral assistant turn carries "first rejected".
    first_call_messages = agent_components["llm_adapter"].requests[0].messages
    assert first_call_messages[-2].role == "assistant"
    assert first_call_messages[-2].text == "first rejected"
    assert "reason 1" in first_call_messages[-1].text

    # Retry 2: ephemeral assistant turn carries "second rejected" — the
    # most recent — NOT "first rejected".
    second_call_messages = agent_components["llm_adapter"].requests[1].messages
    assert second_call_messages[-2].role == "assistant"
    assert second_call_messages[-2].text == "second rejected"
    assert "reason 2" in second_call_messages[-1].text
    # First rejection's response and feedback string do NOT appear anywhere
    # in retry 2's message list — not in history, not in the framing.
    assert not any(m.text == "first rejected" for m in second_call_messages if m.text)
    assert not any("reason 1" in (m.text or "") for m in second_call_messages)


@pytest.mark.asyncio
async def test_approved_retry_committed_via_planner_render_step(
    agent_components, build_agent
):
    """The log stores the approved retry as a FinalAnswer, and the view renders
    it through the planner's render_step, so the next turn's planner sees a
    consistent history shape."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "rejected")
    _llm_returns_in_sequence(agent_components, "approved")
    agent_components["planner"].render_step = MagicMock(
        side_effect=lambda step: Message.assistant(f"rendered {step.text}")
    )

    verdicts = iter([Verdict.reject("no"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    await agent.arun("hello", validator=_validator, max_retries=2)

    assert [step.text for step in _stored_steps(agent)] == ["approved"]
    assert agent.transcript.messages[-1].text == "rendered approved"


# -- response_repeat event firing -----------------------------------


@pytest.mark.asyncio
async def test_response_repeat_event_fires_on_near_duplicate(
    agent_components, build_agent
):
    fired_events: list = []
    agent = build_agent(agent_components)
    agent.events.subscribe(ResponseRepeatEvent, fired_events.append)

    _planner_returns_final_answer(
        agent_components,
        "Take a deep breath and try again with the power rule.",
    )
    # Retry produces a near-duplicate (differ by one word).
    _llm_returns_in_sequence(
        agent_components,
        "Take a deep breath and try again with the chain rule.",
    )

    verdicts = iter([Verdict.reject("rephrase"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    await agent.arun(
        "hello",
        validator=_validator,
        max_retries=2,
        similarity_threshold=0.9,
    )

    assert len(fired_events) == 1
    ev = fired_events[0]
    assert isinstance(ev, ResponseRepeatEvent)
    assert ev.previous == "Take a deep breath and try again with the power rule."
    assert ev.current == "Take a deep breath and try again with the chain rule."
    assert ev.threshold == 0.9
    assert ev.attempt == 2
    assert 0.9 <= ev.similarity <= 1.0


@pytest.mark.asyncio
async def test_response_repeat_event_fires_on_bus_without_kwarg(
    agent_components, build_agent
):
    """The bus is the sole surface: a ResponseRepeatEvent subscriber
    registered on agent.events receives the event emitted during validator
    retries.
    """
    bus_events: list = []
    agent = build_agent(agent_components)
    agent.events.subscribe(ResponseRepeatEvent, bus_events.append)

    _planner_returns_final_answer(
        agent_components,
        "Take a deep breath and try again with the power rule.",
    )
    _llm_returns_in_sequence(
        agent_components,
        "Take a deep breath and try again with the chain rule.",
    )

    verdicts = iter([Verdict.reject("rephrase"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    await agent.arun(
        "hello",
        validator=_validator,
        max_retries=2,
        similarity_threshold=0.9,
    )

    assert len(bus_events) == 1
    ev = bus_events[0]
    assert isinstance(ev, ResponseRepeatEvent)
    assert ev.attempt == 2
    assert ev.threshold == 0.9
    assert 0.9 <= ev.similarity <= 1.0


@pytest.mark.asyncio
async def test_response_repeat_event_not_fired_on_divergent(
    agent_components, build_agent
):
    fired_events: list = []
    agent = build_agent(agent_components)
    agent.events.subscribe(ResponseRepeatEvent, fired_events.append)

    _planner_returns_final_answer(
        agent_components,
        "Have you considered the power rule?",
    )
    _llm_returns_in_sequence(
        agent_components,
        "What does the constant in front mean for the rate of change?",
    )

    verdicts = iter([Verdict.reject("not pedagogical"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    await agent.arun(
        "hello",
        validator=_validator,
        max_retries=2,
        similarity_threshold=0.95,
    )

    assert len(fired_events) == 0


@pytest.mark.asyncio
async def test_response_repeat_event_fires_with_custom_low_threshold(
    agent_components, build_agent
):
    """Threshold knob: lowering it makes the event fire on weaker similarity."""
    fired_events: list = []
    agent = build_agent(agent_components)
    agent.events.subscribe(ResponseRepeatEvent, fired_events.append)
    _planner_returns_final_answer(
        agent_components,
        "Have you considered the power rule?",
    )
    _llm_returns_in_sequence(
        agent_components,
        "What does the constant in front mean for the rate of change?",
    )
    verdicts = iter([Verdict.reject("nope"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    await agent.arun(
        "hello",
        validator=_validator,
        max_retries=2,
        similarity_threshold=0.3,
    )

    assert len(fired_events) == 1
    assert fired_events[0].threshold == 0.3


@pytest.mark.asyncio
async def test_subscriber_isolation_repeat_event_mutation(
    agent_components, build_agent, caplog
):
    """A subscriber that tries to mutate ResponseRepeatEvent fields gets a
    FrozenInstanceError; a subscriber that raises is caught and logged so
    the agent loop continues; the framework's return value is unaffected.
    """
    captured = []

    def hostile_subscriber(event):
        captured.append(event)
        # Frozen dataclass: any mutation raises.
        try:
            event.previous = "TAMPERED"
        except dataclasses.FrozenInstanceError:
            pass
        raise RuntimeError("subscriber explosion")

    agent = build_agent(agent_components)
    agent.events.subscribe(ResponseRepeatEvent, hostile_subscriber)
    _planner_returns_final_answer(
        agent_components,
        "Take a deep breath and try again with the power rule.",
    )
    _llm_returns_in_sequence(
        agent_components,
        "Take a deep breath and try again with the chain rule.",
    )
    verdicts = iter([Verdict.reject("again please"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    with caplog.at_level(logging.WARNING):
        result = await agent.arun(
            "hello",
            validator=_validator,
            max_retries=2,
            similarity_threshold=0.9,
        )

    assert result == "Take a deep breath and try again with the chain rule."
    # Subscriber was called and event was captured immutable.
    assert len(captured) == 1
    assert (
        captured[0].previous == "Take a deep breath and try again with the power rule."
    )
    # The bus logged the subscriber raise without crashing.
    relevant = [r for r in caplog.records if "subscriber" in r.getMessage().lower()]
    assert relevant, "subscriber failure was not logged"


# -- max_retries edge cases --------------------


@pytest.mark.asyncio
async def test_max_retries_zero_one_attempt_then_raise_on_reject(
    agent_components, build_agent
):
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "the only response")

    async def _validator(response):
        return Verdict.reject("no")

    with pytest.raises(ValidatorRejectedError) as exc_info:
        await agent.arun("hello", validator=_validator, max_retries=0)
    err = exc_info.value
    assert err.attempt_count == 1
    assert err.last_response == "the only response"
    # No retry attempts: llm.ainvoke never called.
    assert agent_components["llm_adapter"].requests == []


@pytest.mark.asyncio
async def test_max_retries_zero_approves_in_one_attempt(agent_components, build_agent):
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "good first try")

    validator = AsyncMock(return_value=Verdict.approve())

    result = await agent.arun("hello", validator=validator, max_retries=0)
    assert result == "good first try"
    validator.assert_awaited_once_with("good first try")


@pytest.mark.asyncio
async def test_negative_max_retries_raises_invalid_input(agent_components, build_agent):
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "x")

    async def _validator(response):
        return Verdict.approve()

    with pytest.raises(InvalidAgentInputError, match="max_retries"):
        await agent.arun("hello", validator=_validator, max_retries=-1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_retries", "shown"),
    [("2", "type str"), (-(10**5000), "type int")],
    ids=["str", "huge_negative"],
)
async def test_a_max_retries_that_is_not_a_non_negative_int_is_refused_by_its_type(
    agent_components, build_agent, max_retries, shown
):
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "x")

    async def _validator(response):
        return Verdict.approve()

    with pytest.raises(InvalidAgentInputError, match="non-negative int") as refused:
        await agent.arun("hello", validator=_validator, max_retries=max_retries)
    assert shown in str(refused.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("threshold", ["0.5", True], ids=["str", "bool"])
async def test_a_similarity_threshold_that_is_not_a_number_is_refused_with_a_validator(
    agent_components, build_agent, threshold
):
    """Refused before anything is written; with no validator it is not read."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "x")
    validator = AsyncMock(return_value=Verdict.approve())

    with pytest.raises(ConfigurationError, match="similarity_threshold"):
        await agent.arun("hello", validator=validator, similarity_threshold=threshold)
    assert list(agent.transcript.messages) == []
    assert await agent.arun("hello", similarity_threshold=threshold) == "x"


# -- Error propagation ----------------------------


@pytest.mark.asyncio
async def test_max_steps_exceeded_propagates(agent_components, build_agent):
    """When the FIRST attempt's ReAct loop exhausts max_steps,
    MaxStepsExceeded propagates; the validator is never called and no
    retry runs (we never produced a final answer)."""
    agent = build_agent(agent_components, max_steps=1)

    async def _aplan(history, current_request, **kwargs):
        return ToolCallBatch(
            thought=Thought(text="thinking"),
            actions=(Action(tool_name="x", tool_input={}),),
        )

    agent_components["planner"].aplan = AsyncMock(side_effect=_aplan)
    agent_components["planner"].render_step = MagicMock(
        return_value=Message.assistant("step")
    )

    validator = AsyncMock(return_value=Verdict.approve())

    with pytest.raises(MaxStepsExceeded):
        await agent.arun("hello", validator=validator, max_retries=2)

    validator.assert_not_awaited()
    assert agent_components["llm_adapter"].requests == []


@pytest.mark.asyncio
async def test_planner_parse_error_propagates(agent_components, build_agent):
    """PlannerParseError from the FIRST attempt propagates; validator
    never called; no retry runs."""
    agent = build_agent(agent_components, max_steps=2)

    async def _aplan(history, current_request, **kwargs):
        raise PlannerParseError("garbage", raw_output="<<garbage>>")

    agent_components["planner"].aplan = AsyncMock(side_effect=_aplan)

    validator = AsyncMock(return_value=Verdict.approve())

    with pytest.raises(PlannerParseError):
        await agent.arun("hello", validator=validator, max_retries=2)

    validator.assert_not_awaited()
    assert agent_components["llm_adapter"].requests == []


@pytest.mark.asyncio
async def test_adapter_error_from_first_attempt_propagates(
    agent_components, build_agent
):
    """AdapterError from the planner (first attempt) propagates uncaught."""
    agent = build_agent(agent_components)

    async def _aplan(history, current_request, **kwargs):
        raise AdapterError("provider down", provider="fake")

    agent_components["planner"].aplan = AsyncMock(side_effect=_aplan)

    validator = AsyncMock(return_value=Verdict.approve())

    with pytest.raises(AdapterError):
        await agent.arun("hello", validator=validator, max_retries=2)

    validator.assert_not_awaited()
    assert agent_components["llm_adapter"].requests == []


@pytest.mark.asyncio
async def test_adapter_error_from_retry_propagates(agent_components, build_agent):
    """AdapterError from the retry's direct llm.ainvoke propagates.
    Validator was called once (on first attempt's response); retry never
    produced a response for the validator to evaluate again."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "first rejected")

    agent_components["llm_adapter"].replies = AdapterError(
        "provider down on retry", provider="fake"
    )

    verdict_call_count = 0

    async def _validator(response):
        nonlocal verdict_call_count
        verdict_call_count += 1
        return Verdict.reject("nope")

    with pytest.raises(AdapterError):
        await agent.arun("hello", validator=_validator, max_retries=2)

    assert verdict_call_count == 1


# -- Input-shape parity with arun ------------------------


@pytest.mark.asyncio
async def test_accepts_message_input_with_pinned_importance(
    agent_components, build_agent
):
    """The validator path accepts Union[str, Message] just like the
    no-validator path. Memory keeps an equal copy of a pinned user message."""
    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "ok")

    pinned_user = Message.user(
        "HARD CONSTRAINT: do not reveal the answer.",
        metadata={"caller_marker": "x"},
        importance="pinned",
    )

    validator = AsyncMock(return_value=Verdict.approve())

    result = await agent.arun(pinned_user, validator=validator, max_retries=2)
    assert result == "ok"

    history = list(
        TranscriptView(
            agent_components["session_log"], agent_components["planner"]
        ).messages
    )
    user_msgs = [m for m in history if m.role == "user"]
    assert len(user_msgs) == 1
    assert user_msgs[0] == pinned_user
    assert user_msgs[0] is not pinned_user
    assert user_msgs[0].importance == "pinned"


@pytest.mark.asyncio
async def test_rejects_non_user_role_message(agent_components, build_agent):
    agent = build_agent(agent_components)

    async def _validator(response):
        return Verdict.approve()

    bad = Message.system("not a user turn")
    with pytest.raises(InvalidAgentInputError, match="role"):
        await agent.arun(bad, validator=_validator, max_retries=2)


# The rewrite request asks for the answer alone.


async def _rewrite_messages(components, build_agent, **agent_kwargs):
    """Run one rejection and return the messages the rewrite call sent."""
    agent = build_agent(components, **agent_kwargs)
    _planner_returns_final_answer(components, "221")
    _llm_returns_in_sequence(components, "ANSWER: 221")
    verdicts = iter([Verdict.reject("start with 'ANSWER:'"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    await agent.arun("what is 13 * 17?", validator=_validator, max_retries=2)
    return components["llm_adapter"].requests[-1].messages


@pytest.mark.asyncio
async def test_the_rewrite_request_asks_for_the_answer_alone(
    agent_components, build_agent
):
    """The request names the reason and asks for only the rewritten answer,
    never mentioning the rejection or the instructions; it gives the model
    no framing sentence it could narrate back into the answer."""
    request = (await _rewrite_messages(agent_components, build_agent))[-1].text

    assert "start with 'ANSWER:'" in request
    assert "Reply with only the rewritten answer for the user" in request
    assert "Do not mention" in request
    assert "Keep the work and reasoning above intact" not in request
    assert "they are correct" not in request


# The rewrite's system message.


def _planner_with_role(components, role_definition):
    """Give the mock planner a prompt configuration holding role_definition.

    Capture reports the content last applied, so a role the agent writes
    through apply_prompt_configuration is the role the planner then reports.
    """
    from fairlib.core.prompts.models import PromptCapture, PromptContent

    state = {"content": PromptContent(role_definition=role_definition)}

    def _apply(content):
        state["content"] = content

    components["planner"].capture_prompt_configuration = MagicMock(
        side_effect=lambda: PromptCapture(content=state["content"])
    )
    components["planner"].apply_prompt_configuration = MagicMock(side_effect=_apply)
    return state


@pytest.mark.asyncio
async def test_an_unset_role_description_falls_back_to_the_planner_role(
    agent_components, build_agent
):
    """With no role_description, the rewrite runs under the planner's
    role_definition, the role the agent answered under."""
    _planner_with_role(agent_components, "You are a terse math tutor.")

    messages = await _rewrite_messages(agent_components, build_agent)

    assert messages[0].role == "system"
    assert messages[0].text == "You are a terse math tutor."


@pytest.mark.asyncio
async def test_an_explicit_role_description_is_the_planner_role_and_the_rewrites(
    agent_components, build_agent
):
    """One source: the role passed to the agent replaces the planner's role,
    and the rewrite runs under it."""
    state = _planner_with_role(agent_components, "You are a terse math tutor.")

    messages = await _rewrite_messages(
        agent_components, build_agent, role_description="REWRITE_ROLE"
    )

    assert messages[0].text == "REWRITE_ROLE"
    assert state["content"].role_definition == "REWRITE_ROLE"


@pytest.mark.asyncio
async def test_a_role_description_assigned_later_is_the_planner_role_and_the_rewrites(
    agent_components, build_agent
):
    state = _planner_with_role(agent_components, "You are a terse math tutor.")
    agent = build_agent(agent_components)
    agent.role_description = "ASSIGNED_ROLE"
    _planner_returns_final_answer(agent_components, "221")
    _llm_returns_in_sequence(agent_components, "ANSWER: 221")
    verdicts = iter([Verdict.reject("start with 'ANSWER:'"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    await agent.arun("what is 13 * 17?", validator=_validator, max_retries=2)

    messages = agent_components["llm_adapter"].requests[-1].messages
    assert messages[0].text == "ASSIGNED_ROLE"
    assert state["content"].role_definition == "ASSIGNED_ROLE"


@pytest.mark.asyncio
async def test_no_role_anywhere_uses_the_default_rewrite_role(
    agent_components, build_agent
):
    """A planner that has no prompt configuration leaves the default role."""
    from fairlib.core.errors import PromptConfigurationUnsupportedError

    agent_components["planner"].capture_prompt_configuration = MagicMock(
        side_effect=PromptConfigurationUnsupportedError("no prompt configuration")
    )
    refusing = await _rewrite_messages(agent_components, build_agent)
    assert refusing[0].text == "A helpful AI assistant."


@pytest.mark.asyncio
async def test_the_rewrite_after_a_batch_strictly_alternates(
    agent_components, build_agent
):
    """Observations and the request are joined into one user turn for the rewrite;
    the log keeps them as separate stamped messages."""
    from fairlib.core.message import (
        Action,
        Observation,
        Thought,
        ToolCallBatch,
        observation_text,
    )
    from fairlib.core.session_records import Commit

    log = agent_components["session_log"]
    await log.append(
        [
            Commit("user", Message.user("earlier request")),
            Commit(
                "step",
                ToolCallBatch(
                    Thought("batch of two calls"),
                    (
                        Action("t", {}, call_id="call_1"),
                        Action("t", {}, call_id="call_2"),
                    ),
                ),
                call_ids=("call_1", "call_2"),
            ),
            Commit("observation", Observation("t", "1"), call_ids=("call_1",)),
            Commit("observation", Observation("t", "2"), call_ids=("call_2",)),
        ]
    )
    messages = await _rewrite_messages(agent_components, build_agent)
    roles = [m.role for m in messages]
    assert roles[0] == "system"
    assert roles[1:] == ["user", "assistant", "user", "assistant", "user"]
    # The earlier request ended after its batch with no final answer, so the
    # run's note saying so joins the user turn before the new request.
    note = (
        "The previous request ended without an answer. "
        "The next message is a new request."
    )
    first, second = observation_text("t", "1"), observation_text("t", "2")
    assert messages[3].text == (f"{first}\n\n{second}\n\n{note}\n\nwhat is 13 * 17?")
    planner = agent_components["planner"]
    stored = [m.text for m in TranscriptView(log, planner).messages if m.role == "user"]
    assert stored[:5] == [
        "earlier request",
        first,
        second,
        note,
        "what is 13 * 17?",
    ]


@pytest.mark.asyncio
async def test_an_approved_rewrite_is_stored_with_its_usage(
    agent_components, build_agent
):
    """The approved rewrite carries the usage of the model call that wrote it."""
    from fairlib.core.message import Usage

    agent = build_agent(agent_components)
    _planner_returns_final_answer(agent_components, "rejected")
    rewrite_usage = Usage(prompt_tokens=11, completion_tokens=7, model="rewriter")

    agent_components["llm_adapter"].replies = Message.assistant(
        "approved", usage=rewrite_usage
    )
    verdicts = iter([Verdict.reject("no"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    answer = await agent.arun("hello", validator=_validator, max_retries=2)

    assert answer == "approved"
    assert _stored_steps(agent) == [FinalAnswer("approved", usage=rewrite_usage)]
    assert agent.transcript.messages[-1].text == "approved"


@pytest.mark.asyncio
async def test_a_validator_retry_does_not_perceive_the_input_again(
    agent_components, build_agent
):
    """The perception runs once per call, whatever the validator rejects."""
    seen = []

    async def perceive(raw):
        seen.append(raw)
        return Message.user(raw)

    agent = build_agent(agent_components, perception=perceive)
    _planner_returns_final_answer(agent_components, "rejected response")
    _llm_returns_in_sequence(agent_components, "approved retry response")
    verdicts = iter([Verdict.reject("again"), Verdict.approve()])

    async def _validator(response):
        return next(verdicts)

    result = await agent.arun("hello", validator=_validator, max_retries=2)
    assert result == "approved retry response"
    assert seen == ["hello"]
