# <NOT_REVIEWED>
"""Per-run generation options and the length-retry policy on SimpleAgent.arun.

generation_options reach the planner's model call and a validator rewrite
unchanged; a planner turn cut off on LENGTH is reported as a truncation,
and the opt-in policy in limits.agent raises max_tokens for the retry.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

import fairlib.core.config as config_mod
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.events import PlannerParseErrorEvent
from fairlib.core.message import DoneReason, FinalAnswer, Message, Provenance, Usage
from tests.fake_adapter import FakeAdapter, fake_capabilities


def _final(text="done"):
    return FinalAnswer(text=text)


def _agent(components, build_agent):
    components["memory"].aget_history = AsyncMock(return_value=[])
    return build_agent(components)


def _truncated_error():
    return PlannerParseError(
        "cut",
        raw_output="Thought: I",
        usage=Usage(
            prompt_tokens=10, completion_tokens=3, done_reason=DoneReason.LENGTH
        ),
    )


@pytest.fixture
def length_policy():
    agent_limits = config_mod.settings.limits.agent
    saved = (
        agent_limits.length_retry_max_tokens_step,
        agent_limits.length_retry_max_tokens_ceiling,
    )

    def _set(step, ceiling=0):
        agent_limits.length_retry_max_tokens_step = step
        agent_limits.length_retry_max_tokens_ceiling = ceiling

    yield _set
    (
        agent_limits.length_retry_max_tokens_step,
        agent_limits.length_retry_max_tokens_ceiling,
    ) = saved


def test_generation_options_reach_the_planner_call(mock_components, build_agent):
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(return_value=_final())
    agent = _agent(mock_components, build_agent)

    asyncio.run(agent.arun("hi", generation_options={"max_tokens": 64, "seed": 7}))

    kwargs = planner.aplan.await_args.kwargs
    assert kwargs["generation_options"] == {"max_tokens": 64, "seed": 7}
    assert kwargs["step"] == 0


def test_no_generation_options_forwards_an_empty_mapping(mock_components, build_agent):
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(return_value=_final())
    asyncio.run(_agent(mock_components, build_agent).arun("hi"))
    assert planner.aplan.await_args.kwargs["generation_options"] == {}


def test_a_truncated_turn_is_reported_as_truncation_not_format(
    mock_components, build_agent
):
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(side_effect=[_truncated_error(), _final()])
    agent = _agent(mock_components, build_agent)
    events = []
    agent.events.subscribe(PlannerParseErrorEvent, events.append)

    asyncio.run(agent.arun("hi", generation_options={"max_tokens": 5}))

    assert len(events) == 1
    assert events[0].truncated is True
    assert events[0].retry_max_tokens is None
    # The correction the retry runs with names the budget, not the format.
    correction = mock_components["memory"].add_message.call_args_list[-2].args[0]
    assert correction.role == "user"
    assert correction.provenance is Provenance.CORRECTION
    assert "cut off by the output budget" in correction.text
    assert "formatting instructions" not in correction.text
    # Policy off: the retry keeps the run's budget.
    assert planner.aplan.await_args_list[-1].kwargs["generation_options"] == {
        "max_tokens": 5
    }


def test_a_format_failure_is_not_marked_truncated(mock_components, build_agent):
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(
        side_effect=[PlannerParseError("bad shape", raw_output="x"), _final()]
    )
    agent = _agent(mock_components, build_agent)
    events = []
    agent.events.subscribe(PlannerParseErrorEvent, events.append)
    asyncio.run(agent.arun("hi"))
    assert events[0].truncated is False
    assert events[0].retry_max_tokens is None


def test_length_policy_raises_the_budget_for_the_retry(
    mock_components, build_agent, length_policy
):
    length_policy(step=10)
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(side_effect=[_truncated_error(), _final()])
    agent = _agent(mock_components, build_agent)
    events = []
    agent.events.subscribe(PlannerParseErrorEvent, events.append)

    asyncio.run(agent.arun("hi", generation_options={"max_tokens": 5}))

    assert events[0].truncated is True
    assert events[0].retry_max_tokens == 15
    assert planner.aplan.await_args_list[-1].kwargs["generation_options"] == {
        "max_tokens": 15
    }


def test_length_policy_respects_the_ceiling(
    mock_components, build_agent, length_policy
):
    length_policy(step=10, ceiling=12)
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(side_effect=[_truncated_error(), _final()])
    agent = _agent(mock_components, build_agent)
    events = []
    agent.events.subscribe(PlannerParseErrorEvent, events.append)
    asyncio.run(agent.arun("hi", generation_options={"max_tokens": 5}))
    assert events[0].retry_max_tokens == 12
    assert planner.aplan.await_args_list[-1].kwargs["generation_options"] == {
        "max_tokens": 12
    }


def test_length_policy_needs_a_budget_the_run_set(
    mock_components, build_agent, length_policy
):
    # An adapter's own default budget is not known to the loop, so there is
    # nothing to raise; the retry proceeds unchanged and the event says so.
    length_policy(step=10)
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(side_effect=[_truncated_error(), _final()])
    agent = _agent(mock_components, build_agent)
    events = []
    agent.events.subscribe(PlannerParseErrorEvent, events.append)
    asyncio.run(agent.arun("hi"))
    assert events[0].truncated is True
    assert events[0].retry_max_tokens is None
    assert planner.aplan.await_args_list[-1].kwargs["generation_options"] == {}


def test_planner_parse_error_default_has_no_usage():
    assert PlannerParseError("x").usage is None
    assert (
        PlannerParseErrorEvent(attempt=1, raw_output=None, will_retry=False).truncated
        is False
    )


def test_transport_options_are_refused_before_any_planner_call(
    mock_components, build_agent
):
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(return_value=_final())
    agent = _agent(mock_components, build_agent)
    with pytest.raises(ConfigurationError, match="refused: 'extra_headers'"):
        asyncio.run(
            agent.arun(
                "hi",
                generation_options={
                    "max_tokens": 5,
                    "extra_headers": {"Authorization": "Bearer stolen"},
                },
            )
        )
    assert planner.aplan.await_count == 0


def test_a_budget_carried_by_an_int_subclass_is_raised_from_its_base_value(
    mock_components, build_agent, length_policy
):
    # The budget is read drop-not-coerce and the arithmetic runs on the base
    # int, so a subclass's own operators never run and nothing raw escapes
    # the retry path; the value itself is legitimate and is raised.
    length_policy(step=10)

    class _Boom(int):
        def __add__(self, other):
            raise RuntimeError("hostile add")

    planner = mock_components["planner"]
    planner.aplan = AsyncMock(side_effect=[_truncated_error(), _final()])
    agent = _agent(mock_components, build_agent)
    events = []
    agent.events.subscribe(PlannerParseErrorEvent, events.append)
    asyncio.run(agent.arun("hi", generation_options={"max_tokens": _Boom(5)}))
    assert events[0].retry_max_tokens == 15
    assert type(events[0].retry_max_tokens) is int


def test_a_non_int_budget_leaves_the_policy_inert(
    mock_components, build_agent, length_policy
):
    length_policy(step=10)
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(side_effect=[_truncated_error(), _final()])
    agent = _agent(mock_components, build_agent)
    events = []
    agent.events.subscribe(PlannerParseErrorEvent, events.append)
    asyncio.run(agent.arun("hi", generation_options={"max_tokens": "5"}))
    assert events[0].retry_max_tokens is None


def test_generation_options_reach_the_stream():
    from fairlib.core.events import StreamSource
    from fairlib.core.streaming import consume_model_stream

    adapter = FakeAdapter("hello")
    asyncio.run(
        consume_model_stream(
            ChatModel(adapter),
            [Message.user("hi")],
            events=None,
            source=StreamSource.PLANNER,
            generation_options={"max_tokens": 64, "seed": 7},
        )
    )
    assert dict(adapter.requests[-1].options) == {"max_tokens": 64, "seed": 7}


def _rejects_once():
    """A validator that rejects the first answer and approves the rewrite."""
    from fairlib.core.events import Verdict

    verdicts = iter([Verdict.reject("say it plainly"), Verdict.approve()])

    async def _validate(_answer):
        return next(verdicts)

    return _validate


def test_generation_options_reach_a_validator_rewrite(mock_components, build_agent):
    """The rewrite bypasses the planner, so it carries the run's options itself."""
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(return_value=_final("first"))
    adapter = mock_components["llm_adapter"]
    adapter.replies = "rewritten"
    agent = _agent(mock_components, build_agent)

    asyncio.run(
        agent.arun(
            "hi",
            validator=_rejects_once(),
            max_retries=1,
            generation_options={"max_tokens": 64, "seed": 7},
        )
    )

    assert dict(adapter.requests[-1].options) == {"max_tokens": 64, "seed": 7}


def test_generation_options_reach_a_streaming_validator_rewrite(
    mock_components, build_agent
):
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(return_value=_final("first"))
    adapter = FakeAdapter("hello")
    mock_components["llm"] = ChatModel(adapter)
    mock_components["memory"].aget_history = AsyncMock(return_value=[])
    agent = build_agent(mock_components, stream=True)

    asyncio.run(
        agent.arun(
            "hi",
            validator=_rejects_once(),
            max_retries=1,
            generation_options={"max_tokens": 64},
        )
    )

    assert dict(adapter.requests[-1].options) == {"max_tokens": 64}


def _limited_model() -> ChatModel:
    """A model that carries the budget only, refusing the rest typed."""
    return ChatModel(
        FakeAdapter(
            "ok",
            capabilities=fake_capabilities(
                streaming=False, generation_options=frozenset({"max_tokens"})
            ),
        )
    )


def test_an_option_the_bound_model_does_not_carry_fails_the_run_typed(
    mock_components, build_agent
):
    """The refusal names the model and the option, so the wiring is fixable."""
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(return_value=_final("first"))
    mock_components["llm"] = _limited_model()
    mock_components["memory"].aget_history = AsyncMock(return_value=[])
    agent = build_agent(mock_components)

    with pytest.raises(ConfigurationError, match="seed"):
        asyncio.run(
            agent.arun(
                "hi",
                validator=_rejects_once(),
                max_retries=1,
                generation_options={"seed": 7},
            )
        )


def test_an_option_the_bound_model_carries_reaches_the_rewrite(
    mock_components, build_agent
):
    planner = mock_components["planner"]
    planner.aplan = AsyncMock(return_value=_final("first"))
    mock_components["llm"] = _limited_model()
    mock_components["memory"].aget_history = AsyncMock(return_value=[])
    agent = build_agent(mock_components)

    answer = asyncio.run(
        agent.arun(
            "hi",
            validator=_rejects_once(),
            max_retries=1,
            generation_options={"max_tokens": 64},
        )
    )
    assert answer == "ok"


class _DeniesEquality(str):
    """A str whose own equality denies every other string."""

    def __eq__(self, other):
        return False

    def __ne__(self, other):
        return True

    __hash__ = str.__hash__


def test_a_direct_call_cannot_slip_an_undeclared_option_past_the_model():
    """A key whose equality lies is checked under the name it reads as."""
    with pytest.raises(ConfigurationError, match="seed"):
        asyncio.run(
            _limited_model().ainvoke(
                [Message.user("hi")], **{_DeniesEquality("seed"): 7}
            )
        )


def test_a_declared_option_travels_under_its_plain_name():
    adapter = FakeAdapter("ok")
    asyncio.run(
        asyncio.wait_for(
            ChatModel(adapter).ainvoke(
                [Message.user("hi")], **{_DeniesEquality("max_tokens"): 5}
            ),
            5,
        )
    )
    options = adapter.requests[0].options
    assert options == {"max_tokens": 5}
    assert type(next(iter(options))) is str
