# tests/modules/agent/test_pause_entry.py
"""How a run enters on a log a pause may have left: one row per line of the stated outcomes."""

import asyncio
from typing import Any, Callable, List, Optional, Tuple

import pytest

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ConfigurationError,
    InvalidAgentInputError,
    MaxStepsExceeded,
    ValidatorRejectedError,
)
from fairlib.core.events import (
    AgentRunStartEvent,
    AuthorizerChainChangedEvent,
    Verdict,
)
from fairlib.core.message import Action, Message, Observation, Thought, ToolCallBatch
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import (
    Commit,
    InputRequest,
    NeedsInput,
    Rewound,
    Status,
)
from fairlib.core.types import SessionStatus, VerificationResult
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.core.recorded_run import _Policy, _yes_to
from tests.modules.agent.test_agent_authorizers import _Probe, _StepsPlanner
from tests.modules.agent.test_input_screen_sites import _agent
from tests.modules.agent.test_input_screen_sites import _StepsPlanner as _Plays
from tests.modules.agent.test_pause import (
    _asks_the_writer,
    _go,
    _Outside,
    _step,
    _Writer,
)


def _entering(*calls: str, **built: Any) -> Tuple[SimpleAgent, List[object]]:
    """An agent whose policy asks for the writer with nobody there, and the inputs its perception read."""
    perceived: List[object] = []

    async def perception(raw: object) -> Message:
        perceived.append(raw)
        return Message.user(str(raw))

    manager = SecurityManager(
        LocalWorkspace(), authorizers=[_Policy("asks", [], _asks_the_writer)]
    )
    agent = _agent(
        _Probe(),
        _Writer(),
        _Outside(),
        steps=[_step(*calls)] if calls else [],
        manager=manager,
        perception=perception,
        **built,
    )
    return agent, perceived


def _paused_perceiving(
    *calls: str, **arun: Any
) -> Tuple[SimpleAgent, NeedsInput, List[object]]:
    agent, perceived = _entering(*calls)
    waiting = _go(agent.arun("go", **arun))
    assert type(waiting) is NeedsInput
    return agent, waiting, perceived


def _records(agent: SimpleAgent) -> Tuple[Any, ...]:
    return agent.session_log.records


def _user_turns(agent: SimpleAgent) -> List[str]:
    return [
        r.content.text
        for r in _records(agent)
        if type(r) is Commit and r.kind == "user" and isinstance(r.content, Message)
    ]


def _inputs(agent: SimpleAgent, name: str) -> List[str]:
    """The inputs the named probe tool of the agent was called with."""
    tool = agent.tool_executor.tool_registry.get_by_name(name)
    assert isinstance(tool, _Probe)
    return tool.inputs


def _planner_calls(agent: SimpleAgent) -> int:
    assert isinstance(agent.planner, _Plays)
    return agent.planner.calls


def _refused_writing_nothing(
    agent: SimpleAgent, run: Any, words: str, error: type = InvalidAgentInputError
) -> None:
    records = _records(agent)
    outcome = _go(run)
    assert type(outcome) is error and words in str(outcome)
    assert _records(agent) == records


def pending_reads_what_waits_with_no_run() -> None:
    agent, waiting, _ = _paused_perceiving("writer:b")
    pending = agent.session_log.pending
    assert type(pending) is tuple and pending == waiting.requests
    assert [type(r) for r in pending] == [InputRequest]


def resume_on_a_paused_log_returns_what_waits_and_reads_no_goal() -> None:
    """No model call and no run: nothing is written and no start is published."""
    agent, waiting, perceived = _paused_perceiving("writer:b")
    records = _records(agent)
    started: List[AgentRunStartEvent] = []
    agent.events.subscribe(AgentRunStartEvent, started.append)
    assert _go(agent.arun("goal", resume=True)) == waiting
    assert (_records(agent), _planner_calls(agent), perceived) == (records, 1, ["go"])
    assert started == []


def resume_on_an_unfinished_log_runs_what_can_run_and_reads_no_goal() -> None:
    """A crash after the answers: the answered call runs, asking nobody."""
    agent, waiting, perceived = _paused_perceiving("writer:b")
    log = agent.session_log
    asyncio.run(log.append(log.answered(_yes_to(waiting).responses)))
    starts: List[AgentRunStartEvent] = []
    agent.events.subscribe(AgentRunStartEvent, starts.append)
    assert _go(agent.arun("goal", resume=True)) == "done"
    assert [s.input.text for s in starts] == ["go"] and perceived == ["go"]
    assert _inputs(agent, "writer") == ["b"]


def resume_on_a_finished_log_reads_the_goal() -> None:
    agent, perceived = _entering()
    assert _go(agent.arun("first")) == "done"
    assert _go(agent.arun("goal", resume=True)) == "done"
    assert perceived == _user_turns(agent) == ["first", "goal"]


def resume_with_no_pending_restarts_on_the_recorded_turn() -> None:
    agent, perceived = _entering()
    first = [Status(SessionStatus.RUNNING), Commit("user", Message.user("first"))]
    asyncio.run(agent.session_log.append(first))
    assert _go(agent.arun("goal", resume=True)) == "done"
    assert (perceived, _user_turns(agent)) == ([], ["first"])


def resume_with_no_user_turn_is_a_first_run() -> None:
    agent, perceived = _entering()
    assert _go(agent.arun("goal", resume=True)) == "done"
    assert perceived == _user_turns(agent) == ["goal"]


def a_new_goal_on_an_unfinished_log_is_refused_naming_the_ways_out() -> None:
    agent, _, perceived = _paused_perceiving("writer:b")
    for word in ("abandon", "rewind", "reset"):
        _refused_writing_nothing(agent, agent.arun("new"), word)
    assert perceived == ["go"]


def a_bare_user_turn_is_dropped_by_a_rewound() -> None:
    agent, _ = _entering()
    bare = [Status(SessionStatus.RUNNING), Commit("user", Message.user("first"))]
    asyncio.run(agent.session_log.append(bare))
    assert _go(agent.arun("second")) == "done"
    assert any(type(r) is Rewound for r in _records(agent))
    assert [m.text for m in agent.transcript.messages][0] == "second"


def a_turn_after_a_step_with_no_answer_follows_a_correction() -> None:
    agent, _ = _entering("probe:a")
    agent.max_steps = 1
    assert type(_go(agent.arun("first"))) is MaxStepsExceeded
    assert _go(agent.arun("second")) == "done"
    kinds = [r.kind for r in _records(agent) if type(r) is Commit]
    assert kinds[kinds.index("observation") + 1 :][:2] == ["correction", "user"]


def generation_options_at_a_resume_are_refused() -> None:
    agent, waiting, _ = _paused_perceiving("writer:b")
    run = agent.arun(_yes_to(waiting), generation_options={"seed": 1})
    _refused_writing_nothing(agent, run, "generation options")


def a_similarity_threshold_at_a_resume_is_not_read() -> None:
    """The saved threshold stands, so one no check would take passes."""

    async def rejects(answer: str) -> Any:
        return Verdict.reject("no")

    agent, waiting, _ = _paused_perceiving("writer:b", validator=rejects, max_retries=0)
    resumed = agent.arun(_yes_to(waiting), validator=rejects, similarity_threshold="x")  # pyright: ignore[reportArgumentType]
    assert type(_go(resumed)) is ValidatorRejectedError


def a_per_run_callable_left_out_at_a_resume_is_refused() -> None:
    def verifier(context: Any) -> VerificationResult:
        return VerificationResult.approve()

    agent, waiting, _ = _paused_perceiving("writer:b", action_verifier=verifier)
    _refused_writing_nothing(agent, agent.arun(_yes_to(waiting)), "action_verifier")


def a_lower_max_steps_applies_at_the_next_model_call() -> None:
    agent, waiting, _ = _paused_perceiving("writer:b")
    agent.max_steps = 1
    assert type(_go(agent.arun(_yes_to(waiting)))) is MaxStepsExceeded
    assert _inputs(agent, "writer") == ["b"]
    assert _planner_calls(agent) == 1


class _OneCall(_StepsPlanner):
    @property
    def max_actions_per_turn(self) -> Optional[int]:
        return 1


def a_planner_with_a_smaller_batch_limit_is_refused_at_run_entry() -> None:
    agent, waiting, _ = _paused_perceiving("probe:a", "writer:b")
    later = SimpleAgent(
        llm=agent.llm,
        planner=_OneCall([]),
        tool_executor=agent.tool_executor,
        events=agent.events,
        session_log=agent.session_log,
    )
    run = later.arun(_yes_to(waiting))
    _refused_writing_nothing(later, run, "max_actions_per_turn=1", ConfigurationError)


def authorizer_names_that_differ_at_a_resume_are_published() -> None:
    agent, waiting, _ = _paused_perceiving("writer:b")
    changed: List[AuthorizerChainChangedEvent] = []
    agent.events.subscribe(AuthorizerChainChangedEvent, changed.append)
    added = [_Policy("added", [])]
    assert _go(agent.arun(_yes_to(waiting), authorizers=added)) == "done"
    assert changed == [
        AuthorizerChainChangedEvent(saved=("asks",), current=("asks", "added"))
    ]


def a_fork_after_a_pending_copies_the_pause() -> None:
    """Answering both runs the writer twice under one call id."""
    agent, waiting, _ = _paused_perceiving("writer:b")
    log = agent.session_log
    fork = asyncio.run(log.fork("copy", log.position))
    assert (fork.status, fork.pending) == (SessionStatus.PAUSED, log.pending)
    other, _ = _entering(session_log=fork)
    step = log.turn.step
    assert step is not None
    asked = step.call_ids
    for resumer in (agent, other):
        assert _go(resumer.arun(_yes_to(waiting))) == "done"
        assert _inputs(resumer, "writer") == ["b"]
    observed = [
        r.call_ids
        for each in (log, fork)
        for r in each.records
        if type(r) is Commit and r.kind == "observation"
    ]
    assert observed == [asked, asked]


def a_planner_input_that_is_not_json_is_a_failed_call() -> None:
    agent, _ = _entering()
    agent.planner = _StepsPlanner(
        [ToolCallBatch(Thought("t"), (Action("probe", {"input": object()}),))]
    )
    assert _go(agent.arun("go")) == "done"
    (observation,) = [
        r for r in _records(agent) if type(r) is Commit and r.kind == "observation"
    ]
    assert isinstance(observation.content, Observation)
    assert "JSON" in observation.content.tool_output
    assert _inputs(agent, "probe") == []


def the_external_count_is_restored_by_the_owning_manager_alone() -> None:
    agent, waiting, _ = _paused_perceiving("outside:a", "writer:b")
    manager = agent.tool_executor.security_manager
    assert manager is not None
    assert _go(agent.arun(_yes_to(waiting))) == "done"
    manager.with_capability_bag(CapabilityBag()).restore_external_tool_count(5)
    assert manager.get_external_tool_count() == 1


@pytest.mark.parametrize(
    "row",
    [
        pending_reads_what_waits_with_no_run,
        resume_on_a_paused_log_returns_what_waits_and_reads_no_goal,
        resume_on_an_unfinished_log_runs_what_can_run_and_reads_no_goal,
        resume_on_a_finished_log_reads_the_goal,
        resume_with_no_pending_restarts_on_the_recorded_turn,
        resume_with_no_user_turn_is_a_first_run,
        a_new_goal_on_an_unfinished_log_is_refused_naming_the_ways_out,
        a_bare_user_turn_is_dropped_by_a_rewound,
        a_turn_after_a_step_with_no_answer_follows_a_correction,
        generation_options_at_a_resume_are_refused,
        a_similarity_threshold_at_a_resume_is_not_read,
        a_per_run_callable_left_out_at_a_resume_is_refused,
        a_lower_max_steps_applies_at_the_next_model_call,
        a_planner_with_a_smaller_batch_limit_is_refused_at_run_entry,
        authorizer_names_that_differ_at_a_resume_are_published,
        a_fork_after_a_pending_copies_the_pause,
        a_planner_input_that_is_not_json_is_a_failed_call,
        the_external_count_is_restored_by_the_owning_manager_alone,
    ],
)
def test_an_entry_rule(row: Callable[[], None]) -> None:
    row()
