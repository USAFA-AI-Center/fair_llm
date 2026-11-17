# tests/conformance/test_agent_conformance.py
"""The agent suite: each row passes a conforming agent and fails a broken one."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from typing import Any, Callable, Dict, List

import pytest

import fairlib
import fairlib.conformance
import fairlib.core.interfaces.agent as agent_contract
from fairlib.conformance import (
    AgentCase,
    CheckStatus,
    ConformanceReport,
    check_conformance,
    partners,
)
from fairlib.conformance._runner import ECHO, Asker, Echo
from fairlib.conformance._with_partners import delegated
from fairlib.conformance.partners import (
    MinimalAgent,
    MinimalPlanner,
    MinimalWorkspace,
    ScriptedAdapter,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PauseRefused, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AgentStepEvent
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.message import Action, normalize_user_input
from fairlib.core.model_events import ModelRequest
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import ResumeInput, Status
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SessionStatus
from fairlib.modules.agent.simple_agent import SimpleAgent
from tests.fake_adapter import FakeAdapter

_ROWS = (
    "declared_members_read_plainly",
    "arun_answers_its_goal_with_a_non_empty_str",
    "a_turn_it_cannot_take_is_refused_typed",
    "arun_cooperates_with_the_loop",
    "a_declared_bus_carries_one_step_event_per_step",
    "the_user_turn_is_logged_before_the_first_model_call",
    "a_pause_returns_needs_input_and_its_answers_continue_the_run",
    "answers_it_cannot_take_are_refused_with_nothing_written",
    "each_step_reads_the_tool_sources_first",
    "a_security_refusal_ends_the_run",
    "an_idle_agents_bus_hears_no_model_call",
    "a_pause_in_a_delegation_settles_the_call",
    "runs_in_an_evaluation_cell",
    "runs_as_a_job_of_a_job_runner",
    "runs_with_partners",
)
_ASK = "conformance_ask_first"


def _check(make: Callable[[], Any], **declared: Any) -> ConformanceReport:
    case = AgentCase(make=make, goal="Say hello.", timeout_seconds=2, **declared)
    return asyncio.run(check_conformance(case))


def _reply(request: ModelRequest) -> str:
    """CALL a tool for a turn naming PAUSE or TOOL, and ANSWER any other turn."""
    last = request.messages[-1].text
    for word, tool in (("PAUSE", _ASK), ("TOOL", ECHO)):
        if word in last:
            return "CALL\n" + json.dumps({"tool": tool, "input": {"text": "x"}})
    return "ANSWER\nDone."


def _simple_agent() -> SimpleAgent:
    llm = ChatModel(FakeAdapter(_reply))
    registry = ToolRegistry()
    for tool in (Echo(), Echo(_ASK)):
        registry.register_tool(tool)
    asks = Asker("conformance-asks", "May it go on?", tool=_ASK)
    manager = SecurityManager(MinimalWorkspace(), authorizers=[asks])
    executor = ToolExecutor(registry, manager)
    return SimpleAgent(llm, MinimalPlanner(llm, registry), tool_executor=executor)


_PAUSING: Dict[str, Any] = {"pause_goal": "Ask first."}
_SIMPLE: Dict[str, Any] = {"pause_goal": "PAUSE now.", "tool_goal": "TOOL now."}
_NO_TOOLS = list(_ROWS[8:10])


@pytest.mark.parametrize(
    "make, declared, not_applicable",
    [
        (MinimalAgent, {}, [*_ROWS[5:8], *_NO_TOOLS, _ROWS[10], _ROWS[11]]),
        (
            lambda: MinimalAgent(pause_on="Ask first."),
            _PAUSING,
            [_ROWS[5], *_NO_TOOLS, _ROWS[10]],
        ),
        (_simple_agent, _SIMPLE, []),
    ],
    ids=["answers", "pauses", "simple_agent"],
)
def test_a_conforming_agent_passes_every_row_that_applies(
    make: Any, declared: Dict[str, Any], not_applicable: List[str]
) -> None:
    report = _check(make, **declared)
    assert tuple(item.check for item in report.findings) == _ROWS
    assert [
        item.check for item in report.findings if item.status is not CheckStatus.PASSED
    ] == not_applicable, report.render()
    assert report.ok and report.interface == "AbstractAgent"


def test_the_entry_names_the_case_and_the_package_exports_it() -> None:
    assert "AgentCase" in fairlib.conformance.__all__
    assert "MinimalAgent" in partners.__all__
    assert not hasattr(partners, "_MinimalAgent")
    assert fairlib.AgentCase is AgentCase
    assert "AgentCase" in fairlib.__all__


@pytest.mark.parametrize("field", ["goal", "pause_goal", "tool_goal"])
def test_a_goal_that_is_not_a_str_is_refused(field: str) -> None:
    declared = {"goal": "Say hello.", field: 3}
    with pytest.raises(fairlib.ConfigurationError, match=f"AgentCase.{field}"):
        AgentCase(make=MinimalAgent, **declared)


class _RaisingProperty(MinimalAgent):
    @property
    def llm(self) -> Any:  # pyright: ignore[reportIncompatibleVariableOverride]
        raise RuntimeError("boom")


class _FreshModel(MinimalAgent):
    @property
    def llm(self) -> Any:  # pyright: ignore[reportIncompatibleVariableOverride]
        return ChatModel(ScriptedAdapter(["Hello."]))


class _Empty(MinimalAgent):
    async def arun(self, user_input: object, *, resume: bool = False) -> Any:
        await super().arun(user_input)
        return ""


class _RawRefusal(MinimalAgent):
    async def arun(self, user_input: object, *, resume: bool = False) -> Any:
        if not isinstance(user_input, str):
            raise ValueError("not a str")
        return await super().arun(user_input)


class _Blocks(MinimalAgent):
    async def arun(self, user_input: object, *, resume: bool = False) -> Any:
        time.sleep(0.3)
        return await super().arun(user_input)


class _Silent(AbstractAgent):
    def __init__(self) -> None:
        self.events = AgentEventBus()

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        return "An answer."


class _Numbers(_Silent):
    def __init__(self, *steps: Any) -> None:
        super().__init__()
        self.steps = steps

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        assert self.events is not None
        for step in self.steps:
            self.events.emit(AgentStepEvent(step=step, max_steps=3, history_length=1))
        return "An answer."


class _AnswersAnInt(MinimalAgent):
    async def arun(self, user_input: object, *, resume: bool = False) -> Any:
        if isinstance(user_input, (str, ResumeInput)):
            return await super().arun(user_input)
        return 42


class _NeverLogs(_Silent):
    def __init__(self) -> None:
        super().__init__()
        self.llm = ChatModel(ScriptedAdapter(["Hello."]))
        self.session_log = SessionLog()

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        message, _ = normalize_user_input(user_input)
        assert self.llm is not None
        return (await self.llm.ainvoke([message])).text


class _ResumesEmpty(MinimalAgent):
    async def arun(self, user_input: object, *, resume: bool = False) -> Any:
        answer = await super().arun(user_input)
        return "" if isinstance(user_input, ResumeInput) else answer


class _TakesAnyAnswer(MinimalAgent):
    async def arun(self, user_input: object, *, resume: bool = False) -> Any:
        if isinstance(user_input, ResumeInput):
            return "Taken."
        return await super().arun(user_input)


class _RefusalWrites(MinimalAgent):
    def __init__(self) -> None:
        super().__init__(pause_on="Ask first.")
        self.session_log = SessionLog()

    async def arun(self, user_input: object, *, resume: bool = False) -> Any:
        try:
            return await super().arun(user_input)
        except PauseRefused:
            assert self.session_log is not None
            await self.session_log.append([Status(SessionStatus.FAILED)])
            raise


class _HangsOnPause(MinimalAgent):
    async def arun(self, user_input: object, *, resume: bool = False) -> Any:
        if user_input == "Ask first.":
            await asyncio.Event().wait()
        return await super().arun(user_input)


class _KeepsItsModelBound(_NeverLogs):
    """Binds its bus to its model in a run and never unbinds it."""

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        assert self.llm is not None and self.events is not None
        self.llm.bind_event_bus(self.events)
        return await super().arun(user_input)


class _SkipsTheLoopDuties(_Silent):
    """One call in a run, no refresh before step 1 and no refusal read."""

    def __init__(self) -> None:
        super().__init__()
        registry = ToolRegistry()
        registry.register_tool(Echo())
        self.tool_executor = ToolExecutor(registry)

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        assert self.tool_executor is not None and self.events is not None
        async with self.tool_executor.run():
            for step in (0, 1):
                self.events.emit(
                    AgentStepEvent(step=step, max_steps=2, history_length=1)
                )
            call = Action(tool_name=ECHO, tool_input={"text": "x"})
            await self.tool_executor.aexecute_batch([call])
        return "Done."


@pytest.mark.parametrize(
    "make, declared, row",
    [
        (_RaisingProperty, {}, _ROWS[0]),
        (_Empty, {}, _ROWS[1]),
        (_RawRefusal, {}, _ROWS[2]),
        (_Blocks, {}, _ROWS[3]),
        (_Silent, {}, _ROWS[4]),
        (_NeverLogs, {}, _ROWS[5]),
        (lambda: _ResumesEmpty(pause_on="Ask first."), _PAUSING, _ROWS[6]),
        (lambda: _TakesAnyAnswer(pause_on="Ask first."), _PAUSING, _ROWS[7]),
        (_SkipsTheLoopDuties, {"tool_goal": "Echo."}, _ROWS[8]),
        (_SkipsTheLoopDuties, {"tool_goal": "Echo."}, _ROWS[9]),
        (_KeepsItsModelBound, {}, _ROWS[10]),
        (lambda: _HangsOnPause(pause_on="Ask first."), _PAUSING, _ROWS[11]),
        (_Empty, {}, _ROWS[12]),
        (_Empty, {}, _ROWS[13]),
        (_Empty, {}, _ROWS[14]),
        (_FreshModel, {}, _ROWS[0]),
        (lambda: _Numbers(0, 2), {}, _ROWS[4]),
        (lambda: _Numbers(0.0), {}, _ROWS[4]),
        (_RefusalWrites, _PAUSING, _ROWS[7]),
        (_TakesAnyAnswer, {}, _ROWS[2]),
        (_AnswersAnInt, {}, _ROWS[2]),
    ],
    ids=[
        *_ROWS,
        "a_member_reads_a_new_object_each_time",
        "a_step_is_skipped",
        "a_step_is_not_an_int",
        "a_refused_answer_is_written",
        "an_answer_to_nothing_is_taken",
        "an_object_turn_gets_an_int",
    ],
)
def test_a_broken_agent_fails_the_row_of_its_breach(
    make: Any, declared: Dict[str, Any], row: str
) -> None:
    report = _check(make, **declared)
    assert row in [item.check for item in report.failures], report.render()


def test_a_worker_that_returns_needs_input_is_a_typed_failed_delegation() -> None:
    case = AgentCase(make=MinimalAgent, goal="Ask first.")
    worker = MinimalAgent(pause_on="Ask first.")
    post = asyncio.run(delegated(case, worker, "Ask first."))
    assert not post.succeeded and type(post.error) is ToolInvocationError
    assert "a NeedsInput cannot cross it" in str(post.error)


@pytest.mark.parametrize(
    "words",
    [
        "need not be reentrant",
        "session_log.entry_records",
        "has run_id None",
        "passes the call's taint as entry_records(taint=)",
        "never binds its bus to its model",
    ],
)
def test_the_contract_states_what_an_implementer_relies_on(words: str) -> None:
    assert words in " ".join(inspect.getsource(agent_contract).split())
