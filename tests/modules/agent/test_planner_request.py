# <NOT_REVIEWED>
"""What the agent hands a planner on each step: the request, the step and the options.

The request is the stored user turn on the step that answers it, the hook's
rewrite when the pre-model hook rewrote it, and None on every continuation
step: a later step, the step after a correction, and the first step of a
resume that continues a recorded turn. A planner's model_needs is checked
whenever the planner is installed.
"""

import inspect
from typing import Any, Dict, List, Optional, Sequence, Union

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, FairlibError, PlannerParseError
from fairlib.core.interfaces.lifecycle_hooks import (
    AbstractLifecycleHooks,
    HookResult,
    PreModelHookContext,
)
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Observation,
    Provenance,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.session_records import Commit, Status
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelNeeds,
    SessionStatus,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter

_Plan = Union[ToolCallBatch, FinalAnswer, FairlibError]


class _EchoTool(AbstractTool):
    name = "echo"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"echo {tool_input.input}")


class _RecordingPlanner(AbstractPlanner):
    """Plays its plans in order and records each call's arguments."""

    model_needs = ModelNeeds()

    def __init__(self, plans: Sequence[_Plan]) -> None:
        self._plans = list(plans)
        self.calls: List[Dict[str, Any]] = []

    async def aplan(
        self,
        messages: Sequence[Message],
        request: Optional[Message],
        *,
        step: int,
        generation_options,
    ) -> Union[ToolCallBatch, FinalAnswer]:
        self.calls.append(
            {
                "messages": list(messages),
                "request": request,
                "step": step,
                "generation_options": dict(generation_options),
            }
        )
        plan = self._plans.pop(0)
        if isinstance(plan, FairlibError):
            raise plan
        return plan

    def render_step(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text)
        return Message.assistant(step.thought.text)

    def render_observation(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


def _call(text: str) -> ToolCallBatch:
    return ToolCallBatch(Thought(text), (Action("echo", {"input": text}),))


def _agent(planner: AbstractPlanner, **options) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return SimpleAgent(
        ChatModel(ScriptedAdapter([])),
        planner,
        tool_executor=ToolExecutor(registry),
        **options,
    )


class _Rewrite(AbstractLifecycleHooks):
    """Rewrites the first step's request."""

    async def pre_model(self, context: PreModelHookContext) -> HookResult:
        if context.current_request is None:
            return HookResult.proceed_default()
        return HookResult.modify_request(f"{context.current_request} [x]")


class _Seen(AbstractLifecycleHooks):
    """Records the request each pre-model hook call reads."""

    def __init__(self) -> None:
        self.requests: List[Optional[str]] = []

    async def pre_model(self, context: PreModelHookContext) -> HookResult:
        self.requests.append(context.current_request)
        return HookResult.proceed_default()


class TestTheRequestPerStep:
    @pytest.mark.asyncio
    async def test_the_first_step_gets_the_stored_user_turn_as_the_request(self):
        planner = _RecordingPlanner([FinalAnswer("done")])
        agent = _agent(planner)
        sent = Message.user("go", metadata={"origin": "test"})
        assert await agent.arun(sent) == "done"
        call = planner.calls[0]
        request = call["request"]
        assert type(request) is Message
        assert request.role == "user" and request.text == "go"
        assert request.metadata == {"origin": "test"}
        # It is the last user turn the planner reads; it is not appended again.
        assert call["messages"][-1] == request
        assert [m.text for m in call["messages"]].count("go") == 1

    @pytest.mark.asyncio
    async def test_a_later_step_is_a_continuation_with_no_request(self):
        planner = _RecordingPlanner([_call("a"), FinalAnswer("done")])
        assert await _agent(planner).arun("go") == "done"
        assert [call["request"] is None for call in planner.calls] == [False, True]
        assert planner.calls[1]["messages"][-1].provenance is Provenance.OBSERVATION

    @pytest.mark.asyncio
    async def test_the_step_after_a_correction_has_no_request(self):
        planner = _RecordingPlanner(
            [PlannerParseError("no action", raw_output="x"), FinalAnswer("done")]
        )
        assert await _agent(planner).arun("go") == "done"
        assert planner.calls[0]["request"] is not None
        assert planner.calls[1]["request"] is None
        assert planner.calls[1]["messages"][-1].provenance is Provenance.CORRECTION

    @pytest.mark.asyncio
    async def test_a_resume_continuing_a_recorded_turn_has_no_request(self):
        planner = _RecordingPlanner([FinalAnswer("done")])
        agent = _agent(planner)
        await agent.session_log.append(
            [Status(SessionStatus.RUNNING), Commit("user", Message.user("first"))]
        )
        seen = Observation("echo", "seen c1")
        await agent.session_log.append(
            [
                Commit(
                    "step",
                    ToolCallBatch(
                        Thought("looking"), (Action("echo", {}, call_id="c1"),)
                    ),
                    call_ids=("c1",),
                ),
                Commit("observation", seen, call_ids=("c1",)),
            ]
        )
        assert await agent.arun("go", resume=True) == "done"
        call = planner.calls[0]
        assert call["request"] is None
        assert [m.text for m in call["messages"]] == [
            "first",
            "looking",
            observation_text("echo", "seen c1"),
        ]

    @pytest.mark.asyncio
    async def test_a_resume_continuing_a_recorded_turn_gives_the_hook_no_request(
        self,
    ):
        hooks = _Seen()
        agent = _agent(_RecordingPlanner([FinalAnswer("done")]), lifecycle_hooks=hooks)
        await agent.session_log.append(
            [Status(SessionStatus.RUNNING), Commit("user", Message.user("first"))]
        )
        assert await agent.arun("go", resume=True) == "done"
        assert hooks.requests == [None]

    @pytest.mark.asyncio
    async def test_a_resume_on_an_answered_log_gets_the_new_request(self):
        planner = _RecordingPlanner([FinalAnswer("one"), FinalAnswer("two")])
        agent = _agent(planner)
        await agent.arun("first")
        assert await agent.arun("again", resume=True) == "two"
        assert planner.calls[1]["request"].text == "again"

    @pytest.mark.asyncio
    async def test_a_rewritten_request_is_the_request_and_the_last_user_turn(self):
        planner = _RecordingPlanner([_call("a"), FinalAnswer("done")])
        agent = _agent(planner, lifecycle_hooks=_Rewrite())
        assert await agent.arun("go") == "done"
        first = planner.calls[0]
        assert first["request"].text == "go [x]"
        assert first["messages"][-1] is first["request"]
        assert planner.calls[1]["request"] is None

    @pytest.mark.asyncio
    async def test_step_and_options_are_passed_by_keyword(self):
        planner = _RecordingPlanner([_call("a"), FinalAnswer("done")])
        agent = _agent(planner)
        assert await agent.arun("go", generation_options={"temperature": 0.5}) == (
            "done"
        )
        assert [call["step"] for call in planner.calls] == [0, 1]
        assert planner.calls[0]["generation_options"] == {"temperature": 0.5}


class _Undeclared(AbstractPlanner):
    """A planner that declares no model_needs."""

    async def aplan(self, messages, request, *, step, generation_options):
        return FinalAnswer("done")

    def render_step(self, step) -> Message:
        return Message.assistant(step.text)

    def render_observation(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


class TestTheModelNeedsDeclaration:
    @pytest.mark.parametrize(
        "declared",
        ["text", None, {"tool_calling": False}],
    )
    def test_a_declaration_that_is_not_a_model_needs_is_refused(self, declared):
        planner = _RecordingPlanner([])
        planner.model_needs = declared  # type: ignore[assignment]
        with pytest.raises(
            ConfigurationError, match="model_needs must be a ModelNeeds"
        ):
            _agent(planner)

    def test_a_planner_that_declares_nothing_is_refused(self):
        with pytest.raises(ConfigurationError, match=r"_Undeclared\.model_needs"):
            _agent(_Undeclared())

    def test_a_subclass_of_model_needs_is_refused(self):
        class _Wider(ModelNeeds):
            pass

        planner = _RecordingPlanner([])
        planner.model_needs = _Wider()
        with pytest.raises(ConfigurationError, match="got _Wider"):
            _agent(planner)

    def test_a_refused_planner_assignment_keeps_the_installed_planner(self):
        installed = _RecordingPlanner([])
        agent = _agent(installed)
        refused = _RecordingPlanner([])
        refused.model_needs = "text"  # type: ignore[assignment]
        with pytest.raises(
            ConfigurationError, match="model_needs must be a ModelNeeds"
        ):
            agent.planner = refused
        assert agent.planner is installed

    def test_the_shipped_planner_needs_nothing_of_the_native_path(self):
        assert ReActPlanner.model_needs == ModelNeeds()
        assert type(ReActPlanner.model_needs) is ModelNeeds


class TestTheContractSignature:
    def test_the_planner_has_one_async_plan_operation(self):
        assert not hasattr(AbstractPlanner, "plan")
        assert inspect.iscoroutinefunction(AbstractPlanner.aplan)

    def test_aplan_takes_the_request_then_step_and_options_by_keyword(self):
        parameters = inspect.signature(AbstractPlanner.aplan).parameters
        assert list(parameters) == [
            "self",
            "messages",
            "request",
            "step",
            "generation_options",
        ]
        for name in ("step", "generation_options"):
            assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
            assert parameters[name].default is inspect.Parameter.empty

    def test_model_needs_is_declared_with_no_default(self):
        assert "model_needs" in AbstractPlanner.__annotations__
        assert "model_needs" not in vars(AbstractPlanner)


_FINAL = (
    '{"thought": "t", "action": {"tool_name": "final_answer", '
    '"tool_input": {"text": "ok"}}}'
)


class TestReActPlannerOverTheRequest:
    def _planner(self) -> "tuple[ReActPlanner, FakeAdapter]":
        adapter = FakeAdapter(_FINAL)
        return ReActPlanner(ChatModel(adapter), ToolRegistry(), stream=False), adapter

    @pytest.mark.asyncio
    async def test_a_step_with_a_request_sends_it_once_as_the_last_turn(self):
        planner, adapter = self._planner()
        request = Message.user("what is 2+2?")
        await planner.aplan([request], request, step=0, generation_options={})
        sent = adapter.requests[0].messages
        assert sent[-1].role == "user" and sent[-1].text == "what is 2+2?"
        assert [m.text for m in sent].count("what is 2+2?") == 1
