# <NOT_REVIEWED>
"""AbstractAgent: the contract, what a custom agent gets, and what fairlib does with it."""

import ast
import asyncio
import inspect
import typing
from pathlib import Path
from typing import List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

import fairlib
import fairlib.core.interfaces.agent as agent_contract
import fairlib.core.session as session_module
import fairlib.core.trace
import fairlib.evaluation.runner as evaluation_runner
import fairlib.modules.agent.worker_tool as worker_tool_module
from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import (
    ConfigurationError,
    EventBusError,
    InvalidAgentInputError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AgentStepEvent, ModelInvocationEvent
from fairlib.core.generation_options import (
    current_generation_options,
    generation_options_scope,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Message, normalize_user_input
from fairlib.core.session import JsonSessionStore
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import (
    InputRequest,
    InputResponse,
    NeedsInput,
    ResumeInput,
)
from fairlib.core.trace import AgentRunTrace, TraceRecorder
from fairlib.core.types import JobStatus
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.orchestration.queue import FileWorkQueue
from fairlib.modules.orchestration.runner import CheckpointWorkRunner
from tests.evaluation.conftest import scripted_chat_model
from tests.tool_context import call_context


def _needs_input() -> NeedsInput:
    return NeedsInput((InputRequest(prompt="Which region?"),))


class _Echo(AbstractAgent):
    """The shortest agent that implements the contract."""

    async def arun(self, user_input, *, resume=False) -> str:
        _, text = normalize_user_input(user_input)
        return text


class _Pauses(AbstractAgent):
    """An agent that pauses: it returns NeedsInput and takes ResumeInput later."""

    def __init__(self, events: Optional[AgentEventBus] = None) -> None:
        self.events = events
        self.session_log = SessionLog()

    async def arun(self, user_input, *, resume=False):
        if isinstance(user_input, ResumeInput):
            return "answered"
        return _needs_input()


class _CallsModel(AbstractAgent):
    """An agent with a bus and a model, one model call per run."""

    def __init__(self, llm: ChatModel, events: AgentEventBus) -> None:
        self.llm = llm
        self.events = events

    async def arun(self, user_input, *, resume=False) -> str:
        message, _ = normalize_user_input(user_input)
        reply = await self.llm.ainvoke([message])
        return reply.text


def _counts_binds(replies: List[object]) -> Tuple[ChatModel, List[int]]:
    """A model and a one-item count of the bindings it holds."""
    llm = scripted_chat_model(replies)
    held = [0]
    bind, unbind = llm.bind_event_bus, llm.unbind_event_bus

    def counting_bind(bus: AgentEventBus) -> None:
        held[0] += 1
        bind(bus)

    def counting_unbind(bus: AgentEventBus) -> None:
        held[0] -= 1
        unbind(bus)

    llm.bind_event_bus = counting_bind  # type: ignore[method-assign]
    llm.unbind_event_bus = counting_unbind  # type: ignore[method-assign]
    return llm, held


def _simple_agent(llm: Optional[ChatModel] = None) -> SimpleAgent:
    planner = MagicMock(
        spec=AbstractPlanner, tool_registry=None, llm=None, max_actions_per_turn=None
    )
    return SimpleAgent(
        llm if llm is not None else ChatModel(ScriptedAdapter([])),
        planner,
        WorkingMemory(),
    )


class TestTheContract:
    def test_arun_is_the_one_abstract_member(self) -> None:
        assert AbstractAgent.__abstractmethods__ == frozenset({"arun"})
        with pytest.raises(TypeError):
            AbstractAgent()  # type: ignore[abstract]

    @pytest.mark.parametrize(
        "name",
        [
            "events",
            "tool_executor",
            "llm",
            "role_description",
            "agent_id",
            "session_log",
        ],
    )
    def test_each_declared_attribute_defaults_to_having_none(self, name: str) -> None:
        assert getattr(_Echo(), name) is None

    @pytest.mark.parametrize(
        "name",
        [
            "memory",
            "checkpoints",
            "session_id",
            "planner",
            "stateless",
            "save_state",
            "load_state",
            "replace_checkpoints",
            "arun_with_trace",
            "last_trace",
        ],
    )
    def test_what_the_contract_leaves_out(self, name: str) -> None:
        assert not hasattr(AbstractAgent, name)

    def test_arun_takes_the_turn_and_resume_and_nothing_else(self) -> None:
        parameters = inspect.signature(AbstractAgent.arun).parameters
        assert list(parameters) == ["self", "user_input", "resume"]
        assert parameters["resume"].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters["resume"].default is False

    def test_arun_is_typed_to_return_the_answer_or_the_pause(self) -> None:
        namespace = {
            **vars(typing),
            "Message": Message,
            "NeedsInput": NeedsInput,
            "ResumeInput": ResumeInput,
        }
        hints = typing.get_type_hints(AbstractAgent.arun, namespace)
        assert set(typing.get_args(hints["return"])) == {str, NeedsInput}
        assert set(typing.get_args(hints["user_input"])) == {str, Message, ResumeInput}

    def test_the_docstring_states_the_pausing_agents_duty(self) -> None:
        text = " ".join((AbstractAgent.arun.__doc__ or "").split())
        assert "NeedsInput" in text
        assert "ResumeInput" in text
        assert "its own" in text

    def test_the_docstring_states_the_tool_loop_duties(self) -> None:
        text = " ".join((AbstractAgent.__doc__ or "").split())
        assert "self.tool_executor.run()" in text
        assert "refresh_tools(step)" in text
        assert "security_refusal" in text

    def test_a_declared_bus_promises_a_step_event_per_step(self) -> None:
        text = " ".join((AbstractAgent.__doc__ or "").split())
        assert "AgentStepEvent" in text

    @pytest.mark.asyncio
    async def test_a_custom_agent_implements_arun_and_runs(self) -> None:
        assert await _Echo().arun("hello") == "hello"

    @pytest.mark.asyncio
    async def test_a_pausing_agent_returns_the_pause_and_takes_the_answers(
        self,
    ) -> None:
        agent = _Pauses()
        outcome = await agent.arun("Deploy the build")
        assert isinstance(outcome, NeedsInput)
        answers = [
            InputResponse(request.request_id, allowed=True)
            for request in outcome.requests
        ]
        assert await agent.arun(ResumeInput(tuple(answers))) == "answered"

    def test_the_root_exports_the_contract_and_its_helpers(self) -> None:
        assert fairlib.AbstractAgent is AbstractAgent
        assert fairlib.TraceRecorder is TraceRecorder
        assert fairlib.normalize_user_input is normalize_user_input
        assert fairlib.generation_options_scope is generation_options_scope

    @pytest.mark.parametrize("name", ["BaseAgent", "arun_with_trace"])
    def test_what_is_retired_is_gone_from_the_root(self, name: str) -> None:
        assert name not in fairlib.__all__
        with pytest.raises(AttributeError):
            getattr(fairlib, name)

    def test_the_trace_module_runs_an_agent_through_the_recorder_alone(self) -> None:
        assert not hasattr(fairlib.core.trace, "arun_with_trace")

    @pytest.mark.parametrize("name", ["start", "stop", "record"])
    def test_the_recorder_opens_and_closes_through_its_block(self, name: str) -> None:
        assert not hasattr(TraceRecorder, name)

    def test_the_recorder_is_built_from_the_bus_and_its_metadata(self) -> None:
        parameters = inspect.signature(TraceRecorder).parameters
        assert list(parameters) == ["bus", "metadata"]

    def test_the_contract_module_states_duties_not_what_ships(self) -> None:
        source = inspect.getsource(agent_contract)
        for word in (
            "SimpleAgent",
            "WorkerAgentTool",
            "work runner",
            "A runner may",
            "Written by fairlib",
            "AgentRunTrace",
        ):
            assert word not in source

    def test_a_declared_member_is_read_plainly(self) -> None:
        """A declared member is there on every agent, so a getattr hides a broken one."""
        for module in (worker_tool_module, evaluation_runner):
            for node in ast.walk(ast.parse(inspect.getsource(module))):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "getattr"
                    and isinstance(node.args[1], ast.Constant)
                ):
                    assert node.args[1].value not in ("tool_executor", "llm")

    def test_the_session_module_has_no_second_name_for_the_checkpoint_read(
        self,
    ) -> None:
        assert not hasattr(session_module, "_read_foreign_checkpoint")


class TestGenerationOptionsReachACustomAgent:
    @pytest.mark.asyncio
    async def test_a_callers_scope_reaches_the_body_with_no_line_in_it(self) -> None:
        seen = []

        class _ReadsTheScope(AbstractAgent):
            async def arun(self, user_input, *, resume=False) -> str:
                seen.append(dict(current_generation_options()))
                return "ok"

        with fairlib.generation_options_scope({"seed": 11}):
            await _ReadsTheScope().arun("go")
        assert seen == [{"seed": 11}]

    def test_the_contract_opens_no_scope_of_its_own(self) -> None:
        class _Plain(AbstractAgent):
            async def arun(self, user_input, *, resume=False) -> str:
                return "ok"

        written = _Plain.__dict__["arun"]
        assert not hasattr(written, "__wrapped__")


class TestNormalizeUserInput:
    def test_a_str_becomes_a_user_message_and_its_text(self) -> None:
        message, text = normalize_user_input("hello")
        assert message.role == "user"
        assert text == "hello"

    def test_a_user_message_is_kept_as_a_copy(self) -> None:
        message = Message.user("hello", importance="pinned")
        kept, text = normalize_user_input(message)
        assert (kept, text) == (message, "hello")
        assert kept is not message

    def test_the_copy_holds_no_container_the_caller_holds(self) -> None:
        tags = ["first"]
        message = Message.user("hello", metadata={"tags": tags, "deep": {"t": tags}})
        kept, _ = normalize_user_input(message)
        tags.append("added later")
        assert kept.metadata == {"tags": ["first"], "deep": {"t": ["first"]}}

    def test_metadata_that_cannot_be_copied_is_refused_typed(self) -> None:
        class _Uncopyable:
            def __deepcopy__(self, memo):
                raise RuntimeError("cannot copy")

        message = Message.user("hello", metadata={"lock": _Uncopyable()})
        with pytest.raises(InvalidAgentInputError, match="metadata"):
            normalize_user_input(message)

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "   ",
            None,
            3,
            Message.assistant("no"),
            Message.user("  "),
        ],
    )
    def test_anything_else_is_refused_and_names_no_shipped_agent(
        self, bad: object
    ) -> None:
        with pytest.raises(InvalidAgentInputError) as refused:
            normalize_user_input(bad)
        assert "SimpleAgent" not in str(refused.value)


class _Publishes(AbstractAgent):
    """An agent that publishes one step per turn of the loop, its input as the step."""

    def __init__(self, events: AgentEventBus) -> None:
        self.events = events

    async def arun(self, user_input, *, resume=False) -> str:
        for _ in range(3):
            self.events.emit(
                AgentStepEvent(step=int(user_input), max_steps=9, history_length=0)
            )
            await asyncio.sleep(0)
        return user_input


def _steps(trace: Optional[AgentRunTrace]) -> set:
    assert trace is not None
    return {record.payload["step"] for record in trace.events}


class TestTheRecorderRunsAnAgent:
    @pytest.mark.parametrize("bus", [None, "not a bus", MagicMock(spec=AgentEventBus)])
    def test_it_refuses_anything_but_a_bus_when_it_is_built(self, bus: object) -> None:
        with pytest.raises(ConfigurationError, match="AgentEventBus"):
            TraceRecorder(bus)  # type: ignore[arg-type]  # the wrong type is the point

    @pytest.mark.parametrize("events", [None, AgentEventBus()], ids=["none", "other"])
    @pytest.mark.asyncio
    async def test_it_refuses_an_agent_on_another_bus_before_the_run(
        self, events: Optional[AgentEventBus]
    ) -> None:
        class _Ran(_Echo):
            ran = False

            async def arun(self, user_input, *, resume=False) -> str:
                self.ran = True
                return "ran"

        agent = _Ran()
        agent.events = events
        recorder = TraceRecorder(AgentEventBus())
        with pytest.raises(ConfigurationError, match="AgentEventBus"):
            await recorder.arun(agent, "go")
        assert agent.ran is False
        assert recorder.trace is None

    @pytest.mark.parametrize(
        "model",
        [object(), MagicMock(spec=ChatModel)],
        ids=["object", "a mock claiming the class"],
    )
    @pytest.mark.asyncio
    async def test_it_refuses_a_model_that_is_not_one_before_the_run(
        self, model: object
    ) -> None:
        class _Ran(_Echo):
            ran = False

            async def arun(self, user_input, *, resume=False) -> str:
                self.ran = True
                return "ran"

        agent = _Ran()
        agent.events = AgentEventBus()
        agent.llm = model  # type: ignore[assignment]  # the wrong type is the point
        recorder = TraceRecorder(agent.events)
        with pytest.raises(ConfigurationError, match="takes a ChatModel"):
            await recorder.arun(agent, "go")
        assert agent.ran is False
        assert recorder.trace is None

    @pytest.mark.asyncio
    async def test_it_returns_the_answer_and_holds_what_the_agent_published(
        self,
    ) -> None:
        bus = AgentEventBus()

        class _Steps(AbstractAgent):
            events = bus

            async def arun(self, user_input, *, resume=False) -> str:
                bus.emit(AgentStepEvent(step=1, max_steps=1, history_length=0))
                return "traced"

        agent = _Steps()
        recorder = TraceRecorder(agent.events, metadata={"built": 1, "both": "built"})
        answer = await recorder.arun(
            agent, "go", metadata={"run": 2, "both": "the run's"}
        )
        trace = recorder.trace
        assert answer == "traced"
        assert isinstance(trace, AgentRunTrace)
        assert trace.status == "ok"
        assert trace.output == "traced"
        assert trace.input == "go"
        assert trace.metadata == {"built": 1, "run": 2, "both": "the run's"}
        assert [record.event_type for record in trace.events] == ["AgentStepEvent"]

    @pytest.mark.asyncio
    async def test_its_keywords_reach_the_agents_arun(self) -> None:
        seen = {}

        class _Keywords(AbstractAgent):
            events = AgentEventBus()

            async def arun(self, user_input, *, resume=False, extra=None) -> str:
                seen.update(resume=resume, extra=extra)
                return "ok"

        agent = _Keywords()
        await TraceRecorder(agent.events).arun(agent, "go", resume=True, extra="kept")
        assert seen == {"resume": True, "extra": "kept"}

    @pytest.mark.asyncio
    async def test_a_failed_run_keeps_its_own_exception_and_the_trace_holds_it(
        self,
    ) -> None:
        raised = ToolInvocationError("failed", tool_name="t")

        class _Fails(AbstractAgent):
            events = AgentEventBus()

            async def arun(self, user_input, *, resume=False) -> str:
                self.events.emit(AgentStepEvent(step=0, max_steps=1, history_length=0))
                raise raised

        agent = _Fails()
        recorder = TraceRecorder(agent.events)
        with pytest.raises(ToolInvocationError) as caught:
            await recorder.arun(agent, "go")
        assert caught.value is raised
        assert recorder.trace is not None
        assert recorder.trace.status == "error"
        assert recorder.trace.error_type == "ToolInvocationError"
        assert recorder.trace.output is None
        assert [r.event_type for r in recorder.trace.events] == ["AgentStepEvent"]

    @pytest.mark.asyncio
    async def test_a_read_only_attribute_on_the_agent_changes_nothing(self) -> None:
        raised = ToolInvocationError("failed", tool_name="t")

        class _ReadOnly(AbstractAgent):
            events = AgentEventBus()

            @property
            def last_trace(self) -> None:
                return None

            async def arun(self, user_input, *, resume=False) -> str:
                raise raised

        agent = _ReadOnly()
        recorder = TraceRecorder(agent.events)
        with pytest.raises(ToolInvocationError) as caught:
            await recorder.arun(agent, "go")
        assert caught.value is raised
        assert recorder.trace is not None
        assert recorder.trace.status == "error"

    @pytest.mark.asyncio
    async def test_it_writes_nothing_on_the_agent(self) -> None:
        agent = _Echo()
        agent.events = AgentEventBus()
        before = dict(vars(agent))
        await TraceRecorder(agent.events).arun(agent, "go")
        assert vars(agent) == before

    @pytest.mark.asyncio
    async def test_concurrent_runs_of_one_agent_do_not_mix(self) -> None:
        agent = _Publishes(AgentEventBus())
        first = TraceRecorder(agent.events)
        second = TraceRecorder(agent.events)
        answers = await asyncio.gather(first.arun(agent, "1"), second.arun(agent, "2"))
        assert answers == ["1", "2"]
        assert first.trace is not None and second.trace is not None
        assert first.trace.input == "1" and first.trace.output == "1"
        assert second.trace.input == "2" and second.trace.output == "2"
        assert _steps(first.trace) == {1}
        assert _steps(second.trace) == {2}
        assert len(first.trace.events) == len(second.trace.events) == 3

    @pytest.mark.asyncio
    async def test_a_concurrent_failure_stays_on_its_own_trace(self) -> None:
        class _FailsOnTwo(_Publishes):
            async def arun(self, user_input, *, resume=False) -> str:
                answer = await super().arun(user_input, resume=resume)
                if user_input == "2":
                    raise ToolInvocationError("failed", tool_name="t")
                return answer

        agent = _FailsOnTwo(AgentEventBus())
        first = TraceRecorder(agent.events)
        second = TraceRecorder(agent.events)
        outcomes = await asyncio.gather(
            first.arun(agent, "1"),
            second.arun(agent, "2"),
            return_exceptions=True,
        )
        assert outcomes[0] == "1"
        assert isinstance(outcomes[1], ToolInvocationError)
        assert first.trace is not None and second.trace is not None
        assert first.trace.status == "ok"
        assert second.trace.status == "error"
        assert _steps(first.trace) == {1}
        assert _steps(second.trace) == {2}

    @pytest.mark.asyncio
    async def test_an_event_from_a_child_task_or_a_bare_thread_is_kept(self) -> None:
        class _Offloads(AbstractAgent):
            events = AgentEventBus()

            def _step(self, step: int) -> AgentStepEvent:
                return AgentStepEvent(step=step, max_steps=9, history_length=0)

            async def arun(self, user_input, *, resume=False) -> str:
                async def child() -> None:
                    self.events.emit(self._step(1))

                await asyncio.create_task(child())
                # A plain executor call carries no context, so nothing names
                # the event's run; it is kept, never lost.
                await asyncio.get_running_loop().run_in_executor(
                    None, self.events.emit, self._step(2)
                )
                return "ok"

        agent = _Offloads()
        recorder = TraceRecorder(agent.events)
        await recorder.arun(agent, "go")
        assert _steps(recorder.trace) == {1, 2}

    @pytest.mark.asyncio
    async def test_a_run_recorded_inside_a_recorded_run_reaches_both(self) -> None:
        bus = AgentEventBus()
        inner_agent = _Publishes(bus)
        inner = TraceRecorder(bus)

        class _Delegates(AbstractAgent):
            events = bus

            async def arun(self, user_input, *, resume=False) -> str:
                return await inner.arun(inner_agent, "5")

        outer_agent = _Delegates()
        outer = TraceRecorder(bus)
        await outer.arun(outer_agent, "go")
        assert _steps(outer.trace) == {5}
        assert _steps(inner.trace) == {5}

    @pytest.mark.asyncio
    async def test_a_session_recorder_hears_every_run_on_the_bus(self) -> None:
        agent = _Publishes(AgentEventBus())
        with TraceRecorder(agent.events) as session:
            await asyncio.gather(
                TraceRecorder(agent.events).arun(agent, "1"),
                TraceRecorder(agent.events).arun(agent, "2"),
            )
        session.finish(input_text="both")
        assert _steps(session.trace) == {1, 2}

    @pytest.mark.asyncio
    async def test_a_recorder_records_once(self) -> None:
        agent = _Publishes(AgentEventBus())
        recorder = TraceRecorder(agent.events)
        await recorder.arun(agent, "1")
        trace = recorder.trace
        with pytest.raises(ConfigurationError, match="one run"):
            await recorder.arun(agent, "2")
        assert recorder.trace is trace
        with pytest.raises(ConfigurationError, match="one run"):
            with recorder:
                pass
        assert recorder.trace is trace

    @pytest.mark.asyncio
    async def test_one_recorder_refuses_a_run_while_it_records_one(self) -> None:
        agent = _Publishes(AgentEventBus())
        recorder = TraceRecorder(agent.events)
        outcomes = await asyncio.gather(
            recorder.arun(agent, "1"),
            recorder.arun(agent, "2"),
            return_exceptions=True,
        )
        assert outcomes[0] == "1"
        assert isinstance(outcomes[1], ConfigurationError)
        assert _steps(recorder.trace) == {1}

    @pytest.mark.asyncio
    async def test_the_trace_starts_when_the_run_does(self) -> None:
        agent = _Publishes(AgentEventBus())
        recorder = TraceRecorder(agent.events)
        built_at = recorder.started_at
        await asyncio.sleep(0.01)
        await recorder.arun(agent, "1")
        assert recorder.trace is not None
        assert recorder.trace.started_at > built_at

    @pytest.mark.asyncio
    async def test_the_agents_refusal_of_a_turn_is_the_traced_runs_failure(
        self,
    ) -> None:
        agent = _simple_agent(scripted_chat_model(["never asked"]))
        recorder = TraceRecorder(agent.events)
        with pytest.raises(InvalidAgentInputError, match="role"):
            await recorder.arun(agent, Message.assistant("no"))
        assert recorder.trace is not None
        assert recorder.trace.status == "error"
        assert recorder.trace.input == "no"

    @pytest.mark.asyncio
    async def test_an_agent_that_accepts_any_role_runs_the_turn(self) -> None:
        class _AcceptsAnyRole(AbstractAgent):
            async def arun(self, user_input, *, resume=False) -> str:
                return f"{user_input.role}: {user_input.text}"

        agent = _AcceptsAnyRole()
        agent.events = AgentEventBus()
        recorder = TraceRecorder(agent.events)
        answer = await recorder.arun(agent, Message.assistant("yes"))
        assert answer == "assistant: yes"
        assert recorder.trace is not None
        assert recorder.trace.status == "ok"
        assert recorder.trace.input == "yes"

    @pytest.mark.asyncio
    async def test_a_pause_is_refused_typed_with_its_trace_stored(self) -> None:
        agent = _Pauses(AgentEventBus())
        recorder = TraceRecorder(agent.events)
        with pytest.raises(ConfigurationError, match="NeedsInput"):
            await recorder.arun(agent, "go")
        assert recorder.trace is not None
        assert recorder.trace.status == "error"
        assert recorder.trace.output is None

    @pytest.mark.asyncio
    async def test_it_carries_the_models_events_to_the_agents_bus_for_the_run(
        self,
    ) -> None:
        bus = AgentEventBus()
        heard = []
        bus.subscribe(ModelInvocationEvent, heard.append)
        llm = scripted_chat_model(["one", "two"])
        agent = _CallsModel(llm, bus)

        recorder = TraceRecorder(bus)
        answer = await recorder.arun(agent, "go")

        assert answer == "one"
        assert len(heard) == 1
        assert recorder.trace is not None
        assert "ModelInvocationEvent" in [r.event_type for r in recorder.trace.events]
        # The bus is unbound when the run ends: an idle agent hears nothing.
        await llm.ainvoke([Message.user("outside the run")])
        assert len(heard) == 1

    @pytest.mark.asyncio
    async def test_a_failed_run_unbinds_the_bus_too(self) -> None:
        bus = AgentEventBus()
        heard = []
        bus.subscribe(ModelInvocationEvent, heard.append)
        llm = scripted_chat_model([ToolInvocationError("no", tool_name="t"), "two"])
        agent = _CallsModel(llm, bus)

        with pytest.raises(ToolInvocationError):
            await TraceRecorder(bus).arun(agent, "go")

        heard.clear()
        await llm.ainvoke([Message.user("outside the run")])
        assert heard == []

    @pytest.mark.asyncio
    async def test_a_nested_unbind_leaves_the_outer_run_bound(self) -> None:
        bus = AgentEventBus()
        heard = []
        bus.subscribe(ModelInvocationEvent, heard.append)
        llm = scripted_chat_model(["after the inner unbind"])

        class _BindsAndUnbinds(AbstractAgent):
            """What SimpleAgent does around its own run, inside the traced run."""

            events = bus

            async def arun(self, user_input, *, resume=False) -> str:
                llm.bind_event_bus(bus)
                llm.unbind_event_bus(bus)
                reply = await llm.ainvoke([Message.user("still bound")])
                return reply.text

        agent = _BindsAndUnbinds()
        agent.llm = llm
        await TraceRecorder(bus).arun(agent, "go")
        assert len(heard) == 1

    @pytest.mark.asyncio
    async def test_a_failed_subscribe_leaves_nothing_bound_and_is_the_trace(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bus = AgentEventBus()
        llm, held = _counts_binds(["never"])
        agent = _CallsModel(llm, bus)
        recorder = TraceRecorder(bus)
        monkeypatch.setattr(
            bus, "subscribe", MagicMock(side_effect=EventBusError("full"))
        )

        with pytest.raises(EventBusError, match="full"):
            await recorder.arun(agent, "go")

        assert held == [0]
        assert recorder.trace is not None
        assert recorder.trace.error_type == "EventBusError"

    @pytest.mark.asyncio
    async def test_a_failed_bind_records_the_failure_and_unbinds_nothing(self) -> None:
        bus = AgentEventBus()
        llm = scripted_chat_model(["never"])
        llm.bind_event_bus = MagicMock(  # type: ignore[method-assign]
            side_effect=ConfigurationError("no identity")
        )
        llm.unbind_event_bus = MagicMock()  # type: ignore[method-assign]
        agent = _CallsModel(llm, bus)
        recorder = TraceRecorder(bus)

        with pytest.raises(ConfigurationError, match="no identity"):
            await recorder.arun(agent, "go")

        llm.unbind_event_bus.assert_not_called()
        assert recorder.trace is not None
        assert recorder.trace.error_type == "ConfigurationError"
        # The recorder let go of the bus along with the failure.
        bus.emit(AgentStepEvent(step=0, max_steps=1, history_length=0))
        assert recorder.trace.events == ()


class TestSimpleAgentOnTheContract:
    def test_it_is_an_abstract_agent_holding_a_session_log(self) -> None:
        agent = _simple_agent()
        assert isinstance(agent, AbstractAgent)
        assert isinstance(agent.session_log, SessionLog)
        assert agent.agent_id is None

    def test_its_own_return_stays_the_answer(self) -> None:
        assert inspect.signature(SimpleAgent.arun).return_annotation is str

    @pytest.mark.asyncio
    async def test_it_does_not_pause_so_it_refuses_a_resume_input(self) -> None:
        agent = _simple_agent()
        answers = ResumeInput((InputResponse("a-request", allowed=True),))
        with pytest.raises(InvalidAgentInputError, match="ResumeInput"):
            await agent.arun(answers)

    @pytest.mark.asyncio
    async def test_it_enters_the_generation_options_scope_itself(self) -> None:
        agent = _simple_agent()
        seen = []

        async def body(*args, **kwargs):
            seen.append(dict(current_generation_options()))
            return "ok"

        agent._arun_in_run = body  # type: ignore[method-assign]
        await agent.arun("go", generation_options={"max_tokens": 7})
        assert seen == [{"max_tokens": 7}]
        assert current_generation_options() == {}

    @pytest.mark.asyncio
    async def test_it_refuses_an_option_outside_the_vocabulary(self) -> None:
        agent = _simple_agent()
        with pytest.raises(ConfigurationError, match="generation_options"):
            await agent.arun("go", generation_options={"not_an_option": 1})

    def test_the_checkpoint_members_are_on_simple_agent(self, tmp_path: Path) -> None:
        agent = _simple_agent()
        agent.memory.add_message(Message.user("one"))
        checkpoint = agent.save_state(tmp_path / "at-one.json")
        agent.memory.add_message(Message.user("two"))
        assert agent.checkpoints == (checkpoint,)
        agent.load_state(tmp_path / "at-one.json")
        assert [m.text for m in agent.memory.stored_history()] == ["one"]
        agent.replace_checkpoints(())
        assert agent.checkpoints == ()

    def test_a_role_reads_the_planners_or_the_default(self) -> None:
        agent = _simple_agent()
        assert isinstance(agent.role_description, str)


class TestACallerRefusesAPause:
    @pytest.mark.asyncio
    async def test_a_worker_that_returns_it_is_a_failed_delegation(self) -> None:
        tool = WorkerAgentTool(_Pauses(), name="pauses", description="Pauses.")
        with pytest.raises(ToolInvocationError, match="NeedsInput") as refused:
            await tool.acall(tool.input_schema(subtask="go"), call_context(tool))
        assert refused.value.tool_name == "pauses"

    @pytest.mark.asyncio
    async def test_the_work_runner_fails_the_job_typed(self, tmp_path: Path) -> None:
        queue = FileWorkQueue(tmp_path / "queue")
        runner = CheckpointWorkRunner(
            queue, worker_id="w", sessions=JsonSessionStore(tmp_path / "sessions")
        )
        await queue.enqueue({"goal": "Deploy the build"}, job_id="job")
        finished = await runner.run_one(_Pauses())
        assert finished is not None
        assert finished.status is JobStatus.FAILED
        assert "ConfigurationError" in (finished.last_error or "")
        assert "waiting on input" in (finished.last_error or "")


class TestTheSessionStoreReadsAnAgent:
    def test_a_custom_agent_with_a_memory_saves_and_restores(
        self, tmp_path: Path
    ) -> None:
        store = JsonSessionStore(tmp_path)

        class _HasMemory(_Echo):
            def __init__(self) -> None:
                self.memory = WorkingMemory()

        saved = _HasMemory()
        saved.memory.add_message(Message.user("kept"))
        store.save_agent("s", saved)

        restored = _HasMemory()
        store.restore_agent("s", restored)
        assert [m.text for m in restored.memory.stored_history()] == ["kept"]

    def test_a_custom_agent_with_no_memory_saves_nothing(self, tmp_path: Path) -> None:
        store = JsonSessionStore(tmp_path)
        store.save_agent("s", _Echo())
        assert list(store.load("s").messages) == []

    def test_a_record_with_checkpoints_refuses_an_agent_that_cannot_hold_them(
        self, tmp_path: Path
    ) -> None:
        store = JsonSessionStore(tmp_path)
        store.save(
            "s",
            [Message.user("kept")],
            checkpoints=(AgentCheckpoint(history_length=1),),
        )

        class _HasMemory(_Echo):
            def __init__(self) -> None:
                self.memory = WorkingMemory()

        agent = _HasMemory()
        with pytest.raises(ConfigurationError, match="checkpoints"):
            store.restore_agent("s", agent)
        # Refused before the history changed, so nothing is half restored.
        assert agent.memory.stored_history() == []

    def test_a_simple_agent_restores_its_checkpoints(self, tmp_path: Path) -> None:
        store = JsonSessionStore(tmp_path)
        agent = _simple_agent()
        agent.memory.add_message(Message.user("kept"))
        checkpoint = agent.save_state()
        store.save_agent("s", agent)

        restored = _simple_agent()
        store.restore_agent("s", restored)
        assert [c.history_length for c in restored.checkpoints] == [
            checkpoint.history_length
        ]


def test_cancellation_propagates_through_a_traced_run() -> None:
    class _Stuck(AbstractAgent):
        events = AgentEventBus()

        async def arun(self, user_input, *, resume=False) -> str:
            await asyncio.sleep(60)
            return "never"

    agent = _Stuck()
    recorder = TraceRecorder(agent.events)

    async def main() -> None:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(recorder.arun(agent, "go"), timeout=0.01)

    asyncio.run(main())
    assert recorder.trace is not None
    assert recorder.trace.status == "error"
