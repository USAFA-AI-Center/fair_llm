# <NOT_REVIEWED>
"""SimpleAgent must work with ANY AbstractPlanner subclass.

These tests enforce the abstract-design invariant on SimpleAgent: no
concrete planner classes are imported by simple_agent.py, no
isinstance(self.planner, X) branches exist, and a planner that is not
a ReAct planner at all drives the agent correctly with its own memory
format.
"""

import inspect
from typing import List, Tuple, Union

import pytest

from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import (
    CORRECTION_MARKER_KEY,
    OBSERVATION_MARKER_KEY,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory


class _DummyLLM(AbstractChatModel):
    """Never actually called by the tests below - planners return pre-canned steps."""

    def invoke(self, messages, **kwargs):
        return Message(role="assistant", content="")

    async def ainvoke(self, messages, **kwargs):
        return Message(role="assistant", content="")

    def stream(self, messages, **kwargs):
        yield Message(role="assistant", content="")

    async def astream(self, messages, **kwargs):
        yield Message(role="assistant", content="")

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="_DummyLLM",
            model_name="dummy",
            provider="mal",
            adapter_kwargs={},
        )


class _FakePlanner(AbstractPlanner):
    """Returns a caller-provided sequence of plan steps and records what the
    agent hands back to format_turn_for_memory."""

    def __init__(self, steps: List[Union[Tuple[Thought, Action], FinalAnswer]]):
        self._steps = list(steps)
        self.format_calls = []

    def plan(self, history, user_input=None, **kwargs):
        return self._steps.pop(0)

    async def aplan(self, history, user_input=None, **kwargs):
        return self._steps.pop(0)

    def format_turn_for_memory(self, step) -> Message:
        self.format_calls.append(step)
        if isinstance(step, FinalAnswer):
            return Message(role="assistant", content=f"[fake-final]{step.text}")
        thought, action = step.thought, step.actions[0]
        return Message(
            role="assistant",
            content=f"[fake-step]{thought.text}|{action.tool_name}|{action.tool_input}",
        )


class TestSimpleAgentHasNoConcreteCoupling:
    def test_source_has_no_concrete_planner_imports(self):
        from fairlib.modules.agent import simple_agent

        src = inspect.getsource(simple_agent)
        assert "SimpleReActPlanner" not in src
        assert "from fairlib.modules.planning.react_planner" not in src

    def test_source_has_no_isinstance_on_planner(self):
        from fairlib.modules.agent import simple_agent

        src = inspect.getsource(simple_agent)
        assert "isinstance(self.planner" not in src

    def test_source_has_no_inline_memory_formatting(self):
        """The planner owns the JSON/KV memory shape. Accessing
        action.tool_name for logging or executor dispatch is fine - what is
        forbidden is the agent serializing a plan step into JSON or a KV
        template itself.
        """
        from fairlib.modules.agent import simple_agent

        src = inspect.getsource(simple_agent)
        # No inline JSON serialization of the plan step, and no
        # `import json` - the agent needs no JSON at all; serialization
        # belongs to the planner.
        assert "json.dumps" not in src
        assert "import json" not in src


class TestSimpleAgentWorksWithArbitraryAbstractPlanner:
    def test_planner_defaults_to_no_tool_registry(self):
        assert _FakePlanner([]).tool_registry is None

    def test_planner_defaults_to_no_llm(self):
        assert _FakePlanner([]).llm is None

    @pytest.mark.asyncio
    async def test_final_answer_is_serialized_via_planner(self):
        planner = _FakePlanner([FinalAnswer(text="hello")])
        agent = SimpleAgent(
            llm=_DummyLLM(),
            planner=planner,
            tool_executor=ToolExecutor(ToolRegistry()),
            memory=WorkingMemory(),
        )
        result = await agent.arun("hi")
        assert result == "hello"
        # Exactly one format_turn_for_memory call, with the FinalAnswer.
        assert len(planner.format_calls) == 1
        assert isinstance(planner.format_calls[0], FinalAnswer)
        # Memory contains the planner-owned format verbatim.
        history = await agent.memory.aget_history()
        assistant_msgs = [m for m in history if m.role == "assistant"]
        assert assistant_msgs[0].content == "[fake-final]hello"

    @pytest.mark.asyncio
    async def test_tool_step_is_serialized_via_planner(self):
        # First step: call a tool. Second step: final answer.
        registry = ToolRegistry()

        from fairlib.core.interfaces.tools import (
            AbstractTool,
            SideEffect,
            StringInput,
            TextResult,
            ToolOutput,
        )

        class _EchoTool(AbstractTool):
            name = "echo"
            description = "echoes input"
            input_schema = StringInput
            output_schema = TextResult
            side_effect = SideEffect.READ_ONLY

            async def acall(self, tool_input: StringInput) -> ToolOutput:
                return TextResult(result=f"echoed:{tool_input.input}")

        registry.register_tool(_EchoTool())

        planner = _FakePlanner(
            [
                ToolCallBatch(
                    thought=Thought(text="think"),
                    actions=(Action(tool_name="echo", tool_input="payload"),),
                ),
                FinalAnswer(text="done"),
            ]
        )
        agent = SimpleAgent(
            llm=_DummyLLM(),
            planner=planner,
            tool_executor=ToolExecutor(registry),
            memory=WorkingMemory(),
        )
        result = await agent.arun("hi")
        assert result == "done"
        assert len(planner.format_calls) == 2
        # Memory layout: user, assistant (step1 via planner), system (observation),
        # assistant (final via planner).
        history = await agent.memory.aget_history()
        assistant_msgs = [m for m in history if m.role == "assistant"]
        assert assistant_msgs[0].content == "[fake-step]think|echo|payload"
        assert assistant_msgs[1].content == "[fake-final]done"


class _RecordingTool:
    """Builds a registered write_file-shaped tool that records each input it runs."""

    @staticmethod
    def build():
        from pydantic import BaseModel

        from fairlib.core.interfaces.tools import (
            AbstractTool,
            SideEffect,
            TextResult,
        )

        class _In(BaseModel):
            content: str

        class _Tool(AbstractTool):
            name = "write_file"
            description = "Writes a file."
            input_schema = _In
            output_schema = TextResult
            side_effect = SideEffect.MUTATING

            def __init__(self) -> None:
                self.received: List[BaseModel] = []

            async def acall(self, tool_input: _In) -> TextResult:
                self.received.append(tool_input)
                return TextResult(result="written")

        tool = _Tool()
        registry = ToolRegistry()
        registry.register_tool(tool)
        return registry, tool


class TestALengthCutBatchIsNeverDispatched:
    """The agent refuses a tool call whose model call stopped on the output budget.

    The rule is the agent loop's, so any AbstractPlanner that carries the
    usage of its model call on the step is covered without writing it.
    """

    @staticmethod
    def _cut_batch(done_reason):
        from fairlib.core.message import Usage

        return ToolCallBatch(
            thought=Thought(text="write it"),
            actions=(Action("write_file", {"content": "def f():\n    retu"}),),
            usage=Usage(prompt_tokens=5, completion_tokens=8, done_reason=done_reason),
            raw_text='{"thought": "write it", "action": {"tool_name": "write_file", '
            '"tool_input": {"content": "def f():\\n    retu',
        )

    def _agent(self, steps, registry, bus=None):
        from fairlib.core.event_bus import AgentEventBus

        return SimpleAgent(
            llm=_DummyLLM(),
            planner=_FakePlanner(steps),
            tool_executor=ToolExecutor(registry),
            memory=WorkingMemory(),
            events=bus if bus is not None else AgentEventBus(),
        )

    @pytest.mark.asyncio
    async def test_a_length_cut_batch_is_retried_and_the_tool_never_runs(self):
        from fairlib.core.event_bus import AgentEventBus
        from fairlib.core.events import PlannerParseErrorEvent
        from fairlib.core.message import DoneReason

        registry, tool = _RecordingTool.build()
        bus = AgentEventBus()
        errors: List[PlannerParseErrorEvent] = []
        bus.subscribe(PlannerParseErrorEvent, errors.append)
        agent = self._agent(
            [self._cut_batch(DoneReason.LENGTH), FinalAnswer(text="done")],
            registry,
            bus,
        )

        assert await agent.arun("Write a.py.") == "done"

        assert tool.received == []
        assert len(errors) == 1
        assert errors[0].truncated is True
        assert errors[0].will_retry is True
        assert "retu" in (errors[0].raw_output or "")
        history = await agent.memory.aget_history()
        corrections = [
            m for m in history if m.metadata.get(CORRECTION_MARKER_KEY) is True
        ]
        assert [m.role for m in corrections] == ["user"]
        assert "cut off by the output budget" in corrections[0].content
        # The truncation correction is a marked user turn, never the turn's
        # request: the request stays the conversation's own message.
        from fairlib.core.interfaces.memory import AbstractMemory

        index = AbstractMemory.current_request_index(
            history[: history.index(corrections[0]) + 1]
        )
        assert index is not None
        assert history[index].content == "Write a.py."

    @pytest.mark.asyncio
    async def test_a_length_cut_batch_on_every_attempt_raises_with_its_usage(self):
        from fairlib.core.errors import PlannerParseError
        from fairlib.core.message import DoneReason

        registry, tool = _RecordingTool.build()
        cut = self._cut_batch(DoneReason.LENGTH)
        agent = self._agent([cut, cut, cut, cut], registry)

        with pytest.raises(PlannerParseError, match="cut off") as caught:
            await agent.arun("Write a.py.")

        assert tool.received == []
        assert caught.value.usage == cut.usage

    @pytest.mark.asyncio
    async def test_a_batch_that_stopped_normally_is_dispatched(self):
        from fairlib.core.message import DoneReason

        registry, tool = _RecordingTool.build()
        agent = self._agent(
            [self._cut_batch(DoneReason.STOP), FinalAnswer(text="done")], registry
        )

        assert await agent.arun("Write a.py.") == "done"

        assert [t.content for t in tool.received] == ["def f():\n    retu"]

    @pytest.mark.asyncio
    async def test_a_cut_batch_with_no_reply_text_refuses_with_no_raw_output(self):
        """The refusal quotes the model's own text; a step that carries none quotes nothing."""
        import dataclasses

        from fairlib.core.event_bus import AgentEventBus
        from fairlib.core.events import PlannerParseErrorEvent
        from fairlib.core.message import DoneReason

        registry, tool = _RecordingTool.build()
        bus = AgentEventBus()
        errors: List[PlannerParseErrorEvent] = []
        bus.subscribe(PlannerParseErrorEvent, errors.append)
        cut = dataclasses.replace(self._cut_batch(DoneReason.LENGTH), raw_text=None)
        agent = self._agent([cut, FinalAnswer(text="done")], registry, bus)

        assert await agent.arun("Write a.py.") == "done"

        assert tool.received == []
        assert [e.raw_output for e in errors] == [None]


class TestALengthCutFinalAnswerIsNotComplete:
    """A final answer whose model call stopped on the output budget is never silent.

    With the length-retry policy on it is re-planned like a cut tool call;
    with the policy off it is returned and TruncatedFinalAnswerEvent fires.
    """

    @staticmethod
    def _answer(done_reason, text="The answer is forty"):
        from fairlib.core.message import Usage

        return FinalAnswer(
            text=text,
            usage=Usage(prompt_tokens=5, completion_tokens=8, done_reason=done_reason),
            raw_text=text,
        )

    @staticmethod
    def _agent(steps, bus):
        return SimpleAgent(
            llm=_DummyLLM(),
            planner=_FakePlanner(steps),
            tool_executor=ToolExecutor(ToolRegistry()),
            memory=WorkingMemory(),
            events=bus,
        )

    @staticmethod
    def _bus():
        from fairlib.core.event_bus import AgentEventBus
        from fairlib.core.events import (
            PlannerParseErrorEvent,
            TruncatedFinalAnswerEvent,
        )

        bus = AgentEventBus()
        seen: dict = {"truncated": [], "errors": []}
        bus.subscribe(TruncatedFinalAnswerEvent, seen["truncated"].append)
        bus.subscribe(PlannerParseErrorEvent, seen["errors"].append)
        return bus, seen

    @pytest.mark.asyncio
    async def test_policy_off_the_answer_is_returned_and_the_event_fires(self):
        from fairlib.core.message import DoneReason

        bus, seen = self._bus()
        cut = self._answer(DoneReason.LENGTH)
        agent = self._agent([cut], bus)

        assert await agent.arun("How many?") == "The answer is forty"

        assert len(seen["truncated"]) == 1
        event = seen["truncated"][0]
        assert (event.step, event.output, event.usage) == (0, cut.text, cut.usage)
        assert seen["errors"] == []

    @pytest.mark.asyncio
    async def test_an_answer_that_stopped_normally_fires_nothing(self):
        from fairlib.core.message import DoneReason

        bus, seen = self._bus()
        agent = self._agent([self._answer(DoneReason.STOP)], bus)

        assert await agent.arun("How many?") == "The answer is forty"

        assert seen["truncated"] == []

    @pytest.mark.asyncio
    async def test_an_answer_with_no_usage_cannot_be_judged_and_fires_nothing(self):
        from fairlib.core.config import settings_overlay

        bus, seen = self._bus()
        agent = self._agent([FinalAnswer(text="done")], bus)

        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            assert await agent.arun("How many?") == "done"

        assert seen["truncated"] == []
        assert seen["errors"] == []

    @pytest.mark.asyncio
    async def test_policy_on_the_answer_is_re_planned_at_a_larger_budget(self):
        from fairlib.core.config import settings_overlay
        from fairlib.core.message import DoneReason

        bus, seen = self._bus()
        cut = self._answer(DoneReason.LENGTH, text="The answer is fo")
        whole = self._answer(DoneReason.STOP)
        agent = self._agent([cut, whole], bus)

        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            answer = await agent.arun(
                "How many?", generation_options={"max_tokens": 32}
            )

        assert answer == "The answer is forty"
        assert seen["truncated"] == []
        assert len(seen["errors"]) == 1
        error = seen["errors"][0]
        assert (error.truncated, error.will_retry, error.retry_max_tokens) == (
            True,
            True,
            96,
        )
        assert error.raw_output == "The answer is fo"
        history = await agent.memory.aget_history()
        assert [m.content for m in history if m.role == "assistant"] == [
            "[fake-final]The answer is forty"
        ]

    @pytest.mark.asyncio
    async def test_policy_on_an_answer_cut_on_every_attempt_raises_with_its_usage(
        self,
    ):
        from fairlib.core.config import settings_overlay
        from fairlib.core.errors import PlannerParseError
        from fairlib.core.message import DoneReason

        bus, seen = self._bus()
        cut = self._answer(DoneReason.LENGTH)
        agent = self._agent([cut, cut, cut], bus)

        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            with pytest.raises(PlannerParseError, match="cut off") as caught:
                await agent.arun("How many?")

        assert caught.value.usage == cut.usage
        assert caught.value.raw_output == cut.text
        assert seen["truncated"] == []

    class _RewriteLLM(_DummyLLM):
        """Answers each validator rewrite with the next scripted reply, recording max_tokens."""

        def __init__(self, replies):
            self.replies = list(replies)
            self.budgets = []

        async def ainvoke(self, messages, **kwargs):
            self.budgets.append(kwargs.get("max_tokens"))
            return self.replies.pop(0)

    @staticmethod
    def _reply(text, done_reason):
        from fairlib.core.message import Usage

        return Message(
            role="assistant",
            content=text,
            usage=Usage(prompt_tokens=5, completion_tokens=8, done_reason=done_reason),
        )

    def _rewrite_agent(self, llm, bus):
        from fairlib.core.message import DoneReason

        return SimpleAgent(
            llm=llm,
            planner=_FakePlanner([self._answer(DoneReason.STOP, text="draft")]),
            tool_executor=ToolExecutor(ToolRegistry()),
            memory=WorkingMemory(),
            events=bus,
        )

    @staticmethod
    async def _second_wins(response):
        from fairlib.core.events import Verdict

        if response == "draft":
            return Verdict(approved=False, feedback="shorter")
        return Verdict(approved=True)

    @pytest.mark.asyncio
    async def test_policy_off_an_approved_rewrite_cut_on_length_fires_the_event(self):
        from fairlib.core.message import DoneReason

        bus, seen = self._bus()
        cut = self._reply("A rewri", DoneReason.LENGTH)
        agent = self._rewrite_agent(self._RewriteLLM([cut]), bus)

        answer = await agent.arun(
            "How many?", validator=self._second_wins, max_retries=1
        )

        assert answer == "A rewri"
        assert len(seen["truncated"]) == 1
        event = seen["truncated"][0]
        assert (event.step, event.output, event.usage) == (0, "A rewri", cut.usage)

    @pytest.mark.asyncio
    async def test_policy_on_a_rewrite_cut_on_length_is_asked_again_at_a_larger_budget(
        self,
    ):
        from fairlib.core.config import settings_overlay
        from fairlib.core.message import DoneReason

        bus, seen = self._bus()
        llm = self._RewriteLLM(
            [
                self._reply("A rewri", DoneReason.LENGTH),
                self._reply("A rewrite.", DoneReason.STOP),
            ]
        )
        agent = self._rewrite_agent(llm, bus)

        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            answer = await agent.arun(
                "How many?",
                validator=self._second_wins,
                max_retries=1,
                generation_options={"max_tokens": 32},
            )

        assert answer == "A rewrite."
        assert llm.budgets == [32, 96]
        assert seen["truncated"] == []

    @pytest.mark.asyncio
    async def test_policy_on_a_rewrite_cut_on_every_call_raises_with_its_usage(self):
        from fairlib.core.config import settings_overlay
        from fairlib.core.errors import PlannerParseError
        from fairlib.core.message import DoneReason

        bus, seen = self._bus()
        cut = self._reply("A rewri", DoneReason.LENGTH)
        agent = self._rewrite_agent(self._RewriteLLM([cut] * 5), bus)

        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            with pytest.raises(
                PlannerParseError, match="rewrite was cut off"
            ) as caught:
                await agent.arun(
                    "How many?",
                    validator=self._second_wins,
                    max_retries=1,
                    generation_options={"max_tokens": 32},
                )

        assert caught.value.usage == cut.usage
        assert caught.value.raw_output == "A rewri"
        assert seen["truncated"] == []

    @pytest.mark.asyncio
    async def test_policy_on_a_cut_rewrite_with_no_run_budget_is_asked_again_at_the_adapters(
        self,
    ):
        from fairlib.core.config import settings_overlay
        from fairlib.core.message import DoneReason

        bus, seen = self._bus()
        llm = self._RewriteLLM(
            [
                self._reply("A rewri", DoneReason.LENGTH),
                self._reply("A rewrite.", DoneReason.STOP),
            ]
        )
        agent = self._rewrite_agent(llm, bus)

        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            answer = await agent.arun(
                "How many?", validator=self._second_wins, max_retries=1
            )

        assert answer == "A rewrite."
        assert llm.budgets == [None, None]
        assert [
            (e.attempt, e.will_retry, e.truncated, e.retry_max_tokens, e.step)
            for e in seen["errors"]
        ] == [(1, True, True, None, 0)]
        assert seen["errors"][0].raw_output == "A rewri"

    @pytest.mark.asyncio
    async def test_policy_on_each_cut_rewrite_fires_a_parse_error_event_the_last_without_retry(
        self,
    ):
        from fairlib.core.config import settings_overlay
        from fairlib.core.errors import PlannerParseError
        from fairlib.core.message import DoneReason

        bus, seen = self._bus()
        cut = self._reply("A rewri", DoneReason.LENGTH)
        llm = self._RewriteLLM([cut] * 5)
        agent = self._rewrite_agent(llm, bus)

        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            with pytest.raises(PlannerParseError, match="rewrite was cut off"):
                await agent.arun(
                    "How many?",
                    validator=self._second_wins,
                    max_retries=1,
                    generation_options={"max_tokens": 32},
                )

        assert llm.budgets == [32, 96]
        assert [
            (e.attempt, e.will_retry, e.truncated, e.retry_max_tokens, e.step)
            for e in seen["errors"]
        ] == [(1, True, True, 96, 0), (2, False, True, None, 0)]

    @pytest.mark.asyncio
    async def test_a_streamed_cut_final_answer_is_streamed_then_re_planned_in_order(
        self,
    ):
        import json as json_module

        from fairlib.core.config import settings_overlay
        from fairlib.core.event_bus import AgentEventBus
        from fairlib.core.events import (
            ModelStreamChunkEvent,
            ModelStreamStartEvent,
            PlannerParseErrorEvent,
        )
        from fairlib.core.message import DoneReason, Usage
        from fairlib.modules.planning.react_planner import ReActPlanner

        def reply(text):
            return json_module.dumps(
                {
                    "thought": "t",
                    "action": {
                        "tool_name": "final_answer",
                        "tool_input": {"text": text},
                    },
                }
            )

        class _Streaming(_DummyLLM):
            def __init__(self):
                self.replies = [
                    (reply("The answer is fo"), DoneReason.LENGTH),
                    (reply("The answer is forty"), DoneReason.STOP),
                ]

            async def astream(self, messages, **kwargs):
                text, done = self.replies.pop(0)
                for start in range(0, len(text), 16):
                    yield Message(role="assistant", content=text[start : start + 16])
                yield Message(
                    role="assistant",
                    content="",
                    usage=Usage(prompt_tokens=1, completion_tokens=8, done_reason=done),
                )

        bus = AgentEventBus()
        order = []
        bus.subscribe(ModelStreamStartEvent, lambda e: order.append("start"))
        bus.subscribe(
            ModelStreamChunkEvent,
            lambda e: order.append("chunk") if order[-1:] != ["chunk"] else None,
        )
        bus.subscribe(
            PlannerParseErrorEvent,
            lambda e: order.append(("error", e.truncated, e.will_retry)),
        )
        llm = _Streaming()
        registry = ToolRegistry()
        agent = SimpleAgent(
            llm=llm,
            planner=ReActPlanner(
                llm, registry, stream=True, constrained_decoding=False
            ),
            tool_executor=ToolExecutor(registry),
            memory=WorkingMemory(),
            events=bus,
        )
        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            answer = await agent.arun(
                "How many?", generation_options={"max_tokens": 32}
            )

        assert answer == "The answer is forty"
        assert order == ["start", "chunk", ("error", True, True), "start", "chunk"]

    def test_the_event_is_a_detection_only_fairlib_event(self):
        import dataclasses

        import fairlib
        from fairlib.core.events import FairlibEvent, TruncatedFinalAnswerEvent

        assert fairlib.TruncatedFinalAnswerEvent is TruncatedFinalAnswerEvent
        assert issubclass(TruncatedFinalAnswerEvent, FairlibEvent)
        assert [f.name for f in dataclasses.fields(TruncatedFinalAnswerEvent)] == [
            "step",
            "output",
            "usage",
        ]


def _echo_registry():
    from fairlib.core.interfaces.tools import (
        AbstractTool,
        SideEffect,
        StringInput,
        TextResult,
        ToolOutput,
    )

    class _EchoTool(AbstractTool):
        name = "echo"
        description = "echoes input"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input: StringInput) -> ToolOutput:
            return TextResult(result=f"echoed:{tool_input.input}")

    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return registry


def _one_call_then_done(call_id=None):
    return [
        ToolCallBatch(
            thought=Thought(text="think"),
            actions=(Action(tool_name="echo", tool_input="x", call_id=call_id),),
        ),
        FinalAnswer(text="done"),
    ]


class TestCorrectionsAreMarkedUserTurns:
    @pytest.mark.asyncio
    async def test_a_parse_failure_correction_is_a_marked_user_turn(self):
        from fairlib.core.errors import PlannerParseError

        class _FailsOnce(_FakePlanner):
            async def aplan(self, history, user_input=None, **kwargs):
                if not self.format_calls and not getattr(self, "failed", False):
                    self.failed = True
                    raise PlannerParseError("no Action block", raw_output="garbage")
                return self._steps.pop(0)

        agent = SimpleAgent(
            llm=_DummyLLM(),
            planner=_FailsOnce([FinalAnswer(text="done")]),
            tool_executor=ToolExecutor(ToolRegistry()),
            memory=WorkingMemory(),
        )
        assert await agent.arun("What is 2 + 3?") == "done"
        history = await agent.memory.aget_history()
        assert [m.role for m in history] == ["user", "user", "assistant"]
        request, correction, _ = history
        assert request.content == "What is 2 + 3?"
        assert dict(correction.metadata) == {CORRECTION_MARKER_KEY: True}
        assert "could not be used" in correction.content

    def test_a_correction_is_never_the_turn_request(self):
        from fairlib.core.interfaces.memory import AbstractMemory

        history = [
            Message(role="user", content="What is 2 + 3?"),
            Message(
                role="user",
                content="Your previous response could not be used.",
                metadata={CORRECTION_MARKER_KEY: True},
            ),
        ]
        assert AbstractMemory.current_request_index(history) == 0


class TestFrameworkMarkersOnUserInput:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "key",
        [
            "fairlib.observation",
            "fairlib.correction",
            "fairlib.summary",
            "fairlib.re_grounded",
        ],
    )
    async def test_a_user_message_carrying_a_marker_is_refused(self, key):
        from fairlib.core.errors import InvalidAgentInputError

        agent = SimpleAgent(
            llm=_DummyLLM(),
            planner=_FakePlanner([FinalAnswer(text="done")]),
            tool_executor=ToolExecutor(ToolRegistry()),
            memory=WorkingMemory(),
        )
        with pytest.raises(InvalidAgentInputError, match=key):
            await agent.arun(Message(role="user", content="hi", metadata={key: True}))
        assert await agent.memory.aget_history() == []


class _ObservationShapePlanner(_FakePlanner):
    def __init__(self, steps, shape):
        super().__init__(steps)
        self._shape = shape

    def format_observation_for_memory(self, tool_name, observation, call_id=None):
        return self._shape(observation, call_id)


class _ToolResultsLLM(_DummyLLM):
    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=True,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )


class TestTheObservationIsCheckedAtCommit:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("shape", "llm_class", "match"),
        [
            (
                lambda text, call_id: Message(
                    role="system",
                    content=text,
                    metadata={OBSERVATION_MARKER_KEY: True},
                ),
                _DummyLLM,
                "role 'system'",
            ),
            (
                lambda text, call_id: Message(role="user", content=text),
                _DummyLLM,
                "without OBSERVATION_MARKER_KEY",
            ),
            (
                lambda text, call_id: Message(
                    role="tool",
                    content=text,
                    tool_call_id="c1",
                    metadata={OBSERVATION_MARKER_KEY: True},
                ),
                _DummyLLM,
                "does not declare tool_results",
            ),
            (
                lambda text, call_id: Message(
                    role="tool",
                    content=text,
                    tool_call_id="c1",
                    metadata={OBSERVATION_MARKER_KEY: True},
                ),
                _ToolResultsLLM,
                "breaks the tool-turn rule",
            ),
        ],
        ids=["role-system", "unmarked", "tool-on-false-model", "tool-unpaired"],
    )
    async def test_a_wrong_observation_is_refused_naming_the_planner(
        self, shape, llm_class, match
    ):
        from fairlib.core.errors import ConfigurationError

        agent = SimpleAgent(
            llm=llm_class(),
            planner=_ObservationShapePlanner(_one_call_then_done("c1"), shape),
            tool_executor=ToolExecutor(_echo_registry()),
            memory=WorkingMemory(),
        )
        with pytest.raises(ConfigurationError, match=match) as caught:
            await agent.arun("hi")
        assert "_ObservationShapePlanner" in str(caught.value)
        history = await agent.memory.aget_history()
        assert not any(m.metadata.get(OBSERVATION_MARKER_KEY) for m in history)

    @pytest.mark.asyncio
    async def test_a_paired_tool_observation_is_accepted_on_a_declaring_model(self):
        class _NativePlanner(_ObservationShapePlanner):
            def format_turn_for_memory(self, step):
                if isinstance(step, FinalAnswer):
                    return super().format_turn_for_memory(step)
                return Message(
                    role="assistant",
                    content=step.thought.text,
                    tool_calls=[
                        {
                            "id": action.call_id,
                            "type": "function",
                            "function": {
                                "name": action.tool_name,
                                "arguments": {"input": action.tool_input},
                            },
                        }
                        for action in step.actions
                    ],
                )

        agent = SimpleAgent(
            llm=_ToolResultsLLM(),
            planner=_NativePlanner(
                _one_call_then_done("c1"),
                lambda text, call_id: Message(
                    role="tool",
                    content=text,
                    tool_call_id=call_id,
                    metadata={OBSERVATION_MARKER_KEY: True},
                ),
            ),
            tool_executor=ToolExecutor(_echo_registry()),
            memory=WorkingMemory(),
        )
        assert await agent.arun("hi") == "done"
        history = await agent.memory.aget_history()
        assert [m.role for m in history] == ["user", "assistant", "tool", "assistant"]


def test_a_tool_observation_check_names_a_model_whose_type_name_raises():
    from types import SimpleNamespace

    from fairlib.core.errors import ConfigurationError

    class _NamelessMeta(type):
        @property
        def __name__(cls):
            raise RuntimeError("hostile name")

    class _NamelessModel(metaclass=_NamelessMeta):
        def get_model_capabilities(self):
            return _DummyLLM().get_model_capabilities()

    fake = SimpleNamespace(planner=object(), llm=_NamelessModel())
    observation = Message(
        role="tool",
        content="x",
        tool_call_id="c1",
        metadata={OBSERVATION_MARKER_KEY: True},
    )
    step = Message(role="assistant", content="")
    with pytest.raises(ConfigurationError, match="does not declare tool_results"):
        SimpleAgent._checked_observation(fake, step, observation)
