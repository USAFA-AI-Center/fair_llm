# tests/modules/agent/test_simple_agent_abstract.py
"""SimpleAgent must work with ANY AbstractPlanner subclass.

These tests enforce the abstract-design invariant on SimpleAgent: no
concrete planner classes are imported by simple_agent.py, no
isinstance(self.planner, X) branches exist, and a planner that is not
a ReAct planner at all drives the agent correctly with its own memory
format.
"""

import inspect
from typing import List, Union

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Provenance,
    TextBlock,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    current_request_index,
    observation_text,
)
from fairlib.core.session_records import Commit
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelNeeds, ToolCallContext
from fairlib.modules.agent.simple_agent import SimpleAgent
from tests.fake_adapter import FakeAdapter, Reply, fake_capabilities


class _FakePlanner(AbstractPlanner):
    """Returns a caller-provided sequence of plan steps and records what the
    agent hands back to render_step."""

    model_needs = ModelNeeds()

    def __init__(self, steps: List[Union[ToolCallBatch, FinalAnswer]]):
        self._steps = list(steps)
        self.format_calls = []

    async def aplan(self, messages, request, *, step, generation_options):
        return self._steps.pop(0)

    def render_step(self, step) -> Message:
        self.format_calls.append(step)
        if isinstance(step, FinalAnswer):
            return Message.assistant(f"[fake-final]{step.text}")
        thought, action = step.thought, step.actions[0]
        return Message.assistant(
            f"[fake-step]{thought.text}|{action.tool_name}|{action.tool_input}"
        )

    def render_observation(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


class TestSimpleAgentHasNoConcreteCoupling:
    def test_source_has_no_concrete_planner_imports(self):
        from fairlib.modules.agent import simple_agent

        src = inspect.getsource(simple_agent)
        assert "fairlib.modules.planning" not in src

    def test_source_has_no_isinstance_on_planner(self):
        from fairlib.modules.agent import simple_agent

        src = inspect.getsource(simple_agent)
        assert "isinstance(self.planner" not in src

    def test_source_has_no_inline_step_rendering(self):
        """The planner owns the JSON/KV rendering of a step. Accessing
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


def _stored_steps(agent: SimpleAgent) -> list:
    """The steps agent's log holds, in order."""
    return [
        record.content
        for record in agent.session_log.records
        if isinstance(record, Commit) and record.kind == "step"
    ]


class TestSimpleAgentWorksWithArbitraryAbstractPlanner:
    def test_planner_defaults_to_no_tool_registry(self):
        assert _FakePlanner([]).tool_registry is None

    def test_planner_defaults_to_no_llm(self):
        assert _FakePlanner([]).llm is None

    @pytest.mark.asyncio
    async def test_final_answer_is_serialized_via_planner(self):
        planner = _FakePlanner([FinalAnswer(text="hello")])
        agent = SimpleAgent(
            llm=ChatModel(ScriptedAdapter([])),
            planner=planner,
            tool_executor=ToolExecutor(ToolRegistry()),
        )
        result = await agent.arun("hi")
        assert result == "hello"
        # The log stores the FinalAnswer and the view renders it in the
        # planner's own format.
        assert _stored_steps(agent) == [FinalAnswer(text="hello")]
        history = list(agent.transcript.messages)
        assistant_msgs = [m for m in history if m.role == "assistant"]
        assert assistant_msgs[0].text == "[fake-final]hello"

    @pytest.mark.asyncio
    async def test_tool_step_is_serialized_via_planner(self):
        # First step: call a tool. Second step: final answer.
        registry = ToolRegistry()

        from fairlib.core.interfaces.tools import AbstractTool
        from fairlib.core.types import SideEffect, StringInput, TextResult, ToolOutput

        class _EchoTool(AbstractTool):
            name = "echo"
            description = "echoes input"
            input_schema = StringInput
            output_schema = TextResult
            side_effect = SideEffect.READ_ONLY

            async def acall(
                self, tool_input: StringInput, context: ToolCallContext
            ) -> ToolOutput:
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
            llm=ChatModel(ScriptedAdapter([])),
            planner=planner,
            tool_executor=ToolExecutor(registry),
        )
        result = await agent.arun("hi")
        assert result == "done"
        (batch, answer) = _stored_steps(agent)
        assert isinstance(batch, ToolCallBatch) and batch.thought.text == "think"
        assert answer == FinalAnswer(text="done")
        # The view: the user turn, the step as the planner renders it, the
        # observation, and the answer as the planner renders it.
        history = list(agent.transcript.messages)
        assistant_msgs = [m for m in history if m.role == "assistant"]
        assert assistant_msgs[0].text == "[fake-step]think|echo|payload"
        assert assistant_msgs[1].text == "[fake-final]done"


class _RecordingTool:
    """Builds a registered write_file-shaped tool that records each input it runs."""

    @staticmethod
    def build():
        from pydantic import BaseModel

        from fairlib.core.interfaces.tools import AbstractTool
        from fairlib.core.types import SideEffect, TextResult

        class _In(BaseModel):
            content: str

        class _Tool(AbstractTool):
            name = "write_file"
            description = "Writes a file."
            input_schema = _In
            output_schema = TextResult
            side_effect = SideEffect.MUTATING

            def __init__(self) -> None:
                self.received: List[_In] = []

            async def acall(
                self, tool_input: _In, context: ToolCallContext
            ) -> TextResult:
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
            llm=ChatModel(ScriptedAdapter([])),
            planner=_FakePlanner(steps),
            tool_executor=ToolExecutor(registry),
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
        history = list(agent.transcript.messages)
        corrections = [m for m in history if m.provenance is Provenance.CORRECTION]
        assert [m.role for m in corrections] == ["user"]
        assert "cut off by the output budget" in corrections[0].text
        # The truncation correction is a stamped user turn, never the turn's
        # request: the request stays the conversation's own message.

        index = current_request_index(history[: history.index(corrections[0]) + 1])
        assert index is not None
        assert history[index].text == "Write a.py."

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
            llm=ChatModel(ScriptedAdapter([])),
            planner=_FakePlanner(steps),
            tool_executor=ToolExecutor(ToolRegistry()),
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
        history = list(agent.transcript.messages)
        assert [m.text for m in history if m.role == "assistant"] == [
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

    @staticmethod
    def _budgets(adapter):
        return [request.options.get("max_tokens") for request in adapter.requests]

    @staticmethod
    def _reply(text, done_reason):
        from fairlib.core.message import Usage

        return Message.assistant(
            text,
            usage=Usage(prompt_tokens=5, completion_tokens=8, done_reason=done_reason),
        )

    def _rewrite_agent(self, llm, bus):
        from fairlib.core.message import DoneReason

        return SimpleAgent(
            llm=llm,
            planner=_FakePlanner([self._answer(DoneReason.STOP, text="draft")]),
            tool_executor=ToolExecutor(ToolRegistry()),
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
        agent = self._rewrite_agent(
            ChatModel(
                ScriptedAdapter([cut], capabilities=fake_capabilities(streaming=False))
            ),
            bus,
        )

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
        adapter = FakeAdapter(
            [
                self._reply("A rewri", DoneReason.LENGTH),
                self._reply("A rewrite.", DoneReason.STOP),
            ],
            capabilities=fake_capabilities(streaming=False),
        )
        llm = ChatModel(adapter)
        agent = self._rewrite_agent(llm, bus)

        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            answer = await agent.arun(
                "How many?",
                validator=self._second_wins,
                max_retries=1,
                generation_options={"max_tokens": 32},
            )

        assert answer == "A rewrite."
        assert self._budgets(adapter) == [32, 96]
        assert seen["truncated"] == []

    @pytest.mark.asyncio
    async def test_policy_on_a_rewrite_cut_on_every_call_raises_with_its_usage(self):
        from fairlib.core.config import settings_overlay
        from fairlib.core.errors import PlannerParseError
        from fairlib.core.message import DoneReason

        bus, seen = self._bus()
        cut = self._reply("A rewri", DoneReason.LENGTH)
        agent = self._rewrite_agent(
            ChatModel(
                ScriptedAdapter(
                    [cut] * 5, capabilities=fake_capabilities(streaming=False)
                )
            ),
            bus,
        )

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
        adapter = FakeAdapter(
            [
                self._reply("A rewri", DoneReason.LENGTH),
                self._reply("A rewrite.", DoneReason.STOP),
            ],
            capabilities=fake_capabilities(streaming=False),
        )
        llm = ChatModel(adapter)
        agent = self._rewrite_agent(llm, bus)

        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            answer = await agent.arun(
                "How many?", validator=self._second_wins, max_retries=1
            )

        assert answer == "A rewrite."
        assert self._budgets(adapter) == [None, None]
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
        replies: List[Reply] = [cut] * 5
        adapter = FakeAdapter(replies, capabilities=fake_capabilities(streaming=False))
        llm = ChatModel(adapter)
        agent = self._rewrite_agent(llm, bus)

        with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
            with pytest.raises(PlannerParseError, match="rewrite was cut off"):
                await agent.arun(
                    "How many?",
                    validator=self._second_wins,
                    max_retries=1,
                    generation_options={"max_tokens": 32},
                )

        assert self._budgets(adapter) == [32, 96]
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

        streamed = ScriptedAdapter(
            [
                Message.assistant(
                    reply("The answer is fo"),
                    usage=Usage(
                        prompt_tokens=1,
                        completion_tokens=8,
                        done_reason=DoneReason.LENGTH,
                    ),
                ),
                Message.assistant(
                    reply("The answer is forty"),
                    usage=Usage(
                        prompt_tokens=1,
                        completion_tokens=8,
                        done_reason=DoneReason.STOP,
                    ),
                ),
            ],
            capabilities=fake_capabilities(),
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
        llm = ChatModel(streamed)
        registry = ToolRegistry()
        agent = SimpleAgent(
            llm=llm,
            planner=ReActPlanner(
                llm, registry, stream=True, constrained_decoding=False
            ),
            tool_executor=ToolExecutor(registry),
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
    from fairlib.core.interfaces.tools import AbstractTool
    from fairlib.core.types import SideEffect, StringInput, TextResult, ToolOutput

    class _EchoTool(AbstractTool):
        name = "echo"
        description = "echoes input"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result=f"echoed:{tool_input.input}")

    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return registry


def _one_call_then_done(provider_call_id=None):
    return [
        ToolCallBatch(
            thought=Thought(text="think"),
            actions=(
                Action(
                    tool_name="echo",
                    tool_input="x",
                    provider_call_id=provider_call_id,
                ),
            ),
        ),
        FinalAnswer(text="done"),
    ]


class TestCorrectionsAreStampedUserTurns:
    @pytest.mark.asyncio
    async def test_a_parse_failure_correction_is_a_stamped_user_turn(self):
        from fairlib.core.errors import PlannerParseError

        class _FailsOnce(_FakePlanner):
            async def aplan(self, messages, request, *, step, generation_options):
                if not self.format_calls and not getattr(self, "failed", False):
                    self.failed = True
                    raise PlannerParseError("no Action block", raw_output="garbage")
                return self._steps.pop(0)

        agent = SimpleAgent(
            llm=ChatModel(ScriptedAdapter([])),
            planner=_FailsOnce([FinalAnswer(text="done")]),
            tool_executor=ToolExecutor(ToolRegistry()),
        )
        assert await agent.arun("What is 2 + 3?") == "done"
        history = list(agent.transcript.messages)
        assert [m.role for m in history] == ["user", "user", "assistant"]
        request, correction, _ = history
        assert request.text == "What is 2 + 3?"
        assert correction.provenance is Provenance.CORRECTION
        assert correction.text == (
            "Your previous response could not be used:\nno Action block"
        )

    def test_a_correction_is_never_the_turn_request(self):

        history = [
            Message.user("What is 2 + 3?"),
            Message.user(
                "Your previous response could not be used:\nReply with the JSON object.",
                provenance=Provenance.CORRECTION,
            ),
        ]
        assert current_request_index(history) == 0


class _ObservationShapePlanner(_FakePlanner):
    def __init__(self, steps, shape):
        super().__init__(steps)
        self._shape = shape

    def render_observation(self, tool_name, observation, call_id=None):
        return self._shape(observation, call_id)


class TestTheObservationIsCheckedAtCommit:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("shape", "tool_results", "match"),
        [
            (
                lambda text, call_id: Message.system(text),
                False,
                "role 'system'",
            ),
            (
                lambda text, call_id: Message.tool_result("c1", text),
                False,
                "does not declare tool_results",
            ),
            (
                lambda text, call_id: Message.tool_result("c1", text),
                True,
                "breaks the tool-turn rule",
            ),
        ],
        ids=["role-system", "tool-on-false-model", "tool-unpaired"],
    )
    async def test_a_wrong_observation_is_refused_naming_the_planner(
        self, shape, tool_results, match
    ):
        from fairlib.core.errors import ConfigurationError

        agent = SimpleAgent(
            llm=ChatModel(
                ScriptedAdapter(
                    [], capabilities=fake_capabilities(tool_results=tool_results)
                )
            ),
            planner=_ObservationShapePlanner(_one_call_then_done("c1"), shape),
            tool_executor=ToolExecutor(_echo_registry()),
        )
        with pytest.raises(ConfigurationError, match=match) as caught:
            await agent.arun("hi")
        assert "_ObservationShapePlanner" in str(caught.value)
        history = list(agent.transcript.messages)
        assert not any(m.provenance is Provenance.OBSERVATION for m in history)

    @pytest.mark.asyncio
    async def test_a_paired_tool_observation_is_accepted_on_a_declaring_model(self):
        class _NativePlanner(_ObservationShapePlanner):
            def render_step(self, step):
                if isinstance(step, FinalAnswer):
                    return super().render_step(step)
                return Message(
                    role="assistant",
                    content=(
                        TextBlock(step.thought.text),
                        *(
                            ToolCallBlock(
                                action.provider_call_id,
                                action.tool_name,
                                {"input": action.tool_input},
                            )
                            for action in step.actions
                        ),
                    ),
                )

        agent = SimpleAgent(
            llm=ChatModel(
                ScriptedAdapter([], capabilities=fake_capabilities(tool_results=True))
            ),
            planner=_NativePlanner(
                _one_call_then_done("c1"),
                lambda text, call_id: Message.tool_result(call_id, text),
            ),
            tool_executor=ToolExecutor(_echo_registry()),
        )
        assert await agent.arun("hi") == "done"
        history = list(agent.transcript.messages)
        assert [m.role for m in history] == ["user", "assistant", "tool", "assistant"]


def test_a_role_tool_observation_names_a_model_that_does_not_declare_them():
    from types import SimpleNamespace

    from fairlib.core.errors import ConfigurationError

    fake = SimpleNamespace(
        planner=object(),
        llm=ChatModel(FakeAdapter(capabilities=fake_capabilities(tool_results=False))),
    )
    observation = Message.tool_result("c1", "x")
    step = Message.assistant("")
    with pytest.raises(ConfigurationError, match="does not declare tool_results"):
        SimpleAgent._checked_observation(fake, step, observation)  # pyright: ignore[reportArgumentType]


def test_a_role_tool_observation_names_a_model_that_has_not_yet_stated():
    """The refusal says the model has not stated, not that it declared it does not."""
    from types import SimpleNamespace

    from fairlib.core.errors import ConfigurationError

    fake = SimpleNamespace(
        planner=object(),
        llm=ChatModel(FakeAdapter(capabilities=fake_capabilities(tool_results=None))),
    )
    observation = Message.tool_result("c1", "x")
    with pytest.raises(ConfigurationError, match="has not yet stated") as caught:
        SimpleAgent._checked_observation(fake, Message.assistant(""), observation)  # pyright: ignore[reportArgumentType]
    assert "does not declare" not in str(caught.value)


class _CountingPlanner(_FakePlanner):
    """A fake planner that states a per-turn count and records the bus bound into it."""

    def __init__(self, steps=(), *, count=None, llm=None, registry=None):
        super().__init__(list(steps))
        self._count = count
        self._llm = llm
        self._registry = registry
        self.bound_bus = None

    @property
    def max_actions_per_turn(self):
        return self._count

    @property
    def llm(self):
        return self._llm

    @property
    def tool_registry(self):
        return self._registry

    def bind_event_bus(self, events):
        self.bound_bus = events


def _echo_batch(size):
    return ToolCallBatch(
        thought=Thought(text="call"),
        actions=tuple(
            Action(tool_name="echo", tool_input={"input": f"call {index}"})
            for index in range(size)
        ),
        raw_text=f"a reply of {size} calls",
    )


def _counted_agent(planner, registry=None, bus=None, llm=None):
    return SimpleAgent(
        llm=llm if llm is not None else ChatModel(ScriptedAdapter([])),
        planner=planner,
        tool_executor=ToolExecutor(
            registry if registry is not None else ToolRegistry()
        ),
        events=bus,
    )


def _ceiling_limit(value):
    from fairlib.core.config import settings_overlay

    return settings_overlay({"limits.agent.max_actions_per_turn_ceiling": value})


async def _observations(agent):
    history = list(agent.transcript.messages)
    return [m for m in history if m.provenance is Provenance.OBSERVATION]


class _StepShapePlanner(_FakePlanner):
    """Renders the kind of step named by kind as shape gives it."""

    def __init__(self, steps, kind, shape):
        super().__init__(steps)
        self._kind = kind
        self._shape = shape

    def render_step(self, step):
        if isinstance(step, self._kind):
            return self._shape(step)
        return super().render_step(step)


def _refuses(step):
    raise ConfigurationError("this planner cannot render it")


class TestTheStepIsRenderedBeforeItIsStored:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", [ToolCallBatch, FinalAnswer])
    @pytest.mark.parametrize(
        ("shape", "match"),
        [
            (
                lambda step: "a str",
                "render_step returned str; it must return a Message",
            ),
            (_refuses, "this planner cannot render it"),
        ],
    )
    async def test_a_step_the_planner_cannot_render_is_never_stored(
        self, kind, shape, match
    ):
        agent = SimpleAgent(
            llm=ChatModel(ScriptedAdapter([])),
            planner=_StepShapePlanner(_one_call_then_done("c1"), kind, shape),
            tool_executor=ToolExecutor(_echo_registry()),
        )
        with pytest.raises(ConfigurationError, match=match):
            await agent.arun("hi")
        stored = [type(step) for step in _stored_steps(agent)]
        assert kind not in stored
        # The view still renders, so the next run is not refused by the log.
        agent.planner = _FakePlanner([FinalAnswer(text="again")])
        assert await agent.arun("again") == "again"


class TestThePerTurnCeilingIsThePlannersCount:
    def test_a_planner_states_no_count_by_default(self):
        assert _FakePlanner([]).max_actions_per_turn is None

    def test_simple_agent_takes_no_max_actions_per_turn_argument(self):
        assert "max_actions_per_turn" not in inspect.signature(SimpleAgent).parameters

    def test_a_planner_that_states_four_gives_a_ceiling_of_four(self):
        agent = _counted_agent(_CountingPlanner(count=4))
        assert agent.max_actions_per_turn == 4

    @pytest.mark.asyncio
    async def test_a_planner_that_states_none_is_unbounded_under_the_shipped_limit(
        self,
    ):
        from fairlib.core.events import ToolCallPostEvent

        registry = _echo_registry()
        planner = _CountingPlanner(
            [_echo_batch(20), FinalAnswer(text="done")], registry=registry
        )
        agent = _counted_agent(planner, registry)
        calls = []
        agent.events.subscribe(ToolCallPostEvent, calls.append)
        assert agent.max_actions_per_turn is None
        assert await agent.arun("hi") == "done"
        assert [call.succeeded for call in calls] == [True] * 20

    @pytest.mark.asyncio
    async def test_a_planner_that_states_none_takes_a_set_limit_as_its_ceiling(self):
        from fairlib.core.event_bus import AgentEventBus
        from fairlib.core.events import PlannerParseErrorEvent

        bus = AgentEventBus()
        errors = []
        bus.subscribe(PlannerParseErrorEvent, errors.append)
        registry = _echo_registry()
        planner = _CountingPlanner(
            [_echo_batch(4), FinalAnswer(text="done")], registry=registry
        )
        with _ceiling_limit(3):
            agent = _counted_agent(planner, registry, bus)
        assert agent.max_actions_per_turn == 3
        assert await agent.arun("hi") == "done"
        assert await _observations(agent) == []
        assert [e.raw_output for e in errors] == ["a reply of 4 calls"]

    def test_a_stated_count_above_a_set_limit_is_refused_naming_both(self):
        from fairlib.core.errors import ConfigurationError

        with _ceiling_limit(3):
            with pytest.raises(ConfigurationError) as caught:
                _counted_agent(_CountingPlanner(count=5))
        message = str(caught.value)
        assert "max_actions_per_turn=5" in message
        assert "max_actions_per_turn_ceiling=3" in message

    def test_a_stated_count_equal_to_a_set_limit_is_accepted(self):
        with _ceiling_limit(3):
            agent = _counted_agent(_CountingPlanner(count=3))
        assert agent.max_actions_per_turn == 3

    @pytest.mark.parametrize("count", [0, True, 2.0, "2"], ids=repr)
    def test_a_planner_count_that_is_not_an_int_of_at_least_1_is_refused(self, count):
        from fairlib.core.errors import ConfigurationError

        planner = _CountingPlanner(count=count)
        with pytest.raises(ConfigurationError, match="max_actions_per_turn"):
            _counted_agent(planner)
        assert planner.bound_bus is None


def _refused_assignment(case):
    """The planner each refused-assignment case assigns, under the limit it runs with."""
    if case == "a different llm":
        return _CountingPlanner(llm=ChatModel(ScriptedAdapter([]))), None
    if case == "a foreign registry":
        return _CountingPlanner(registry=ToolRegistry()), None
    if case == "a bad count":
        return _CountingPlanner(count=0), None
    return _CountingPlanner(count=5), 3


class TestAssigningAPlannerRunsTheConstructionChecks:
    @pytest.mark.parametrize(
        "case",
        ["a different llm", "a foreign registry", "a bad count", "above the limit"],
    )
    def test_a_refused_planner_leaves_the_current_one_in_place(self, case):
        from contextlib import nullcontext

        from fairlib.core.errors import ConfigurationError

        llm = ChatModel(ScriptedAdapter([]))
        registry = ToolRegistry()
        refused, limit = _refused_assignment(case)
        current = _CountingPlanner(count=2, llm=llm, registry=registry)
        with _ceiling_limit(limit) if limit is not None else nullcontext():
            agent = _counted_agent(current, registry, llm=llm)
            with pytest.raises(ConfigurationError):
                agent.planner = refused
        assert agent.planner is current
        assert agent.max_actions_per_turn == 2
        assert refused.bound_bus is None
        assert current.bound_bus is agent.events

    @pytest.mark.asyncio
    async def test_an_accepted_planner_is_bound_to_the_agents_bus_and_sets_the_ceiling(
        self,
    ):
        from fairlib.core.events import PlannerParseErrorEvent

        registry = _echo_registry()
        agent = _counted_agent(_CountingPlanner(registry=registry), registry)
        errors = []
        agent.events.subscribe(PlannerParseErrorEvent, errors.append)
        swapped = _CountingPlanner(
            [_echo_batch(3), FinalAnswer(text="done")], count=2, registry=registry
        )

        agent.planner = swapped

        assert agent.planner is swapped
        assert swapped.bound_bus is agent.events
        assert agent.max_actions_per_turn == 2
        assert await agent.arun("hi") == "done"
        assert await _observations(agent) == []
        assert [e.raw_output for e in errors] == ["a reply of 3 calls"]


class _RaisingPlanner(_CountingPlanner):
    """A planner one of whose members, read by the agent's checks, raises."""

    def __init__(self, member, error, **kwargs):
        super().__init__(**kwargs)
        self._raising = member
        self._error = error

    def _read(self, member, value):
        if member == self._raising:
            raise self._error
        return value

    @property
    def max_actions_per_turn(self):
        return self._read("max_actions_per_turn", self._count)

    @property
    def llm(self):
        return self._read("llm", self._llm)

    @property
    def tool_registry(self):
        return self._read("tool_registry", self._registry)


_READ_MEMBERS = ["max_actions_per_turn", "llm", "tool_registry"]


class TestAPlannerMemberThatRaisesIsAConfigurationError:
    @pytest.mark.parametrize("member", _READ_MEMBERS)
    @pytest.mark.parametrize("when", ["construction", "assignment"])
    def test_a_foreign_exception_is_refused_naming_the_planner_chained(
        self, member, when
    ):
        from fairlib.core.errors import ConfigurationError

        registry = ToolRegistry()
        error = RuntimeError("boom")
        planner = _RaisingPlanner(member, error, registry=registry)
        with pytest.raises(ConfigurationError) as caught:
            if when == "construction":
                _counted_agent(planner, registry)
            else:
                agent = _counted_agent(_CountingPlanner(registry=registry), registry)
                agent.planner = planner
        assert type(caught.value) is ConfigurationError
        assert str(caught.value) == (
            f"SimpleAgent could not read _RaisingPlanner.{member}: RuntimeError: boom"
        )
        assert caught.value.__cause__ is error
        assert planner.bound_bus is None

    @pytest.mark.parametrize("member", _READ_MEMBERS)
    def test_a_fairlib_error_passes_through_unchanged(self, member):
        from fairlib.core.errors import PlannerParseError

        registry = ToolRegistry()
        error = PlannerParseError("planner says no")
        with pytest.raises(PlannerParseError) as caught:
            _counted_agent(_RaisingPlanner(member, error, registry=registry), registry)
        assert caught.value is error


@pytest.mark.asyncio
async def test_a_react_planner_assigned_later_emits_on_the_agents_bus():
    import json

    from fairlib.core.events import ConstrainedDecodingDeclinedEvent
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import schema_reply_model

    answer = json.dumps(
        {
            "thought": "t",
            "action": {"tool_name": "final_answer", "tool_input": {"text": "done"}},
        }
    )
    llm = schema_reply_model(answer, refusal="the schema is not carried")
    registry = ToolRegistry()
    agent = _counted_agent(
        _CountingPlanner(llm=llm, registry=registry), registry, llm=llm
    )
    declined = []
    agent.events.subscribe(ConstrainedDecodingDeclinedEvent, declined.append)

    agent.planner = ReActPlanner(llm, registry, stream=False, constrained_decoding=True)

    assert await agent.arun("hi") == "done"
    assert [event.reason for event in declined] == ["the schema is not carried"]


class TestARefusedConstructionBindsNoPlanner:
    @pytest.mark.parametrize("check", ["the executor's bus", "the budget"])
    def test_the_planner_is_not_bound_when_a_later_check_refuses(self, check):
        from fairlib.core.errors import ConfigurationError
        from fairlib.core.event_bus import AgentEventBus

        registry = ToolRegistry()
        planner = _CountingPlanner(registry=registry)
        if check == "the executor's bus":
            executor = ToolExecutor(registry, events=AgentEventBus())
            extra = {}
        else:
            executor = ToolExecutor(registry)
            extra = {"budget": "not a budget"}
        with pytest.raises(ConfigurationError):
            SimpleAgent(
                llm=ChatModel(ScriptedAdapter([])),
                planner=planner,
                tool_executor=executor,
                **extra,  # pyright: ignore[reportArgumentType]
            )
        assert planner.bound_bus is None


class TestTheOversizedTurnRefusal:
    def test_the_refusal_tells_the_model_the_count_and_carries_the_reply(self):
        from fairlib.core.errors import PlannerParseError
        from fairlib.modules.agent.turn_normalize import normalize_step

        with pytest.raises(PlannerParseError) as caught:
            normalize_step(_echo_batch(3), max_actions_per_turn=2)
        assert str(caught.value) == (
            "This turn holds 3 tool calls; a turn may hold at most 2. "
            "Issue at most 2 calls in one turn."
        )
        assert caught.value.raw_output == "a reply of 3 calls"

    def test_a_batch_with_no_reply_text_refuses_with_no_raw_output(self):
        from fairlib.core.errors import PlannerParseError
        from fairlib.modules.agent.turn_normalize import normalize_step

        batch = ToolCallBatch(
            thought=Thought(text="t"),
            actions=(Action("echo", "x"), Action("echo", "y")),
        )
        with pytest.raises(PlannerParseError) as caught:
            normalize_step(batch, max_actions_per_turn=1)
        assert caught.value.raw_output is None

    def test_no_count_bounds_nothing(self):
        from fairlib.modules.agent.turn_normalize import normalize_step

        batch, call_ids, refusals = normalize_step(
            _echo_batch(30), max_actions_per_turn=None
        )
        assert batch.thought.text == "call"
        assert len(batch.actions) == len(call_ids) == 30
        assert refusals == {}


class _BadRepr:
    def __repr__(self) -> str:
        raise RuntimeError("repr failed")


class _Uncopyable:
    def __deepcopy__(self, memo):
        raise RuntimeError("cannot copy")


class TestCallIdsAreMintedAtNormalization:
    def test_every_action_gets_a_fresh_uuid_and_keeps_its_provider_id(self):
        import re

        from fairlib.modules.agent.turn_normalize import normalize_step

        batch = ToolCallBatch(
            thought=Thought(text="t"),
            actions=(
                Action("echo", "x", provider_call_id="call_0"),
                Action("echo", "y", provider_call_id="call_0"),
                Action("echo", "z"),
            ),
        )
        minted, call_ids, _ = normalize_step(batch, max_actions_per_turn=None)
        actions = minted.actions
        assert [action.call_id for action in actions] == list(call_ids)
        assert all(re.fullmatch("[0-9a-f]{32}", call_id) for call_id in call_ids)
        assert len(set(call_ids)) == 3
        assert [a.provider_call_id for a in actions] == ["call_0", "call_0", None]
        assert [a.tool_input for a in actions] == ["x", "y", "z"]

    def test_a_call_id_the_planner_set_is_replaced(self):
        from fairlib.modules.agent.turn_normalize import normalize_step

        batch = ToolCallBatch(
            thought=Thought(text="t"), actions=(Action("echo", "x", call_id="mine"),)
        )
        minted, _, _ = normalize_step(batch, max_actions_per_turn=None)
        actions = minted.actions
        assert actions[0].call_id != "mine"
        assert actions[0].provider_call_id is None

    def test_a_second_normalization_mints_new_ids(self):
        from fairlib.modules.agent.turn_normalize import normalize_step

        _, first, _ = normalize_step(_echo_batch(2), max_actions_per_turn=None)
        _, second, _ = normalize_step(_echo_batch(2), max_actions_per_turn=None)
        assert not set(first) & set(second)

    @pytest.mark.parametrize(
        "tool_input",
        [
            object(),
            {"when": object()},
            _BadRepr(),
            _Uncopyable(),
            {1j: "x"},
            {"x": float("nan")},
        ],
        ids=["object", "nested", "bad repr", "uncopyable", "complex key", "nan"],
    )
    def test_an_input_that_is_not_json_is_refused_typed_for_that_call(self, tool_input):
        from fairlib.core.errors import ToolInputValidationError
        from fairlib.modules.agent.turn_normalize import normalize_step

        batch = ToolCallBatch(
            thought=Thought(text="t"),
            actions=(Action("echo", "ok"), Action("calc", tool_input)),
        )
        minted, _, refusals = normalize_step(batch, max_actions_per_turn=None)
        assert len(minted.actions) == 2
        assert list(refusals) == [1]
        refusal = refusals[1]
        assert type(refusal) is ToolInputValidationError
        assert refusal.tool_name == "calc"
        assert "not JSON" in refusal.failure_text()

    def test_json_inputs_of_every_shape_are_taken(self):
        from fairlib.modules.agent.turn_normalize import normalize_step

        inputs = ["text", {"a": [1, 2.5, None, True]}, [1, "x"], 3, None]
        batch = ToolCallBatch(
            thought=Thought(text="t"),
            actions=tuple(Action("echo", given) for given in inputs),
        )
        minted, _, refusals = normalize_step(batch, max_actions_per_turn=None)
        assert refusals == {}
        assert [a.tool_input for a in minted.actions] == inputs


class _ToolCallBlockPlanner(_FakePlanner):
    """Stores each step as ToolCallBlocks, as a native planner does."""

    def render_step(self, step) -> Message:
        self.format_calls.append(step)
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text)
        return Message(
            role="assistant",
            content=tuple(
                ToolCallBlock(a.provider_call_id, a.tool_name, a.tool_input)
                for a in step.actions
            ),
        )

    def render_observation(self, tool_name, observation, call_id=None):
        return Message.tool_result(call_id, observation)


class TestARefusedInputOnANativePlannerDoesNotAbortTheRun:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool_input, type_label",
        [({1, 2}, "set"), (_BadRepr(), "_BadRepr"), (float("nan"), "float")],
        ids=["set", "bad repr", "nan"],
    )
    async def test_the_stored_step_holds_a_stand_in_and_the_model_reads_the_refusal(
        self, tool_input, type_label
    ):
        planner = _ToolCallBlockPlanner(
            [
                ToolCallBatch(
                    thought=Thought(text="t"),
                    actions=(
                        Action("echo", {"input": "x"}, provider_call_id="p1"),
                        Action("echo", tool_input, provider_call_id="p2"),
                    ),
                ),
                FinalAnswer(text="done"),
            ]
        )
        agent = SimpleAgent(
            llm=ChatModel(
                ScriptedAdapter([], capabilities=fake_capabilities(tool_results=True))
            ),
            planner=planner,
            tool_executor=ToolExecutor(_echo_registry()),
        )
        assert await agent.arun("hi") == "done"
        history = list(agent.transcript.messages)
        roles = [m.role for m in history]
        assert roles == ["user", "assistant", "tool", "tool", "assistant"]
        blocks = [b for b in history[1].content if isinstance(b, ToolCallBlock)]
        assert len(blocks) == len(history[1].content)
        assert [dict(b.arguments) for b in blocks] == [
            {"input": "x"},
            {"refused_input": type_label},
        ]
        assert [b.id for b in blocks] == ["p1", "p2"]
        assert "not JSON" in history[3].text
        assert planner.format_calls[0].actions[0].tool_input == {"input": "x"}
