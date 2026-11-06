# <NOT_REVIEWED>
"""Every SimpleAgent holds a session log, and its loop commits through append."""

import asyncio
import re
from typing import List, Optional, Sequence, Union

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    FairlibError,
    MaxStepsExceeded,
    PlannerParseError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ActionVerificationEvent,
    LifecycleHookEvent,
    MemorySummarizedEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    Verdict,
)
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.lifecycle_hooks import (
    CallableLifecycleHooks,
    HookResult,
    PostToolHookContext,
    PreToolHookContext,
)
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    MediaBlock,
    Message,
    Provenance,
    TextBlock,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import (
    Commit,
    Compaction,
    Range,
    Reset,
    Rewound,
    Status,
)
from fairlib.core.sqlite_session_store import SqliteSessionStore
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
    VerificationContext,
    VerificationResult,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool, WorkerSubtaskInput
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.memory.summarization import SummarizingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.tool_context import call_context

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


class _ScriptPlanner(AbstractPlanner):
    """Plays its plans in order and renders each as one assistant turn."""

    model_needs = ModelNeeds()

    def __init__(self, plans: Sequence[_Plan]) -> None:
        self._plans = list(plans)
        self.read: List[List[str]] = []

    async def aplan(self, messages, request, *, step, generation_options) -> _Plan:
        self.read.append([message.text for message in messages])
        plan = self._plans.pop(0)
        if isinstance(plan, FairlibError):
            raise plan
        return plan

    def format_turn_for_memory(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text)
        return Message.assistant(step.thought.text)

    def format_observation_for_memory(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


def _call(text: str, provider_call_id=None) -> ToolCallBatch:
    return ToolCallBatch(
        Thought(text),
        (Action("echo", {"input": text}, provider_call_id=provider_call_id),),
    )


def _agent(plans: Sequence[_Plan], **options) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    memory = options.pop("memory", None) or WorkingMemory()
    return SimpleAgent(
        ChatModel(ScriptedAdapter([])),
        _ScriptPlanner(plans),
        memory,
        tool_executor=ToolExecutor(registry),
        **options,
    )


def _commits(log: SessionLog) -> List[Commit]:
    return [record for record in log.records if isinstance(record, Commit)]


class TestTheAgentHoldsALog:
    def test_an_agent_holds_its_memory_log_from_construction(self):
        memory = WorkingMemory()
        agent = _agent([], memory=memory)
        assert isinstance(agent.session_log, SessionLog)
        assert agent.session_log is memory.session_log

    @pytest.mark.asyncio
    async def test_the_agent_binds_its_bus_to_the_log_it_takes(self):
        agent = _agent([])
        heard: List[Commit] = []
        agent.events.subscribe(Commit, heard.append)
        await agent.session_log.append([Commit("user", Message.user("hi"))])
        assert [record.message.text for record in heard] == ["hi"]

    @pytest.mark.asyncio
    async def test_a_log_a_runner_sets_is_bound_and_read(self):
        agent = _agent([FinalAnswer("done")])
        first = agent.session_log
        log = SessionLog()
        agent.session_log = log
        heard: List[Commit] = []
        agent.events.subscribe(Commit, heard.append)
        assert await agent.arun("go") == "done"
        assert [record.kind for record in heard] == ["user", "step"]
        assert [message.text for message in agent.memory.get_history()] == [
            "go",
            "done",
        ]
        assert first.records == ()

    @pytest.mark.asyncio
    async def test_the_memory_views_a_log_a_runner_sets_at_once(self):
        agent = _agent([])
        log = SessionLog()
        await log.append(
            [
                Commit("user", Message.user("old")),
                Commit("step", Message.assistant("older")),
            ]
        )
        agent.session_log = log
        assert agent.session_log is log
        assert [m.text for m in agent.memory.get_history()] == ["old", "older"]
        agent.memory.clear()
        assert agent.transcript.messages == ()
        assert isinstance(log.records[-1], Reset)

    @pytest.mark.asyncio
    async def test_a_delegation_clears_the_log_the_workers_runner_set(self):
        worker = _agent([FinalAnswer("done")])
        log = SessionLog()
        await log.append([Commit("user", Message.user("old"))])
        worker.session_log = log
        tool = WorkerAgentTool(worker, name="echo_worker", description="Echoes.")
        result = await asyncio.wait_for(
            tool.acall(WorkerSubtaskInput(subtask="task"), call_context(tool)), 5
        )
        assert result.summary == "done"
        (read,) = worker.planner.read
        assert read == ["task"]
        assert [type(record).__name__ for record in log.records][:4] == [
            "Commit",
            "Reset",
            "Status",
            "Commit",
        ]

    def test_two_agents_sharing_a_memory_read_and_write_one_log(self):
        memory = WorkingMemory()
        first, second = _agent([], memory=memory), _agent([], memory=memory)
        log = SessionLog()
        first.session_log = log
        assert first.memory.session_log is first.session_log is log
        assert second.session_log is second.memory.session_log

    @pytest.mark.parametrize("value", [None, "log", WorkingMemory()])
    def test_a_log_that_is_not_a_session_log_is_refused_where_it_is_set(self, value):
        agent = _agent([])
        log = agent.session_log
        with pytest.raises(ConfigurationError, match="SessionLog"):
            agent.session_log = value
        assert agent.session_log is log
        assert agent.memory.session_log is log
        assert agent.transcript.messages == ()

    @pytest.mark.asyncio
    async def test_the_transcript_reads_the_view(self):
        agent = _agent([_call("look"), FinalAnswer("done")])
        await agent.arun("go")
        assert isinstance(agent.transcript, TranscriptView)
        assert list(agent.transcript.messages) == agent.memory.get_history()


class TestTheLoopCommitsRecords:
    @pytest.mark.asyncio
    async def test_a_turn_is_one_append_of_its_records(self):
        agent = _agent([_call("look"), FinalAnswer("done")])
        await agent.arun("go")
        commits = _commits(agent.session_log)
        assert [commit.kind for commit in commits] == [
            "user",
            "step",
            "observation",
            "step",
        ]
        # The user turn ends the run's first append, and the final answer
        # shares its append with Status completed.
        assert [commit.boundary for commit in commits] == [True, False, True, False]
        step, observation = commits[1], commits[2]
        assert len(step.call_ids) == 1 and step.call_ids[0]
        assert observation.call_ids == step.call_ids
        assert commits[3].call_ids == ()

    @pytest.mark.asyncio
    async def test_a_provider_id_used_twice_never_names_a_record(self):
        agent = _agent(
            [_call("one", "call_0"), _call("two", "call_0"), FinalAnswer("done")]
        )
        assert await agent.arun("go") == "done"
        steps = [c for c in _commits(agent.session_log) if c.kind == "step"]
        ids = [call_id for step in steps for call_id in step.call_ids]
        assert len(set(ids)) == 2
        assert all(re.fullmatch("[0-9a-f]{32}", call_id) for call_id in ids)
        assert [message.text for message in agent.memory.get_history()] == [
            "go",
            "one",
            '<observation tool="echo">\necho one\n</observation>',
            "two",
            '<observation tool="echo">\necho two\n</observation>',
            "done",
        ]

    @pytest.mark.asyncio
    async def test_a_stateless_run_starts_from_a_reset(self):
        agent = _agent([FinalAnswer("one"), FinalAnswer("two")], stateless=True)
        await agent.arun("first")
        await agent.arun("second")
        assert sum(isinstance(r, Reset) for r in agent.session_log.records) == 2
        assert [message.text for message in agent.memory.get_history()] == [
            "second",
            "two",
        ]

    @pytest.mark.asyncio
    async def test_the_window_holds_after_each_append(self):
        agent = _agent(
            [_call("a"), _call("b"), _call("c"), FinalAnswer("done")],
            memory=WorkingMemory(max_size=3),
        )
        await agent.arun("go")
        texts = [message.text for message in agent.memory.get_history()]
        assert texts == ["go", "done"]
        trims = [r for r in agent.session_log.records if isinstance(r, Range)]
        assert trims and all(r.cause == "trim" for r in trims)


class _IdTool(_EchoTool):
    """Echoes, and keeps the call id each run was handed."""

    def __init__(self, seen: List[Optional[str]]) -> None:
        self.seen = seen

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.seen.append(context.call_id)
        return TextResult(result=f"echo {tool_input.input}")


class _KeyedPlanner(_ScriptPlanner):
    """Keeps the id each observation is formatted with."""

    def __init__(self, plans: Sequence[_Plan]) -> None:
        super().__init__(plans)
        self.formatted: List[Optional[str]] = []

    def format_observation_for_memory(self, tool_name, observation, call_id=None):
        self.formatted.append(call_id)
        return Message.user(observation_text(tool_name, observation))


class _JsonWritableMapping(dict):
    """A dict subclass json.dumps writes, which is still not JSON data by type."""


def _keyed_agent(planner: _KeyedPlanner, seen: List[Optional[str]], **options):
    registry = ToolRegistry()
    registry.register_tool(_IdTool(seen))
    return SimpleAgent(
        ChatModel(ScriptedAdapter([])),
        planner,
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
        **options,
    )


def _two_calls(first_input=None) -> ToolCallBatch:
    return ToolCallBatch(
        Thought("two"),
        (
            Action(
                "echo",
                {"input": "a"} if first_input is None else first_input,
                provider_call_id="call_P",
            ),
            Action("echo", {"input": "b"}),
        ),
    )


class TestCallIdsAreFairlibs:
    @pytest.mark.asyncio
    async def test_every_reader_of_a_call_id_reads_the_minted_one(self):
        pre: List[Optional[str]] = []
        post: List[Optional[str]] = []
        verified: List[Optional[str]] = []

        async def on_pre(context: PreToolHookContext) -> HookResult:
            pre.append(context.call_id)
            return HookResult.proceed_default()

        async def on_post(context: PostToolHookContext) -> HookResult:
            post.append(context.call_id)
            return HookResult.proceed_default()

        async def verify(context: VerificationContext) -> VerificationResult:
            verified.append(context.call_id)
            return VerificationResult.approve()

        seen: List[Optional[str]] = []
        planner = _KeyedPlanner([_two_calls(), FinalAnswer("done")])
        agent = _keyed_agent(
            planner,
            seen,
            lifecycle_hooks=CallableLifecycleHooks(pre_tool=on_pre, post_tool=on_post),
            action_verifier=verify,
        )
        heard: List[object] = []
        for kind in (LifecycleHookEvent, ActionVerificationEvent):
            agent.events.subscribe(kind, heard.append)
        assert await agent.arun("go") == "done"

        commits = _commits(agent.session_log)
        step = next(c for c in commits if c.kind == "step" and c.call_ids)
        ids = list(step.call_ids)
        assert len(set(ids)) == 2
        assert all(re.fullmatch("[0-9a-f]{32}", call_id) for call_id in ids)
        assert seen == ids
        assert pre == ids and post == ids and verified == ids
        assert [e.call_id for e in heard if e.call_id is not None] == [
            ids[0],
            ids[1],
            ids[0],
            ids[0],
            ids[1],
            ids[1],
        ]
        observed = [c.call_ids for c in commits if c.kind == "observation"]
        assert observed == [(ids[0],), (ids[1],)]

    @pytest.mark.asyncio
    async def test_the_formatter_reads_the_provider_id_or_the_minted_one(self):
        planner = _KeyedPlanner([_two_calls(), FinalAnswer("done")])
        agent = _keyed_agent(planner, [])
        assert await agent.arun("go") == "done"
        step = next(
            c for c in _commits(agent.session_log) if c.kind == "step" and c.call_ids
        )
        assert planner.formatted == ["call_P", step.call_ids[1]]

    @pytest.mark.parametrize("provider_call_id", ["call_P", None, ""])
    @pytest.mark.asyncio
    async def test_the_stored_step_carries_the_ids_its_observations_answer(
        self, provider_call_id
    ):
        class _TurnKeys(_KeyedPlanner):
            """Keys each stored call as a native planner does."""

            def __init__(self, plans: Sequence[_Plan]) -> None:
                super().__init__(plans)
                self.keys: List[Optional[str]] = []

            def format_turn_for_memory(self, step) -> Message:
                if isinstance(step, ToolCallBatch):
                    self.keys.extend(
                        a.provider_call_id or a.call_id for a in step.actions
                    )
                return super().format_turn_for_memory(step)

        planner = _TurnKeys([_call("a", provider_call_id), FinalAnswer("done")])
        agent = _keyed_agent(planner, [])
        assert await agent.arun("go") == "done"
        step = next(
            c for c in _commits(agent.session_log) if c.kind == "step" and c.call_ids
        )
        assert planner.keys == planner.formatted
        assert planner.keys == [provider_call_id or step.call_ids[0]]

    @pytest.mark.asyncio
    async def test_a_planner_input_that_is_not_json_settles_as_a_failed_call(self):
        seen: List[Optional[str]] = []
        planner = _KeyedPlanner([_two_calls({"input": object()}), FinalAnswer("done")])
        agent = _keyed_agent(planner, seen)
        announced: List[ToolCallPreEvent] = []
        agent.events.subscribe(ToolCallPreEvent, announced.append)
        assert await agent.arun("go") == "done"

        commits = _commits(agent.session_log)
        step = next(c for c in commits if c.kind == "step" and c.call_ids)
        assert seen == [step.call_ids[1]]
        assert [event.tool_input for event in announced] == [
            {"refused_input": "dict"},
            {"input": "b"},
        ]
        observations = [c for c in commits if c.kind == "observation"]
        assert [c.call_ids for c in observations] == [
            (step.call_ids[0],),
            (step.call_ids[1],),
        ]
        assert "not JSON" in observations[0].message.text
        assert "echo b" in observations[1].message.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool_input",
        [("a",), {"input": ("a",)}, _JsonWritableMapping(input="a")],
        ids=["a tuple", "a tuple inside", "a dict subclass"],
    )
    async def test_an_input_json_writes_that_is_not_json_data_settles_as_a_failed_call(
        self, tool_input
    ):
        seen: List[Optional[str]] = []
        planner = _KeyedPlanner([_two_calls(tool_input), FinalAnswer("done")])
        agent = _keyed_agent(planner, seen)
        assert await agent.arun("go") == "done"
        commits = _commits(agent.session_log)
        step = next(c for c in commits if c.kind == "step" and c.call_ids)
        assert seen == [step.call_ids[1]]
        observation = next(c for c in commits if c.kind == "observation")
        assert "Its input is not JSON data." in observation.message.text

    @pytest.mark.asyncio
    async def test_a_hook_override_that_is_not_json_settles_as_a_failed_call(self):
        async def swap(context: PreToolHookContext) -> HookResult:
            if context.tool_input == {"input": "a"}:
                return HookResult.modify_tool_input(object(), reason="swap")
            return HookResult.proceed_default()

        seen: List[Optional[str]] = []
        planner = _KeyedPlanner([_two_calls(), FinalAnswer("done")])
        agent = _keyed_agent(
            planner, seen, lifecycle_hooks=CallableLifecycleHooks(pre_tool=swap)
        )
        assert await agent.arun("go") == "done"
        commits = _commits(agent.session_log)
        step = next(c for c in commits if c.kind == "step" and c.call_ids)
        assert seen == [step.call_ids[1]]
        observations = [c for c in commits if c.kind == "observation"]
        assert "not JSON" in observations[0].message.text
        assert "did not run" in observations[0].message.text


class TestFactsAreTakenAtCommit:
    @pytest.mark.asyncio
    async def test_the_observation_commit_holds_the_text_the_loop_holds(self):
        async def rewrite(context: PostToolHookContext) -> HookResult:
            return HookResult.modify_observation("rewritten", reason="r")

        agent = _agent(
            [_call("a"), FinalAnswer("done")],
            lifecycle_hooks=CallableLifecycleHooks(post_tool=rewrite),
        )
        posted: List[ToolCallPostEvent] = []
        agent.events.subscribe(ToolCallPostEvent, posted.append)
        await agent.arun("go")
        observation = next(
            c for c in _commits(agent.session_log) if c.kind == "observation"
        )
        assert [e.observation for e in posted] == ["echo a"]
        assert "rewritten" in observation.message.text
        assert "echo a" not in observation.message.text

    @pytest.mark.asyncio
    async def test_a_failure_while_a_turn_is_built_appends_none_of_it(self):
        class _BreaksOnSecond(_KeyedPlanner):
            def format_observation_for_memory(
                self, tool_name, observation, call_id=None
            ):
                if self.formatted:
                    raise ConfigurationError("the formatter broke")
                return super().format_observation_for_memory(
                    tool_name, observation, call_id=call_id
                )

        planner = _BreaksOnSecond([_call("x"), _two_calls(), FinalAnswer("done")])
        agent = _keyed_agent(planner, [])
        with pytest.raises(ConfigurationError):
            await agent.arun("go")
        commits = _commits(agent.session_log)
        assert [c.kind for c in commits] == ["user", "step", "observation"]
        assert commits[-1].boundary

    @pytest.mark.asyncio
    async def test_a_step_its_observations_and_its_note_are_one_append(self):
        agent = _agent(
            [_call("a"), _call("a"), FinalAnswer("done")],
            repeated_call_threshold=2,
        )
        await agent.arun("go")
        records = list(agent.session_log.records)
        second = [r for r in records if isinstance(r, Commit)][3:6]
        assert [c.kind for c in second] == ["step", "observation", "correction"]
        assert [c.boundary for c in second] == [False, False, True]


class _CustomMemory(AbstractMemory):
    """A memory of an adopter's own, which the agent refuses."""

    def add_message(self, message: Message) -> None:
        pass

    def get_history(self) -> List[Message]:
        return []

    def clear(self) -> None:
        pass


class _WindowSubclass(WorkingMemory):
    """A subclass of a shipped memory is a custom memory too."""


class TestACustomMemoryIsRefused:
    @pytest.mark.parametrize("memory_type", [_CustomMemory, _WindowSubclass])
    def test_construction_refuses_a_custom_memory_saying_what_to_use(self, memory_type):
        with pytest.raises(ConfigurationError) as refused:
            _agent([], memory=memory_type())
        text = str(refused.value)
        assert memory_type.__name__ in text
        assert "WorkingMemory" in text and "SummarizingMemory" in text
        assert "session_log" in text

    def test_the_setter_refuses_a_custom_memory_and_keeps_the_log(self):
        agent = _agent([])
        memory, log = agent.memory, agent.session_log
        with pytest.raises(ConfigurationError, match="_CustomMemory"):
            agent.memory = _CustomMemory()
        assert agent.memory is memory
        assert agent.session_log is log

    def test_both_shipped_memories_are_taken(self):
        llm = ChatModel(ScriptedAdapter([]))
        for memory in (WorkingMemory(), SummarizingMemory(llm)):
            agent = _agent([], memory=memory)
            assert agent.memory is memory
            assert agent.session_log is memory.session_log

    def test_the_worker_manager_refuses_a_custom_memory(self):
        llm = ChatModel(ScriptedAdapter([]))
        with pytest.raises(ConfigurationError, match="_CustomMemory"):
            build_worker_manager(llm, [_EchoTool()], memory=_CustomMemory())


def _degraded() -> DegradedResponse:
    return DegradedResponse.for_kind(
        DegradedResponse.Kind.RATE_LIMIT, "scripted 429", provider="fake"
    )


def _appends(log: SessionLog) -> List[List[str]]:
    """Each append's record kinds: a Commit by its kind, a Status by its status."""
    appends: List[List[str]] = [[]]
    for record in log.records:
        if isinstance(record, Commit):
            appends[-1].append(record.kind)
        elif isinstance(record, Status):
            appends[-1].append(record.status.value)
        else:
            appends[-1].append(type(record).__name__)
        if record.boundary:
            appends.append([])
    return appends[:-1]


async def _approve(text: str) -> Verdict:
    return Verdict.approve()


def _react_agent(replies: List[str], **capabilities) -> tuple:
    """A ReActPlanner agent over a FakeAdapter, and the adapter that records requests."""
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    adapter = FakeAdapter(
        replies, capabilities=fake_capabilities(streaming=False, **capabilities)
    )
    model = ChatModel(adapter)
    planner = ReActPlanner(model, registry, stream=False)
    agent = SimpleAgent(
        model, planner, WorkingMemory(), tool_executor=ToolExecutor(registry)
    )
    return agent, adapter


def _final_text(text: str) -> str:
    registry = ToolRegistry()
    planner = ReActPlanner(ChatModel(FakeAdapter()), registry, stream=False)
    return planner.format_turn_for_memory(FinalAnswer(text)).text


class TestTheUserTurnCommitsUpFront:
    @pytest.mark.asyncio
    async def test_the_first_planner_call_reads_the_user_turn_from_the_history(self):
        agent = _agent([FinalAnswer("done")])
        await agent.arun("go")
        assert agent.planner.read == [["go"]]
        assert _appends(agent.session_log)[0] == ["running", "user"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("validator", [None, _approve], ids=["plain", "validator"])
    async def test_a_pinned_request_reaches_the_model_once_keeping_importance(
        self, validator
    ):
        agent, adapter = _react_agent([_final_text("done")])
        request = Message.user("pinned request", importance="pinned")
        assert await agent.arun(request, validator=validator) == "done"
        users = [m for m in adapter.requests[0].messages if m.role == "user"]
        assert [(m.text, m.importance) for m in users] == [("pinned request", "pinned")]

    @pytest.mark.asyncio
    async def test_a_user_turns_image_reaches_the_model_at_step_zero(self):
        agent, adapter = _react_agent(
            [_final_text("a cat")], input_media=frozenset({"image/png"})
        )
        image = MediaBlock("image/png", b"\x89PNG")
        request = Message(role="user", content=(TextBlock("What is this?"), image))
        assert await agent.arun(request) == "a cat"
        users = [m for m in adapter.requests[0].messages if m.role == "user"]
        assert len(users) == 1 and users[0].text == "What is this?"
        assert [b for b in users[0].content if isinstance(b, MediaBlock)] == [image]

    @pytest.mark.asyncio
    async def test_a_callers_later_edit_of_its_message_reaches_no_record(self):
        tags = ["first"]
        request = Message.user("go", metadata={"tags": tags})
        agent = _agent([FinalAnswer("done")])
        await agent.arun(request)
        stored = _commits(agent.session_log)[0].message
        tags.append("added later")
        assert stored.text == "go"
        assert tuple(stored.metadata["tags"]) == ("first",)
        assert stored is not request


class _RenderingPlanner(_ScriptPlanner):
    """A custom planner written to aplan's contract: it sends its messages, as given."""

    def __init__(self, llm: ChatModel, plans: Sequence[_Plan]) -> None:
        super().__init__(plans)
        self._llm = llm
        self.requests: List[Optional[str]] = []

    async def aplan(self, messages, request, *, step, generation_options) -> _Plan:
        self.requests.append(None if request is None else request.text)
        await self._llm.ainvoke([Message.system("custom"), *messages])
        return await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )


def _rendering_agent(plans: Sequence[_Plan], **options) -> tuple:
    """An agent over a _RenderingPlanner, and the adapter that records its requests."""
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    adapter = FakeAdapter(
        ["reply"] * 8,
        capabilities=fake_capabilities(
            streaming=False, input_media=frozenset({"image/png"})
        ),
    )
    model = ChatModel(adapter)
    agent = SimpleAgent(
        model,
        _RenderingPlanner(model, plans),
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
        **options,
    )
    return agent, adapter


def _user_texts(adapter: FakeAdapter) -> List[str]:
    """The user turns' texts of the adapter's first request."""
    return [m.text for m in adapter.requests[0].messages if m.role == "user"]


async def _rewrite(ctx) -> HookResult:
    return HookResult.modify_request(f"{ctx.current_request} [audited]")


class TestAPlannerSendsItsMessages:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("validator", [None, _approve], ids=["plain", "validator"])
    async def test_a_custom_planner_sends_the_request_once_at_step_zero(
        self, validator
    ):
        agent, adapter = _rendering_agent([FinalAnswer("done")])
        assert await agent.arun("What is 6 * 7?", validator=validator) == "done"
        assert _user_texts(adapter) == ["What is 6 * 7?"]
        assert agent.planner.requests == ["What is 6 * 7?"]

    @pytest.mark.asyncio
    async def test_a_custom_planner_sends_a_user_turns_image(self):
        agent, adapter = _rendering_agent([FinalAnswer("a cat")])
        image = MediaBlock("image/png", b"\x89PNG")
        request = Message(role="user", content=(TextBlock("What is this?"), image))
        assert await agent.arun(request) == "a cat"
        users = [m for m in adapter.requests[0].messages if m.role == "user"]
        assert [m.text for m in users] == ["What is this?"]
        assert [b for b in users[0].content if isinstance(b, MediaBlock)] == [image]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("validator", [None, _approve], ids=["plain", "validator"])
    async def test_a_step_zero_rewrite_reaches_a_custom_planner_after_the_original(
        self, validator
    ):
        agent, adapter = _rendering_agent(
            [FinalAnswer("done")],
            lifecycle_hooks=CallableLifecycleHooks(pre_model=_rewrite),
        )
        assert await agent.arun("compute", validator=validator) == "done"
        assert _user_texts(adapter) == ["compute", "compute [audited]"]
        assert agent.planner.requests == ["compute [audited]"]
        assert [c.message.text for c in _commits(agent.session_log)][0] == "compute"

    @pytest.mark.asyncio
    async def test_a_step_zero_rewrite_reaches_the_shipped_planner_once_each(self):
        agent, adapter = _react_agent([_final_text("done")])
        hooks = CallableLifecycleHooks(pre_model=_rewrite)
        assert await agent.arun("compute", lifecycle_hooks=hooks) == "done"
        users = _user_texts(adapter)
        assert len(users) == 1
        assert users[0].count("compute") == 2
        assert users[0].count("compute [audited]") == 1


class TestTheAgentWritesStatus:
    @pytest.mark.asyncio
    async def test_a_run_starts_running_and_ends_completed_with_the_final_commit(
        self,
    ):
        agent = _agent([_call("look"), FinalAnswer("done")])
        await agent.arun("go")
        assert _appends(agent.session_log) == [
            ["running", "user"],
            ["step", "observation"],
            ["step", "completed"],
        ]

    @pytest.mark.asyncio
    async def test_an_approved_answer_commits_with_completed(self):
        agent = _agent([FinalAnswer("done")])
        await agent.arun("go", validator=_approve)
        assert _appends(agent.session_log) == [
            ["running", "user"],
            ["step", "completed"],
        ]

    @pytest.mark.asyncio
    async def test_a_typed_end_appends_failed_on_its_own(self):
        agent = _agent([_call("a"), _call("b")], max_steps=2)
        with pytest.raises(MaxStepsExceeded):
            await agent.arun("go")
        assert _appends(agent.session_log)[-1] == ["failed"]

    @pytest.mark.asyncio
    async def test_resume_continues_an_unfinished_turn_with_no_user_turn(self):
        """A step whose call has not settled is continued: running alone, then the run."""
        agent = _agent([FinalAnswer("done")])
        await agent.session_log.append(
            [Status(SessionStatus.RUNNING), Commit("user", Message.user("first"))]
        )
        await agent.session_log.append(
            [Commit("step", Message.assistant("looking"), call_ids=("c1",))]
        )
        assert agent.session_log.turn.unfinished
        assert await agent.arun("go", resume=True) == "done"
        assert _appends(agent.session_log) == [
            ["running", "user"],
            ["step"],
            ["running"],
            ["step", "completed"],
        ]
        assert agent.planner.read[0][0] == "first"
        assert "go" not in agent.planner.read[0]

    @pytest.mark.asyncio
    async def test_resume_continues_a_turn_whose_step_settled_with_no_answer(self):
        """A settled tool step and no final answer: the recorded turn is the request."""
        agent = _agent([FinalAnswer("done")])
        await agent.session_log.append(
            [Status(SessionStatus.RUNNING), Commit("user", Message.user("first"))]
        )
        seen = Message.user("seen c1", provenance=Provenance.OBSERVATION)
        await agent.session_log.append(
            [
                Commit("step", Message.assistant("looking"), call_ids=("c1",)),
                Commit("observation", seen, call_ids=("c1",)),
            ]
        )
        assert not agent.session_log.turn.unfinished
        assert await agent.arun("go", resume=True) == "done"
        assert _appends(agent.session_log) == [
            ["running", "user"],
            ["step", "observation"],
            ["running"],
            ["step", "completed"],
        ]
        assert agent.planner.read[0] == ["first", "looking", "seen c1"]

    @pytest.mark.asyncio
    async def test_resume_continues_a_turn_a_failed_run_left_with_no_step(self):
        """A run that failed at step 0 left its turn unanswered, so a resume continues it."""
        agent = _agent([_degraded(), FinalAnswer("done")])
        with pytest.raises(DegradedResponse):
            await agent.arun("go")
        assert agent.session_log.turn.step is None
        assert await agent.arun("again", resume=True) == "done"
        assert _appends(agent.session_log) == [
            ["running", "user"],
            ["failed"],
            ["running"],
            ["step", "completed"],
        ]
        assert agent.planner.read[1] == ["go"]

    @pytest.mark.asyncio
    async def test_resume_on_a_completed_log_appends_a_user_turn_and_plans_again(self):
        agent = _agent([FinalAnswer("one"), FinalAnswer("done")])
        await agent.arun("first")
        assert await agent.arun("first", resume=True) == "done"
        assert _appends(agent.session_log) == [
            ["running", "user"],
            ["step", "completed"],
            ["running", "user"],
            ["step", "completed"],
        ]
        assert agent.planner.read[1] == ["first", "one", "first"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reset_first", [False, True], ids=["empty", "reset"])
    async def test_resume_with_no_user_turn_in_scope_is_a_plain_run(self, reset_first):
        agent = _agent([FinalAnswer("one"), FinalAnswer("done")])
        if reset_first:
            await agent.arun("first")
            await agent.session_log.reset()
        assert await agent.arun("go", resume=True) in ("one", "done")
        assert agent.planner.read[-1] == ["go"]
        assert _appends(agent.session_log)[-2:] == [
            ["running", "user"],
            ["step", "completed"],
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "user_input, options",
        [
            (Message.system("not a user turn"), {}),
            ("go", {"validator": _approve, "max_retries": -1}),
            ("go", {"generation_options": {"no_such_option": 1}}),
        ],
        ids=["role", "max_retries", "generation_options"],
    )
    async def test_an_entry_refused_before_the_run_writes_nothing(
        self, user_input, options
    ):
        agent = _agent([FinalAnswer("done")], stateless=True)
        with pytest.raises(FairlibError):
            await agent.arun(user_input, **options)
        assert agent.session_log.records == ()


class TestARequestLeftWithoutAnAnswer:
    @pytest.mark.asyncio
    async def test_the_next_request_is_read_as_its_own_after_max_steps(self):
        agent = _agent([_call("a"), _call("b"), FinalAnswer("42")], max_steps=2)
        with pytest.raises(MaxStepsExceeded):
            await agent.arun("Use echo.")
        assert await agent.arun("What is 6 * 7?") == "42"
        assert agent.planner.read[-1][-2:] == [
            "The previous request ended without an answer. The next message is a "
            "new request.",
            "What is 6 * 7?",
        ]
        assert _appends(agent.session_log)[-2] == [
            "running",
            "correction",
            "user",
        ]
        note = _commits(agent.session_log)[-3]
        assert note.message.provenance is Provenance.CORRECTION

    @pytest.mark.asyncio
    async def test_a_degraded_end_after_a_settled_step_is_corrected_too(self):
        agent = _agent([_call("a"), _degraded(), FinalAnswer("done")])
        with pytest.raises(DegradedResponse):
            await agent.arun("first")
        await agent.arun("second")
        kinds = [c.kind for c in _commits(agent.session_log)]
        assert kinds[-3:] == ["correction", "user", "step"]

    @pytest.mark.asyncio
    async def test_an_answered_request_is_not_corrected(self):
        agent = _agent([_call("a"), FinalAnswer("one"), FinalAnswer("two")])
        await agent.arun("first")
        await agent.arun("second")
        assert "correction" not in [c.kind for c in _commits(agent.session_log)]

    @pytest.mark.asyncio
    async def test_a_bare_user_turn_is_dropped_by_a_rewound(self):
        agent = _agent([FinalAnswer("one"), _degraded(), FinalAnswer("two")])
        await agent.arun("first")
        with pytest.raises(DegradedResponse):
            await agent.arun("lost")
        assert await agent.arun("third") == "two"
        assert agent.planner.read[-1] == ["first", "one", "third"]
        assert _appends(agent.session_log)[-2] == ["Rewound", "running", "user"]
        rewound = next(r for r in agent.session_log.records if isinstance(r, Rewound))
        assert rewound.to_position == 4

    @pytest.mark.asyncio
    async def test_a_user_turn_followed_only_by_corrections_is_dropped(self):
        unparsed = PlannerParseError("no Action block", raw_output="garbage")
        agent = _agent(
            [FinalAnswer("one"), unparsed, unparsed, FinalAnswer("two")],
            max_parse_attempts=2,
        )
        await agent.arun("first")
        with pytest.raises(PlannerParseError):
            await agent.arun("lost")
        assert _appends(agent.session_log)[-3:] == [
            ["running", "user"],
            ["correction"],
            ["failed"],
        ]
        assert await agent.arun("third") == "two"
        assert agent.planner.read[-1] == ["first", "one", "third"]
        assert _appends(agent.session_log)[-2] == ["Rewound", "running", "user"]
        history = [m.text for m in agent.memory.get_history()]
        assert history == ["first", "one", "third", "two"]

    @pytest.mark.asyncio
    async def test_a_user_turn_a_caller_added_to_memory_stands(self):
        agent = _agent([FinalAnswer("done")])
        agent.memory.add_message(Message.user("rule", importance="pinned"))
        await agent.arun("go")
        assert agent.planner.read == [["rule", "go"]]
        assert not any(isinstance(r, Rewound) for r in agent.session_log.records)

    @pytest.mark.asyncio
    async def test_resume_continues_a_bare_user_turn_a_cancel_left(self):
        """A run cancelled before its first step left a bare turn: a resume keeps it."""
        agent = _agent([FinalAnswer("done")])
        await agent.session_log.append(
            [Status(SessionStatus.RUNNING), Commit("user", Message.user("first"))]
        )
        await agent.arun("first", resume=True)
        assert agent.planner.read == [["first"]]
        assert not any(isinstance(r, Rewound) for r in agent.session_log.records)
        assert _appends(agent.session_log)[1:] == [["running"], ["step", "completed"]]

    @pytest.mark.asyncio
    async def test_a_dropped_turn_brings_back_the_correction_it_carried(self):
        agent = _agent([_call("a"), _degraded(), FinalAnswer("done")], max_steps=1)
        with pytest.raises(MaxStepsExceeded):
            await agent.arun("first")
        with pytest.raises(DegradedResponse):
            await agent.arun("lost")
        await agent.arun("third")
        assert [m.text for m in agent.memory.get_history()] == [
            "first",
            "a",
            '<observation tool="echo">\necho a\n</observation>',
            "The previous request ended without an answer. The next message is a "
            "new request.",
            "third",
            "done",
        ]


class TestTheAgentTakesALogAtConstruction:
    def test_a_session_log_passed_is_the_agents_and_its_memory_views_it(self):
        log = SessionLog()
        memory = WorkingMemory()
        agent = _agent([], memory=memory, session_log=log)
        assert agent.session_log is log
        assert memory.session_log is log
        assert agent.memory is memory

    @pytest.mark.asyncio
    async def test_the_agent_binds_its_bus_to_the_log_passed(self):
        log = SessionLog()
        agent = _agent([], session_log=log)
        heard: List[Commit] = []
        agent.events.subscribe(Commit, heard.append)
        await log.append([Commit("user", Message.user("hi"))])
        assert [record.message.text for record in heard] == ["hi"]

    @pytest.mark.parametrize("value", [object(), "log", WorkingMemory()])
    def test_anything_but_a_session_log_is_refused(self, value):
        with pytest.raises(ConfigurationError, match="SessionLog"):
            _agent([], session_log=value)

    @pytest.mark.asyncio
    async def test_a_run_on_a_store_bound_log_persists_and_a_second_open_reads_it(
        self, tmp_path
    ):
        store = SqliteSessionStore(tmp_path / "runs.db")
        log = await SessionLog.open(store, "job-7")
        agent = _agent([_call("one"), FinalAnswer("done")], session_log=log)

        assert await agent.arun("go") == "done"

        assert [r.kind for r in _commits(log)] == [
            "user",
            "step",
            "observation",
            "step",
        ]
        assert [r.position for r in await store.read("job-7")] == [
            r.position for r in log.records
        ]
        again = await SessionLog.open(store, "job-7")
        assert again.records == log.records
        assert TranscriptView(again).messages == agent.transcript.messages
        assert again.last_request == log.last_request == (None, False)

    @pytest.mark.asyncio
    async def test_a_second_agent_opened_on_the_same_store_continues_the_session(
        self, tmp_path
    ):
        store = SqliteSessionStore(tmp_path / "runs.db")
        first = _agent(
            [FinalAnswer("one")], session_log=await SessionLog.open(store, "job-7")
        )
        await first.arun("a")
        second = _agent(
            [FinalAnswer("two")], session_log=await SessionLog.open(store, "job-7")
        )
        await second.arun("b")
        assert [m.text for m in second.memory.get_history()] == ["a", "one", "b", "two"]
        assert [
            m.text
            for m in TranscriptView(await SessionLog.open(store, "job-7")).messages
        ] == [
            "a",
            "one",
            "b",
            "two",
        ]


class _Recording(Compactor):
    """Records each ask and each bind; drops the oldest group past keep groups."""

    id = "recording"

    def __init__(self, order: List[str], keep: int = 100) -> None:
        self.order = order
        self.keep = keep
        self.bound: List[Optional[AgentEventBus]] = []

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        self.order.append(f"compact {len(view.messages)}")
        groups = view.groups
        if len(groups) > self.keep and not groups[0].request:
            return Compaction(0, 1)
        return None

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        self.bound.append(events)


class _OrderedPlanner(_ScriptPlanner):
    def __init__(self, plans: Sequence[_Plan], order: List[str]) -> None:
        super().__init__(plans)
        self.order = order

    async def aplan(self, messages, request, *, step, generation_options) -> _Plan:
        self.order.append(f"plan {len(messages)}")
        return await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )


def _compacting_agent(
    plans: Sequence[_Plan], order: List[str], compactor: Compactor
) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return SimpleAgent(
        ChatModel(ScriptedAdapter([])),
        _OrderedPlanner(plans, order),
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
        compactor=compactor,
    )


class TestTheAgentCompactsOncePerStep:
    def test_with_no_compactor_the_agent_holds_none(self):
        assert _agent([]).compactor is None

    @pytest.mark.parametrize("compactor", [object(), "window", WorkingMemory()])
    def test_a_compactor_that_is_not_a_compactor_is_refused(self, compactor):
        with pytest.raises(ConfigurationError, match="compactor"):
            _agent([], compactor=compactor)

    @pytest.mark.asyncio
    async def test_it_asks_the_compactor_once_before_each_plan(self):
        order: List[str] = []
        compactor = _Recording(order)
        agent = _compacting_agent([_call("x"), FinalAnswer("done")], order, compactor)
        assert await agent.arun("go") == "done"
        assert order == ["compact 1", "plan 1", "compact 3", "plan 3"]

    @pytest.mark.asyncio
    async def test_it_binds_the_run_bus_into_the_compactor_for_the_run_only(self):
        order: List[str] = []
        compactor = _Recording(order)
        agent = _compacting_agent([FinalAnswer("done")], order, compactor)
        await agent.arun("go")
        assert compactor.bound == [agent.events, None]
        failing = _compacting_agent(
            [ConfigurationError("broken planner")], [], compactor
        )
        with pytest.raises(FairlibError):
            await failing.arun("go")
        assert compactor.bound[2:] == [failing.events, None]

    @pytest.mark.asyncio
    async def test_its_compaction_is_recorded_and_published_on_the_agent_bus(self):
        order: List[str] = []
        agent = _compacting_agent(
            [_call("x"), FinalAnswer("done")], order, _Recording(order, keep=1)
        )
        heard: List[MemorySummarizedEvent] = []
        agent.events.subscribe(MemorySummarizedEvent, heard.append)
        await agent.session_log.append([Commit("user", Message.user("old"))])
        await agent.session_log.append([Commit("step", Message.assistant("older"))])
        assert await agent.arun("go") == "done"
        ranges = [r for r in agent.session_log.records if isinstance(r, Range)]
        assert ranges and {r.compactor_id for r in ranges} == {"recording"}
        assert [e.compactor_id for e in heard] == ["recording"] * len(ranges)
        assert "old" not in [m.text for m in agent.transcript.messages]

    def test_build_worker_manager_gives_the_manager_its_compactor(self):
        compactor = _Recording([])
        manager = build_worker_manager(
            ChatModel(ScriptedAdapter([])), [_EchoTool()], compactor=compactor
        )
        assert manager.compactor is compactor
