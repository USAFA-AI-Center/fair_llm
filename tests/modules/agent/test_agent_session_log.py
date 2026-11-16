# tests/modules/agent/test_agent_session_log.py
"""Every SimpleAgent holds a session log, and its loop commits through append."""

import asyncio
import re
from typing import List, Optional, Sequence, Union

import pytest

from fairlib.conformance.partners import MinimalNativePlanner, ScriptedAdapter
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
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.lifecycle_hooks import (
    LifecycleHooks,
    ObservationRewrite,
    PostToolHookContext,
)
from fairlib.core.message import (
    Action,
    FinalAnswer,
    MediaBlock,
    Message,
    Observation,
    Provenance,
    TextBlock,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    ToolResultBlock,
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
    WorkerSummaryResult,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool, WorkerSubtaskInput
from fairlib.modules.memory.compactors import WindowCompactor
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.core.log_view import BLOCKS
from tests.fake_adapter import FakeAdapter, fake_capabilities, media_bytes
from tests.media_tool import PNG, Snapshot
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

    async def aplan(
        self, messages, request, *, step, generation_options
    ) -> Union[ToolCallBatch, FinalAnswer]:
        self.read.append([message.text for message in messages])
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


def _call(text: str, provider_call_id=None) -> ToolCallBatch:
    return ToolCallBatch(
        Thought(text),
        (Action("echo", {"input": text}, provider_call_id=provider_call_id),),
    )


def _agent(plans: Sequence[_Plan] = (), **options) -> SimpleAgent:
    """A SimpleAgent given only its model, its planner and keywords."""
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return SimpleAgent(
        ChatModel(ScriptedAdapter([])),
        _ScriptPlanner(plans),
        tool_executor=ToolExecutor(registry),
        **options,
    )


def _reads(agent: SimpleAgent) -> List[List[str]]:
    """The text of what each aplan call of the agent's script planner read."""
    assert isinstance(agent.planner, _ScriptPlanner)
    return agent.planner.read


def _commits(log: SessionLog) -> List[Commit]:
    return [record for record in log.records if isinstance(record, Commit)]


class TestTheAgentHoldsALog:
    @pytest.mark.asyncio
    async def test_the_agent_binds_its_bus_to_the_log_it_takes(self):
        agent = _agent([])
        heard: List[Commit] = []
        agent.events.subscribe(Commit, heard.append)
        await agent.session_log.append([Commit("user", Message.user("hi"))])
        (record,) = heard
        assert isinstance(record.content, Message) and record.content.text == "hi"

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
        assert [message.text for message in agent.transcript.messages] == [
            "go",
            "done",
        ]
        assert first.records == ()

    @pytest.mark.asyncio
    async def test_a_run_publishes_the_log_on_the_running_agents_bus(self):
        """One log handed to a later agent is published on whichever agent runs it."""
        first = _agent([FinalAnswer("one")])
        later = _agent([], session_log=first.session_log)
        heard: dict = {"first": [], "later": []}
        first.events.subscribe(Commit, heard["first"].append)
        later.events.subscribe(Commit, heard["later"].append)
        assert await first.arun("go") == "one"
        assert [record.kind for record in heard["first"]] == ["user", "step"]
        assert heard["later"] == []

    @pytest.mark.asyncio
    async def test_the_transcript_views_a_log_a_runner_sets_at_once(self):
        agent = _agent([])
        log = SessionLog()
        await log.append(
            [
                Commit("user", Message.user("old")),
                Commit("step", FinalAnswer("older")),
            ]
        )
        agent.session_log = log
        assert agent.session_log is log
        assert [m.text for m in agent.transcript.messages] == ["old", "older"]
        await agent.session_log.reset()
        assert agent.transcript.messages == ()
        assert isinstance(log.records[-1], Reset)

    @pytest.mark.asyncio
    async def test_a_delegation_leaves_the_log_the_workers_runner_set(self):
        worker = _agent([FinalAnswer("done")])
        log = SessionLog()
        await log.append([Commit("user", Message.user("old"))])
        worker.session_log = log
        tool = WorkerAgentTool(worker, name="echo_worker", description="Echoes.")
        result = await asyncio.wait_for(
            tool.acall(WorkerSubtaskInput(subtask="task"), call_context(tool)), 5
        )
        assert isinstance(result, WorkerSummaryResult)
        assert result.summary == "done"
        (read,) = _reads(worker)
        assert read == ["task"]
        assert worker.session_log is log
        assert [m.text for m in TranscriptView(log, worker.planner).messages] == ["old"]
        assert len(log.records) == 1

    @pytest.mark.asyncio
    async def test_while_a_run_is_in_flight_another_run_or_log_is_refused(self):
        """A second arun and a new session_log are refused typed, with nothing written."""
        entered, release = asyncio.Event(), asyncio.Event()

        class _Held(_ScriptPlanner):
            async def aplan(self, *args, **kwargs) -> Union[ToolCallBatch, FinalAnswer]:
                entered.set()
                await release.wait()
                return await super().aplan(*args, **kwargs)

        agent = _agent()
        agent.planner = _Held([FinalAnswer("done"), FinalAnswer("again")])
        run = asyncio.create_task(agent.arun("go"))
        await asyncio.wait_for(entered.wait(), 5)
        log, records = agent.session_log, agent.session_log.records
        try:
            with pytest.raises(ConfigurationError, match="one run at a time"):
                await asyncio.wait_for(agent.arun("again"), 5)
            with pytest.raises(ConfigurationError, match="one run at a time"):
                agent.session_log = SessionLog()
        finally:
            release.set()
        assert agent.session_log is log and log.records == records
        assert await asyncio.wait_for(run, 5) == "done"
        assert await asyncio.wait_for(agent.arun("again"), 5) == "again"

    @pytest.mark.parametrize("value", [None, "log"])
    def test_a_log_that_is_not_a_session_log_is_refused_where_it_is_set(self, value):
        agent = _agent([])
        log = agent.session_log
        with pytest.raises(ConfigurationError, match="SessionLog"):
            agent.session_log = value
        assert agent.session_log is log
        assert agent.transcript.messages == ()

    @pytest.mark.asyncio
    async def test_the_transcript_reads_the_view(self):
        agent = _agent([_call("look"), FinalAnswer("done")])
        await agent.arun("go")
        assert isinstance(agent.transcript, TranscriptView)
        assert agent.transcript.messages == (
            TranscriptView(agent.session_log, agent.planner).messages
        )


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
        # The user turn ends the run's first append, the step's ends with the
        # Pending holding the run's state, and the final answer shares its
        # append with Status completed.
        assert _appends(agent.session_log) == [
            ["running", "user"],
            ["step", "observation", "Pending"],
            ["step", "completed"],
        ]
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
        assert [message.text for message in agent.transcript.messages] == [
            "go",
            "one",
            '<observation tool="echo">\necho one\n</observation>',
            "two",
            '<observation tool="echo">\necho two\n</observation>',
            "done",
        ]

    @pytest.mark.asyncio
    async def test_a_reset_between_runs_starts_the_next_from_an_empty_view(self):
        agent = _agent([FinalAnswer("one"), FinalAnswer("two")])
        await agent.arun("first")
        await agent.session_log.reset()
        await agent.arun("second")
        assert sum(isinstance(r, Reset) for r in agent.session_log.records) == 1
        assert [message.text for message in agent.transcript.messages] == [
            "second",
            "two",
        ]

    @pytest.mark.asyncio
    async def test_the_window_holds_after_each_append(self):
        agent = _agent(
            [_call("a"), _call("b"), _call("c"), FinalAnswer("done")],
            compactor=WindowCompactor(3),
        )
        await agent.arun("go")
        texts = [message.text for message in agent.transcript.messages]
        # The window trims at each step's start, so the view after the run is
        # the window of the last step plus the final answer it committed.
        assert texts == [
            "go",
            "c",
            '<observation tool="echo">\necho c\n</observation>',
            "done",
        ]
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
    """Renders each call as a keyed call block and each observation as the tool turn answering it."""

    def render_step(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text)
        return BLOCKS.render_step(step)

    def render_observation(self, tool_name, observation, call_id=None):
        return Message.tool_result(call_id, observation_text(tool_name, observation))


class _JsonWritableMapping(dict):
    """A dict subclass json.dumps writes, which is still not JSON data by type."""


def _keyed_agent(planner: _KeyedPlanner, seen: List[Optional[str]], **options):
    registry = ToolRegistry()
    registry.register_tool(_IdTool(seen))
    return SimpleAgent(
        ChatModel(
            ScriptedAdapter([], capabilities=fake_capabilities(tool_results=True))
        ),
        planner,
        tool_executor=ToolExecutor(registry),
        **options,
    )


def _wire_ids(agent: SimpleAgent) -> tuple:
    """The ids the view's call blocks and its tool results carry, in view order."""
    blocks = [block for m in agent.transcript.messages for block in m.content]
    return (
        [b.id for b in blocks if isinstance(b, ToolCallBlock)],
        [b.tool_call_id for b in blocks if isinstance(b, ToolResultBlock)],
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
        post: List[Optional[str]] = []
        verified: List[Optional[str]] = []

        async def on_post(context: PostToolHookContext) -> None:
            post.append(context.call_id)

        async def verify(context: VerificationContext) -> VerificationResult:
            verified.append(context.call_id)
            return VerificationResult.approve()

        seen: List[Optional[str]] = []
        planner = _KeyedPlanner([_two_calls(), FinalAnswer("done")])
        agent = _keyed_agent(
            planner,
            seen,
            lifecycle_hooks=LifecycleHooks(post_tool=on_post),
            action_verifier=verify,
        )
        heard: List[Union[LifecycleHookEvent, ActionVerificationEvent]] = []
        for kind in (LifecycleHookEvent, ActionVerificationEvent):
            agent.events.subscribe(kind, heard.append)
        assert await agent.arun("go") == "done"

        commits = _commits(agent.session_log)
        step = next(c for c in commits if c.kind == "step" and c.call_ids)
        ids = list(step.call_ids)
        assert len(set(ids)) == 2
        assert all(re.fullmatch("[0-9a-f]{32}", call_id) for call_id in ids)
        assert seen == ids
        assert post == ids and verified == ids
        assert [e.call_id for e in heard if e.call_id is not None] == [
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
        # The view reads the turn's observations in call order, the first
        # under the provider's id and the second under the minted one.
        ids = ["call_P", step.call_ids[1]]
        assert _wire_ids(agent) == (ids, ids)

    @pytest.mark.parametrize("provider_call_id", ["call_P", None, ""])
    @pytest.mark.asyncio
    async def test_the_stored_step_carries_the_ids_its_observations_answer(
        self, provider_call_id
    ):
        planner = _KeyedPlanner([_call("a", provider_call_id), FinalAnswer("done")])
        agent = _keyed_agent(planner, [])
        assert await agent.arun("go") == "done"
        step = next(
            c for c in _commits(agent.session_log) if c.kind == "step" and c.call_ids
        )
        ids = [provider_call_id or step.call_ids[0]]
        assert _wire_ids(agent) == (ids, ids)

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
        first, second = (c.content for c in observations)
        assert isinstance(first, Observation) and isinstance(second, Observation)
        assert "not JSON" in first.tool_output
        assert "echo b" in second.tool_output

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
        assert isinstance(observation.content, Observation)
        assert "Its input is not JSON data." in observation.content.tool_output


class TestFactsAreTakenAtCommit:
    @pytest.mark.asyncio
    async def test_the_observation_commit_holds_the_text_the_loop_holds(self):
        async def rewrite(context: PostToolHookContext) -> ObservationRewrite:
            return ObservationRewrite("rewritten", reason="r")

        agent = _agent(
            [_call("a"), FinalAnswer("done")],
            lifecycle_hooks=LifecycleHooks(post_tool=rewrite),
        )
        posted: List[ToolCallPostEvent] = []
        agent.events.subscribe(ToolCallPostEvent, posted.append)
        await agent.arun("go")
        observation = next(
            c for c in _commits(agent.session_log) if c.kind == "observation"
        )
        assert [e.observation for e in posted] == ["echo a"]
        assert isinstance(observation.content, Observation)
        assert "rewritten" in observation.content.tool_output
        assert "echo a" not in observation.content.tool_output

    @pytest.mark.asyncio
    async def test_a_failure_while_a_turn_is_built_appends_none_of_it(self):
        class _BreaksOnSecond(_KeyedPlanner):
            def render_observation(self, tool_name, observation, call_id=None):
                if observation == "echo b":
                    raise ConfigurationError("the formatter broke")
                return super().render_observation(
                    tool_name, observation, call_id=call_id
                )

        planner = _BreaksOnSecond([_call("x"), _two_calls(), FinalAnswer("done")])
        agent = _keyed_agent(planner, [])
        with pytest.raises(ConfigurationError):
            await agent.arun("go")
        commits = _commits(agent.session_log)
        assert [c.kind for c in commits] == ["user", "step", "observation"]
        assert _appends(agent.session_log)[1:] == [
            ["step", "observation", "Pending"],
            ["failed"],
        ]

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
        assert _appends(agent.session_log)[2] == [
            "step",
            "observation",
            "correction",
            "Pending",
        ]


class _RaisesAtCommit(_ScriptPlanner):
    """Plays its plans and raises error from the renderer member names."""

    def __init__(self, plans: Sequence[_Plan], member: str, error: Exception) -> None:
        super().__init__(plans)
        self._member = member
        self._error = error

    def render_step(self, step) -> Message:
        if self._member == "render_step":
            raise self._error
        return super().render_step(step)

    def render_observation(self, tool_name, observation, call_id=None) -> Message:
        if self._member == "render_observation":
            raise self._error
        return super().render_observation(tool_name, observation, call_id)


def _raising_agent(plans: Sequence[_Plan], member: str, error: Exception):
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return SimpleAgent(
        ChatModel(ScriptedAdapter([])),
        _RaisesAtCommit(plans, member, error),
        tool_executor=ToolExecutor(registry),
    )


class TestACommitRendersAsAReadDoes:
    @pytest.mark.parametrize(
        ("member", "plans"),
        [
            ("render_step", [_call("a"), FinalAnswer("done")]),
            ("render_step", [FinalAnswer("done")]),
            ("render_observation", [_call("a"), FinalAnswer("done")]),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_raw_raise_is_refused_typed_naming_the_planner(self, member, plans):
        agent = _raising_agent(plans, member, RuntimeError("broke"))
        with pytest.raises(ConfigurationError) as caught:
            await agent.arun("go")
        assert f"_RaisesAtCommit.{member} raised RuntimeError: broke" in str(
            caught.value
        )
        assert [c.kind for c in _commits(agent.session_log)] == ["user"]

    @pytest.mark.parametrize("member", ["render_step", "render_observation"])
    @pytest.mark.asyncio
    async def test_a_fairlib_error_passes_through_as_raised(self, member):
        refusal = ConfigurationError("too many calls")
        agent = _raising_agent([_call("a"), FinalAnswer("done")], member, refusal)
        with pytest.raises(ConfigurationError) as caught:
            await agent.arun("go")
        assert caught.value is refusal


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


def _react_agent(
    replies: List[str], tool: Optional[AbstractTool] = None, **capabilities
) -> tuple:
    """A ReActPlanner agent over a FakeAdapter, and the adapter that records requests."""
    registry = ToolRegistry()
    registry.register_tool(tool or _EchoTool())
    adapter = FakeAdapter(
        replies,  # pyright: ignore[reportArgumentType]
        capabilities=fake_capabilities(streaming=False, **capabilities),
    )
    model = ChatModel(adapter)
    planner = ReActPlanner(model, registry, stream=False)
    agent = SimpleAgent(model, planner, tool_executor=ToolExecutor(registry))
    return agent, adapter


def _final_text(text: str) -> str:
    registry = ToolRegistry()
    planner = ReActPlanner(ChatModel(FakeAdapter()), registry, stream=False)
    return planner.render_step(FinalAnswer(text)).text


def _snapshot_text() -> str:
    """A ReAct reply that calls the snapshot tool."""
    registry = ToolRegistry()
    planner = ReActPlanner(ChatModel(FakeAdapter()), registry, stream=False)
    call = Action("snapshot", {"input": ""})
    return planner.render_step(ToolCallBatch(Thought("look"), (call,))).text


class TestAToolResultsMedia:
    @pytest.mark.asyncio
    async def test_it_follows_its_observation_and_reads_back_from_the_log(self):
        media = frozenset({"image/png"})
        replies = [_snapshot_text(), _final_text("a chart")]
        agent, adapter = _react_agent(replies, Snapshot(), input_media=media)
        assert await agent.arun("chart?") == "a chart"
        (turn,) = [m for m in adapter.requests[1].messages if media_bytes(m)]
        assert media_bytes(turn) == (PNG,)
        assert '<observation tool="snapshot">' in turn.text and "image/png" in turn.text
        (commit,) = [c for c in _commits(agent.session_log) if c.kind == "observation"]
        assert isinstance(commit.content, Observation)
        assert commit.content.media == (MediaBlock("image/png", PNG),)
        later, again = _react_agent(
            [_final_text("again")], Snapshot(), input_media=media
        )
        later.session_log = agent.session_log
        assert await later.arun("and now?") == "again"
        assert (PNG,) in [media_bytes(m) for m in again.requests[0].messages]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "native, refused",
        [(False, "image/png"), (True, "renders observations as role 'tool' turns")],
    )
    async def test_a_pairing_that_cannot_carry_it_is_refused_before_any_model_call(
        self, native, refused
    ):
        agent, adapter = _react_agent(
            [_final_text("x")],
            Snapshot(),
            tool_calling=native,
            tool_results=native,
            input_media=frozenset({"image/png"} if native else ()),
        )
        if native:
            registry = agent.tool_executor.tool_registry
            agent.planner = MinimalNativePlanner(agent.llm, registry)
        with pytest.raises(ConfigurationError, match=refused):
            await agent.arun("chart?")
        assert adapter.requests == []


class TestTheUserTurnCommitsUpFront:
    @pytest.mark.asyncio
    async def test_the_first_planner_call_reads_the_user_turn_from_the_history(self):
        agent = _agent([FinalAnswer("done")])
        await agent.arun("go")
        assert _reads(agent) == [["go"]]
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
        stored = _commits(agent.session_log)[0].content
        assert isinstance(stored, Message)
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

    async def aplan(
        self, messages, request, *, step, generation_options
    ) -> Union[ToolCallBatch, FinalAnswer]:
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
        ["reply"] * 8,  # pyright: ignore[reportArgumentType]
        capabilities=fake_capabilities(
            streaming=False, input_media=frozenset({"image/png"})
        ),
    )
    model = ChatModel(adapter)
    agent = SimpleAgent(
        model,
        _RenderingPlanner(model, plans),
        tool_executor=ToolExecutor(registry),
        **options,
    )
    return agent, adapter


def _user_texts(adapter: FakeAdapter) -> List[str]:
    """The user turns' texts of the adapter's first request."""
    return [m.text for m in adapter.requests[0].messages if m.role == "user"]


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


class TestTheAgentWritesStatus:
    @pytest.mark.asyncio
    async def test_a_run_starts_running_and_ends_completed_with_the_final_commit(
        self,
    ):
        agent = _agent([_call("look"), FinalAnswer("done")])
        await agent.arun("go")
        assert _appends(agent.session_log) == [
            ["running", "user"],
            ["step", "observation", "Pending"],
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
        """A step whose call may have started runs it again: running alone, its observation, then the run."""
        agent = _agent([FinalAnswer("done")])
        await agent.session_log.append(
            [Status(SessionStatus.RUNNING), Commit("user", Message.user("first"))]
        )
        await agent.session_log.append(
            [
                Commit(
                    "step",
                    ToolCallBatch(
                        Thought("looking"), (Action("echo", {}, call_id="c1"),)
                    ),
                    call_ids=("c1",),
                )
            ]
        )
        assert agent.session_log.turn.unfinished
        assert await agent.arun("go", resume=True) == "done"
        assert _appends(agent.session_log) == [
            ["running", "user"],
            ["step"],
            ["running"],
            ["observation", "Pending"],
            ["step", "completed"],
        ]
        assert _reads(agent)[0][0] == "first"
        assert "go" not in _reads(agent)[0]

    @pytest.mark.asyncio
    async def test_resume_continues_a_turn_whose_step_settled_with_no_answer(self):
        """A settled tool step and no final answer: the recorded turn is the request."""
        agent = _agent([FinalAnswer("done")])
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
        assert not agent.session_log.turn.unfinished
        assert await agent.arun("go", resume=True) == "done"
        assert _appends(agent.session_log) == [
            ["running", "user"],
            ["step", "observation"],
            ["running"],
            ["step", "completed"],
        ]
        assert _reads(agent)[0] == [
            "first",
            "looking",
            observation_text("echo", "seen c1"),
        ]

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
        assert _reads(agent)[1] == ["go"]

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
        assert _reads(agent)[1] == ["first", "one", "first"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reset_first", [False, True], ids=["empty", "reset"])
    async def test_resume_with_no_user_turn_in_scope_is_a_plain_run(self, reset_first):
        agent = _agent([FinalAnswer("one"), FinalAnswer("done")])
        if reset_first:
            await agent.arun("first")
            await agent.session_log.reset()
        assert await agent.arun("go", resume=True) in ("one", "done")
        assert _reads(agent)[-1] == ["go"]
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
        agent = _agent([FinalAnswer("done")])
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
        assert _reads(agent)[-1][-2:] == [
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
        assert isinstance(note.content, Message)
        assert note.content.provenance is Provenance.CORRECTION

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
        assert _reads(agent)[-1] == ["first", "one", "third"]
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
        assert _reads(agent)[-1] == ["first", "one", "third"]
        assert _appends(agent.session_log)[-2] == ["Rewound", "running", "user"]
        history = [m.text for m in agent.transcript.messages]
        assert history == ["first", "one", "third", "two"]

    @pytest.mark.asyncio
    async def test_a_user_turn_a_caller_appended_to_the_log_stands(self):
        agent = _agent([FinalAnswer("done")])
        await agent.session_log.append(
            [Commit("user", Message.user("rule", importance="pinned"))]
        )
        await agent.arun("go")
        assert _reads(agent) == [["rule", "go"]]
        assert not any(isinstance(r, Rewound) for r in agent.session_log.records)

    @pytest.mark.asyncio
    async def test_resume_continues_a_bare_user_turn_a_cancel_left(self):
        """A run cancelled before its first step left a bare turn: a resume keeps it."""
        agent = _agent([FinalAnswer("done")])
        await agent.session_log.append(
            [Status(SessionStatus.RUNNING), Commit("user", Message.user("first"))]
        )
        await agent.arun("first", resume=True)
        assert _reads(agent) == [["first"]]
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
        assert [m.text for m in agent.transcript.messages] == [
            "first",
            "a",
            '<observation tool="echo">\necho a\n</observation>',
            "The previous request ended without an answer. The next message is a "
            "new request.",
            "third",
            "done",
        ]


class TestTheAgentTakesALogAtConstruction:
    def test_a_session_log_passed_is_the_agents(self):
        log = SessionLog()
        agent = _agent([], session_log=log)
        assert agent.session_log is log

    @pytest.mark.asyncio
    async def test_the_agent_binds_its_bus_to_the_log_passed(self):
        log = SessionLog()
        agent = _agent([], session_log=log)
        heard: List[Commit] = []
        agent.events.subscribe(Commit, heard.append)
        await log.append([Commit("user", Message.user("hi"))])
        (record,) = heard
        assert isinstance(record.content, Message) and record.content.text == "hi"

    @pytest.mark.parametrize("value", [object(), "log"])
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
        assert (
            TranscriptView(again, agent.planner).messages == agent.transcript.messages
        )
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
        assert [m.text for m in second.transcript.messages] == ["a", "one", "b", "two"]
        assert [
            m.text
            for m in TranscriptView(
                await SessionLog.open(store, "job-7"), second.planner
            ).messages
        ] == [
            "a",
            "one",
            "b",
            "two",
        ]


class _Recording(Compactor):
    """Records each ask and each bind; drops the oldest group past keep groups."""

    @property
    def id(self) -> str:
        return "recording"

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

    async def aplan(
        self, messages, request, *, step, generation_options
    ) -> Union[ToolCallBatch, FinalAnswer]:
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
        tool_executor=ToolExecutor(registry),
        compactor=compactor,
    )


class TestTheAgentCompactsOncePerStep:
    def test_with_no_compactor_the_agent_holds_none(self):
        assert _agent([]).compactor is None

    @pytest.mark.parametrize("compactor", [object(), "window"])
    def test_a_compactor_that_is_not_a_compactor_is_refused(self, compactor):
        with pytest.raises(ConfigurationError, match="SimpleAgent takes a Compactor"):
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
        await agent.session_log.append([Commit("step", FinalAnswer("older"))])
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


class TestTheAgentTakesNoMemory:
    def test_an_agent_given_no_log_holds_a_fresh_one_of_its_own(self):
        first, second = _agent(), _agent()
        assert type(first.session_log) is SessionLog
        assert first.session_log.records == ()
        assert first.session_log is not second.session_log
        assert first.session_log.session_id != second.session_log.session_id
        assert first.compactor is None

    @pytest.mark.asyncio
    async def test_a_run_commits_to_the_log_the_agent_holds(self):
        agent = _agent([FinalAnswer("done")])
        log = agent.session_log
        assert await agent.arun("hi") == "done"
        assert agent.session_log is log
        assert [m.text for m in agent.transcript.messages] == ["hi", "done"]

    def test_none_is_refused_as_the_agents_log(self):
        agent = _agent()
        log = agent.session_log
        with pytest.raises(ConfigurationError, match="SessionLog"):
            agent.session_log = None  # pyright: ignore[reportAttributeAccessIssue]
        assert agent.session_log is log

    @pytest.mark.parametrize("value", [SessionLog(), 5])
    def test_an_argument_after_the_planner_is_refused_by_position(self, value):
        with pytest.raises(TypeError, match="positional"):
            SimpleAgent(
                ChatModel(ScriptedAdapter([])),
                _ScriptPlanner([]),
                value,  # pyright: ignore[reportCallIssue]
            )

    @pytest.mark.parametrize("keyword", ["memory", "stateless"])
    def test_memory_and_stateless_are_not_keywords(self, keyword):
        with pytest.raises(TypeError, match=keyword):
            _agent(**{keyword: True})  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize("value", [0, -1, True, 2.0, "3", None])
    def test_max_steps_that_is_not_an_exact_int_of_at_least_one_is_refused(self, value):
        with pytest.raises(ConfigurationError, match="max_steps"):
            _agent(max_steps=value)

    def test_max_steps_of_one_is_taken(self):
        assert _agent(max_steps=1).max_steps == 1
