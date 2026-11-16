# tests/modules/agent/test_pause_proofs.py
"""What a pause promises, as rows over an agent builder and a store.

Each proof is a function of a build, which makes the agent of a session on a
FileSessionStore, and of the store. Every row runs twice: resumed by the agent
that paused, and by one built again over the same store as a later process
builds it. One test resumes in a real child process. The build's models answer
from what each request holds, so a rebuilt model answers as the first did, and
each request is kept as the JSON of its messages and its merged options, the
bytes a provider is sent. Two differences are excluded by name: a later
process's tool with no run_state, and a max_tokens a length retry raised.
"""

import asyncio
import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Tuple, Union

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.config import settings_overlay
from fairlib.core.errors import InvalidAgentInputError
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.model_events import ModelRequest
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import Answered, NeedsInput, Pending, ResumeInput
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SessionStatus
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.core.recorded_run import _Policy, _yes_to, final
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.modules.agent.test_agent_authorizers import PATIENCE, _Probe
from tests.modules.agent.test_pause import _asks_the_writer, _Writer
from tests.scripted_channel import ScriptedChannel, no, yes

Seen = List[Tuple[str, str, Any]]
Build = Callable[..., Awaitable[SimpleAgent]]

_OPTIONS = {"seed": 7}
_ROOT = Path(__file__).resolve().parents[3]


def _wire(request: ModelRequest) -> str:
    return json.dumps(
        [[m.to_dict() for m in request.messages], dict(request.options)],
        sort_keys=True,
        default=repr,
    )


def _turn(*calls: Tuple[str, Dict[str, str]]) -> str:
    actions = [{"tool_name": name, "tool_input": value} for name, value in calls]
    return json.dumps({"thought": "t", "actions": actions})


def _reply(request: ModelRequest) -> Any:
    """Three calls, the counter once more, then the answer; under a max_tokens of 32 the first is cut."""
    seen = sum(
        m.text.count('<observation tool="')
        for m in request.messages
        if m.role != "system"
    )
    if seen == 0 and request.options.get("max_tokens") == 32:
        return Message.assistant(
            '{"thought"', usage=Usage(done_reason=DoneReason.LENGTH)
        )
    if seen == 0:
        return _turn(
            ("counter", {"input": "a"}),
            ("writer", {"input": "b"}),
            ("worker", {"subtask": "c"}),
        )
    if seen == 3:
        return _turn(("counter", {"input": "d"}))
    return _turn(("final_answer", {"text": "done"}))


class _Counter(_Probe):
    """Answers how many calls this instance has run, keeping nothing across a process."""

    name = "counter"

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    async def acall(self, tool_input: Any, context: Any) -> Any:
        self.count += 1
        return await super().acall(type(tool_input)(input=str(self.count)), context)


class _KeptCounter(_Counter):
    async def run_state(self) -> Any:
        return self.count

    async def restore_run_state(self, state: Any) -> None:
        self.count = state


class _Recording(_Writer):
    """A writer that notes, as it runs, whether the log holds a Yes to what its call asked."""

    def __init__(self, store: FileSessionStore, session: str, seen: Seen) -> None:
        super().__init__()
        self._store, self._session, self._seen = store, session, seen

    async def acall(self, tool_input: Any, context: Any) -> Any:
        records = await self._store.read(self._session)
        asked = {
            request.request_id
            for pending in records
            if type(pending) is Pending
            for call in pending.calls
            if call.call_id == context.call_id
            for request in call.requests
        }
        recorded = any(
            type(r) is Answered and r.request_id in asked and r.response.allowed
            for r in records
        )
        self._seen.append(("writer", self._session, recorded))
        return await super().acall(tool_input, context)


def _model(kind: str, session: str, seen: Seen, reply: Callable[..., Any]) -> ChatModel:
    def answer(request: ModelRequest) -> Any:
        seen.append((kind, session, _wire(request)))
        return reply(request)

    capabilities = fake_capabilities(streaming=False)
    return ChatModel(FakeAdapter(answer, capabilities=capabilities, refusal="none"))


async def _build(
    store: FileSessionStore,
    session: str,
    *,
    seen: Seen,
    channel: Any = None,
    keeps_state: bool = True,
) -> SimpleAgent:
    """The agent of session: a counter, a writer the policy asks for, and a worker."""
    worker_llm = _model("worker", session, seen, lambda request: final("worked"))
    worker_registry = ToolRegistry()
    worker = SimpleAgent(
        llm=worker_llm,
        planner=ReActPlanner(
            llm=worker_llm, tool_registry=worker_registry, stream=False
        ),
        tool_executor=ToolExecutor(worker_registry),
        stream=False,
    )
    registry = ToolRegistry()
    for tool in (
        _KeptCounter() if keeps_state else _Counter(),
        _Recording(store, session, seen),
        WorkerAgentTool(worker, name="worker", description="Delegates."),
    ):
        registry.register_tool(tool)
    manager = SecurityManager(
        LocalWorkspace(),
        authorizers=[_Policy("asks", [], _asks_the_writer)],
        input_channel=channel,
    )
    llm = _model("planner", session, seen, _reply)
    planner = ReActPlanner(
        llm=llm, tool_registry=registry, max_actions_per_turn=3, stream=False
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry, manager),
        session_log=await SessionLog.open(store, session),
        stream=False,
    )


def _in_one_process(build: Build) -> Build:
    """A build that gives the agent it made before for a session it has built."""
    agents: Dict[str, SimpleAgent] = {}

    async def built(store: FileSessionStore, session: str, **options: Any) -> Any:
        if session not in agents:
            agents[session] = await build(store, session, **options)
        return agents[session]

    return built


async def _unpaused(
    build: Build, store: FileSessionStore, seen: Seen, **arun: Any
) -> Any:
    """The same run with a person there to say yes, so nothing pauses."""
    agent = await build(store, "reference", seen=seen, channel=ScriptedChannel(yes))
    return await agent.arun("go", **arun)


async def _resumed(
    build: Build,
    store: FileSessionStore,
    seen: Seen,
    session: str = "run",
    answer: Callable[..., Any] = yes,
    **arun: Any,
) -> Tuple[Union[str, NeedsInput], Any]:
    """Pause the run with nobody there, then answer every request through the agent the build gives next."""
    waiting = await (await build(store, session, seen=seen)).arun("go", **arun)
    resumer = await build(store, session, seen=seen)
    answers = ResumeInput(tuple(answer(r) for r in resumer.session_log.pending))
    return waiting, await resumer.arun(answers)


def _sent(seen: Seen, session: str) -> List[Tuple[str, str]]:
    return [(kind, wire) for kind, s, wire in seen if s == session and kind != "writer"]


async def every_request_after_a_resume_is_the_unpaused_runs(
    build: Build, store: FileSessionStore
) -> None:
    """The planner's and a worker's requests carry the bytes, options merged, of the run with no pause."""
    seen: Seen = []
    assert await _unpaused(build, store, seen, generation_options=_OPTIONS) == "done"
    waiting, answer = await _resumed(build, store, seen, generation_options=_OPTIONS)
    assert (type(waiting), answer) == (NeedsInput, "done")
    sent = _sent(seen, "run")
    assert [kind for kind, _ in sent] == ["planner", "worker", "planner", "planner"]
    assert sent == _sent(seen, "reference")
    assert all(json.loads(wire)[1]["seed"] == 7 for _, wire in sent)


async def a_raised_max_tokens_stays_raised_for_a_worker(
    build: Build, store: FileSessionStore
) -> None:
    """Excluded by name: a max_tokens a length retry raised reaches the resumed worker raised."""
    seen: Seen = []
    options = {"max_tokens": 32}
    with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
        assert await _unpaused(build, store, seen, generation_options=options) == "done"
        await _resumed(build, store, seen, generation_options=options)
    run, reference = _sent(seen, "run"), _sent(seen, "reference")
    worker = [kind for kind, _ in run].index("worker")
    assert [i for i, pair in enumerate(zip(run, reference)) if pair[0] != pair[1]] == [
        worker
    ]
    tokens = [json.loads(sent[worker][1])[1]["max_tokens"] for sent in (run, reference)]
    assert tokens == [96, 32]


async def no_tool_runs_without_the_decision_recorded_for_it(
    build: Build, store: FileSessionStore
) -> None:
    """A Yes runs the writer once with its Yes in the log; a No never runs it."""
    seen: Seen = []
    for session, answer in (("yes", yes), ("no", no)):
        _, done = await _resumed(build, store, seen, session=session, answer=answer)
        assert done == "done"
    assert [(s, ok) for kind, s, ok in seen if kind == "writer"] == [("yes", True)]


async def a_rewind_to_a_paused_position_brings_the_pause_back(
    build: Build, store: FileSessionStore
) -> None:
    """After the resume ends, a rewind to the pause reads paused again and refuses a new goal."""
    seen: Seen = []
    paused = await build(store, "run", seen=seen)
    waiting = await paused.arun("go")
    assert isinstance(waiting, NeedsInput)
    at = paused.session_log.position
    assert await (await build(store, "run", seen=seen)).arun(_yes_to(waiting)) == "done"
    await (await build(store, "run", seen=seen)).session_log.rewind(at)
    again = await build(store, "run", seen=seen)
    log = again.session_log
    assert (log.status, log.pending) == (SessionStatus.PAUSED, waiting.requests)
    with pytest.raises(InvalidAgentInputError, match="abandon"):
        await again.arun("new")


@pytest.mark.parametrize("later", [False, True], ids=["same_process", "later_process"])
@pytest.mark.parametrize(
    "proof",
    [
        every_request_after_a_resume_is_the_unpaused_runs,
        a_raised_max_tokens_stays_raised_for_a_worker,
        no_tool_runs_without_the_decision_recorded_for_it,
        a_rewind_to_a_paused_position_brings_the_pause_back,
    ],
)
def test_a_pause_proof(proof: Any, later: bool, tmp_path: Path) -> None:
    build = _build if later else _in_one_process(_build)
    asyncio.run(
        asyncio.wait_for(proof(build, FileSessionStore(tmp_path)), 6 * PATIENCE)
    )


def test_a_later_process_tool_with_no_run_state_restarts_by_name(
    tmp_path: Path,
) -> None:
    """Excluded by name: the counter keeps no state, so the request after its next call differs."""
    seen: Seen = []
    store = FileSessionStore(tmp_path)

    async def run() -> None:
        await _unpaused(partial(_build, keeps_state=False), store, seen)
        await _resumed(partial(_build, keeps_state=False), store, seen)

    asyncio.run(asyncio.wait_for(run(), 6 * PATIENCE))
    run_sent, reference = _sent(seen, "run"), _sent(seen, "reference")
    assert [a == b for a, b in zip(run_sent, reference)] == [True, True, True, False]
    last = [
        json.loads(sent[-1][1])[0][-1]["content"][0]["text"]
        for sent in (run_sent, reference)
    ]
    assert [text.splitlines()[1] for text in last] == ["1", "2"]


def _resume_in_child(root: str) -> None:
    """Resume session run on the store at root with a Yes to all it waits on, and print what was seen."""

    async def resume() -> Seen:
        seen: Seen = []
        agent = await _build(FileSessionStore(root), "run", seen=seen)
        await agent.arun(_yes_to(NeedsInput(agent.session_log.pending)))
        return seen

    print(json.dumps(asyncio.run(asyncio.wait_for(resume(), 6 * PATIENCE))))


def test_a_resume_in_another_process_sends_the_unpaused_runs_requests(
    tmp_path: Path,
) -> None:
    seen: Seen = []
    store = FileSessionStore(tmp_path)

    async def pause() -> None:
        await _unpaused(_build, store, seen, generation_options=_OPTIONS)
        paused = await _build(store, "run", seen=seen)
        await paused.arun("go", generation_options=_OPTIONS)

    asyncio.run(asyncio.wait_for(pause(), 6 * PATIENCE))
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\nfrom tests.modules.agent.test_pause_proofs import "
            "_resume_in_child\n_resume_in_child(sys.argv[1])",
            str(tmp_path),
        ],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert child.returncode == 0, child.stderr[-2000:]
    seen += [tuple(entry) for entry in json.loads(child.stdout.splitlines()[-1])]
    assert _sent(seen, "run") == _sent(seen, "reference")
    assert [(s, ok) for kind, s, ok in seen if kind == "writer"] == [
        ("reference", False),
        ("run", True),
    ]
