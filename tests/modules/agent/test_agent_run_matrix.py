# tests/modules/agent/test_agent_run_matrix.py
"""The agent-run matrix: SimpleAgent over its runnable planner, compactor and model levels crossed, every other pair of levels on a runnable row, free of models.

Each row of ROWS names one level of each factor, and each cell runs one
scenario on it; REFUSED holds one pairing per cause the agent refuses. The
planners are ReActPlanner in its JSON (two calls a turn) and key-value
forms, MinimalPlanner and MinimalNativePlanner; the models a ScriptedAdapter
declaring the least, one declaring native tool turns and image input, and
OpenAIAdapter on a fake client. The oracle reads only what every planner
shares: the answer the script gives, one settled call per scripted call and
one step per scripted step of calls, a parse failure and a cut step each
read as their own kind, every request a well-formed tool turn, one model
call per scripted reply, streamed when the planner streams, each run's
start and end, a compaction by the cell's compactor when the long session
runs under one, no failed compaction and no loop-guard trip, and the typed
outcome of a refused pairing or a failed model.

The data paths run a row's session interrupted, by a reopen of its log after
a move on it, a crash or a pause, and compare it with the session run whole:
the answer, the requests from the interruption on, the view and the records.
They cross every row with this process's logs, a RAG tool's levels and the
shipped stores pairwise, and a JobRunner over each job and session store.
"""

import asyncio
import dataclasses
import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional, Sequence, Tuple

import pytest

from fairlib.conformance._runner import Asker
from fairlib.conformance._with_partners import calls
from fairlib.conformance.partners import (
    MinimalAgent,
    MinimalCompactor,
    MinimalContextProvider,
    MinimalCostLedger,
    MinimalDurableExecutor,
    MinimalEmbedder,
    MinimalInputChannel,
    MinimalJobStore,
    MinimalNativePlanner,
    MinimalPlanner,
    MinimalRetriever,
    MinimalScorer,
    MinimalSessionStore,
    MinimalTool,
    MinimalToolSource,
    MinimalVectorStore,
    MinimalWorkspace,
    ScriptedAdapter,
    minimal_action_verifier,
    minimal_grounded_context_builder,
    minimal_post_tool_hook,
    minimal_pre_model_hook,
    minimal_pricing,
)
from fairlib.core.budget import CostBudget
from fairlib.core.chat_model import ChatModel
from fairlib.core.config import settings_overlay
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    FairlibError,
    MaxStepsExceeded,
)
from fairlib.core.events import (
    AgentRunEndEvent,
    AgentRunStartEvent,
    CompactionFailedEvent,
    LoopGuardTrippedEvent,
    MemorySummarizedEvent,
    ModelInvocationEvent,
    ModelStreamStartEvent,
    PlannerParseErrorEvent,
    ToolCallPostEvent,
)
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.lifecycle_hooks import LifecycleHooks
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    DoneReason,
    Message,
    ToolCallBlock,
    Usage,
    tool_turn_violation,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import InputResponse, NeedsInput, ResumeInput
from fairlib.core.sqlite_session_store import SqliteSessionStore
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import Document, JobStatus, ToolCallContext
from fairlib.core.work_queue import WorkQueue
from fairlib.modules.action.tools.rag_tool import RAGQueryTool
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.compactors import SummarizingCompactor, WindowCompactor
from fairlib.modules.memory.grounding import numbered_sources
from fairlib.modules.memory.retriever import SimpleRetriever
from fairlib.modules.memory.retriever_rerank import CrossEncoderRerankingRetriever
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.modules.orchestration.file_job_store import FileJobStore
from fairlib.modules.orchestration.job_runner import JobRunner
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.media_tool import Snapshot


def _table(lines: str) -> Tuple[Tuple[str, ...], ...]:
    return tuple(tuple(line.split()) for line in lines.strip().splitlines())


# planner compactor model stream tool security extras
ROWS = _table(
    """
json none least stream source open hooks
json none rich stream worker open budget
json none openai once source asker budget
json window least once worker minimal none
json window rich once source asker none
json window openai once worker open none
json summary least once source asker none
json summary rich stream media open hooks
json summary openai once tool asker budget
json minimal least once source local hooks
json minimal rich stream media local none
json minimal openai stream tool open none
kv none least once tool open hooks
kv none rich stream tool local budget
kv none openai stream source asker budget
kv window least once source open budget
kv window rich once tool minimal none
kv window openai stream worker local none
kv summary least once source asker none
kv summary rich stream source open budget
kv summary openai stream source local budget
kv minimal least stream tool open budget
kv minimal rich stream source minimal none
kv minimal openai once tool asker hooks
text none least once source minimal hooks
text none rich once media minimal none
text none openai once tool asker hooks
text window least once source local budget
text window rich once source local hooks
text window openai once tool minimal hooks
text summary least once worker asker hooks
text summary rich once media minimal budget
text summary openai once source asker budget
text minimal least once tool open budget
text minimal rich once source open hooks
text minimal openai once source local budget
native none rich once source asker none
native window rich once tool minimal hooks
native summary rich once source local hooks
native minimal rich once tool local none
native minimal rich once worker open budget
kv window rich stream media asker hooks
"""
)
# One pairing per refusal cause: a native planner on a model declaring no tool
# turns, media under a native planner, and media for a model reading none.
REFUSED = _table(
    """
native none least once tool open none
native none rich once media open none
text none least once media open none
"""
)

ANSWER = "Done."
BAD = "bad"
PAUSE = "pause"
# The step a reply states: an answer, calls on these inputs, the same cut off
# by the output budget, or what no planner reads.
SCENARIOS: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    "answer_only": (("answer",),),
    "one_tool_then_answer": (("call", "a"), ("answer",)),
    "batch_where_declared": (("call", "a", "b"), ("answer",)),
    "parse_failure_then_retry": (("garbage",), ("answer",)),
    "length_cut_step": (("cut", "a"), ("answer",)),
    "tool_failure_observed": (("call", BAD), ("answer",)),
    "degraded_model_propagates": (("degraded",),),
    "long_session_compacts": (*(("call", f"x{i}") for i in range(6)), ("answer",)),
    "pause_then_resume": (("call", PAUSE), ("answer",)),
}
_TOOL_NAMES = {
    "tool": "minimal_echo",
    "source": "minimal_echo",
    "media": "snapshot",
    "rag": RAGQueryTool.name,
}
CUT = Usage(prompt_tokens=1, completion_tokens=1, done_reason=DoneReason.LENGTH)


def _applies(row: Tuple[str, ...], scenario: str) -> bool:
    if scenario == "batch_where_declared":
        return row[0] in ("json", "native")
    if scenario == "parse_failure_then_retry":
        return row[0] != "native"
    return scenario != "pause_then_resume" or row[5] == "asker"


def _input(tool: str, text: str) -> Dict[str, Any]:
    """The tool's input for text: BAD is one it fails on, and a media call names its media type."""
    if tool.startswith("rag"):
        return {"query": text}
    if tool == "worker":
        return {} if text == BAD else {"subtask": text}
    if tool == "media":
        text = {BAD: "text/plain", PAUSE: ""}.get(text, "image/png")
    return {"input": "" if text == BAD else text}


def _written(row: Tuple[str, ...], step: Tuple[str, ...]) -> Any:
    """The reply stating step in the form the row's planner asks; a step no planner reads is not one.

    A ReAct planner on a model that takes a response schema asks for its JSON
    action object whatever its reply format.
    """
    planner, tool = row[0], row[4]
    if planner == "kv" and row[2] == "openai":
        planner = "json_one"
    if step[0] not in ("answer", "call", "cut"):
        return "Not a step."
    name = _TOOL_NAMES.get(tool.split("-")[0], tool)
    inputs = [_input(tool, text) for text in step[1:]]
    if planner == "native":
        if step[0] == "answer":
            return Message.assistant(ANSWER)
        blocks = (ToolCallBlock(f"call_{i}", name, x) for i, x in enumerate(inputs))
        return Message("assistant", tuple(blocks))
    if step[0] == "answer":
        name, inputs = FINAL_ANSWER_TOOL, [{"text": ANSWER}]
    if planner == "text":
        return f"ANSWER\n{ANSWER}" if step[0] == "answer" else calls(name, inputs[0])
    if planner == "kv":
        return f"Thought: t\nAction:\ntool_name: {name}\ntool_input: {json.dumps(inputs[0])}"
    actions = [{"tool_name": name, "tool_input": x} for x in inputs]
    if planner == "json_one":
        return json.dumps({"thought": "t", "action": actions[0]})
    return json.dumps({"thought": "t", "actions": actions})


def _replies(
    row: Tuple[str, ...], steps: Sequence[Tuple[str, ...]]
) -> List[Tuple[str, Any]]:
    """Each step's kind and the reply stating it for the row."""
    return [(step[0], _written(row, step)) for step in steps]


def _scripted(kind: str, reply: Any) -> Any:
    """What a ScriptedAdapter answers for one reply of the given step kind."""
    if kind == "degraded":
        return DegradedResponse.for_kind(
            DegradedResponse.Kind.AUTH, "invalid api key", provider="scripted"
        )
    if kind != "cut":
        return reply
    if type(reply) is str:
        return Message.assistant(reply, usage=CUT)
    return dataclasses.replace(reply, usage=CUT)


def _model(
    level: str,
    replies: List[Tuple[str, Any]],
    requests: List[Any],
    crash_after: Optional[int] = None,
) -> ChatModel:
    """The row's model on (step kind, reply) pairs, recording each request it prepares into requests.

    With crash_after, the request after that many dies as a killed process would.
    """
    if level == "openai":
        import openai

        from tests.modules.mal.openai_fake import (
            completion,
            openai_adapter,
            status_error,
            streamed,
        )

        pending = list(replies)

        async def create(**arguments: Any) -> Any:
            kind, text = pending.pop(0)
            if kind == "degraded":
                raise status_error(openai.AuthenticationError, 401, "invalid api key")
            finish = "length" if kind == "cut" else "stop"
            return (streamed if arguments.get("stream") else completion)(text, finish)

        adapter: Any = openai_adapter(create)
    else:
        rich = fake_capabilities(
            tool_calling=True, tool_results=True, input_media=frozenset({"image/png"})
        )
        adapter = ScriptedAdapter(
            [_scripted(kind, reply) for kind, reply in replies],
            capabilities=rich if level == "rich" else None,
        )
    prepare = adapter.prepare

    def recorded(request: Any, *, stream: bool) -> Any:
        if len(requests) == crash_after:
            raise asyncio.CancelledError()
        requests.append(request)
        return prepare(request, stream=stream)

    adapter.prepare = recorded
    return ChatModel(adapter)


async def _dies(tool_input: Any, context: ToolCallContext) -> NoReturn:
    """A crash: the call it stands in for raises CancelledError."""
    raise asyncio.CancelledError()


def _agent(
    row: Tuple[str, ...],
    model: ChatModel,
    session_log: Optional[SessionLog] = None,
    crash_in_call: bool = False,
    built: Optional[AbstractTool] = None,
) -> SimpleAgent:
    """The agent the row names on session_log, building only the levels it names.

    built is the tool a RAG level names. With crash_in_call, its tool's call
    dies as a killed process would.
    """
    planner, compactor, _, stream, tool, security, extras = row
    registry = ToolRegistry()
    if built is None:
        built = (
            Snapshot()
            if tool == "media"
            else WorkerAgentTool(MinimalAgent(), name="worker", description="Works.")
            if tool == "worker"
            else MinimalTool()
        )
    if crash_in_call:
        built.acall = _dies
    if tool == "source":
        registry.add_source(MinimalToolSource([built]))
    else:
        registry.register_tool(built)
    streams = stream == "stream"
    planners = {
        "json": lambda: ReActPlanner(
            model, registry, max_actions_per_turn=2, stream=streams
        ),
        "kv": lambda: ReActPlanner(
            model, registry, reply_format=ReplyFormat.KEY_VALUE, stream=streams
        ),
        "text": lambda: MinimalPlanner(model, registry),
        "native": lambda: MinimalNativePlanner(model, registry),
    }
    summary = "A summary of the earlier turns."
    compactors = {
        "none": lambda: None,
        "window": lambda: WindowCompactor(4),
        "summary": lambda: SummarizingCompactor(ChatModel(FakeAdapter(summary)), 4, 2),
        "minimal": MinimalCompactor,
    }
    manager = None
    if security != "open":
        asks = security == "asker"
        manager = SecurityManager(
            LocalWorkspace() if security == "local" else MinimalWorkspace(),
            authorizers=[Asker("asker", "May it go on?", only=_input(tool, PAUSE))]
            if asks
            else (),
            input_channel=MinimalInputChannel() if asks else None,
        )
    keywords = {
        "none": dict,
        "hooks": lambda: {
            "context_providers": [MinimalContextProvider()],
            "lifecycle_hooks": LifecycleHooks(
                pre_model=minimal_pre_model_hook, post_tool=minimal_post_tool_hook
            ),
            "action_verifier": minimal_action_verifier,
        },
        "budget": lambda: {
            "budget": CostBudget(pricing=minimal_pricing, ledger=MinimalCostLedger()),
            "durable_executor": MinimalDurableExecutor(),
        },
    }
    return SimpleAgent(
        model,
        planners[planner](),
        tool_executor=ToolExecutor(registry, manager),
        stream=streams,
        compactor=compactors[compactor](),
        # Every media call names image/png, so its repeats are not loops.
        repeated_call_threshold=0 if tool == "media" else None,
        session_log=session_log,
        **keywords[extras](),
    )


async def _ran(
    row: Tuple[str, ...], scenario: str
) -> Tuple[List[Any], List[Any], List[Any], Optional[SimpleAgent]]:
    """Each outcome of the cell's runs, every event the agent's bus carried, every request its model prepared, and the agent."""
    requests: List[Any] = []
    model = _model(row[2], _replies(row, SCENARIOS[scenario]), requests)
    events: List[Any] = []
    outcomes: List[Any] = []
    agent = None
    try:
        agent = _agent(row, model)
        agent.events.subscribe_all(events.append)
        outcome = await asyncio.wait_for(agent.arun("Do the task."), 10)
        while type(outcome) is NeedsInput:
            outcomes.append(outcome)
            answers = (InputResponse(r.request_id, True) for r in outcome.requests)
            outcome = await asyncio.wait_for(
                agent.arun(ResumeInput(tuple(answers))), 10
            )
        outcomes.append(outcome)
    except FairlibError as exc:
        outcomes.append(exc)
    return outcomes, events, requests, agent


CELLS = [(row, s) for row in ROWS for s in SCENARIOS if _applies(row, s)]
CELLS += [(row, "answer_only") for row in REFUSED]


@pytest.mark.parametrize(
    ("row", "scenario"), CELLS, ids=[f"{' '.join(r)}-{s}" for r, s in CELLS]
)
def test_every_cell_runs_as_its_script_says(
    row: Tuple[str, ...], scenario: str
) -> None:
    if row[2] == "openai":
        pytest.importorskip("openai")
    outcomes, events, requests, agent = asyncio.run(_ran(row, scenario))

    def of(kind: type) -> List[Any]:
        return [e for e in events if type(e) is kind]

    invoked = [e for e in of(ModelInvocationEvent) if e.provider != "fake"]
    if row in REFUSED:
        assert (type(outcomes[-1]), invoked) == (ConfigurationError, []), outcomes
        return
    script = SCENARIOS[scenario]
    if scenario == "degraded_model_propagates":
        assert type(outcomes[-1]) is DegradedResponse, outcomes
    else:
        assert outcomes[-1] == ANSWER, outcomes
    assert [type(o) for o in outcomes[:-1]] == [NeedsInput] * (
        scenario == "pause_then_resume"
    )
    called = [step for step in script if step[0] == "call"]
    posts = [p for p in of(ToolCallPostEvent) if not p.paused]
    assert len(posts) == sum(len(step) - 1 for step in called)
    assert len({p.step for p in posts}) == len(called)
    assert all(p.succeeded is (scenario != "tool_failure_observed") for p in posts)
    assert [e.truncated for e in of(PlannerParseErrorEvent)] == {
        "parse_failure_then_retry": [False],
        "length_cut_step": [True],
    }.get(scenario, [])
    assert [tool_turn_violation(r.messages) for r in requests] == [None] * len(requests)
    assert len(invoked) == len(script)
    assert len(of(ModelStreamStartEvent)) == len(invoked) * (row[3] == "stream")
    assert len(of(AgentRunStartEvent)) == len(of(AgentRunEndEvent)) == len(outcomes)
    assert of(CompactionFailedEvent) == of(LoopGuardTrippedEvent) == []
    if scenario == "long_session_compacts" and row[1] != "none":
        assert agent is not None and agent.compactor is not None
        assert {e.compactor_id for e in of(MemorySummarizedEvent)} == {
            agent.compactor.id
        }


ONE = SCENARIOS["one_tool_then_answer"]
TWO = (("call", "b"), ("answer",))
PAUSES = SCENARIOS["pause_then_resume"]
# Each data path: the first agent's turns as (goal, steps), the move it ends on,
# and the steps of the last turn. Uninterrupted, one agent runs it all; else a
# second agent runs the last turn on the log reopened from its store, resuming
# a turn a crash ended or answering the one a pause ended. A crash inside a
# call loses its step, so the second agent plans that step again.
DATA_PATHS = {
    "reopen_between_turns": ((("One.", ONE),), "", ("Two.", TWO)),
    "rewind_then_reopen": ((("One.", ONE), ("Three.", ONE)), "rewind", ("Two.", TWO)),
    "reset_then_reopen": ((("One.", ONE),), "reset", ("Two.", TWO)),
    "compact_purge_reopen": (
        (("One.", SCENARIOS["long_session_compacts"]),),
        "purge",
        ("Two.", TWO),
    ),
    "fork_then_open": ((("One.", ONE),), "fork", ("Two.", TWO)),
    "crash_then_resume": ((("One.", ONE[:1]),), "crash", ("One.", TWO)),
    "crash_in_call": ((("One.", ONE[:1]),), "crash_in_call", ("One.", TWO)),
    "pause_fresh_resume": ((("One.", ONE[:1] + PAUSES[:1]),), "pause", ("", ONE[1:])),
}
_STORES = {
    # The in-process log never reopens, so its cells check a fresh agent on
    # the live log.
    "memory": lambda tmp: None,
    "minimal": lambda tmp: MinimalSessionStore(),
    "file": lambda tmp: FileSessionStore(tmp / "sessions"),
    "sqlite": lambda tmp: SqliteSessionStore(tmp / "sessions.db"),
}


async def _knowledge(level: str, tmp: Path) -> RAGQueryTool:
    """The RAG tool a level names, over a store holding the passages the calls ask for, one each."""
    _, store, retriever, grounder = level.split("-")
    if store == "faiss":
        from fairlib.modules.memory.vector_faiss import FaissVectorStore

        vectors = FaissVectorStore(MinimalEmbedder(), str(tmp / "faiss"))
    else:
        vectors = {"minimal": MinimalVectorStore, "memory": InMemoryVectorStore}[store](
            MinimalEmbedder()
        )
    await vectors.aadd_documents([Document(text) for text in ("a", "b", PAUSE)])
    base = (
        SimpleRetriever(vectors) if retriever == "simple" else MinimalRetriever(vectors)
    )
    if retriever == "rerank":
        base = CrossEncoderRerankingRetriever(base, MinimalScorer())
    grounders = {
        "numbered": numbered_sources,
        "minimal": minimal_grounded_context_builder,
    }
    return RAGQueryTool(base, top_k=1, grounder=grounders[grounder])


async def _session(
    row: Tuple[str, ...], path: str, kind: str, tmp: Path, interrupted: bool
) -> Tuple[Any, List[List[Any]], SimpleAgent]:
    """The path's session on a log of kind: its answer, each agent's requests, and the last agent on the log read back."""
    turns, move, (goal, last) = DATA_PATHS[path]
    tmp.mkdir()
    store = _STORES[kind](tmp)
    cut = move if interrupted and move.startswith("crash") else ""
    steps = [step for _, script in turns for step in script]
    requests: List[List[Any]] = [[], []]

    async def build(
        model: ChatModel, log: Optional[SessionLog], crash_in_call: bool
    ) -> SimpleAgent:
        rag = row[4].startswith("rag")
        built = await _knowledge(row[4], tmp) if rag else None
        return _agent(row, model, log, crash_in_call, built)

    replies = _replies(row, [*steps, *([] if interrupted else last)])
    model = _model(row[2], replies, requests[0], 1 if cut == "crash" else None)
    log = None if store is None else await SessionLog.open(store, "s")
    agent = await build(model, log, cut == "crash_in_call")
    marks = []
    outcome: Any = None
    try:
        for text, _ in turns:
            outcome = await asyncio.wait_for(agent.arun(text), 10)
            marks.append(agent.session_log.position)
    except asyncio.CancelledError:
        if not cut:
            raise
    else:
        assert not cut, "the run did not crash"
    log = agent.session_log
    if move == "rewind":
        await log.rewind(marks[0])
    elif move == "reset":
        await log.reset()
    elif move == "purge":
        view = agent.transcript.messages
        await log.purge()
        assert agent.transcript.messages == view
    elif move == "fork":
        log = await log.fork("t", log.position)
    if interrupted:
        if store is not None:
            log = await SessionLog.open(store, log.session_id)
        again = steps[-1:] if move == "crash_in_call" else []
        replies = _replies(row, [*again, *last])
        agent = await build(_model(row[2], replies, requests[1]), log, False)
    agent.session_log = log
    if move == "pause":
        answers = (InputResponse(r.request_id, True) for r in outcome.requests)
        outcome = await asyncio.wait_for(agent.arun(ResumeInput(tuple(answers))), 10)
    elif interrupted or not move.startswith("crash"):
        outcome = await asyncio.wait_for(agent.arun(goal, resume=bool(cut)), 10)
    if store is not None:
        agent.session_log = await SessionLog.open(store, log.session_id)
    return outcome, requests, agent


def _documents(agent: SimpleAgent) -> List[Dict[str, Any]]:
    """Each record's document, its session id dropped and each minted id read as the order it first appears in."""
    seen: Dict[str, int] = {}

    def read(value: Any, key: str = "") -> Any:
        if type(value) is dict:
            return {k: read(v, k) for k, v in value.items() if k != "session_id"}
        if type(value) is list:
            return [read(v, key) for v in value]
        minted = key in ("call_id", "call_ids", "run_id", "request_id")
        return seen.setdefault(value, len(seen)) if minted else value

    return [read(record.to_dict()) for record in agent.session_log.records]


def _wire(request: Any) -> str:
    """The request's messages and options as JSON text, compared byte for byte."""
    return json.dumps(
        [m.to_dict() for m in request.messages] + [dict(request.options)],
        sort_keys=True,
        default=repr,
    )


def _rows_of(planner: str, path: str) -> List[Tuple[str, ...]]:
    """The rows of planner the path runs on: an asker row for a pause."""
    return [
        r
        for r in ROWS
        if r[0] == planner and (path != "pause_fresh_resume" or r[5] == "asker")
    ]


def _same_session(
    row: Tuple[str, ...], path: str, agent: SimpleAgent, agent_i: SimpleAgent
) -> None:
    """The interrupted session agent_i holds reads as agent's: its view, its records, and each RAG source.

    The records compare with minted ids read in order and a resume's own
    Status apart.
    """
    assert agent.transcript.messages == agent_i.transcript.messages
    records, records_i = _documents(agent), _documents(agent_i)
    if path.startswith("crash"):
        # The resume opens its own run with Status running, so every position
        # past it is one on.
        at = next(i for i, r in enumerate(records_i) if i and r["type"] == "Status")
        assert records_i.pop(at) == {**records[0], "position": at, "boundary": True}
        for record in records_i[at:]:
            for key in {"position", "from_position", "to_position"} & set(record):
                record[key] -= record[key] > at
    assert records == records_i
    if row[4].startswith("rag"):
        # Each passage a run retrieved holds one marker of its own, read back alike.
        context, context_i = (
            a.tool_executor.tool_registry.get(RAGQueryTool).grounded_context
            for a in (agent, agent_i)
        )
        assert context is not None and context_i is not None
        sources, sources_i = (
            [(s.marker, s.content) for s in c.sources] for c in (context, context_i)
        )
        assert sources == sources_i
        assert (
            len(set(m for m, _ in sources))
            == len(set(c for _, c in sources))
            == len(sources)
            > 0
        )


# Every row on every path in this process.
DATA_CELLS = [
    (row, path, kind)
    for row in ROWS
    for path in DATA_PATHS
    for kind in ("memory", "minimal")
    if path != "pause_fresh_resume" or row[5] == "asker"
]
# The RAG rows: each asker row with a RAG tool, its levels pairwise over the
# vector store, retriever and grounder, on MinimalSessionStore.
RAG_ROWS = [
    (
        *row[:4],
        f"rag-{store}-{retriever}-{('numbered', 'minimal')[(i + j) % 2]}",
        *row[5:],
    )
    for (i, store, j, retriever), row in zip(
        itertools.cycle(
            (i, store, j, retriever)
            for i, store in enumerate(("minimal", "memory", "faiss"))
            for j, retriever in enumerate(("minimal", "simple", "rerank"))
        ),
        [row for row in ROWS if row[5] == "asker"],
    )
]
DATA_CELLS += [(row, path, "minimal") for row in RAG_ROWS for path in DATA_PATHS]
# The shipped stores take each (path, planner) pair once, the i-th path on a
# row of the planner picked by i, the store alternating so that every path and
# every planner meets both stores.
SHIPPED = [
    (i, path, planner, ("file", "sqlite")[(i + j) % 2])
    for i, path in enumerate(DATA_PATHS)
    for j, planner in enumerate(("json", "kv", "text", "native"))
]
assert all(
    len({(c[k], c[3]) for c in SHIPPED}) == 2 * len({c[k] for c in SHIPPED})
    for k in (1, 2)
)
DATA_CELLS += [
    (rows[i % len(rows)], path, store)
    for i, path, planner, store in SHIPPED
    for rows in [_rows_of(planner, path)]
]


@pytest.mark.parametrize(
    ("row", "path", "kind"),
    DATA_CELLS,
    ids=[f"{' '.join(r)}-{p}-{k}" for r, p, k in DATA_CELLS],
)
def test_every_data_path_reads_as_the_session_it_interrupts(
    row: Tuple[str, ...], path: str, kind: str, tmp_path: Path
) -> None:
    """Interrupted on a log of kind, a session gives the answer, requests, view and records it gives run whole in this process.

    The requests compare from the first the second agent sends.
    """
    if row[2] == "openai":
        pytest.importorskip("openai")
    if "faiss" in row[4]:
        pytest.importorskip("faiss")

    async def both() -> List[Tuple[Any, List[List[Any]], SimpleAgent]]:
        return [
            await asyncio.wait_for(
                _session(
                    row,
                    path,
                    kind if run == "interrupted" else "memory",
                    tmp_path / run,
                    run == "interrupted",
                ),
                20,
            )
            for run in ("whole", "interrupted")
        ]

    (answer, sent, agent), (answer_i, sent_i, agent_i) = asyncio.run(both())
    assert answer == answer_i == ANSWER
    taken = len(sent_i[0]) - (path == "crash_in_call")
    assert [_wire(r) for r in sent[0][taken:]] == [_wire(r) for r in sent_i[1]] != []
    _same_session(row, path, agent, agent_i)


BOUNDS = {
    "max_steps": (("call", "a"), ("call", "b"), ("answer",)),
    "repeated_call": (("call", "a"), ("call", "a"), ("answer",)),
}


@pytest.mark.parametrize("bound", BOUNDS)
@pytest.mark.parametrize("planner", ("json", "kv", "text", "native"))
def test_a_crash_resume_keeps_the_run_s_bounds_and_its_id(
    planner: str, bound: str
) -> None:
    """Resumed on its reopened log after a crash, a run keeps its step count, its loop guard and its run id, as run whole.

    Under max_steps 2 the third step is refused; a call repeated with its
    result trips the guard once. A turn whose run ended failed is continued by
    a new run.
    """
    row = next(
        r
        for r in ROWS
        if r[0] == planner and r[2] != "openai" and r[4] in ("tool", "source")
        if r[5] != "asker"
    )
    script = BOUNDS[bound]

    async def run(parts: Sequence[Tuple[Any, Optional[int]]]) -> Tuple[Any, int, int]:
        store = MinimalSessionStore()
        events: List[Any] = []
        outcome: Any = None
        for n, (steps, crash_after) in enumerate(parts):
            model = _model(row[2], _replies(row, steps), [], crash_after)
            agent = _agent(row, model, await SessionLog.open(store, "s"))
            if bound == "max_steps":
                agent.max_steps = 2
            agent.events.subscribe_all(events.append)
            try:
                outcome = await asyncio.wait_for(agent.arun("One.", resume=n > 0), 10)
            except asyncio.CancelledError:
                pass
            except FairlibError as exc:
                outcome = type(exc)
        trips = sum(type(e) is LoopGuardTrippedEvent for e in events)
        ids = {e.run_id for e in events if type(e) is AgentRunStartEvent}
        return outcome, trips, len(ids)

    whole = asyncio.run(run([(script, None)]))
    expected = {"max_steps": MaxStepsExceeded, "repeated_call": ANSWER}[bound]
    assert whole == (expected, int(bound == "repeated_call"), 1)
    assert asyncio.run(run([(script[:1], 1), (script[1:], None)])) == whole
    if bound == "max_steps":
        # A run that ended failed is not resumed: a new run continues its turn.
        assert asyncio.run(run([(script[:2], None), (script[2:], None)])) == (
            ANSWER,
            0,
            2,
        )


def test_only_a_top_level_run_saves_its_state() -> None:
    """A SimpleAgent worker's tool step commits with no Pending; its parent's tool step commits with one."""
    row = ("kv", "none", "least", "once", "tool", "open", "none")
    worker = _agent(row, _model("least", _replies(row, ONE), []))
    heard: List[str] = []
    worker.events.subscribe_all(lambda event: heard.append(type(event).__name__))
    parent_row = (*row[:4], "worker", *row[5:])
    parent = _agent(
        parent_row,
        _model("least", _replies(parent_row, ONE), []),
        built=WorkerAgentTool(worker, name="worker", description="Works."),
    )
    assert asyncio.run(asyncio.wait_for(parent.arun("Go."), 10)) == ANSWER
    assert "Commit" in heard and "Pending" not in heard
    kinds = [type(record).__name__ for record in parent.session_log.records]
    assert kinds.count("Pending") == 1


def test_a_model_assigned_to_the_agent_is_held_to_its_planner() -> None:
    """A native planner's agent refuses an assigned model declaring no tool turns and keeps its own, calling neither."""
    row = ("native", "none", "rich", *REFUSED[0][3:])
    requests: List[Any] = []
    model = _model("rich", _replies(row, ONE), requests)
    agent = _agent(row, model)
    with pytest.raises(ConfigurationError, match="model_needs"):
        agent.llm = _model("least", _replies(row, ONE), requests)
    assert agent.llm is model and requests == []


RUNNER_CELLS = [
    (jobs, sessions, path)
    for jobs in ("minimal", "file")
    for sessions in ("minimal", "file")
    for path in ("crash_then_resume", "pause_fresh_resume", "minimal_agent")
]


@pytest.mark.parametrize(
    ("jobs", "sessions", "path"),
    RUNNER_CELLS,
    ids=[f"{j}-{s}-{p}" for j, s, p in RUNNER_CELLS],
)
def test_a_job_runner_carries_a_crash_and_a_pause_on_its_stores(
    jobs: str, sessions: str, path: str, tmp_path: Path
) -> None:
    """A job one runner crashes on or parks ends on the next claim as the session run whole does.

    A SimpleAgent on an asker row of a planner per pair of stores runs the
    path, a fresh agent taking each claim; MinimalAgent pauses and answers.
    """
    planner = ("json", "kv", "text", "native")[
        2 * (jobs == "file") + (sessions == "file")
    ]
    row = _rows_of(planner, "pause_fresh_resume")[-1]
    if row[2] == "openai":
        pytest.importorskip("openai")
    job_store = (
        MinimalJobStore() if jobs == "minimal" else FileJobStore(tmp_path / "jobs")
    )
    store = _STORES[sessions](tmp_path)

    async def run() -> Tuple[Any, Any, Optional[SimpleAgent]]:
        with settings_overlay({"limits.orchestration.base_backoff_seconds": 0.0}):
            queue = WorkQueue(job_store)
        await queue.enqueue({"goal": "One."}, job_id="j")
        agents: List[Any] = [MinimalAgent(pause_on="One.")] * 2
        if path != "minimal_agent":
            turns, move, (_, last) = DATA_PATHS[path]
            crash = 1 if move == "crash" else None
            scripts = (([s for _, t in turns for s in t], crash), (last, None))
            agents = [
                _agent(row, _model(row[2], _replies(row, steps), [], at))
                for steps, at in scripts
            ]
        record = None
        for n, each in enumerate(agents):
            runner = JobRunner(queue, worker_id=f"w{n}", sessions=store)
            try:
                record = await asyncio.wait_for(runner.run_one(each), 10)
            except asyncio.CancelledError:
                # The worker died, and its lease runs out.
                held = await job_store.get("j")
                assert held is not None
                ran_out = dataclasses.replace(
                    held, lease_expires_at=0.0, revision=held.revision + 1
                )
                await job_store.swap(ran_out, revision=held.revision)
                continue
            assert record is not None
            if record.status is JobStatus.WAITING:
                answers = [InputResponse(r.request_id, True) for r in record.requests]
                await queue.resume("j", answers)
        agent = agents[-1]
        agent.session_log = await SessionLog.open(store, "j")
        if path == "minimal_agent":
            return record, agent, None
        _, _, whole = await _session(row, path, "memory", tmp_path / "whole", False)
        return record, agent, whole

    record, agent, whole = asyncio.run(run())
    answer = ANSWER if whole else "A minimal answer."
    assert (record.status, record.result) == (JobStatus.SUCCEEDED, answer)
    if whole is not None:
        _same_session(row, path, whole, agent)
