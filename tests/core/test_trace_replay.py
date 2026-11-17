# tests/core/test_trace_replay.py
"""A saved trace, with the build that ran it, replays to the requests its run sent.

The run's AgentRunStartEvent holds the records its view read at the start, and
every record the run published after it is in the trace, so the two fold to
the view each step read. The build then rebuilds each request from that view:
the planner's request at its step, and the validator's rewrite from the
draft and feedback its DraftRejectedEvent holds. A context provider's messages
are in no record, so each request places the messages of the
ContextContributedEvents since the request before it just before the turn's
request, as the agent does. Each rebuilt request's digest
equals the one the trace's ModelRequestEvent holds, and a changed build shows
as the first digest that differs.

One name is read below the public surface, since nothing public does what it
does over a saved trace: the rewrite request's text (_validator_rewrite_request,
which the agent alone writes). The fold of the trace's records is read the way
an adopter reads it, through a SessionLog opened on a store holding them.
"""

import asyncio
from typing import Any, Callable, Optional

from fairlib.core.authorization import Allow, Ask
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelRequestEvent
from fairlib.core.message import Message, coalesce_user_turns, with_context
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import TranscriptView
from fairlib.core.session_records import (
    SESSION_RECORD_TYPES,
    NeedsInput,
    Range,
    record_from_dict,
)
from fairlib.core.trace import AgentRunTrace, TraceRecorder
from fairlib.modules.agent.simple_agent import SimpleAgent, _validator_rewrite_request
from fairlib.modules.memory.compactors import SummarizingCompactor
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.core.log_view import log_of, view_of
from tests.core.recorded_run import (
    MAX_RETRIES,
    SCRIPT,
    NumberedContext,
    _Policy,
    _yes_to,
    build,
    final,
    plan,
    validator,
)
from tests.modules.planning.scripted_model import reply_model

_RECORD_NAMES = frozenset(cls.__name__ for cls in SESSION_RECORD_TYPES)


async def _record_run_2(path: Any, **build_options: Any) -> SimpleAgent:
    """Run the agent twice and save the second run's trace to path."""
    agent = build(reply_model(*SCRIPT), **build_options)
    await asyncio.wait_for(agent.arun("first question"), 5)
    recorder = TraceRecorder(agent.events)
    try:
        await asyncio.wait_for(
            recorder.arun(
                agent,
                "second question",
                validator=validator,
                max_retries=MAX_RETRIES,
            ),
            5,
        )
    finally:
        assert recorder.trace is not None
        await recorder.trace.save(path)
    return agent


def _records(payloads: list) -> list:
    return [record_from_dict(payload) for payload in payloads]


async def _replayed(
    trace: AgentRunTrace,
    rebuild: Callable[[Any], SimpleAgent],
    *,
    start_view: Optional[list] = None,
    rewrite_request: Callable[[str], str] = _validator_rewrite_request,
    unread: frozenset = frozenset(),
) -> list[tuple[str, int, str, str]]:
    """Each model request of the run as (kind, step, digest sent, digest rebuilt).

    rebuild makes the build's agent, and rewrite_request is the build's text
    asking for a rewrite on the validator's feedback. The events named in
    unread are left out of the trace.

    A request after a DraftRejectedEvent of its step is the validator's
    rewrite; any other is the planner's request at the step the latest
    AgentStepEvent opened. The run's request reaches the planner at step 0;
    a later step plans with None, the continuation.
    """
    replies = sum(1 for e in trace.events if e.event_type == "ModelRequestEvent")
    llm = reply_model(*([final("replayed")] * replies))
    agent = rebuild(llm)
    rebuilt: list[str] = []
    bus = AgentEventBus()
    bus.subscribe(ModelRequestEvent, lambda event: rebuilt.append(event.request_digest))
    llm.bind_event_bus(bus)

    rows: list[tuple[str, int, str, str]] = []
    records: list = []
    request: Optional[Message] = None
    step = 0
    rejected: Optional[dict] = None
    contributed: list[Message] = []
    async with agent.tool_executor.run():
        for event in trace.events:
            name, payload = event.event_type, event.payload
            if name in unread:
                continue
            if name == "AgentRunStartEvent":
                records = (
                    _records(payload["view"]) if start_view is None else start_view
                )
                request = Message.from_dict(payload["input"])
            elif name in _RECORD_NAMES:
                records.append(record_from_dict(payload))
            elif name == "AgentStepEvent":
                step, rejected = payload["step"], None
            elif name == "DraftRejectedEvent":
                rejected = payload
            elif name == "ContextContributedEvent":
                contributed += [Message.from_dict(m) for m in payload["messages"]]
            elif name == "ModelRequestEvent":
                view = with_context(
                    list(await view_of(records, agent.planner)), contributed
                )
                contributed = []
                if rejected is None:
                    kind = "planner"
                    await agent.tool_executor.refresh_tools(step)
                    await agent.planner.aplan(
                        view,
                        request if step == 0 else None,
                        step=step,
                        generation_options={},
                    )
                else:
                    kind = "rewrite"
                    await agent.llm.ainvoke(
                        coalesce_user_turns(
                            [
                                Message.system(agent.role_description),
                                *view,
                                Message.assistant(rejected["draft"]),
                                Message.user(rewrite_request(rejected["feedback"])),
                            ]
                        )
                    )
                rows.append((kind, step, payload["request_digest"], rebuilt[-1]))
    return rows


def _first_mismatch(rows: list) -> Optional[tuple[str, int]]:
    for kind, step, sent, rebuilt in rows:
        if sent != rebuilt:
            return kind, step
    return None


def test_a_saved_trace_replays_to_the_requests_its_run_sent(tmp_path):
    path = tmp_path / "run.json"
    agent = asyncio.run(_record_run_2(path))
    trace = asyncio.run(AgentRunTrace.load(path))

    (start,) = [e for e in trace.events if e.event_type == "AgentRunStartEvent"]
    trims = [r for r in _records(start.payload["view"]) if isinstance(r, Range)]
    assert trims, "run 2 starts on a view a trim already shortened"

    # Each rewrite after the first is built from the rewrite before it and
    # the feedback that rejected it.
    rejections = [
        e.payload for e in trace.events if e.event_type == "DraftRejectedEvent"
    ]
    assert [(r["attempt"], r["draft"]) for r in rejections] == [
        (1, "draft"),
        (2, "rewrite one"),
        (3, "rewrite two"),
    ]
    assert len({r["feedback"] for r in rejections}) == 3

    rows = asyncio.run(_replayed(trace, build))
    assert [(kind, step) for kind, step, _, _ in rows] == [
        ("planner", 0),
        ("planner", 1),
        ("planner", 2),
        ("rewrite", 2),
        ("rewrite", 2),
        ("rewrite", 2),
    ]
    assert [sent == rebuilt for _, _, sent, rebuilt in rows] == [True] * 6

    # The start view and every record after it fold to the view the run left.
    records = _records(start.payload["view"]) + [
        record_from_dict(e.payload)
        for e in trace.events
        if e.event_type in _RECORD_NAMES and e.sequence > start.sequence
    ]
    assert asyncio.run(view_of(records, agent.planner)) == agent.transcript.messages


def test_a_changed_build_shows_as_the_first_digest_that_differs(tmp_path):
    path = tmp_path / "run.json"
    asyncio.run(_record_run_2(path))
    trace = asyncio.run(AgentRunTrace.load(path))

    def changed(llm: Any) -> SimpleAgent:
        return build(llm, echo_description="Repeats what it is given.")

    rows = asyncio.run(_replayed(trace, changed))
    assert _first_mismatch(rows) == ("planner", 0)
    # The tool catalog is in each planner request and not in the rewrites.
    assert [sent == rebuilt for _, _, sent, rebuilt in rows] == [
        False,
        False,
        False,
        True,
        True,
        True,
    ]


def test_a_changed_rewrite_request_shows_at_the_first_rewrite(tmp_path):
    """A build that asks for a rewrite in other words matches every planner step."""
    path = tmp_path / "run.json"
    asyncio.run(_record_run_2(path))
    trace = asyncio.run(AgentRunTrace.load(path))

    def reworded(feedback: str) -> str:
        return _validator_rewrite_request(feedback) + " Keep it short."

    rows = asyncio.run(_replayed(trace, build, rewrite_request=reworded))
    assert _first_mismatch(rows) == ("rewrite", 2)
    assert [sent == rebuilt for _, _, sent, rebuilt in rows] == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]


def test_a_trace_without_its_start_view_does_not_replay(tmp_path):
    path = tmp_path / "run.json"
    asyncio.run(_record_run_2(path))
    trace = asyncio.run(AgentRunTrace.load(path))

    rows = asyncio.run(_replayed(trace, build, start_view=[]))
    assert _first_mismatch(rows) == ("planner", 0)


def _summarizing(
    llm: Any, max_history_length: int = 4, messages_to_keep_at_end: int = 2
) -> SummarizingCompactor:
    return SummarizingCompactor(llm, max_history_length, messages_to_keep_at_end)


async def _record_a_summarized_run(path: Any) -> None:
    """Run an agent whose compactor summarizes with its own model, and save run 2's trace."""
    llm = reply_model(
        plan("echo", {"input": "one"}),
        final("first"),
        plan("echo", {"input": "two"}),
        final("second"),
    )
    base = build(llm)
    agent = SimpleAgent(
        llm=llm,
        planner=base.planner,
        tool_executor=base.tool_executor,
        events=base.events,
        role_description=base.role_description,
        stream=False,
        compactor=_summarizing(reply_model(*["the summary"] * 4)),
    )
    await asyncio.wait_for(agent.arun("first question"), 5)
    recorder = TraceRecorder(agent.events)
    try:
        await asyncio.wait_for(recorder.arun(agent, "second question"), 5)
    finally:
        assert recorder.trace is not None
        await recorder.trace.save(path)


async def _summarizer_digest(records: list, compactor: SummarizingCompactor) -> str:
    """The digest of the request compactor sends over the view records fold to.

    The view renders through the planner of an agent built as the recorded one was.
    """
    digests: list[str] = []
    bus = AgentEventBus()
    bus.subscribe(ModelRequestEvent, lambda event: digests.append(event.request_digest))
    compactor.bind_event_bus(bus)
    planner = build(reply_model("x")).planner
    await compactor.compact(TranscriptView(await log_of(records), planner))
    (digest,) = digests
    return digest


def test_a_summarizer_request_is_traced_and_replays_from_the_view_it_compacted(
    tmp_path,
):
    path = tmp_path / "run.json"
    asyncio.run(_record_a_summarized_run(path))
    trace = asyncio.run(AgentRunTrace.load(path))

    names = [e.event_type for e in trace.events]
    first_range = next(i for i, e in enumerate(trace.events) if e.event_type == "Range")
    assert names[first_range + 1] == "MemorySummarizedEvent"
    requests = [i for i in range(first_range) if names[i] == "ModelRequestEvent"]
    # The summarizer's request is the one the compaction sent before its Range.
    sent = trace.events[requests[-1]].payload["request_digest"]

    (start,) = [e for e in trace.events if e.event_type == "AgentRunStartEvent"]
    before = _records(start.payload["view"]) + [
        record_from_dict(e.payload)
        for e in trace.events[:first_range]
        if e.event_type in _RECORD_NAMES and e.sequence > start.sequence
    ]
    rebuilt = asyncio.run(_summarizer_digest(before, _summarizing(reply_model("x"))))
    assert rebuilt == sent
    changed = asyncio.run(
        _summarizer_digest(
            before, _summarizing(reply_model("x"), messages_to_keep_at_end=1)
        )
    )
    assert changed != sent


def test_a_run_with_a_context_provider_replays_from_its_contribution_events(
    tmp_path,
):
    """Every request, each rewrite included, read a note no record holds."""
    path = tmp_path / "run.json"
    asyncio.run(_record_run_2(path, context_providers=[NumberedContext()]))
    trace = asyncio.run(AgentRunTrace.load(path))

    contributions = [
        e.payload for e in trace.events if e.event_type == "ContextContributedEvent"
    ]
    assert [(c["step"], c["attempt"]) for c in contributions] == [
        (0, 1),
        (1, 1),
        (2, 1),
        (2, 2),
        (2, 3),
        (2, 4),
    ]
    # Run 2 starts with the provider's fourth answer: run 1 sent three requests.
    assert [Message.from_dict(c["messages"][0]).text[:7] for c in contributions] == [
        f"Note {n}:" for n in range(4, 10)
    ]

    rows = asyncio.run(_replayed(trace, build))
    assert [(kind, step) for kind, step, _, _ in rows] == [
        ("planner", 0),
        ("planner", 1),
        ("planner", 2),
        ("rewrite", 2),
        ("rewrite", 2),
        ("rewrite", 2),
    ]
    assert [sent == rebuilt for _, _, sent, rebuilt in rows] == [True] * 6


def test_a_trace_without_its_contribution_events_does_not_replay(tmp_path):
    path = tmp_path / "run.json"
    asyncio.run(_record_run_2(path, context_providers=[NumberedContext()]))
    trace = asyncio.run(AgentRunTrace.load(path))

    rows = asyncio.run(
        _replayed(trace, build, unread=frozenset({"ContextContributedEvent"}))
    )
    assert _first_mismatch(rows) == ("planner", 0)
    assert [sent == rebuilt for _, _, sent, rebuilt in rows] == [False] * 6


async def _record_a_resumed_run(path: Any) -> None:
    """Pause on an echo nobody approves, then save the trace of the run a Yes resumes."""
    manager = SecurityManager(
        LocalWorkspace(),
        authorizers=[
            _Policy(
                "asks",
                [],
                lambda r: Ask("echo?") if r.tool_input == {"input": "one"} else Allow(),
            )
        ],
    )
    llm = reply_model(
        plan("echo", {"input": "one"}), plan("echo", {"input": "two"}), final("done")
    )
    agent = build(llm, security_manager=manager)
    waiting = await asyncio.wait_for(agent.arun("a question"), 5)
    assert isinstance(waiting, NeedsInput)
    recorder = TraceRecorder(agent.events)
    try:
        await asyncio.wait_for(recorder.arun(agent, _yes_to(waiting)), 5)
    finally:
        assert recorder.trace is not None
        await recorder.trace.save(path)


def test_a_resumed_run_replays_from_a_start_that_holds_its_unfinished_turn(tmp_path):
    """The paused step is in the start's view, though no view message reads it."""
    path = tmp_path / "run.json"
    asyncio.run(_record_a_resumed_run(path))
    trace = asyncio.run(AgentRunTrace.load(path))
    assert trace.status == "ok"
    rows = asyncio.run(_replayed(trace, build))
    assert [(kind, step, sent == rebuilt) for kind, step, sent, rebuilt in rows] == [
        ("planner", 1, True),
        ("planner", 2, True),
    ]
