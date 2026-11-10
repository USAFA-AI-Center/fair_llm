# <NOT_REVIEWED>
# tests/core/test_trace_document.py
"""A saved trace loads back: the document save writes is the one from_dict reads.

The document carries format_version 1 and the event records; the grouping by
step is rebuilt on load. Every event type the recorder records reads back
equal, and a document with a missing or newer version, a missing key or an
unknown key is refused.
"""

import asyncio
import json
from typing import Any

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AddedNullsRemovedEvent,
    AgentRunEndEvent,
    AgentRunStartEvent,
    AgentStepEvent,
    AuthorizationEvent,
    AuthorizerChainChangedEvent,
    BoundedRunEvent,
    ChatTemplateFallbackEvent,
    ChatTemplateFallbackReason,
    CompactionFailedEvent,
    ConstrainedDecodingDeclinedEvent,
    ContextContributedEvent,
    DegradedResponseEvent,
    DraftRejectedEvent,
    LoopGuardTrippedEvent,
    MemorySummarizedEvent,
    ModelInvocationEvent,
    ModelInvocationOutcome,
    ModelRequestEvent,
    ModelRetryEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    ObservationWithheldEvent,
    PlannerParseErrorEvent,
    ResponseRepeatEvent,
    ScheduledGroup,
    StreamFinishReason,
    StreamSource,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolCallRetryEvent,
    ToolRunStateIgnoredEvent,
    TruncatedFinalAnswerEvent,
)
from fairlib.core.message import DoneReason, FinalAnswer, Message, Provenance, Usage
from fairlib.core.sandbox import Bound, ComputeBounds, IsolationLevel
from fairlib.core.session_records import (
    Answered,
    Commit,
    InputResponse,
    Pending,
    Range,
    Reset,
    Rewound,
    RunState,
    Status,
)
from fairlib.core.trace import _TRACE_EVENT_TYPES, AgentRunTrace, TraceRecorder
from fairlib.core.types import SessionStatus, SideEffect, Taint, TextResult


def _samples() -> dict[type, Any]:
    """One event of each type the recorder records, keyed by its type."""
    summary = Message.user("summary", provenance=Provenance.SUMMARY)
    view = (
        Commit("user", Message.user("hi"), taint=Taint.CLEAN, position=0),
        Range(0, 1, "compaction", messages=(summary,), position=1),
    )
    events = [
        AgentRunStartEvent(run_id="run-1", input=Message.user("go"), view=view),
        Commit("step", FinalAnswer("done"), taint=Taint.UNTRUSTED, position=2),
        Range(0, 1, "trim", position=3),
        Rewound(1, position=4),
        Reset(position=5),
        Status(SessionStatus.FAILED, metadata={"attempt": 2}, position=6),
        Pending(RunState(run_id="run-1"), position=7),
        Answered(InputResponse("r1", allowed=True), position=8),
        DraftRejectedEvent(
            run_id="run-1", step=2, attempt=1, draft="draft", feedback="too short"
        ),
        AgentRunEndEvent(run_id="run-1", status=SessionStatus.COMPLETED),
        AgentStepEvent(step=0, max_steps=5, history_length=1),
        PlannerParseErrorEvent(attempt=1, raw_output="nope", will_retry=True, step=0),
        ToolCallPreEvent(
            run_id="run-1",
            call_id="c1",
            step=0,
            tool_name="calc",
            tool_input={"expression": "1+1"},
            call_index=0,
        ),
        ToolCallPostEvent(
            run_id="run-1",
            call_id="c1",
            step=0,
            tool_name="calc",
            tool_input={"expression": "1+1"},
            succeeded=True,
            observation="2",
            call_index=0,
            output=TextResult(result="2"),
        ),
        ToolCallRetryEvent(
            run_id="run-1",
            call_id="c1",
            step=0,
            tool_name="calc",
            tool_input={"expression": "1+1"},
            call_index=0,
            retry_attempt=1,
            max_tool_retries=2,
        ),
        ModelRetryEvent(
            provider="p",
            model="m",
            retry_attempt=1,
            max_retries=3,
            kind="rate_limited",
            delay_seconds=0.5,
        ),
        ToolBatchScheduledEvent(
            batch_size=2,
            max_parallel_tools=4,
            groups=(
                ScheduledGroup(
                    side_effect=SideEffect.READ_ONLY,
                    parallel=True,
                    tool_names=("a", "b"),
                ),
            ),
        ),
        LoopGuardTrippedEvent(count=3, threshold=3, step=4),
        ResponseRepeatEvent(
            previous="a", current="a", similarity=1.0, threshold=0.9, attempt=2
        ),
        MemorySummarizedEvent(
            compactor_id="summarizing",
            cause="compaction",
            dropped=(Message.user("old"),),
            messages=(summary,),
        ),
        CompactionFailedEvent(
            compactor_id="summarizing",
            error_type="DegradedResponse",
            reason="the summary was cut off",
        ),
        ModelStreamStartEvent(stream_id=1, source=StreamSource.PLANNER),
        ModelStreamEndEvent(
            stream_id=1,
            source=StreamSource.PLANNER,
            finish_reason=StreamFinishReason.COMPLETED,
            chunk_count=2,
            total_chars=10,
        ),
        ModelInvocationEvent(
            model_name="m",
            provider="p",
            duration_ms=1.5,
            outcome=ModelInvocationOutcome.COMPLETED,
            request_digest="ab" * 16,
            message_count=2,
        ),
        ModelRequestEvent(
            model_name="m",
            provider="p",
            request_digest="ab" * 16,
            roles=("system", "user"),
            rendered='{"messages": []}',
        ),
        ChatTemplateFallbackEvent(
            model_name="m",
            provider="p",
            request_digest="ab" * 16,
            reason=ChatTemplateFallbackReason.NO_CHAT_TEMPLATE,
        ),
        BoundedRunEvent(
            entry_point="pkg.module:function",
            required=IsolationLevel.BOUNDED,
            achieved=None,
            bounds=ComputeBounds(cpu_seconds=8, wall_seconds=10),
            outcome=BoundedRunEvent.Outcome.BOUND_TRIPPED,
            duration_seconds=10.25,
            bound=Bound.WALL,
            tool_name="calculus",
        ),
        ConstrainedDecodingDeclinedEvent(model_name="m", provider="p", reason="no"),
        TruncatedFinalAnswerEvent(
            step=1,
            output="cut",
            usage=Usage(completion_tokens=4, done_reason=DoneReason.LENGTH),
        ),
        AddedNullsRemovedEvent(provider="openai", paths=("$.a",)),
        DegradedResponseEvent(
            kind="rate_limited",
            provider="p",
            retryable=True,
            should_compress=False,
            retry_after=1.0,
            status_code=429,
            message="slow down",
        ),
        AuthorizationEvent(
            tool_name="calc",
            call_id="c1",
            kind="allow",
            decided_by="manager",
            arguments={"expression": "1+1"},
            tool_input={"expression": "1+1"},
            reason="",
            taint=Taint.CLEAN,
        ),
        ObservationWithheldEvent(
            step=0, tool_name="calc", call_id="c1", reason="screened"
        ),
        ContextContributedEvent(
            run_id="run-1",
            step=0,
            attempt=1,
            provider_id="project-instructions",
            messages=(Message.user("rules", provenance=Provenance.CONTEXT),),
            reason=None,
        ),
        AuthorizerChainChangedEvent(saved=("ask-before-writes",), current=()),
        ToolRunStateIgnoredEvent(tool_name="cursor"),
    ]
    return {type(event): event for event in events}


_SAMPLES = _samples()


def _traced(*events: Any) -> AgentRunTrace:
    bus = AgentEventBus()
    with TraceRecorder(bus, metadata={"case": "document"}) as recorder:
        for event in events:
            bus.emit(event)
    return recorder.finish(input_text="go", output="done")


def _document(trace: AgentRunTrace) -> dict[str, Any]:
    """The document save writes, as stdlib json reads it back."""
    return json.loads(json.dumps(trace.to_dict()))


def test_the_samples_cover_exactly_the_traced_event_types():
    assert set(_SAMPLES) == set(_TRACE_EVENT_TYPES)


@pytest.mark.parametrize(
    "event_type", _TRACE_EVENT_TYPES, ids=lambda event_type: event_type.__name__
)
def test_every_traced_event_type_reads_back_equal(event_type, tmp_path):
    sample = _SAMPLES.get(event_type)
    assert sample is not None, f"{event_type.__name__} has no sample to round-trip"
    trace = _traced(AgentStepEvent(step=0, max_steps=5, history_length=1), sample)

    assert AgentRunTrace.from_dict(_document(trace)) == trace
    path = asyncio.run(trace.save(tmp_path / "trace.json"))
    assert asyncio.run(AgentRunTrace.load(path)) == trace


def test_a_trace_of_every_event_type_reads_back_with_its_grouping(tmp_path):
    trace = _traced(
        _SAMPLES[ModelInvocationEvent],
        AgentStepEvent(step=0, max_steps=5, history_length=1),
        *_SAMPLES.values(),
    )
    path = asyncio.run(trace.save(tmp_path / "trace.json"))
    loaded = asyncio.run(AgentRunTrace.load(path))

    assert loaded == trace
    assert loaded.before_first_step == trace.before_first_step != ()
    assert loaded.steps == trace.steps != ()


def test_the_document_carries_its_version_and_not_the_grouping():
    document = _traced(AgentStepEvent(step=0, max_steps=5, history_length=1)).to_dict()

    assert document["format_version"] == 1
    assert "steps" not in document
    assert "before_first_step" not in document


def test_an_unversioned_document_is_refused():
    document = _document(_traced())
    del document["format_version"]

    with pytest.raises(ConfigurationError, match="format_version"):
        AgentRunTrace.from_dict(document)


def test_a_newer_document_is_refused():
    document = _document(_traced())
    document["format_version"] = 2

    with pytest.raises(ConfigurationError, match="newer"):
        AgentRunTrace.from_dict(document)


@pytest.mark.parametrize("version", [0, "1", 1.0, True, None])
def test_a_malformed_version_is_refused(version):
    document = _document(_traced())
    document["format_version"] = version

    with pytest.raises(ConfigurationError, match="format_version"):
        AgentRunTrace.from_dict(document)


@pytest.mark.parametrize(
    "key",
    [
        "run_id",
        "status",
        "started_at",
        "ended_at",
        "input",
        "output",
        "error_type",
        "error_message",
        "metadata",
        "events",
    ],
)
def test_a_document_missing_a_key_is_refused(key):
    document = _document(_traced())
    del document[key]

    with pytest.raises(ConfigurationError, match=key):
        AgentRunTrace.from_dict(document)


@pytest.mark.parametrize("key", ["steps", "before_first_step", "extra"])
def test_a_document_with_an_unknown_key_is_refused(key):
    document = _document(_traced())
    document[key] = []

    with pytest.raises(ConfigurationError, match=key):
        AgentRunTrace.from_dict(document)


@pytest.mark.parametrize(
    "key", ["sequence", "event_type", "timestamp", "payload", "run_id"]
)
def test_an_event_record_missing_a_key_is_refused(key):
    document = _document(_traced(_SAMPLES[AgentStepEvent]))
    del document["events"][0][key]

    with pytest.raises(ConfigurationError, match=key):
        AgentRunTrace.from_dict(document)


def test_an_event_record_with_an_unknown_key_is_refused():
    document = _document(_traced(_SAMPLES[AgentStepEvent]))
    document["events"][0]["extra"] = 1

    with pytest.raises(ConfigurationError, match="extra"):
        AgentRunTrace.from_dict(document)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("status", 1),
        ("run_id", 1),
        ("output", ["done"]),
        ("metadata", []),
        ("events", {}),
    ],
)
def test_a_document_value_of_the_wrong_type_is_refused(key, value):
    document = _document(_traced())
    document[key] = value

    with pytest.raises(ConfigurationError, match=key):
        AgentRunTrace.from_dict(document)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sequence", "0"),
        ("sequence", True),
        ("sequence", 1),
        ("event_type", None),
        ("timestamp", 0),
        ("payload", []),
        ("run_id", 1),
    ],
)
def test_an_event_record_value_of_the_wrong_type_is_refused(key, value):
    document = _document(_traced(_SAMPLES[AgentStepEvent]))
    document["events"][0][key] = value

    with pytest.raises(ConfigurationError, match=key):
        AgentRunTrace.from_dict(document)


def test_a_document_that_is_not_an_object_is_refused():
    with pytest.raises(ConfigurationError, match="JSON object"):
        AgentRunTrace.from_dict([])  # type: ignore[arg-type]


def test_a_document_holding_a_value_json_does_not_have_is_refused():
    document = _document(_traced(_SAMPLES[AgentStepEvent]))
    document["events"][0]["payload"]["step"] = float("nan")

    with pytest.raises(ConfigurationError, match="non-finite"):
        AgentRunTrace.from_dict(document)


def test_a_file_that_is_not_json_is_refused(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text("{not json")

    with pytest.raises(ConfigurationError, match="not one JSON value"):
        asyncio.run(AgentRunTrace.load(path))


@pytest.mark.asyncio
async def test_a_trace_load_does_its_work_off_the_event_loop(tmp_path, monkeypatch):
    import inspect
    import threading

    import fairlib.core.trace as trace_module

    assert inspect.iscoroutinefunction(AgentRunTrace.load)
    threads: list[int] = []
    real = trace_module.read_json_document

    def recorded(*args: Any, **kwargs: Any) -> Any:
        threads.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(trace_module, "read_json_document", recorded)
    trace = _traced(_SAMPLES[AgentStepEvent])
    path = await trace.save(tmp_path / "trace.json")

    assert await AgentRunTrace.load(path) == trace
    assert len(threads) == 1
    assert threading.get_ident() not in threads
