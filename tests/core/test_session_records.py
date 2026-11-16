# tests/core/test_session_records.py
"""The durable records of a session log and the values a pause carries."""

import dataclasses
import json
from collections.abc import Mapping
from typing import Any, Dict, Tuple, get_args

import pytest

from fairlib.core.errors import ConfigurationError, InvalidAgentInputError
from fairlib.core.events import FairlibEvent
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Observation,
    Provenance,
    ThinkingBlock,
    Thought,
    ToolCallBatch,
    Usage,
)
from fairlib.core.sandbox import JsonValue
from fairlib.core.session_records import (
    SESSION_LOG_FORMAT_VERSION,
    SESSION_RECORD_TYPES,
    Answered,
    Commit,
    CommitKind,
    InputRequest,
    InputResponse,
    LogRecord,
    NeedsInput,
    Pending,
    PendingCall,
    Range,
    Reset,
    ResumeInput,
    Rewound,
    RunState,
    Status,
    guard_digest,
    record_from_dict,
)
from fairlib.core.types import SessionStatus, Taint


def _request() -> InputRequest:
    return InputRequest(
        prompt="Which region?",
        tool_name="deploy",
        tool_input={"region": None, "sizes": [1, 2]},
        origin="authorizer",
        request_id="r1",
    )


def _response() -> InputResponse:
    return InputResponse(
        request_id="r1",
        allowed=False,
        arguments={"region": "west"},
        answer={"text": "west"},
    )


def _run_state() -> RunState:
    return RunState(**_RUN_STATE_FIELDS)


def _pending_call() -> PendingCall:
    return PendingCall(
        call_id="c1",
        decision={"kind": "ask", "policy": "approve"},
        requests=(_request(),),
        state={"cursor": [1, 2]},
    )


_RUN_STATE_FIELDS: Dict[str, Any] = {
    "run_id": "run-1",
    "step": 3,
    "generation_options": {"temperature": 0.25, "stop": ["END"]},
    "max_retries": 2,
    "similarity_threshold": 0.75,
    "parse_failures": 1,
    "tool_attempts": 4,
    "tool_successes": 2,
    "guard": ("d1", "d2"),
    "external_count": 1,
    "retries": {"deploy": 2},
    "callables": ("validator",),
    "authorizers": ("approve",),
    "tool_state": {"deploy": {"cursor": 1}},
    "in_step": ({"call_id": "c3", "digest": "d3", "succeeded": True},),
}

_STAMP = {
    "session_id": "s1",
    "position": 9,
    "format_version": SESSION_LOG_FORMAT_VERSION,
    "boundary": True,
}

_SAMPLES: Dict[type, Dict[str, Any]] = {
    Commit: {
        **_STAMP,
        "kind": "step",
        "content": ToolCallBatch(
            Thought("calling"),
            (
                Action("search", {"q": ["a", 1]}, call_id="c1", provider_call_id="p1"),
                Action("clock", "now", call_id="c2"),
            ),
            usage=Usage(prompt_tokens=2, model="m"),
            thinking=(ThinkingBlock("why", token="sig"),),
        ),
        "call_ids": ("c1", "c2"),
        "taint": Taint.UNTRUSTED,
    },
    Range: {
        **_STAMP,
        "from_position": 2,
        "to_position": 5,
        "cause": "compaction",
        "compactor_id": "summary",
        "messages": (Message.user("short", provenance=Provenance.SUMMARY),),
        "taint": Taint.CLEAN,
    },
    Rewound: {**_STAMP, "to_position": 4},
    Reset: dict(_STAMP),
    Status: {
        **_STAMP,
        "status": SessionStatus.RUNNING,
        "metadata": {"job": "j1"},
    },
    Pending: {**_STAMP, "run_state": _run_state(), "calls": (_pending_call(),)},
    Answered: {**_STAMP, "response": _response()},
}

_VALUE_SAMPLES: Dict[type, Dict[str, Any]] = {
    RunState: _RUN_STATE_FIELDS,
    InputRequest: {
        "prompt": "Which region?",
        "tool_name": "deploy",
        "tool_input": {"region": None},
        "origin": "authorizer",
        "request_id": "r1",
    },
    InputResponse: {
        "request_id": "r1",
        "allowed": False,
        "arguments": {"region": "west"},
        "answer": "west",
    },
    PendingCall: {
        "call_id": "c1",
        "decision": {"kind": "ask"},
        "requests": (_request(),),
        "state": {"cursor": 1},
    },
}


def _through_json(document: Any) -> Any:
    return json.loads(json.dumps(document))


def _assert_sample_names_every_field(cls: type, sample: Dict[str, Any]) -> None:
    names = {item.name for item in dataclasses.fields(cls)}
    assert set(sample) == names, (
        f"{cls.__name__} has a field with no sample here, so nothing proves it "
        "survives: name it in the sample and round-trip it"
    )


def _assert_each_field_equal(cls: type, built: Any, back: Any) -> None:
    for item in dataclasses.fields(cls):
        assert getattr(back, item.name) == getattr(built, item.name), item.name


@pytest.mark.parametrize("cls", SESSION_RECORD_TYPES)
def test_every_field_survives_a_record(cls: type) -> None:
    sample = _SAMPLES[cls]
    _assert_sample_names_every_field(cls, sample)
    built = cls(**sample)
    back = record_from_dict(_through_json(built.to_dict()))
    assert type(back) is cls
    _assert_each_field_equal(cls, built, back)
    assert back == built


@pytest.mark.parametrize("cls", list(_VALUE_SAMPLES))
def test_every_field_survives_a_value(cls: type) -> None:
    sample = _VALUE_SAMPLES[cls]
    _assert_sample_names_every_field(cls, sample)
    built = cls(**sample)
    back = cls.from_dict(_through_json(built.to_dict()))
    _assert_each_field_equal(cls, built, back)
    assert back == built


@pytest.mark.parametrize("cls", [*SESSION_RECORD_TYPES, *_VALUE_SAMPLES])
def test_a_sample_differs_from_every_default(cls: type) -> None:
    """A field left at its default would prove nothing about surviving."""
    sample = {**_SAMPLES, **_VALUE_SAMPLES}[cls]
    for item in dataclasses.fields(cls):
        if item.default is not dataclasses.MISSING:
            default = item.default
        elif item.default_factory is not dataclasses.MISSING:
            default = item.default_factory()
        else:
            continue
        if item.name == "format_version":
            continue
        assert sample[item.name] != default, item.name


def test_every_record_type_is_listed_once() -> None:
    assert len(SESSION_RECORD_TYPES) == len(set(SESSION_RECORD_TYPES))
    assert {cls.__name__ for cls in SESSION_RECORD_TYPES} == {
        "Commit",
        "Range",
        "Rewound",
        "Reset",
        "Status",
        "Pending",
        "Answered",
    }
    stamped = Commit.__mro__[1]
    assert set(stamped.__subclasses__()) == set(SESSION_RECORD_TYPES)


def test_the_union_of_records_is_named_log_record() -> None:
    assert get_args(LogRecord) == SESSION_RECORD_TYPES


@pytest.mark.parametrize("cls", SESSION_RECORD_TYPES)
def test_a_record_is_a_direct_event(cls: type) -> None:
    """Dispatch is by exact type, so each record subclasses FairlibEvent directly."""
    assert FairlibEvent in cls.__bases__
    assert dataclasses.is_dataclass(cls)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(cls(**_SAMPLES[cls]), "position", 1)


@pytest.mark.parametrize("cls", SESSION_RECORD_TYPES)
def test_a_newer_format_version_is_refused(cls: type) -> None:
    newer = SESSION_LOG_FORMAT_VERSION + 1
    document = cls(**_SAMPLES[cls]).to_dict()
    document["format_version"] = newer
    with pytest.raises(ConfigurationError, match="newer"):
        record_from_dict(document)
    with pytest.raises(ConfigurationError, match="newer"):
        cls(**{**_SAMPLES[cls], "format_version": newer})


def test_a_newer_record_is_refused_before_its_shape_is_read() -> None:
    """A later build may hold a shape this build cannot read, and the version says so."""
    document = {
        "type": "Kept",
        "format_version": SESSION_LOG_FORMAT_VERSION + 1,
        "shape": "unknown",
    }
    with pytest.raises(ConfigurationError, match="newer"):
        record_from_dict(document)


@pytest.mark.parametrize("version", [0, -1, True, "1", None, 1.0])
def test_a_malformed_format_version_is_refused(version: Any) -> None:
    document = Reset(**_SAMPLES[Reset]).to_dict()
    document["format_version"] = version
    with pytest.raises(ConfigurationError):
        record_from_dict(document)


@pytest.mark.parametrize(
    "document",
    [
        "not an object",
        {},
        {"type": "Kept", "format_version": 1},
        {"type": ["Commit"], "format_version": 1},
        {"type": "Commit", "format_version": 1},
        {
            "type": "Pending",
            "format_version": 1,
            "session_id": "s",
            "position": 0,
            "boundary": True,
            "run_state": {},
            "calls": 3,
        },
        {
            "type": "Status",
            "format_version": 1,
            "session_id": "s",
            "position": 0,
            "boundary": True,
            "status": "not a status",
            "metadata": {},
        },
    ],
)
def test_a_malformed_record_document_is_refused_typed(document: Any) -> None:
    with pytest.raises(ConfigurationError):
        record_from_dict(document)


def test_a_record_stamps_defaults_until_a_log_writes_it() -> None:
    record = Commit("user", Message.user("hi"))
    assert record.session_id == ""
    assert record.position == -1
    assert record.boundary is False
    assert record.format_version == SESSION_LOG_FORMAT_VERSION


def _batch(*call_ids: str) -> ToolCallBatch:
    return ToolCallBatch(
        Thought("t"), tuple(Action("echo", {}, call_id=cid) for cid in call_ids)
    )


def test_commit_call_ids_follow_its_kind() -> None:
    answer = FinalAnswer("x")
    seen = Observation("echo", "x")
    assert Commit("step", answer).call_ids == ()
    assert Commit("step", _batch("a", "b"), call_ids=["a", "b"]).call_ids == (  # pyright: ignore[reportArgumentType]
        "a",
        "b",
    )
    assert Commit("observation", seen, call_ids=("a",)).call_ids == ("a",)
    with pytest.raises(ConfigurationError, match="share"):
        Commit("step", _batch("a", "a"), call_ids=("a", "a"))
    with pytest.raises(ConfigurationError, match="exactly one"):
        Commit("observation", seen)
    with pytest.raises(ConfigurationError, match="exactly one"):
        Commit("observation", seen, call_ids=("a", "b"))
    with pytest.raises(ConfigurationError, match="no call ids"):
        Commit("user", Message.user("x"), call_ids=("a",))
    with pytest.raises(ConfigurationError, match="no call ids"):
        Commit("correction", Message.user("x"), call_ids=("a",))
    with pytest.raises(ConfigurationError):
        Commit("step", _batch(""), call_ids=("",))
    with pytest.raises(ConfigurationError):
        Commit("step", _batch("a"), call_ids=(1,))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ConfigurationError):
        Commit("step", _batch("a"), call_ids=3)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("kind", ["final", "", None])
def test_commit_refuses_a_kind_outside_its_vocabulary(kind: Any) -> None:
    with pytest.raises(ConfigurationError):
        Commit(kind, Message.user("x"))


def test_commit_refuses_a_message_that_is_not_one() -> None:
    with pytest.raises(ConfigurationError):
        Commit("user", "plain text")  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "kind, content",
    [
        ("user", FinalAnswer("a")),
        ("user", Observation("echo", "a")),
        ("correction", _batch("a")),
        ("step", Message.assistant("a")),
        ("step", Observation("echo", "a")),
        ("step", "a"),
        ("observation", Message.tool_result("a", "a")),
        ("observation", FinalAnswer("a")),
    ],
)
def test_a_commits_content_is_the_type_its_kind_holds(
    kind: CommitKind, content: Any
) -> None:
    call_ids = ("a",) if kind == "observation" else ()
    with pytest.raises(ConfigurationError, match=f"{kind} Commit holds"):
        Commit(kind, content, call_ids=call_ids)


def test_a_step_names_exactly_its_actions_call_ids() -> None:
    assert Commit("step", _batch("a", "b"), call_ids=("a", "b")).call_ids == (
        "a",
        "b",
    )
    with pytest.raises(ConfigurationError, match="call ids"):
        Commit("step", _batch("a", "b"))
    with pytest.raises(ConfigurationError, match="call ids"):
        Commit("step", _batch("a", "b"), call_ids=("b", "a"))
    with pytest.raises(ConfigurationError, match="call ids"):
        Commit("step", FinalAnswer("x"), call_ids=("a",))
    unminted = ToolCallBatch(Thought("t"), (Action("echo", {}),))
    with pytest.raises(ConfigurationError, match="call_id"):
        Commit("step", unminted)


@pytest.mark.parametrize(
    "content",
    [
        FinalAnswer(3),  # pyright: ignore[reportArgumentType]
        FinalAnswer("a", usage={"model": "m"}),  # pyright: ignore[reportArgumentType]
        ToolCallBatch(Thought(4), (Action("echo", {}, call_id="a"),)),  # pyright: ignore[reportArgumentType]
        ToolCallBatch(Thought("t"), (Action(5, {}, call_id="a"),)),  # pyright: ignore[reportArgumentType]
        ToolCallBatch(Thought("t"), (Action("echo", {"when": object()}, call_id="a"),)),
        ToolCallBatch(Thought("t"), (Action("echo", float("inf"), call_id="a"),)),
        ToolCallBatch(
            Thought("t"),
            (Action("echo", {}, call_id="a", provider_call_id=6),),  # pyright: ignore[reportArgumentType]
        ),
        ToolCallBatch(Thought("t"), ("not an action",)),  # pyright: ignore[reportArgumentType]
    ],
)
def test_a_step_holding_what_its_document_cannot_is_refused(content: Any) -> None:
    call_ids = ("a",) if isinstance(content, ToolCallBatch) else ()
    with pytest.raises(ConfigurationError, match="Commit"):
        Commit("step", content, call_ids=call_ids)


@pytest.mark.parametrize("seen", [Observation("echo", 3), Observation(None, "x")])  # pyright: ignore[reportArgumentType]
def test_an_observation_is_a_tool_name_and_its_text(seen: Observation) -> None:
    with pytest.raises(ConfigurationError, match="Commit"):
        Commit("observation", seen, call_ids=("a",))


def test_a_stored_step_keeps_no_raw_text_and_holds_its_input_frozen() -> None:
    action = Action("echo", {"items": [1, {"k": "v"}]}, call_id="a")
    batch = ToolCallBatch(Thought("t"), (action,), raw_text="the reply")
    commit = Commit("step", batch, call_ids=("a",))
    assert isinstance(commit.content, ToolCallBatch)
    assert commit.content.raw_text is None
    stored = commit.content.actions[0].tool_input
    with pytest.raises(TypeError):
        stored["items"] = []
    assert stored["items"] == (1, {"k": "v"})
    assert not hasattr(stored["items"], "append")
    assert action.tool_input == {"items": [1, {"k": "v"}]}
    answer = Commit("step", FinalAnswer("a", raw_text="ANSWER a")).content
    assert isinstance(answer, FinalAnswer)
    assert answer.raw_text is None


@pytest.mark.parametrize(
    "kind, content, call_ids",
    [
        ("user", Message.user("hi", metadata={"k": [1]}), ()),
        ("correction", Message.user("again", provenance=Provenance.CORRECTION), ()),
        ("step", FinalAnswer("done", usage=Usage(completion_tokens=1)), ()),
        ("step", _batch("a", "b"), ("a", "b")),
        ("observation", Observation("echo", "seen"), ("a",)),
    ],
)
def test_every_kind_reads_back_equal(
    kind: CommitKind, content: Any, call_ids: Tuple[str, ...]
) -> None:
    built = Commit(kind, content, call_ids=call_ids, session_id="s1", position=0)
    back = record_from_dict(_through_json(built.to_dict()))
    assert back == built
    assert isinstance(back, Commit)
    assert type(back.content) is type(built.content)


def test_a_document_of_the_shape_before_content_is_refused_naming_it() -> None:
    document = Commit("user", Message.user("hi"), session_id="s1", position=3).to_dict()
    document["message"] = document.pop("content")
    with pytest.raises(ConfigurationError, match="position 3 of session 's1'"):
        record_from_dict(document)


@pytest.mark.parametrize("type_name", ["Message", "Observation", None, 3])
def test_a_step_document_naming_no_step_type_is_refused(type_name: Any) -> None:
    document = _through_json(
        Commit("step", FinalAnswer("a"), session_id="s1", position=0).to_dict()
    )
    document["content"]["type"] = type_name
    with pytest.raises(ConfigurationError, match="step"):
        record_from_dict(document)


@pytest.mark.parametrize(
    "start, end",
    [(-1, 2), (3, 2), (True, 2), (0, "2"), (0, 2.0)],
)
def test_range_refuses_coordinates_that_are_not_positions(start: Any, end: Any) -> None:
    with pytest.raises(ConfigurationError):
        Range(start, end, "trim")


def test_range_refuses_a_cause_or_replacement_outside_its_shape() -> None:
    with pytest.raises(ConfigurationError):
        Range(0, 1, "tidy")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ConfigurationError):
        Range(0, 1, "trim", messages=("text",))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ConfigurationError):
        Range(0, 1, "trim", compactor_id=4)  # pyright: ignore[reportArgumentType]


def test_a_range_cannot_cover_what_comes_after_it() -> None:
    assert Range(0, 5, "trim", position=5).to_position == 5
    with pytest.raises(ConfigurationError, match="own position"):
        Range(0, 6, "trim", position=5)


def test_a_commit_and_a_range_read_unknown_taint_when_their_writer_says_nothing() -> (
    None
):
    assert Commit("user", Message.user("hi")).taint is Taint.UNKNOWN
    assert Range(0, 1, "trim").taint is Taint.UNKNOWN


@pytest.mark.parametrize("taint", ["clean", None, 0, Taint])
def test_a_taint_that_is_not_a_taint_member_is_refused(taint: Any) -> None:
    with pytest.raises(ConfigurationError, match="Commit.taint"):
        Commit("user", Message.user("hi"), taint=taint)
    with pytest.raises(ConfigurationError, match="Range.taint"):
        Range(0, 1, "trim", taint=taint)


@pytest.mark.parametrize("cls", [Commit, Range])
def test_a_stored_taint_is_its_members_value(cls: type) -> None:
    document = _through_json(cls(**_SAMPLES[cls]).to_dict())
    assert document["taint"] == _SAMPLES[cls]["taint"].value


@pytest.mark.parametrize("cls", [Commit, Range])
@pytest.mark.parametrize("stored", ["CLEAN", "trusted", 1, None, ["clean"]])
def test_a_stored_taint_that_names_no_member_is_refused(cls: type, stored: Any) -> None:
    document = _through_json(cls(**_SAMPLES[cls]).to_dict())
    document["taint"] = stored
    with pytest.raises(ConfigurationError, match="taint"):
        record_from_dict(document)


@pytest.mark.parametrize("cls", [Commit, Range])
def test_a_stored_record_with_no_taint_is_refused(cls: type) -> None:
    document = _through_json(cls(**_SAMPLES[cls]).to_dict())
    del document["taint"]
    with pytest.raises(ConfigurationError, match="has no taint"):
        record_from_dict(document)


def test_a_rewound_cannot_point_past_itself() -> None:
    assert Rewound(5, position=5).to_position == 5
    with pytest.raises(ConfigurationError, match="own position"):
        Rewound(6, position=5)
    with pytest.raises(ConfigurationError):
        Rewound("3")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ConfigurationError):
        Rewound(-1)
    with pytest.raises(ConfigurationError):
        Rewound(True)


def test_status_holds_a_session_status_and_json_metadata() -> None:
    assert Status(SessionStatus.FAILED).metadata == {}
    with pytest.raises(ConfigurationError):
        Status("running")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ConfigurationError):
        Status(SessionStatus.RUNNING, metadata={"when": object()})  # pyright: ignore[reportArgumentType]


def test_answered_reads_its_request_id_from_its_response() -> None:
    assert Answered(_response()).request_id == "r1"
    with pytest.raises(ConfigurationError):
        Answered({"request_id": "r1"})  # pyright: ignore[reportArgumentType]


class TestRunState:
    def test_every_field_but_generation_options_is_json_by_construction(self) -> None:
        for name in _RUN_STATE_FIELDS:
            if name == "generation_options":
                continue
            with pytest.raises(ConfigurationError, match=name):
                RunState(**{**_RUN_STATE_FIELDS, name: object()})

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), {"a": {1, 2}}])
    def test_a_value_json_does_not_have_is_refused(self, value: Any) -> None:
        with pytest.raises(ConfigurationError):
            RunState(run_id="r", tool_state={"t": value})

    def test_a_container_that_holds_itself_is_refused(self) -> None:
        loop: list = []
        loop.append(loop)
        with pytest.raises(ConfigurationError):
            RunState(run_id="r", tool_state={"t": loop})

    def test_a_run_id_is_text(self) -> None:
        with pytest.raises(ConfigurationError):
            RunState(run_id=4)  # pyright: ignore[reportArgumentType]

    def test_it_holds_read_only_values(self) -> None:
        cursor: list[JsonValue] = [1]
        built = RunState(run_id="r", tool_state={"t": {"cursor": cursor}}, guard=["d"])  # pyright: ignore[reportArgumentType]
        cursor.append(2)
        held = built.tool_state["t"]
        assert isinstance(held, Mapping)
        assert held["cursor"] == (1,)
        assert built.guard == ("d",)
        with pytest.raises(TypeError):
            built.tool_state["x"] = 1  # pyright: ignore[reportIndexIssue]
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(built, "step", 2)

    def test_generation_options_hold_the_callers_values(self) -> None:
        """They are checked when Pending is built, so a run can hold anything until it pauses."""
        marker = object()
        built = RunState(run_id="r", generation_options={"seed": marker})
        assert built.generation_options["seed"] is marker
        with pytest.raises(TypeError):
            built.generation_options["seed"] = 1  # pyright: ignore[reportIndexIssue]

    def test_generation_options_must_be_a_mapping(self) -> None:
        with pytest.raises(ConfigurationError):
            RunState(run_id="r", generation_options=["temperature"])  # pyright: ignore[reportArgumentType]

    def test_a_missing_field_is_refused_on_read(self) -> None:
        document = _run_state().to_dict()
        del document["guard"]
        with pytest.raises(ConfigurationError, match="guard"):
            RunState.from_dict(document)

    def test_key_order_survives(self) -> None:
        options = {"z": 1, "a": 2, "m": 3}
        built = RunState(run_id="r", generation_options=options)
        back = RunState.from_dict(_through_json(built.to_dict()))
        assert list(back.generation_options) == ["z", "a", "m"]

    @pytest.mark.parametrize(
        "name, value",
        [
            ("step", "x"),
            ("step", True),
            ("step", None),
            ("step", 1.5),
            ("step", -1),
            ("max_retries", None),
            ("max_retries", "2"),
            ("parse_failures", True),
            ("tool_attempts", "4"),
            ("tool_successes", [2]),
            ("external_count", -1),
            ("similarity_threshold", "hi"),
            ("similarity_threshold", True),
            ("similarity_threshold", [0.5]),
            ("guard", "abc"),
            ("guard", 3),
            ("guard", ("d1", 2)),
            ("callables", "ab"),
            ("callables", (1,)),
            ("authorizers", "ab"),
            ("authorizers", {"a": 1}),
            ("retries", {"a": "b"}),
            ("retries", {"a": True}),
            ("retries", {"a": -1}),
            ("retries", ["a"]),
            ("tool_state", [1]),
            ("tool_state", "state"),
            ("in_step", ({"a": 1},)),
            ("in_step", ("d1",)),
            ("in_step", {"digest": "d1"}),
            ("in_step", ({"digest": "d1"},)),
            ("in_step", ({"call_id": 1, "digest": "d1"},)),
            ("in_step", ({"call_id": "c1", "digest": 1},)),
            ("in_step", ({"call_id": "c1", "digest": ""},)),
            ("in_step", ({"call_id": "c1", "digest": "d1", "succeeded": 1},)),
            ("generation_options", {1: "a"}),
        ],
    )
    def test_a_field_of_the_wrong_type_is_refused_where_it_is_built(
        self, name: str, value: Any
    ) -> None:
        with pytest.raises(ConfigurationError, match=name):
            RunState(run_id="r", **{name: value})

    @pytest.mark.parametrize(
        "name, value",
        [
            ("step", "x"),
            ("step", True),
            ("max_retries", None),
            ("guard", "abc"),
            ("callables", "ab"),
            ("retries", {"a": "b"}),
            ("in_step", [{"a": 1}]),
            ("similarity_threshold", "hi"),
        ],
    )
    def test_a_corrupt_stored_pending_is_refused_where_it_is_read(
        self, name: str, value: Any
    ) -> None:
        document = Pending(**_SAMPLES[Pending]).to_dict()
        document["run_state"][name] = value
        with pytest.raises(ConfigurationError, match=name):
            record_from_dict(_through_json(document))

    @pytest.mark.parametrize("value", [None, 0.5, 0.0])
    def test_a_similarity_threshold_is_a_number_or_none(self, value: Any) -> None:
        assert (
            RunState(run_id="r", similarity_threshold=value).similarity_threshold
            == value
        )

    def test_a_whole_number_threshold_reads_as_a_float(self) -> None:
        held = RunState(run_id="r", similarity_threshold=1).similarity_threshold
        assert held == 1.0
        assert type(held) is float

    def test_an_entry_of_in_step_is_a_call_id_a_digest_and_its_flags(self) -> None:
        entry = {"call_id": "c1", "digest": "d1", "succeeded": True, "external": False}
        built = RunState(run_id="r", in_step=[entry])  # pyright: ignore[reportArgumentType]
        assert built.in_step == (entry,)

    def test_generation_options_are_read_only_at_every_depth(self) -> None:
        stop = ["END"]
        options = {"stop": stop, "nested": {"keys": ["k"]}}
        built = RunState(run_id="r", generation_options=options)
        with pytest.raises(AttributeError):
            built.generation_options["stop"].append("b")
        with pytest.raises(TypeError):
            built.generation_options["nested"]["other"] = 1
        stop.append("b")
        assert built.generation_options["stop"] == ("END",)
        assert built.to_dict()["generation_options"] == {
            "stop": ["END"],
            "nested": {"keys": ["k"]},
        }

    def test_a_generation_option_that_holds_itself_names_run_state(self) -> None:
        held: Dict[str, Any] = {}
        held["self"] = held
        with pytest.raises(ConfigurationError) as refused:
            RunState(run_id="r", generation_options={"held": held})
        assert "RunState.generation_options" in str(refused.value)
        assert "tool call" not in str(refused.value)

    def test_a_nested_generation_option_keeps_the_callers_value(self) -> None:
        marker = object()
        built = RunState(run_id="r", generation_options={"seed": [marker]})
        assert built.generation_options["seed"][0] is marker

    def test_generation_options_that_hold_themselves_are_refused(self) -> None:
        loop: list = []
        loop.append(loop)
        with pytest.raises(ConfigurationError, match="generation_options"):
            RunState(run_id="r", generation_options={"stop": loop})


class TestGuardDigest:
    @pytest.mark.parametrize(
        "left, right",
        [
            (1, 1.0),
            (0, -0.0),
            (1, True),
            ({"a": 1}, {"a": 1.0}),
            ({"a": [1, {"b": 2.0}]}, {"a": [1.0, {"b": 2}]}),
            ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ],
    )
    def test_equal_inputs_read_alike(self, left: Any, right: Any) -> None:
        assert guard_digest("t", left, "o") == guard_digest("t", right, "o")

    @pytest.mark.parametrize(
        "other",
        [
            ("u", {"a": 1}, "o"),
            ("t", {"a": 2}, "o"),
            ("t", {"a": 1}, "p"),
            ("t", {"a": 1.5}, "o"),
            ("t", {"a": "1"}, "o"),
        ],
    )
    def test_a_different_call_reads_differently(self, other: Tuple[Any, ...]) -> None:
        assert guard_digest("t", {"a": 1}, "o") != guard_digest(*other)

    def test_it_is_plain_text_a_run_state_can_hold(self) -> None:
        digest = guard_digest("t", {"a": 1}, "o")
        assert RunState(run_id="r", guard=(digest,)).guard == (digest,)

    def test_an_input_json_does_not_have_is_refused(self) -> None:
        with pytest.raises(ConfigurationError):
            guard_digest("t", {"a": object()}, "o")  # pyright: ignore[reportArgumentType]


class TestPending:
    def test_a_generation_option_json_does_not_have_stops_it_being_built(self) -> None:
        state = RunState(run_id="r", generation_options={"seed": object()})
        with pytest.raises(ConfigurationError, match="generation_options"):
            Pending(state, (PendingCall("c1"),))

    @pytest.mark.parametrize("field_name", ["decision", "state"])
    def test_a_call_value_json_does_not_have_stops_it_being_built(
        self, field_name: str
    ) -> None:
        with pytest.raises(ConfigurationError, match=field_name):
            PendingCall("c1", **{field_name: object()})  # pyright: ignore[reportArgumentType]

    def test_a_request_must_be_one(self) -> None:
        with pytest.raises(ConfigurationError):
            PendingCall("c1", requests=("Which region?",))  # pyright: ignore[reportArgumentType]

    def test_it_holds_a_run_state(self) -> None:
        with pytest.raises(ConfigurationError):
            Pending({"run_id": "r"}, ())  # pyright: ignore[reportArgumentType]

    def test_it_holds_pending_calls(self) -> None:
        with pytest.raises(ConfigurationError):
            Pending(RunState(run_id="r"), ({"call_id": "c1"},))  # pyright: ignore[reportArgumentType]

    def test_a_call_id_is_required_text(self) -> None:
        with pytest.raises(ConfigurationError):
            PendingCall("")
        with pytest.raises(ConfigurationError):
            PendingCall(3)  # pyright: ignore[reportArgumentType]


class TestInputValues:
    def test_a_request_mints_its_id_and_defaults_to_a_tool_asking(self) -> None:
        first = InputRequest(prompt="Which region?")
        second = InputRequest(prompt="Which region?")
        assert first.request_id != second.request_id
        assert first.origin == "tool"
        assert first.tool_input is None

    def test_a_request_takes_its_fields_in_order(self) -> None:
        built = InputRequest("p", "t", {"a": 1}, "authorizer", "r9")
        assert (built.prompt, built.tool_name, built.origin, built.request_id) == (
            "p",
            "t",
            "authorizer",
            "r9",
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"prompt": 3},
            {"prompt": "p", "tool_name": 3},
            {"prompt": "p", "origin": "person"},
            {"prompt": "p", "request_id": ""},
            {"prompt": "p", "tool_input": object()},
        ],
    )
    def test_a_malformed_request_is_refused(self, kwargs: Dict[str, Any]) -> None:
        with pytest.raises(ConfigurationError):
            InputRequest(**kwargs)

    def test_a_response_takes_the_surface_call(self) -> None:
        built = InputResponse("r1", allowed=True)
        assert built.request_id == "r1"
        assert built.allowed is True
        assert built.arguments is None
        assert built.answer is None

    def test_a_response_never_defaults_to_yes(self) -> None:
        with pytest.raises(TypeError):
            InputResponse("r1")  # pyright: ignore[reportCallIssue]

    @pytest.mark.parametrize("allowed", ["no", 0, 1, None])
    def test_allowed_is_a_real_bool(self, allowed: Any) -> None:
        with pytest.raises(ConfigurationError):
            InputResponse("r1", allowed=allowed)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"request_id": 3, "allowed": True},
            {"request_id": "", "allowed": True},
            {"request_id": "r", "allowed": True, "arguments": ["not", "an", "object"]},
            {"request_id": "r", "allowed": True, "arguments": {"a": object()}},
            {"request_id": "r", "allowed": True, "answer": object()},
        ],
    )
    def test_a_malformed_response_is_refused(self, kwargs: Dict[str, Any]) -> None:
        with pytest.raises(ConfigurationError):
            InputResponse(**kwargs)

    def test_needs_input_holds_its_requests_as_a_tuple(self) -> None:
        assert NeedsInput([_request()]).requests == (_request(),)  # pyright: ignore[reportArgumentType]

    def test_needs_input_with_nothing_to_ask_is_refused(self) -> None:
        """A caller's while loop would answer it with nothing, forever."""
        with pytest.raises(ConfigurationError):
            NeedsInput([])  # pyright: ignore[reportArgumentType]
        with pytest.raises(ConfigurationError):
            NeedsInput(["Which region?"])  # pyright: ignore[reportArgumentType]
        with pytest.raises(ConfigurationError):
            NeedsInput(_request())  # pyright: ignore[reportArgumentType]

    def test_resume_input_holds_its_responses_as_a_tuple(self) -> None:
        assert ResumeInput([_response()]).responses == (_response(),)  # pyright: ignore[reportArgumentType]

    def test_an_empty_resume_input_is_refused(self) -> None:
        """session_log.pending is the read, so an empty answer means nothing."""
        with pytest.raises(InvalidAgentInputError, match="pending"):
            ResumeInput([])  # pyright: ignore[reportArgumentType]

    def test_a_resume_input_holds_responses(self) -> None:
        with pytest.raises(ConfigurationError):
            ResumeInput(["yes"])  # pyright: ignore[reportArgumentType]


class TestARecordHoldsItsMessagesFrozen:
    def test_a_commits_message_metadata_is_read_only_through_every_level(self) -> None:
        message = Message.user("a", metadata={"tags": ["x"], "by": {"name": "me"}})
        commit = Commit("user", message)
        assert isinstance(commit.content, Message)
        with pytest.raises(TypeError):
            commit.content.metadata["by"]["name"] = "them"
        assert not hasattr(commit.content.metadata["tags"], "append")
        assert commit.content.metadata["by"]["name"] == "me"
        assert tuple(commit.content.metadata["tags"]) == ("x",)
        assert commit.content.text == "a"

    def test_a_ranges_messages_are_read_only_through_every_level(self) -> None:
        message = Message.user(
            "short", provenance=Provenance.SUMMARY, metadata={"files": [{"a": 1}]}
        )
        record = Range(0, 2, "compaction", messages=(message,))
        with pytest.raises(TypeError):
            record.messages[0].metadata["files"][0]["a"] = 2
        assert record.messages[0].metadata["files"][0]["a"] == 1

    def test_a_frozen_message_still_writes_and_reads_its_document(self) -> None:
        message = Message.user("a", metadata={"tags": ["x"], "by": {"name": "me"}})
        commit = Commit("user", message, session_id="s1", position=0, boundary=True)
        document = _through_json(commit.to_dict())
        assert document["content"]["metadata"] == {"tags": ["x"], "by": {"name": "me"}}
        assert record_from_dict(document) == commit
        summary = Range(
            0, 1, "compaction", messages=(message,), session_id="s1", position=1
        )
        assert record_from_dict(_through_json(summary.to_dict())) == summary

    @pytest.mark.parametrize("metadata", [{"when": object()}, {"n": {1, 2}}, {3: "x"}])
    def test_metadata_that_is_not_json_is_refused(self, metadata: Any) -> None:
        with pytest.raises(ConfigurationError):
            Commit("user", Message.user("a", metadata=metadata))
        with pytest.raises(ConfigurationError):
            Range(0, 1, "trim", messages=(Message.user("a", metadata=metadata),))
