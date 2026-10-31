# <NOT_REVIEWED>
"""Tests for Message.provenance: the field, its wire form and the request it hides."""

import copy
import dataclasses
import pickle

import pytest

import fairlib
from fairlib.core.errors import ConfigurationError
from fairlib.core.message import (
    Message,
    Provenance,
    TextBlock,
    current_request_index,
)
from fairlib.core.session import SessionRecord


class TestTheField:
    def test_a_first_message_has_none(self):
        assert Message.user("hi").provenance is None
        assert Message.assistant("hi").provenance is None
        assert Message.system("hi").provenance is None
        assert Message.tool_result("c1", "hi").provenance is None

    def test_a_turn_the_framework_writes_names_its_origin(self):
        user = Message.user("x", provenance=Provenance.CORRECTION)
        assistant = Message.assistant("x", provenance=Provenance.SUMMARY)
        built = Message(
            role="user",
            content=(TextBlock("x"),),
            provenance=Provenance.OBSERVATION,
        )
        assert user.provenance is Provenance.CORRECTION
        assert assistant.provenance is Provenance.SUMMARY
        assert built.provenance is Provenance.OBSERVATION

    @pytest.mark.parametrize("value", ["observation", True, 1, object()])
    def test_anything_but_a_member_is_refused(self, value):
        with pytest.raises(ConfigurationError, match="provenance"):
            Message(role="user", content=(), provenance=value)

    def test_every_copy_keeps_it(self):
        message = Message.user("x", provenance=Provenance.RE_GROUND)
        assert message.with_text("y").provenance is Provenance.RE_GROUND
        assert (
            dataclasses.replace(message, importance="pinned").provenance
            is Provenance.RE_GROUND
        )
        assert copy.deepcopy(message).provenance is Provenance.RE_GROUND
        assert pickle.loads(pickle.dumps(message)) == message

    def test_it_takes_part_in_equality(self):
        assert Message.user("x") != Message.user("x", provenance=Provenance.SUMMARY)

    def test_the_type_is_a_root_export(self):
        assert fairlib.Provenance is Provenance
        assert "Provenance" in fairlib.__all__

    @pytest.mark.parametrize(
        "name",
        [
            "has_marker",
            "FRAMEWORK_MARKER_KEYS",
            "OBSERVATION_MARKER_KEY",
            "CORRECTION_MARKER_KEY",
            "RE_GROUND_MARKER_KEY",
            "SUMMARY_MARKER_KEY",
            "WORKER_SUMMARY_MARKER_KEY",
        ],
    )
    def test_the_marker_names_are_gone_from_the_root(self, name):
        assert name not in fairlib.__all__
        with pytest.raises(AttributeError):
            getattr(fairlib, name)


class TestTheWire:
    def test_a_member_is_written_as_its_value(self):
        message = Message.user("x", provenance=Provenance.OBSERVATION)
        assert message.to_dict()["provenance"] == "observation"

    def test_none_is_written_as_null(self):
        assert Message.user("x").to_dict()["provenance"] is None

    @pytest.mark.parametrize("member", list(Provenance))
    def test_a_member_round_trips(self, member):
        message = Message.user("x", provenance=member)
        assert Message.from_dict(message.to_dict()) == message

    def test_a_document_without_it_reads_as_none(self):
        document = Message.user("x").to_dict()
        del document["provenance"]
        assert Message.from_dict(document).provenance is None

    @pytest.mark.parametrize("value", ["nope", 1, True, ["observation"]])
    def test_a_value_naming_no_member_is_refused(self, value):
        document = Message.user("x").to_dict()
        document["provenance"] = value
        with pytest.raises(ConfigurationError, match="provenance"):
            Message.from_dict(document)


class TestMetadataIsTheCallers:
    @pytest.mark.parametrize(
        "key",
        [
            "fairlib.observation",
            "fairlib.correction",
            "fairlib.summary",
            "fairlib.re_grounded",
        ],
    )
    def test_a_former_marker_key_is_an_ordinary_key(self, key):
        message = Message.user("hi", metadata={key: True})
        assert message.provenance is None
        assert current_request_index([message]) == 0
        assert Message.from_dict(message.to_dict()).metadata == {key: True}


class TestCurrentRequestIndex:
    @pytest.mark.parametrize("member", list(Provenance))
    def test_a_turn_the_framework_wrote_is_never_the_request(self, member):
        history = [Message.user("request"), Message.user("x", provenance=member)]
        assert current_request_index(history) == 0

    def test_only_framework_turns_leave_no_request(self):
        history = [Message.user("x", provenance=Provenance.CORRECTION)]
        assert current_request_index(history) is None


def _record(version, *messages):
    return {"version": version, "session_id": "s", "messages": list(messages)}


def _document(role, text, **fields):
    return {"role": role, "content": text, **fields}


class TestTheSessionRecord:
    def test_provenance_round_trips_at_the_current_version(self):
        record = SessionRecord(
            session_id="s",
            messages=(
                Message.user("request"),
                Message.user("x", provenance=Provenance.OBSERVATION),
            ),
        )
        assert SessionRecord.from_dict(record.to_dict()) == record

    def test_a_marker_key_at_the_current_version_is_an_ordinary_key(self):
        record = SessionRecord(
            session_id="s",
            messages=(Message.user("x", metadata={"fairlib.observation": True}),),
        )
        (loaded,) = SessionRecord.from_dict(record.to_dict()).messages
        assert loaded.metadata == {"fairlib.observation": True}
        assert loaded.provenance is None

    @pytest.mark.parametrize(
        "key",
        [
            "fairlib.observation",
            "fairlib.correction",
            "fairlib.summary",
            "fairlib.summary_body",
            "fairlib.re_grounded",
            "fairlib.worker_summary",
        ],
    )
    def test_an_older_record_drops_its_marker_keys(self, key):
        document = _document("user", "x", metadata={key: True, "source": "kept"})
        (loaded,) = SessionRecord.from_dict(_record(3, document)).messages
        assert loaded.metadata == {"source": "kept"}
        assert loaded.provenance is None

    def test_an_older_record_with_no_marker_keeps_its_metadata(self):
        document = _document("user", "x", metadata={"source": "kept"})
        (loaded,) = SessionRecord.from_dict(_record(3, document)).messages
        assert loaded.metadata == {"source": "kept"}

    def test_older_metadata_that_is_not_an_object_is_still_refused(self):
        document = _document("user", "x", metadata=["nope"])
        with pytest.raises(ConfigurationError, match="metadata"):
            SessionRecord.from_dict(_record(3, document))

    def test_a_late_system_turn_is_stamped_by_position(self):
        loaded = SessionRecord.from_dict(
            _record(
                2,
                _document("system", "opening"),
                _document("user", "request"),
                _document("system", "a correction"),
                _document("assistant", "a call"),
                _document("system", "one result"),
                _document("system", "the next result"),
            )
        ).messages
        assert [m.role for m in loaded] == [
            "system",
            "user",
            "user",
            "assistant",
            "user",
            "user",
        ]
        assert [m.provenance for m in loaded] == [
            None,
            None,
            Provenance.CORRECTION,
            None,
            Provenance.OBSERVATION,
            Provenance.OBSERVATION,
        ]
        assert all(not m.metadata for m in loaded)

    def test_a_late_system_turn_is_stamped_whatever_key_it_carried(self):
        loaded = SessionRecord.from_dict(
            _record(
                2,
                _document("user", "request"),
                _document(
                    "system", "x", metadata={"fairlib.summary": True, "source": "kept"}
                ),
            )
        ).messages
        assert loaded[1].provenance is Provenance.CORRECTION
        assert loaded[1].metadata == {"source": "kept"}
