# <NOT_REVIEWED>
# tests/core/test_message_provenance.py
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
        message = Message.user("x", provenance=Provenance.CONTEXT)
        assert message.with_text("y").provenance is Provenance.CONTEXT
        assert (
            dataclasses.replace(message, importance="pinned").provenance
            is Provenance.CONTEXT
        )
        assert copy.deepcopy(message).provenance is Provenance.CONTEXT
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
