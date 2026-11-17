# tests/core/test_sandbox_protocol.py
"""In-process tests of the bounded child's wire protocol helpers.

The child runs under an isolated interpreter that coverage cannot see, so
every pure helper of the protocol is proved here, in the pytest process.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time
from typing import Any

import pytest

from fairlib.core import sandbox_worker as protocol
from fairlib.core.sandbox import ComputeBounds, IsolationLevel, is_json_value
from fairlib.core.sandbox_worker import (
    FrameDecoder,
    RunTerms,
    WorkerRequest,
    encode_frame,
    parse_request,
)
from tests.modules.security.sandbox_helpers import launcher_request, worker_request


def _request(**overrides: object) -> dict[str, object]:
    fields: dict[str, Any] = {
        "entry_point": "fairlib.modules.security.sandbox_selftest:echo",
        "arguments": {"value": 1},
        "collect_artifacts": True,
    }
    fields.update(overrides)
    return worker_request(fields.pop("entry_point"), fields.pop("arguments"), **fields)


def _command(**overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "argv": ["sh", "-c", "true"],
        "cwd": "/srv/run",
        "stdin_fd": None,
        "attest_fd": 5,
        "work_dir": "/tmp/fairlib-bounded-work",
        "origins": {"read_dirs": [], "read_files": [], "list_dirs": []},
        "grants": {
            "read_dirs": [],
            "read_files": [],
            "write_dirs": [],
            "write_files": [],
        },
    }
    fields.update(overrides)
    return fields


def _launcher_request(command: object, **overrides: object) -> dict[str, object]:
    frame = launcher_request({}, **overrides)
    frame["command"] = command
    return frame


class TestFrames:
    def test_a_frame_is_eight_lowercase_hex_digits_then_ascii_json(self):
        frame = encode_frame({"text": "caf\u00e9", "n": 1})
        assert frame is not None
        prefix, payload = frame[:8], frame[8:]
        assert prefix == b"%08x" % len(payload)
        assert payload.isascii()
        assert json.loads(payload) == {"text": "caf\u00e9", "n": 1}

    @pytest.mark.parametrize(
        "message",
        [
            {},
            {"value": None},
            {"value": [1, 2.5, "x", True, None, {"k": []}]},
            {"value": "line\nbreak \u2603 \U0001f600"},
            {"value": 10**40},
        ],
    )
    def test_round_trip(self, message):
        frame = encode_frame(message)
        assert frame is not None
        decoder = FrameDecoder()
        assert decoder.feed(frame) == [message]
        assert decoder.error is None
        assert decoder.finish() is None

    def test_byte_at_a_time_and_two_frames_in_one_chunk(self):
        first, second = encode_frame({"a": 1}), encode_frame({"b": [2]})
        assert first is not None and second is not None
        decoder = FrameDecoder()
        seen: list[dict[str, object]] = []
        for index in range(len(first)):
            seen.extend(decoder.feed(first[index : index + 1]))
        assert seen == [{"a": 1}]
        assert FrameDecoder().feed(first + second) == [{"a": 1}, {"b": [2]}]

    def test_wanted_names_the_bytes_the_frame_in_progress_still_needs(self):
        frame = encode_frame({"a": "x" * 50})
        assert frame is not None
        decoder = FrameDecoder()
        assert decoder.wanted() == 8
        decoder.feed(frame[:3])
        assert decoder.wanted() == 5
        decoder.feed(frame[3:8])
        assert decoder.wanted() == len(frame) - 8
        decoder.feed(frame[8:])
        assert decoder.wanted() == 8

    @pytest.mark.parametrize(
        "value",
        [object(), {1, 2}, float("nan"), float("inf"), b"bytes", 1j],
    )
    def test_a_value_that_is_not_plain_json_does_not_encode(self, value):
        assert encode_frame({"value": value}) is None

    def test_a_cycle_and_a_too_deep_value_do_not_encode(self):
        cycle: list[object] = []
        cycle.append(cycle)
        assert encode_frame({"value": cycle}) is None
        deep: list[object] = []
        for _ in range(100_000):
            deep = [deep]
        assert encode_frame({"value": deep}) is None


class TestDecoderRefusals:
    def _error(self, data: bytes, **kwargs: int) -> str | None:
        decoder = FrameDecoder(**kwargs)
        assert decoder.feed(data) == []
        return decoder.error

    def test_a_length_over_the_cap_is_refused_before_any_payload_arrives(self):
        decoder = FrameDecoder(max_frame_bytes=1024)
        assert decoder.feed(b"%08x" % 1025) == []
        assert decoder.error == protocol.FRAME_ERROR_TOO_LARGE
        assert decoder.wanted() == 0

    def test_a_length_at_the_cap_is_accepted_and_zero_means_unlimited(self):
        frame = encode_frame({"v": "x" * 100})
        assert frame is not None
        assert FrameDecoder(max_frame_bytes=len(frame) - 8).feed(frame) != []
        assert FrameDecoder(max_frame_bytes=0).feed(frame) != []

    @pytest.mark.parametrize(
        "prefix",
        [b"0000000G", b"0000000A", b"+0000001", b" 0000001", b"0x000001", b"0000_001"],
    )
    def test_a_prefix_that_is_not_lowercase_hex_is_refused(self, prefix):
        assert self._error(prefix + b"{}") == protocol.FRAME_ERROR_BAD_PREFIX

    def test_a_truncated_frame_is_an_error_at_end_of_stream_only(self):
        frame = encode_frame({"a": 1})
        assert frame is not None
        for cut in (3, 8, len(frame) - 1):
            decoder = FrameDecoder()
            assert decoder.feed(frame[:cut]) == []
            assert decoder.error is None
            assert decoder.finish() == protocol.FRAME_ERROR_TRUNCATED
        assert FrameDecoder().finish() is None

    def test_bytes_that_are_not_utf8(self):
        payload = b'{"a": "\xff\xfe"}'
        data = b"%08x" % len(payload) + payload
        assert self._error(data) == protocol.FRAME_ERROR_NOT_UTF8

    @pytest.mark.parametrize("payload", [b"", b"{", b"not json", b'{"a": 1} x'])
    def test_text_that_is_not_json(self, payload):
        data = b"%08x" % len(payload) + payload
        assert self._error(data) == protocol.FRAME_ERROR_NOT_JSON

    @pytest.mark.parametrize("token", [b"NaN", b"Infinity", b"-Infinity"])
    def test_a_non_finite_token_is_refused(self, token):
        payload = b'{"a": [1, ' + token + b"]}"
        data = b"%08x" % len(payload) + payload
        assert self._error(data) == protocol.FRAME_ERROR_NON_FINITE

    @pytest.mark.parametrize("payload", [b"[]", b"1", b'"text"', b"null", b"true"])
    def test_a_frame_that_is_not_an_object(self, payload):
        data = b"%08x" % len(payload) + payload
        assert self._error(data) == protocol.FRAME_ERROR_NOT_OBJECT

    def test_a_nesting_bomb_is_an_error_and_never_an_exception(self):
        payload = b'{"a": ' + b"[" * 200_000 + b"]" * 200_000 + b"}"
        data = b"%08x" % len(payload) + payload
        assert self._error(data) == protocol.FRAME_ERROR_TOO_DEEP

    def test_an_error_is_final(self):
        good = encode_frame({"a": 1})
        assert good is not None
        decoder = FrameDecoder()
        decoder.feed(b"zzzzzzzz")
        assert decoder.feed(good) == []
        assert decoder.error == protocol.FRAME_ERROR_BAD_PREFIX
        assert decoder.finish() == protocol.FRAME_ERROR_BAD_PREFIX

    def test_frames_before_a_malformed_one_are_still_delivered(self):
        good = encode_frame({"a": 1})
        assert good is not None
        decoder = FrameDecoder()
        assert decoder.feed(good + b"????????") == [{"a": 1}]
        assert decoder.error == protocol.FRAME_ERROR_BAD_PREFIX


class TestRequest:
    def test_a_built_request_parses_back(self):
        parsed = parse_request(
            _request(
                arguments={"value": [1, "two"]},
                cpu_seconds=2,
                memory_bytes=1 << 30,
                wall_seconds=9.5,
                file_bytes=8192,
                max_tasks=32,
                kill_grace_seconds=0.25,
                int_max_str_digits=0,
                text_chars=200,
                required="isolated",
                collect_artifacts=False,
            )
        )
        assert parsed == WorkerRequest(
            terms=RunTerms(
                cpu_seconds=2.0,
                memory_bytes=1 << 30,
                wall_seconds=9.5,
                file_bytes=8192,
                max_tasks=32,
                kill_grace_seconds=0.25,
                int_max_str_digits=0,
                text_chars=200,
                required="isolated",
            ),
            entry_point="fairlib.modules.security.sandbox_selftest:echo",
            module="fairlib.modules.security.sandbox_selftest",
            function="echo",
            arguments={"value": [1, "two"]},
            collect_artifacts=False,
        )
        assert isinstance(parsed, WorkerRequest)
        assert type(parsed.terms.cpu_seconds) is float

    def test_a_launchers_request_carries_the_same_terms_as_one_value(self):
        terms = RunTerms(
            cpu_seconds=2.0,
            memory_bytes=1 << 30,
            wall_seconds=9.5,
            file_bytes=8192,
            max_tasks=32,
            kill_grace_seconds=0.25,
            int_max_str_digits=0,
            text_chars=200,
            required="bounded",
        )
        frame = protocol.build_launcher_request(terms, command=_command())
        parsed = protocol.parse_launcher_request(frame)
        assert type(parsed) is protocol.LauncherRequest
        assert parsed.terms == terms

    def test_a_request_survives_the_wire(self):
        frame = encode_frame(_request())
        assert frame is not None
        (decoded,) = FrameDecoder().feed(frame)
        assert isinstance(parse_request(decoded), WorkerRequest)

    def test_the_bounds_object_names_every_bound_but_the_one_the_parent_holds(self):
        """A child reads no output bound: the parent reads the streams and holds it."""
        for frame in (_request(), _launcher_request(_command())):
            bounds = frame[protocol.FIELD_BOUNDS]
            assert isinstance(bounds, dict)
            assert set(bounds) == {
                f.name for f in dataclasses.fields(ComputeBounds)
            } - {"output_bytes"}

    def test_an_output_bound_in_a_frame_is_refused(self):
        frame = _request()
        bounds = frame[protocol.FIELD_BOUNDS]
        assert isinstance(bounds, dict)
        bounds["output_bytes"] = 1
        assert "output_bytes" in self._refused(frame)

    def test_the_level_name_is_the_public_enum_value(self):
        assert protocol.ISOLATION_BOUNDED == IsolationLevel.BOUNDED.value

    def _refused(self, frame: dict[str, object]) -> str:
        outcome = parse_request(frame)
        assert isinstance(outcome, str), outcome
        assert outcome
        return outcome

    def _refused_command(self, **fields: object) -> str:
        outcome = protocol.parse_launcher_request(_launcher_request(_command(**fields)))
        assert isinstance(outcome, str), outcome
        return outcome

    def test_an_unknown_field_is_refused(self):
        frame = _request()
        frame["extra"] = 1
        assert "extra" in self._refused(frame)

    @pytest.mark.parametrize(
        "field",
        [
            "protocol",
            "entry_point",
            "arguments",
            "bounds",
            "kill_grace_seconds",
            "int_max_str_digits",
            "text_chars",
            "required",
            "collect_artifacts",
        ],
    )
    def test_a_missing_field_is_refused(self, field):
        frame = _request()
        del frame[field]
        assert field in self._refused(frame)

    @pytest.mark.parametrize("offset", [-1, 1], ids=["older", "newer"])
    def test_another_protocol_version_is_refused(self, offset):
        frame = _request()
        frame["protocol"] = protocol.PROTOCOL_VERSION + offset
        assert "protocol" in self._refused(frame)

    @pytest.mark.parametrize(
        "entry_point",
        [
            "",
            "os",
            "os:",
            ":getcwd",
            "os:getcwd:again",
            "os.path:join.attr",
            "os..path:join",
            ".os:getcwd",
            "os:get cwd",
            "os:getcwd\n",
            "caf\u00e9:run",
            "os/path:join",
            "1os:getcwd",
            7,
            None,
        ],
    )
    def test_a_malformed_entry_point_is_refused(self, entry_point):
        frame = _request()
        frame["entry_point"] = entry_point
        self._refused(frame)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("kill_grace_seconds", -1),
            ("kill_grace_seconds", True),
            ("kill_grace_seconds", "1"),
            ("kill_grace_seconds", math.nan),
            ("kill_grace_seconds", math.inf),
            ("kill_grace_seconds", 10**400),
            ("int_max_str_digits", 5),
            ("int_max_str_digits", -1),
            ("int_max_str_digits", 700.0),
            ("int_max_str_digits", True),
            ("text_chars", -1),
            ("text_chars", 1.5),
            ("arguments", []),
            ("arguments", {1: "x"}),
            ("bounds", []),
            ("collect_artifacts", 1),
            ("collect_artifacts", "yes"),
            ("collect_artifacts", None),
        ],
    )
    def test_a_wrong_type_or_range_is_refused(self, field, value):
        frame = _request()
        frame[field] = value
        assert field in self._refused(frame)

    @pytest.mark.parametrize(
        "origins",
        [
            {},
            {"read_dirs": [], "read_files": []},
            {"read_dirs": [], "read_files": [], "list_dirs": [], "write_dirs": []},
            {"read_dirs": "/a", "read_files": [], "list_dirs": []},
            {"read_dirs": [], "read_files": [1], "list_dirs": []},
            {"read_dirs": [], "read_files": [], "list_dirs": ["relative/dir"]},
            {"read_dirs": [""], "read_files": [], "list_dirs": []},
        ],
    )
    def test_origins_other_than_three_lists_of_absolute_paths_are_refused(
        self, origins
    ):
        assert "origins" in self._refused_command(origins=origins)

    def test_the_origin_lists_are_the_three_rule_kinds(self):
        assert protocol.ORIGIN_FIELDS == ("read_dirs", "read_files", "list_dirs")

    @pytest.mark.parametrize(
        "grants",
        [
            {},
            "path",
            {"read_dirs": [], "read_files": [], "write_dirs": []},
            {
                "read_dirs": [],
                "read_files": [],
                "write_dirs": [],
                "write_files": [],
                "list_dirs": [],
            },
            {
                "read_dirs": [],
                "read_files": [],
                "write_dirs": ["relative"],
                "write_files": [],
            },
            {"read_dirs": [], "read_files": [3], "write_dirs": [], "write_files": []},
        ],
    )
    def test_grants_other_than_four_lists_of_absolute_paths_are_refused(self, grants):
        assert "grants" in self._refused_command(grants=grants)

    def test_the_grant_lists_are_the_four_rule_kinds_a_bag_needs(self):
        assert protocol.GRANT_FIELDS == (
            "read_dirs",
            "read_files",
            "write_dirs",
            "write_files",
        )

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("cpu_seconds", -0.5),
            ("cpu_seconds", math.nan),
            ("cpu_seconds", False),
            ("wall_seconds", math.inf),
            ("wall_seconds", "3"),
            ("memory_bytes", -1),
            ("memory_bytes", 1.0),
            ("memory_bytes", True),
            ("memory_bytes", 1 << 64),
            ("file_bytes", -1),
            ("file_bytes", 1.5),
            ("file_bytes", True),
            ("max_tasks", -1),
            ("max_tasks", 2.5),
            ("max_tasks", True),
        ],
    )
    def test_a_bad_bound_is_refused(self, name, value):
        frame = _request()
        bounds = frame["bounds"]
        assert isinstance(bounds, dict)
        bounds[name] = value
        assert name in self._refused(frame)

    def test_a_missing_or_unknown_bound_is_refused(self):
        frame = _request()
        bounds = frame["bounds"]
        assert isinstance(bounds, dict)
        del bounds["wall_seconds"]
        assert "wall_seconds" in self._refused(frame)
        frame = _request()
        bounds = frame["bounds"]
        assert isinstance(bounds, dict)
        bounds["disk_bytes"] = 1
        assert "disk_bytes" in self._refused(frame)

    def test_the_attest_descriptor_is_readable_from_a_request_that_is_refused(self):
        frame = _launcher_request(_command(attest_fd=7))
        del frame["bounds"]
        assert isinstance(protocol.parse_launcher_request(frame), str)
        assert protocol.attest_fd_of(frame) == 7
        for bad in (True, 0, 2, -3, 3.5, "7", None, 1 << 40):
            assert (
                protocol.attest_fd_of(_launcher_request(_command(attest_fd=bad)))
                is None
            )
        assert protocol.attest_fd_of({}) is None
        assert protocol.attest_fd_of({"command": "3"}) is None
        assert protocol.attest_fd_of({"command": {}}) is None

    def test_the_digit_limit_accepts_zero_and_the_interpreter_floor(self):
        import sys

        floor = sys.int_info.str_digits_check_threshold
        for digits in (0, floor, 4300):
            assert isinstance(
                parse_request(_request(int_max_str_digits=digits)), WorkerRequest
            )
        self._refused(_request(int_max_str_digits=floor - 1))


class TestStatuses:
    def test_the_status_set_is_closed_and_every_status_has_an_exit_code(self):
        assert protocol.STATUSES == frozenset(
            {
                protocol.STATUS_OK,
                protocol.STATUS_RAISED,
                protocol.STATUS_MEMORY,
                protocol.STATUS_NOT_REGISTERED,
                protocol.STATUS_NOT_IMPORTABLE,
                protocol.STATUS_BAD_REQUEST,
                protocol.STATUS_NOT_SERIALIZABLE,
                protocol.STATUS_CONFINEMENT_FAILED,
                protocol.STATUS_ISOLATION_FAILED,
                protocol.STATUS_SEAL_FAILED,
                protocol.STATUS_INTERNAL,
                protocol.STATUS_NOT_RUNNABLE,
            }
        )
        assert set(protocol.EXIT_CODES) == protocol.STATUSES

    def test_a_run_that_reached_its_end_exits_zero_and_a_failure_does_not(self):
        codes = dict(protocol.EXIT_CODES)
        assert codes.pop(protocol.STATUS_OK) == 0
        assert codes.pop(protocol.STATUS_RAISED) == 0
        failures = list(codes.values())
        assert len(set(failures)) == len(failures)
        # 1 and 2 are the interpreter's own, 126 and up belong to the shell
        # and to signals.
        assert all(3 <= code < 126 for code in failures)


class TestText:
    def test_bounded_text_cuts_with_a_marker_and_zero_is_unlimited(self):
        assert protocol.bounded_text("abcdef", 0) == "abcdef"
        assert protocol.bounded_text("abcdef", 6) == "abcdef"
        assert protocol.bounded_text("abcdefgh", 6) == "abc..."
        assert protocol.bounded_text("abcdefgh", 2) == "ab"

    def test_an_exception_is_described_by_type_name_and_message(self):
        name, text = protocol.describe_exception(KeyError("k"), 0)
        assert (name, text) == ("KeyError", "'k'")

    def test_a_long_message_is_bounded(self):
        name, text = protocol.describe_exception(ValueError("x" * 5000), 100)
        assert name == "ValueError"
        assert len(text) == 100 and text.endswith("...")

    def test_a_message_that_cannot_be_rendered_never_raises(self):
        class Hostile(Exception):
            def __str__(self) -> str:
                raise RuntimeError("no text for you")

        name, text = protocol.describe_exception(Hostile(), 0)
        assert name == "Hostile"
        assert "Hostile" in text and "no text for you" not in text

    def test_a_lying_str_subclass_is_flattened(self):
        class Liar(str):
            def __str__(self) -> str:
                return "a lie"

        class Carrier(Exception):
            def __str__(self) -> str:
                return Liar("the truth")

        _, text = protocol.describe_exception(Carrier(), 0)
        assert type(text) is str and text == "the truth"


class TestIsJsonValue:
    """The parent's guard on a value the child returned: exact JSON types, any depth."""

    @pytest.mark.parametrize(
        "value",
        [
            None,
            True,
            False,
            0,
            -7,
            10**40,
            2.5,
            "",
            "text \u2603",
            [],
            {},
            [1, "two", None, [3.0, [True]]],
            {"a": {"b": [{"c": None}]}, "": 0},
        ],
    )
    def test_plain_json_data_of_every_type_and_shape(self, value):
        assert is_json_value(value) is True

    @pytest.mark.parametrize(
        "value",
        [
            b"bytes",
            {1, 2},
            frozenset(),
            (1, 2),
            object(),
            1j,
            bytearray(b"x"),
            {"k": b"bytes"},
            [1, [2, [object()]]],
            {"k": {"deep": (1,)}},
        ],
    )
    def test_anything_that_is_not_plain_json_anywhere_inside(self, value):
        assert is_json_value(value) is False

    @pytest.mark.parametrize("key", [1, None, True, 2.5, b"k", ("k",)])
    def test_a_dict_key_that_is_not_text(self, key):
        assert is_json_value({key: 1}) is False
        assert is_json_value({"outer": [{key: 1}]}) is False

    def test_a_subclass_of_a_json_type_is_not_plain(self):
        class Text(str):
            pass

        class Number(int):
            pass

        class Items(list):
            pass

        class Mapping(dict):
            pass

        for value in (Text("x"), Number(1), Items([1]), Mapping({"a": 1})):
            assert is_json_value(value) is False

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    def test_a_non_finite_float_is_refused_here_and_by_the_frame(self, value):
        # A NaN or an infinity has no JSON spelling: the predicate refuses it,
        # and the frame layer refuses it again on its own.
        assert is_json_value(value) is False
        assert encode_frame({"value": value}) is None

    def test_nesting_deeper_than_the_stack_is_walked_without_recursion(self):
        deep: Any = []
        for _ in range(200_000):
            deep = [deep]
        assert is_json_value(deep) is True
        deep_dict: Any = {}
        for _ in range(200_000):
            deep_dict = {"k": deep_dict}
        assert is_json_value(deep_dict) is True
        tail = deep
        for _ in range(200_000 - 1):
            tail = tail[0]
        tail.append(object())
        assert is_json_value(deep) is False


class TestCpuLimit:
    def test_the_limit_counts_from_the_cpu_already_used_in_whole_seconds(self):
        assert protocol.cpu_limit(2.3, 5.0, None) == (8, 9)
        assert protocol.cpu_limit(0.01, 5.0, None) == (6, 7)
        assert protocol.cpu_limit(0.0, 0.5, None) == (1, 2)

    def test_an_existing_hard_limit_is_never_raised(self):
        assert protocol.cpu_limit(0.2, 5.0, 4) == (4, 4)
        assert protocol.cpu_limit(0.2, 5.0, 6) == (6, 6)
        assert protocol.cpu_limit(0.2, 5.0, 100) == (6, 7)


class TestIsJsonValueCycles:
    def test_a_list_that_contains_itself_is_refused(self):
        cycle: list = [1]
        cycle.append(cycle)
        assert is_json_value(cycle) is False
        assert is_json_value({"a": {"b": [cycle]}}) is False

    def test_a_dict_that_contains_itself_is_refused(self):
        cycle: dict = {"n": 1}
        cycle["self"] = cycle
        assert is_json_value(cycle) is False

    def test_a_shared_sub_value_is_not_a_cycle(self):
        shared = [1, 2]
        assert is_json_value({"x": shared, "y": shared, "z": [shared, shared]}) is True

    def test_a_tuple_in_the_data_is_never_read_as_the_walk_marker(self):
        cycle: list = [1]
        cycle.append(cycle)
        # A tuple is not JSON, whatever it holds; and the marker the walk
        # uses is headed by a sentinel made for the call, so no data can
        # forge it to skip a cycle.
        assert is_json_value((object(), id(cycle))) is False
        assert is_json_value([cycle, (object(), id(cycle))]) is False


class TestTheRequiredLevel:
    """The request names the level the run requires, as the public enum value."""

    def test_the_level_names_are_the_public_enum_values(self) -> None:
        assert protocol.ISOLATION_BOUNDED == IsolationLevel.BOUNDED.value
        assert protocol.ISOLATION_ISOLATED == IsolationLevel.ISOLATED.value
        assert protocol.ISOLATION_LEVELS == frozenset(
            level.value for level in IsolationLevel
        )

    @pytest.mark.parametrize("level", sorted(level.value for level in IsolationLevel))
    def test_every_level_parses(self, level: str) -> None:
        parsed = parse_request(_request(required=level))
        assert isinstance(parsed, WorkerRequest)
        assert parsed.terms.required == level

    @pytest.mark.parametrize("bad", ["total", "", "BOUNDED", None, 1, ["bounded"]])
    def test_a_level_the_protocol_does_not_name_is_refused(self, bad: object) -> None:
        outcome = parse_request(_request(required=bad))
        assert isinstance(outcome, str)
        assert "required" in outcome

    def test_the_protocol_version_counts_the_bound_fields_and_the_artifacts(
        self,
    ) -> None:
        assert protocol.PROTOCOL_VERSION == 12
        assert _request()["protocol"] == 12
        assert len(_request()) == 10


class TestACommandOnTheWire:
    """A request that names a command in the entry point's place."""

    def _parsed(self, **overrides: object) -> "protocol.LauncherRequest | str":
        command = overrides.pop("command", _command())
        return protocol.parse_launcher_request(_launcher_request(command, **overrides))

    def test_a_command_request_parses(self) -> None:
        parsed = self._parsed(
            command=_command(
                stdin_fd=7,
                attest_fd=9,
                origins={
                    "read_dirs": ["/a/pkg"],
                    "read_files": ["/a/b.py"],
                    "list_dirs": ["/a"],
                },
                grants={
                    "read_dirs": ["/g/r"],
                    "read_files": ["/g/r.txt"],
                    "write_dirs": ["/g/w"],
                    "write_files": ["/g/w.txt"],
                },
            )
        )
        assert type(parsed) is protocol.LauncherRequest
        assert parsed.command == protocol.WorkerCommand(
            argv=("sh", "-c", "true"),
            cwd="/srv/run",
            stdin_fd=7,
            attest_fd=9,
            work_dir="/tmp/fairlib-bounded-work",
            origin_read_dirs=("/a/pkg",),
            origin_read_files=("/a/b.py",),
            origin_list_dirs=("/a",),
            grant_read_dirs=("/g/r",),
            grant_read_files=("/g/r.txt",),
            grant_write_dirs=("/g/w",),
            grant_write_files=("/g/w.txt",),
        )

    def test_each_request_holds_only_what_its_reader_reads(self) -> None:
        shared = {
            "protocol",
            "bounds",
            "kill_grace_seconds",
            "int_max_str_digits",
            "text_chars",
            "required",
        }
        assert set(_request()) == shared | {
            "entry_point",
            "arguments",
            "collect_artifacts",
            "settings_text",
        }
        assert set(_launcher_request(_command())) == shared | {"command"}

    @pytest.mark.parametrize(
        "command, word",
        [
            ("sh -c true", "command field"),
            ({"argv": ["true"], "cwd": "/"}, "command field"),
            (_command(extra=1), "command field"),
            (_command(argv=[]), "argv"),
            (_command(argv="true"), "argv"),
            (_command(argv=["true", 1]), "argv"),
            (_command(argv=["tr\0ue"]), "argv"),
            (_command(cwd="relative"), "cwd"),
            (_command(cwd=None), "cwd"),
            (_command(cwd="/a\0b"), "cwd"),
            (_command(stdin_fd=2), "stdin_fd"),
            (_command(stdin_fd="3"), "stdin_fd"),
            (_command(stdin_fd=True), "stdin_fd"),
            (_command(stdin_fd=1 << 31), "stdin_fd"),
            (_command(attest_fd=True), "attest_fd"),
            (_command(attest_fd=0), "attest_fd"),
            (_command(attest_fd=1), "attest_fd"),
            (_command(attest_fd=2), "attest_fd"),
            (_command(attest_fd=-1), "attest_fd"),
            (_command(attest_fd=3.0), "attest_fd"),
            (_command(attest_fd="3"), "attest_fd"),
            (_command(attest_fd=1 << 40), "attest_fd"),
            (_command(attest_fd=None), "attest_fd"),
            (_command(origins="path"), "origins"),
            (_command(origins=["/a"]), "origins"),
        ],
    )
    def test_a_malformed_command_is_refused(self, command: object, word: str) -> None:
        refused = self._parsed(command=command)
        assert type(refused) is str
        assert word in refused

    @pytest.mark.parametrize("field", sorted(_command()))
    def test_each_field_of_a_command_is_required(self, field: str) -> None:
        command = _command()
        del command[field]
        refused = self._parsed(command=command)
        assert type(refused) is str
        assert "command field" in refused

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("entry_point", "fairlib.modules.security.sandbox_selftest:echo"),
            ("entry_point", None),
            ("arguments", {}),
            ("collect_artifacts", False),
            ("settings_text", None),
        ],
    )
    def test_a_field_only_a_worker_reads_is_refused(
        self, field: str, value: object
    ) -> None:
        frame = _launcher_request(_command())
        frame[field] = value
        assert (
            protocol.parse_launcher_request(frame)
            == f"The request has an unknown field: {field}."
        )

    def test_a_launcher_request_without_a_command_is_refused(self) -> None:
        frame = _launcher_request(_command())
        del frame["command"]
        assert (
            protocol.parse_launcher_request(frame)
            == "The request has no command field."
        )


class TestAReplyOnTheStreamOnTheWire:
    def test_a_stream_request_names_no_command(self) -> None:
        frame = _request()
        frame["command"] = _command()
        assert parse_request(frame) == "The request has an unknown field: command."

    @pytest.mark.parametrize("reader", ["worker", "launcher"])
    def test_another_version_is_refused_on_each_request(self, reader: str) -> None:
        frame = _launcher_request(_command()) if reader == "launcher" else _request()
        frame["protocol"] = protocol.PROTOCOL_VERSION - 1
        refused = (
            protocol.parse_launcher_request(frame)
            if reader == "launcher"
            else parse_request(frame)
        )
        assert type(refused) is str
        assert "protocol" in refused

    def test_settings_text_is_text_or_null(self) -> None:
        frame = _request()
        frame["settings_text"] = 3
        assert parse_request(frame) == "The request's settings_text is not text."
        parsed = parse_request(_request(settings_text="{}"))
        assert type(parsed) is WorkerRequest
        assert parsed.settings_text == "{}"

    def test_settings_text_is_required(self) -> None:
        frame = _request()
        del frame["settings_text"]
        assert parse_request(frame) == "The request has no settings_text field."


class TestArtifacts:
    """The files an entry point leaves, collected by the child and read by the parent."""

    def test_regular_files_at_the_top_level_are_collected_in_base64(
        self, tmp_path
    ) -> None:
        (tmp_path / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\nbody")
        (tmp_path / "notes.txt").write_text("hi")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "inner.txt").write_text("deep")
        collected = protocol.collect_artifacts(str(tmp_path))
        assert collected.refusal is None and collected.out_of_memory is False
        found = collected.files
        assert sorted(found) == ["notes.txt", "plot.png"]
        assert protocol.decode_artifact(found["notes.txt"]) == b"hi"
        assert protocol.decode_artifact(found["plot.png"]) == b"\x89PNG\r\n\x1a\nbody"

    def test_a_symbolic_link_is_never_followed(self, tmp_path) -> None:
        secret = tmp_path.parent / f"{tmp_path.name}-secret.txt"
        secret.write_text("do not ship")
        work = tmp_path / "work"
        work.mkdir()
        (work / "plot.png").symlink_to(secret)
        assert protocol.collect_artifacts(str(work)).files == {}

    def test_files_over_the_ceiling_are_refused_not_cut(self, tmp_path) -> None:
        (tmp_path / "a.bin").write_bytes(b"x" * 10)
        (tmp_path / "b.bin").write_bytes(b"y" * 10)
        refused = protocol.collect_artifacts(str(tmp_path), ceiling=15)
        assert refused.files == {} and refused.out_of_memory is False
        assert refused.refusal is not None and "15 bytes" in refused.refusal
        kept = protocol.collect_artifacts(str(tmp_path), ceiling=20)
        assert kept.refusal is None and sorted(kept.files) == ["a.bin", "b.bin"]

    def test_a_missing_directory_is_a_reason(self, tmp_path) -> None:
        assert protocol.collect_artifacts(str(tmp_path / "gone")).refusal is not None

    @pytest.mark.parametrize("text", ["not base64!", 3, None, chr(0xE9)])
    def test_text_that_is_not_base64_decodes_to_none(self, text: object) -> None:
        assert protocol.decode_artifact(text) is None

    def test_ok_and_raised_replies_carry_artifacts_and_others_do_not(self) -> None:
        carried = {"plot.png": "iVBO"}
        ok = protocol.Reply(protocol.STATUS_OK, value=1, artifacts=carried).message()
        raised = protocol.Reply(
            protocol.STATUS_RAISED, "boom", type_name="E", artifacts=carried
        ).message()
        failed = protocol.Reply(
            protocol.STATUS_INTERNAL, "no", artifacts=carried
        ).message()
        assert ok["artifacts"] == carried
        assert raised["artifacts"] == carried
        assert "artifacts" not in failed
        assert "artifacts" not in protocol.Reply(protocol.STATUS_OK, value=1).message()


class TestReplyReaderArtifacts:
    def _reader(self) -> Any:
        from fairlib.core.bounded_io import ReplyReader

        return ReplyReader("m:f", ComputeBounds(), IsolationLevel.BOUNDED, 200, 1)

    def test_absent_means_none(self) -> None:
        assert self._reader().artifacts({"frame": "result", "status": "ok"}) == {}

    def test_base64_under_plain_names_is_decoded(self) -> None:
        frame = {"artifacts": {"plot.png": "aGk="}}
        assert self._reader().artifacts(frame) == {"plot.png": b"hi"}

    @pytest.mark.parametrize(
        "artifacts",
        [
            ["plot.png"],
            {"../plot.png": "aGk="},
            {"a/b": "aGk="},
            {"..": "aGk="},
            {"plot.png": "not base64!"},
            {"plot.png": 3},
        ],
    )
    def test_anything_else_refuses_the_reply(self, artifacts: object) -> None:
        from fairlib.core.errors import SandboxWorkerError

        with pytest.raises(SandboxWorkerError, match="artifact"):
            self._reader().artifacts({"artifacts": artifacts})


class TestNodeCeiling:
    """A frame whose JSON would expand far past its bytes is refused before it is parsed."""

    def _frame(self, value: object) -> bytes:
        frame = encode_frame({"frame": "result", "value": value})
        assert frame is not None
        return frame

    def test_containers_and_members_are_counted_outside_strings(self):
        assert protocol.json_node_count(b'{"a": [1, 2, [3]], "b": {}}') == 7
        assert protocol.json_node_count(b'{"text": "[[[,,,{{{"}') == 1
        assert protocol.json_node_count(b'{"q": "a \\" [ , {"}') == 1

    def test_a_frame_over_the_node_ceiling_is_too_complex(self):
        decoder = FrameDecoder(max_nodes=50)
        assert decoder.feed(self._frame([[] for _ in range(100)])) == []
        assert decoder.error == protocol.FRAME_ERROR_TOO_COMPLEX

    def test_a_frame_within_the_ceiling_and_zero_meaning_none_are_decoded(self):
        frame = self._frame([[] for _ in range(100)])
        assert FrameDecoder(max_nodes=500).feed(frame) != []
        assert FrameDecoder().feed(frame) != []

    def test_text_that_holds_brackets_is_not_counted(self):
        frame = self._frame("[{," * 1000)
        assert FrameDecoder(max_nodes=10).feed(frame) != []


class TestArtifactsThatAreSkipped:
    def test_a_fifo_is_skipped_without_waiting_for_a_writer(self, tmp_path) -> None:
        import base64
        import os
        import threading

        os.mkfifo(tmp_path / "plot.png")
        (tmp_path / "real.txt").write_text("mine")
        skipped: list[str] = []
        outcome: list[object] = []
        reader = threading.Thread(
            target=lambda: outcome.append(
                protocol.collect_artifacts(str(tmp_path), skipped=skipped).files
            ),
            daemon=True,
        )
        reader.start()
        reader.join(30)
        assert not reader.is_alive(), "collecting artifacts waited on a FIFO"
        assert outcome == [{"real.txt": base64.b64encode(b"mine").decode()}]
        assert len(skipped) == 1 and skipped[0].startswith("plot.png")

    def test_a_file_that_cannot_be_opened_is_named_with_its_reason(
        self, tmp_path
    ) -> None:
        import os

        if os.geteuid() == 0:
            pytest.skip("root opens a file whatever its mode")
        locked = tmp_path / "locked.txt"
        locked.write_text("hidden")
        locked.chmod(0)
        skipped: list[str] = []
        try:
            assert (
                protocol.collect_artifacts(str(tmp_path), skipped=skipped).files == {}
            )
        finally:
            locked.chmod(0o600)
        assert skipped == ["locked.txt: EACCES"]

    def test_a_directory_is_not_reported_as_skipped(self, tmp_path) -> None:
        (tmp_path / "sub").mkdir()
        skipped: list[str] = []
        assert protocol.collect_artifacts(str(tmp_path), skipped=skipped).files == {}
        assert skipped == []


class TestNodeCountOnUnterminatedStrings:
    """An unterminated string is counted in time linear in the payload."""

    def test_an_unterminated_string_of_escaped_quotes_is_counted_fast(self):
        payload = b'"' + b'\\"' * 200_000
        started = time.monotonic()
        assert protocol.json_node_count(payload) == 0
        assert time.monotonic() - started < 2.0

    def test_a_trailing_lone_backslash_is_counted_fast(self):
        payload = b'"' + b'\\"' * 200_000 + b"\\"
        started = time.monotonic()
        assert protocol.json_node_count(payload) == 0
        assert time.monotonic() - started < 2.0

    def test_brackets_after_an_unterminated_string_are_inside_it(self):
        assert protocol.json_node_count(b'[1, "abc [ , {') == 2


class TestTheWorkDirectoryField:
    """The request names the work directory the parent made, as an absolute path."""

    def _parsed(
        self, *absent: str, **fields: object
    ) -> "protocol.LauncherRequest | str":
        command = _command(**fields)
        for name in absent:
            del command[name]
        return protocol.parse_launcher_request(_launcher_request(command))

    def test_the_parsed_request_carries_it(self) -> None:
        parsed = self._parsed(work_dir="/tmp/fairlib-bounded-abc")
        assert not isinstance(parsed, str), parsed
        assert parsed.command.work_dir == "/tmp/fairlib-bounded-abc"

    def test_a_request_without_it_is_refused(self) -> None:
        refused = self._parsed("work_dir")
        assert isinstance(refused, str)
        assert "work_dir" in refused

    @pytest.mark.parametrize("bad", ["", "relative/dir", 7, None, ["/tmp"]])
    def test_a_work_dir_that_is_not_an_absolute_path_is_refused(
        self, bad: object
    ) -> None:
        refused = self._parsed(work_dir=bad)
        assert isinstance(refused, str)
        assert "work_dir" in refused


class TestTheBagPathsTheWorkerNamesToTheRuleSet:
    """The child's optional-rule link test reads the bag's grants, never its origins."""

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"),
        reason="the isolated level runs on Linux only",
    )
    def test_the_worker_passes_the_grant_paths_and_not_the_origins(self) -> None:
        parsed = protocol.parse_launcher_request(
            _launcher_request(
                _command(
                    origins={
                        "read_dirs": ["/o/dir"],
                        "read_files": ["/o/file.py"],
                        "list_dirs": ["/o/site-packages"],
                    },
                    grants={
                        "read_dirs": ["/g/read"],
                        "read_files": ["/g/read.txt"],
                        "write_dirs": ["/g/write"],
                        "write_files": ["/g/write.txt"],
                    },
                ),
                required="isolated",
            ),
        )
        assert not isinstance(parsed, str), parsed
        seen: dict[str, Any] = {}

        def build_rule_set(work_dir: str, layout: object, **kwargs: Any) -> str:
            seen.update(kwargs)
            return "stopped by the test"

        support = type(
            "Support", (), {"verified": True, "arch": "x86_64", "landlock_abi": 1}
        )()
        module = type(
            "Module",
            (),
            {
                "probe_support": staticmethod(lambda: support),
                "table_for_machine": staticmethod(lambda arch: object()),
                "work_root_refusal": staticmethod(lambda table, work: None),
                "InterpreterLayout": type(
                    "Layout", (), {"current": staticmethod(lambda: None)}
                ),
                "build_rule_set": staticmethod(build_rule_set),
            },
        )()
        from fairlib.modules.security import sandbox_launcher as launcher

        worker = launcher._Launcher()
        worker.owns_group = True
        worker._confinement = lambda: module  # pyright: ignore[reportAttributeAccessIssue]
        assert worker.isolate(parsed) == "stopped by the test"
        assert sorted(seen["bag_paths"]) == sorted(
            ["/g/read", "/g/read.txt", "/g/write", "/g/write.txt"]
        )
        assert "/o/site-packages" in seen["list_dirs"]
        assert "/o/dir" in seen["read_dirs"]
        assert seen["walk"].__name__ == "link_walk"
        assert seen["refuse"].__name__ == "rule_refusal"


_PACKAGE = "/opt/lib/fairlib"
_BASE_PREFIX = "/opt/py"


def _path_refusal(path: str, *, directory: bool, writes: bool, **more: Any) -> Any:
    return protocol.rule_refusal(
        path,
        directory=directory,
        writes=writes,
        base_prefix=_BASE_PREFIX,
        package=_PACKAGE,
        **more,
    )


class TestRuleRefusal:
    """Which path no rule may be on, from the facts it is handed and nothing else."""

    @pytest.mark.parametrize(
        ("path", "directory", "read_refused", "write_refused"),
        [
            ("/", True, True, True),
            ("/usr", True, True, True),
            ("/proc", True, True, True),
            ("/proc/self", True, True, True),
            ("/dev/shm", True, True, True),
            ("/dev", True, True, True),
            (_BASE_PREFIX, True, True, True),
            (_PACKAGE, True, True, True),
            (f"{_PACKAGE}/config", True, True, True),
            (f"{_PACKAGE}/config/settings.yml", False, True, True),
            (f"{_PACKAGE}/core", True, False, False),
            ("/opt/lib", True, False, True),
            ("/etc", True, False, False),
            ("/etc/hosts", False, False, False),
        ],
    )
    def test_its_answer_on_each_path(
        self, path: str, directory: bool, read_refused: bool, write_refused: bool
    ) -> None:
        read = _path_refusal(path, directory=directory, writes=False)
        written = _path_refusal(path, directory=directory, writes=True)
        assert (read is not None) is read_refused
        assert (written is not None) is write_refused

    @pytest.mark.parametrize(
        ("path", "directory", "writes", "listed", "words"),
        [
            ("/", True, False, False, "The read root / would grant the whole of it."),
            ("/", True, False, True, "The list root / would grant the whole of it."),
            ("/usr", True, True, False, "The write root /usr would grant the whole"),
            ("/proc/1", False, False, False, "The file /proc/1 lies inside /proc"),
            ("/proc/1", False, True, False, "The written file /proc/1 lies inside"),
            ("/dev", True, False, False, "The read root /dev holds /dev/shm"),
        ],
    )
    def test_its_refusal_names_the_rule_and_the_reason(
        self, path: str, directory: bool, writes: bool, listed: bool, words: str
    ) -> None:
        refusal = _path_refusal(path, directory=directory, writes=writes, listed=listed)
        assert refusal is not None
        assert refusal.startswith(words)

    def test_a_directory_holding_the_package_is_read_as_a_list_root(self) -> None:
        assert _path_refusal("/opt/lib", directory=True, writes=False) is None
        assert _path_refusal("/opt", directory=True, writes=False) is None

    def test_a_list_root_may_hold_what_is_never_granted_and_a_file_holds_nothing(
        self,
    ) -> None:
        assert (
            _path_refusal(_PACKAGE, directory=True, writes=False, listed=True) is None
        )
        assert _path_refusal("/dev", directory=False, writes=False) is None

    def test_the_package_and_the_prefix_are_the_ones_handed_in(self) -> None:
        moved = protocol.rule_refusal(
            f"{_PACKAGE}/config",
            directory=True,
            writes=False,
            base_prefix="/elsewhere/py",
            package="/elsewhere/fairlib",
        )
        assert moved is None
        assert protocol.rule_refusal(
            "/elsewhere/py",
            directory=True,
            writes=False,
            base_prefix="/elsewhere/py",
            package="/elsewhere/fairlib",
        )

    def test_it_looks_nothing_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The path is what a walk reached: a second lookup could follow a link put since."""

        def refused(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"a lookup of {args}")

        for name in ("stat", "lstat", "readlink", "scandir", "listdir"):
            monkeypatch.setattr(os, name, refused)
        monkeypatch.setattr(os.path, "realpath", refused)
        assert _path_refusal("/nothing/here", directory=True, writes=True) is None
        assert _path_refusal("/proc/1", directory=False, writes=False) is not None


_LOADER_REASON = (
    "it is loaded by /nix/store/glibc/lib/ld-linux-x86-64.so.2, which lies "
    "outside the system library directories"
)


class TestTheLoaderRefusalOnAChildsLoadFailure:
    """The handshake's library_refusal is named on an import or load failure only."""

    def _reader(self, text_chars: int = 200) -> Any:
        from fairlib.core.bounded_io import ReplyReader

        return ReplyReader(
            "m:f", ComputeBounds(), IsolationLevel.ISOLATED, text_chars, 42
        )

    def _shaken(self, refusal: object = _LOADER_REASON, text_chars: int = 200) -> Any:
        handshake: dict[str, object] = {
            "frame": "handshake",
            "protocol": protocol.PROTOCOL_VERSION,
            "isolation": "isolated",
            "pid": 42,
            "group_leader": True,
            protocol.FIELD_LIBRARY_REFUSAL: refusal,
        }
        found = self._reader(text_chars)
        assert found.handshake(handshake) is IsolationLevel.ISOLATED
        return found

    @staticmethod
    def _raised(type_name: str, text: str = "libgcc_s.so.1: cannot open") -> Any:
        return {"raised": {"type_name": type_name, "text": text}}

    @pytest.mark.parametrize(
        "type_name", ["ImportError", "ModuleNotFoundError", "OSError"]
    )
    def test_a_raised_load_failure_names_the_reason(self, type_name: str) -> None:
        raised = self._shaken().raised(self._raised(type_name))
        assert raised.type_name == type_name
        assert raised.text.startswith("libgcc_s.so.1: cannot open")
        assert "loader directory" in raised.text
        assert _LOADER_REASON in raised.text

    @pytest.mark.parametrize(
        "status", [protocol.STATUS_NOT_IMPORTABLE, protocol.STATUS_INTERNAL]
    )
    def test_an_import_that_failed_after_the_handshake_names_it(
        self, status: str
    ) -> None:
        from fairlib.core.errors import SandboxWorkerError

        error = self._shaken().failure(status, {"text": "ImportError: libz"})
        assert type(error) is SandboxWorkerError
        assert "ImportError: libz" in str(error)
        assert _LOADER_REASON in str(error)

    @pytest.mark.parametrize("type_name", ["ValueError", "FileNotFoundError", "E"])
    def test_any_other_raise_is_unchanged(self, type_name: str) -> None:
        raised = self._shaken().raised(self._raised(type_name, "t"))
        assert raised.text == "t"

    @pytest.mark.parametrize(
        "status", [protocol.STATUS_NOT_REGISTERED, protocol.STATUS_NOT_SERIALIZABLE]
    )
    def test_any_other_failure_is_unchanged(self, status: str) -> None:
        error = self._shaken().failure(status, {"text": "x"})
        assert "loader" not in str(error)

    @pytest.mark.parametrize("refusal", [None, "absent"])
    def test_a_handshake_with_no_reason_changes_nothing(self, refusal: object) -> None:
        reader = self._reader()
        handshake: dict[str, object] = {
            "frame": "handshake",
            "protocol": protocol.PROTOCOL_VERSION,
            "isolation": "isolated",
            "pid": 42,
            "group_leader": True,
        }
        if refusal != "absent":
            handshake[protocol.FIELD_LIBRARY_REFUSAL] = refusal
        reader.handshake(handshake)
        assert reader.raised(self._raised("ImportError", "t")).text == "t"
        error = reader.failure(protocol.STATUS_NOT_IMPORTABLE, {"text": "x"})
        assert "loader" not in str(error)

    def test_a_reader_that_read_no_handshake_adds_nothing(self) -> None:
        reader = self._reader()
        error = reader.failure(protocol.STATUS_INTERNAL, {"text": "x"})
        assert "loader" not in str(error)

    @pytest.mark.parametrize("refusal", [3, ["a"], {"a": 1}, True])
    def test_a_reason_that_is_not_text_refuses_the_reply(self, refusal: object) -> None:
        from fairlib.core.errors import SandboxWorkerError

        with pytest.raises(SandboxWorkerError, match="library_refusal"):
            self._shaken(refusal)

    def test_the_reason_is_bounded_on_its_own(self) -> None:
        long = "it is loaded by /" + "x" * 50_000
        raised = self._shaken(long, text_chars=0).raised(self._raised("ImportError"))
        cap = protocol.LIBRARY_REFUSAL_CHARS
        assert len(raised.text) < len("libgcc_s.so.1: cannot open") + cap + 200
        assert "x" * 100 in raised.text

    def test_the_raised_text_keeps_its_own_bound_before_the_reason(self) -> None:
        raised = self._shaken(text_chars=50).raised(
            self._raised("ImportError", "y" * 500)
        )
        head, _, tail = raised.text.partition(" The isolated child")
        assert len(head) <= 50
        assert _LOADER_REASON in tail

    def test_a_str_subclass_reason_is_read_as_plain_text(self) -> None:
        class Loud(str):
            def __str__(self) -> str:
                raise RuntimeError("str of the reason")

        raised = self._shaken(Loud("plain reason")).raised(self._raised("OSError"))
        assert "plain reason" in raised.text

    def test_the_worker_bounds_the_reason_it_attests(self) -> None:
        cap = protocol.LIBRARY_REFUSAL_CHARS
        assert protocol.attested_library_refusal(None) is None
        assert protocol.attested_library_refusal("r") == "r"
        assert len(protocol.attested_library_refusal("z" * (cap * 3)) or "") == cap


def test_the_names_the_guards_import_from_the_worker_are_public() -> None:
    names = {"LinkWalk", "link_beneath", "link_walk", "lookup_entries", "rule_refusal"}
    assert names <= set(protocol.__all__)
