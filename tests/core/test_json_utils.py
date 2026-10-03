"""Tests for json_utils - sanitization and safe parsing of malformed LLM JSON."""

import json
import math

import pytest

from fairlib.core.errors import NoJsonValueError, PlannerParseError
from fairlib.core.json_utils import (
    read_first_json_value,
    read_json_strict,
    read_json_value,
    read_leading_json,
    safe_json_loads,
    sanitize_json_string,
)


def _first(text: str):
    """read_first_json_value's value and retained text."""
    value, retained, _ = read_first_json_value(text)
    return value, retained


def _leading(text: str):
    """read_leading_json's value and retained text."""
    value, retained, _ = read_leading_json(text)
    return value, retained


# TestSanitizeJsonString


class TestSanitizeJsonString:
    """Verify backslash escape sanitization logic."""

    # --- No-op cases: input should pass through unchanged ---

    def test_no_backslashes_unchanged(self):
        text = '{"thought": "hello world"}'
        assert sanitize_json_string(text) == text

    def test_empty_string(self):
        assert sanitize_json_string("") == ""

    def test_valid_newline_escape_preserved(self):
        text = r'{"text": "line1\nline2"}'
        assert sanitize_json_string(text) == text

    def test_valid_tab_escape_preserved(self):
        text = r'{"text": "col1\tcol2"}'
        assert sanitize_json_string(text) == text

    def test_valid_quote_escape_preserved(self):
        text = r'{"text": "he said \"hello\""}'
        assert sanitize_json_string(text) == text

    def test_valid_backslash_escape_preserved(self):
        text = r'{"path": "C:\\Users\\admin"}'
        assert sanitize_json_string(text) == text

    def test_valid_unicode_escape_preserved(self):
        text = r'{"char": "\u00e9"}'
        assert sanitize_json_string(text) == text

    def test_valid_slash_escape_preserved(self):
        text = r'{"url": "http:\/\/example.com"}'
        assert sanitize_json_string(text) == text

    def test_valid_form_feed_preserved(self):
        text = r'{"x": "\f"}'
        assert sanitize_json_string(text) == text

    def test_valid_backspace_preserved(self):
        text = r'{"x": "\b"}'
        assert sanitize_json_string(text) == text

    def test_valid_carriage_return_preserved(self):
        text = r'{"x": "\r"}'
        assert sanitize_json_string(text) == text

    # --- LaTeX fixes: invalid escapes should be doubled ---

    def test_latex_inline_math(self):
        """\\( and \\) are not valid JSON escapes and should be doubled."""
        # After sanitization, the single backslash before ( and ) should be doubled
        # But \\( in the raw string is actually two chars: \ and (
        # Let's test with what the LLM actually produces
        bad = '{"text": "solve \\(x + 1 = 2\\)"}'
        result = sanitize_json_string(bad)
        # The invalid \( and \) should now be \\( and \\)
        assert json.loads(result)["text"] == "solve \\(x + 1 = 2\\)"

    def test_latex_log_command(self):
        """\\log is not a valid JSON escape - \\l is invalid."""
        bad = '{"text": "compute \\log_2(8)"}'
        result = sanitize_json_string(bad)
        parsed = json.loads(result)
        assert "\\log_2(8)" in parsed["text"]

    def test_latex_ln_command(self):
        bad = '{"text": "find \\ln(3)"}'
        result = sanitize_json_string(bad)
        parsed = json.loads(result)
        assert "\\ln(3)" in parsed["text"]

    def test_latex_frac_known_limitation(self):
        """\\f is a valid JSON escape (form feed), so \\frac becomes \\x0c + 'rac'.

        This is an inherent ambiguity: the sanitizer cannot distinguish LaTeX
        \\frac from a JSON form-feed escape followed by 'rac'. The sanitizer
        correctly identifies \\f as valid and preserves it. In practice, LLMs
        that wrap LaTeX in \\\\( ... \\\\) avoid this issue.
        """
        bad = '{"text": "\\frac{1}{2}"}'
        result = sanitize_json_string(bad)
        parsed = json.loads(result)
        # \f is consumed as form feed - this is correct sanitizer behavior
        assert parsed["text"] == "\x0crac{1}{2}"

    def test_latex_sqrt(self):
        bad = '{"text": "\\sqrt{4} = 2"}'
        result = sanitize_json_string(bad)
        parsed = json.loads(result)
        assert "\\sqrt{4}" in parsed["text"]

    # --- Mixed valid + invalid escapes ---

    def test_mixed_valid_and_invalid(self):
        """Valid \\n should stay, invalid \\( should be doubled."""
        bad = '{"text": "line1\\nsolve \\(x\\)"}'
        result = sanitize_json_string(bad)
        parsed = json.loads(result)
        assert "\n" in parsed["text"]  # \n decoded to actual newline
        assert "\\(" in parsed["text"]  # \( preserved as literal

    def test_valid_backslash_next_to_invalid(self):
        """A valid \\\\ followed by an invalid \\( should both be handled."""
        bad = '{"text": "path\\\\dir and \\(x\\)"}'
        result = sanitize_json_string(bad)
        parsed = json.loads(result)
        assert "\\" in parsed["text"]
        assert "\\(" in parsed["text"]

    # --- Edge cases ---

    def test_trailing_backslash(self):
        """A lone backslash at the end of string should be doubled."""
        bad = '{"text": "end\\'
        result = sanitize_json_string(bad)
        assert result.endswith("\\\\")

    def test_consecutive_invalid_escapes(self):
        bad = '{"text": "\\(\\)\\["}'
        result = sanitize_json_string(bad)
        parsed = json.loads(result)
        assert parsed["text"] == "\\(\\)\\["

    def test_invalid_unicode_too_short(self):
        """\\uXX (only 2 hex digits) is not a valid \\uXXXX escape."""
        bad = '{"text": "\\u00"}'
        result = sanitize_json_string(bad)
        parsed = json.loads(result)
        assert "\\u00" in parsed["text"]


# TestSafeJsonLoads


class TestSafeJsonLoads:
    """Verify two-pass parse strategy."""

    # --- Pass 1: valid JSON parsed directly ---

    def test_valid_json_parsed_directly(self):
        result = safe_json_loads('{"key": "value"}')
        assert result == {"key": "value"}

    def test_valid_json_with_escapes(self):
        result = safe_json_loads('{"text": "line1\\nline2"}')
        assert result == {"text": "line1\nline2"}

    def test_valid_json_array(self):
        result = safe_json_loads("[1, 2, 3]")
        assert result == [1, 2, 3]

    def test_valid_json_nested(self):
        result = safe_json_loads('{"a": {"b": "c"}}')
        assert result == {"a": {"b": "c"}}

    def test_valid_json_number(self):
        assert safe_json_loads("42") == 42

    def test_valid_json_string(self):
        assert safe_json_loads('"hello"') == "hello"

    # --- Pass 2: invalid JSON recovered after sanitization ---

    def test_latex_json_recovered(self):
        """JSON with LaTeX \\( should fail raw but succeed after sanitization."""
        bad = '{"thought": "solve \\(x\\)", "action": {"tool_name": "calc"}}'
        result = safe_json_loads(bad)
        assert result["thought"] == "solve \\(x\\)"
        assert result["action"]["tool_name"] == "calc"

    def test_latex_log_recovered(self):
        bad = '{"answer": "use \\log_2(n)"}'
        result = safe_json_loads(bad)
        assert "\\log_2(n)" in result["answer"]

    def test_multiple_latex_commands_recovered(self):
        """\\sqrt and \\ln are recovered; \\frac hits the \\f ambiguity (see sanitize tests)."""
        bad = '{"text": "\\sqrt{x} + \\ln(y)"}'
        result = safe_json_loads(bad)
        assert "\\sqrt" in result["text"]
        assert "\\ln" in result["text"]

    # --- Still raises on truly broken JSON ---

    def test_completely_broken_json_raises(self):
        with pytest.raises(json.JSONDecodeError):
            safe_json_loads("not json at all")

    def test_unclosed_brace_raises(self):
        with pytest.raises(json.JSONDecodeError):
            safe_json_loads('{"key": "value"')

    def test_empty_string_raises(self):
        with pytest.raises(json.JSONDecodeError):
            safe_json_loads("")

    def test_no_backslash_broken_json_raises(self):
        """Broken JSON without backslashes should raise immediately (no sanitize attempt)."""
        with pytest.raises(json.JSONDecodeError):
            safe_json_loads("{key: value}")

    # --- Original error preserved ---

    def test_raises_original_error_when_sanitization_fails(self):
        """If sanitization still can't fix it, the original error is raised."""
        bad = '{"broken \\(still broken'
        with pytest.raises(json.JSONDecodeError) as exc_info:
            safe_json_loads(bad)
        # Should be the original error from the first json.loads attempt
        assert exc_info.value is not None


# TestRealisticLLMOutput


class TestRealisticLLMOutput:
    """Test with realistic LLM JSON outputs containing LaTeX."""

    def test_react_planner_response_with_latex(self):
        """Simulates a ReAct planner response where thought contains LaTeX."""
        bad = (
            '{"thought": "The student wrote \\(2x + 3 = 7\\) but should use '
            '\\\\frac{4}{2}", "action": {"tool_name": "calculator", '
            '"tool_input": "2x + 3 = 7"}}'
        )
        result = safe_json_loads(bad)
        assert result["action"]["tool_name"] == "calculator"
        assert result["action"]["tool_input"] == "2x + 3 = 7"

    def test_manager_planner_delegate_with_latex(self):
        """Simulates a manager planner delegation with LaTeX in task."""
        bad = (
            '{"tool_name": "delegate", "tool_input": '
            '{"worker_name": "MathTutor", "task": "Help with \\(x^2 + 2x + 1 = 0\\)"}}'
        )
        result = safe_json_loads(bad)
        assert result["tool_name"] == "delegate"
        assert result["tool_input"]["worker_name"] == "MathTutor"

    def test_final_answer_with_latex(self):
        bad = (
            '{"tool_name": "final_answer", "tool_input": '
            '"The derivative of \\(x^2\\) is \\(2x\\) using the power rule."}'
        )
        result = safe_json_loads(bad)
        assert result["tool_name"] == "final_answer"
        assert "2x" in result["tool_input"]


class TestSafeJsonLoadsDeepNesting:
    """Model-controlled nesting depth must surface as a typed error."""

    def test_deep_nesting_raises_planner_parse_error(self):
        from fairlib.core.errors import PlannerParseError

        deep = "[" * 10000 + "]" * 10000
        with pytest.raises(PlannerParseError) as excinfo:
            safe_json_loads(deep)
        assert excinfo.value.raw_output is not None


def test_plain_data_writes_enum_members_as_values_keys_included():
    from fairlib.core.events import SummarizationReason
    from fairlib.core.json_utils import plain_data

    value = {
        SummarizationReason.CAPABILITY_DENIED: [SummarizationReason.PLUGIN_DEGRADED]
    }
    assert plain_data(value) == {"capability_denied": ["plugin_degraded"]}
    assert json.dumps(plain_data(value)) == '{"capability_denied": ["plugin_degraded"]}'


def test_plain_data_expands_dataclasses_and_read_only_mappings():
    from dataclasses import dataclass
    from types import MappingProxyType

    from fairlib.core.json_utils import plain_data

    @dataclass
    class Inner:
        x: int
        y: str

    value = MappingProxyType({"inner": Inner(1, "a"), "pair": (1, 2)})
    assert plain_data(value) == {"inner": {"x": 1, "y": "a"}, "pair": (1, 2)}
    assert type(plain_data(value)) is dict


def test_plain_data_keeps_named_tuples_and_copies_leaves():
    from collections import namedtuple

    from fairlib.core.json_utils import plain_data

    Point = namedtuple("Point", "x y")
    assert plain_data(Point(1, 2)) == Point(1, 2)
    assert type(plain_data(Point(1, 2))) is Point

    leaf = bytearray(b"ab")
    copied = plain_data({"k": leaf})
    assert copied["k"] == leaf and copied["k"] is not leaf
    assert plain_data({"k": leaf}, copy_leaves=False)["k"] is leaf


def test_plain_data_stops_at_a_container_that_holds_itself():
    from fairlib.core.json_utils import plain_data

    cycle = []
    cycle.append(cycle)
    result = plain_data(cycle)
    assert result[0] is cycle


def _raising_mapping():
    from collections.abc import Mapping

    class RaisingItems(Mapping):
        def __getitem__(self, key):
            return {"k": 1}[key]

        def __iter__(self):
            return iter(["k"])

        def __len__(self):
            return 1

        def items(self):
            raise RuntimeError("items() must not be walked")

    return RaisingItems()


def test_plain_data_copies_a_non_dict_mapping_whole_as_asdict_does():
    from fairlib.core.json_utils import plain_data

    mapping = _raising_mapping()
    copied = plain_data({"nested": mapping})["nested"]
    assert type(copied) is type(mapping)
    assert copied is not mapping


def test_a_message_with_a_non_dict_mapping_in_metadata_still_serializes():
    from fairlib.core.message import Message
    from fairlib.core.model_invocation import DIGEST_UNAVAILABLE, request_digest

    message = Message(role="user", content="x", metadata={"nested": _raising_mapping()})
    message.to_dict()
    assert request_digest([message]) != DIGEST_UNAVAILABLE


def test_plain_data_keeps_container_subclass_types():
    from collections import OrderedDict, defaultdict

    from fairlib.core.json_utils import plain_data

    class Pair(tuple):
        pass

    ordered = plain_data(OrderedDict([("b", 1), ("a", 2)]))
    assert type(ordered) is OrderedDict and list(ordered) == ["b", "a"]
    grouped = plain_data(defaultdict(list, {"a": [1]}))
    assert type(grouped) is defaultdict and grouped.default_factory is list
    assert type(plain_data(Pair((1, 2)))) is Pair


def test_plain_data_rebuilds_a_defaultdict_the_way_asdict_does():
    from collections import defaultdict

    from fairlib.core.json_utils import plain_data

    class FactoryOnly(defaultdict):
        def __init__(self, factory):
            super().__init__(factory)

    class CountingWrites(defaultdict):
        writes = 0

        def __setitem__(self, key, item):
            type(self).writes += 1
            super().__setitem__(key, item)

    grouped = FactoryOnly(list)
    grouped["a"].append(1)
    copied = plain_data(grouped)
    assert type(copied) is FactoryOnly and copied == {"a": [1]}

    counted = CountingWrites(list, {"a": [1], "b": [2]})
    CountingWrites.writes = 0
    plain_data(counted)
    assert CountingWrites.writes == 2


def test_plain_data_refuses_a_value_it_cannot_copy_typed():
    import threading

    from fairlib.core.errors import ConfigurationError
    from fairlib.core.json_utils import plain_data

    class BrokenItems(dict):
        def items(self):
            raise RuntimeError("broken items")

    for value in ({"nested": BrokenItems(a=1)}, {"lock": threading.Lock()}):
        with pytest.raises(ConfigurationError, match="converted to plain data"):
            plain_data(value)


def test_a_message_that_cannot_be_copied_is_refused_typed_at_save(tmp_path):
    import threading

    from fairlib.core.errors import ConfigurationError
    from fairlib.core.message import Message
    from fairlib.core.session import JsonSessionStore

    message = Message(role="user", content="x", metadata={"lock": threading.Lock()})
    with pytest.raises(ConfigurationError):
        message.to_dict()
    with pytest.raises(ConfigurationError):
        JsonSessionStore(tmp_path).save("s1", [message])


def test_plain_data_can_keep_a_dataclass_as_a_leaf():
    from dataclasses import dataclass

    from fairlib.core.events import SummarizationReason
    from fairlib.core.json_utils import plain_data

    @dataclass
    class Point:
        x: int

    point = Point(1)
    kept = plain_data(
        {"p": point, "r": SummarizationReason.CAPABILITY_DENIED},
        copy_leaves=False,
        expand_dataclasses=False,
    )
    assert kept == {"p": point, "r": "capability_denied"}
    assert kept["p"] is point


def test_safe_json_loads_accepts_a_literal_newline_inside_a_string() -> None:
    """A model's multi-paragraph value carries raw newlines; they parse as text."""
    assert safe_json_loads('{"answer": "first paragraph\nsecond paragraph"}') == {
        "answer": "first paragraph\nsecond paragraph"
    }


class TestReadLeadingJson:
    """read_leading_json reads the JSON value a model wrote, leniently."""

    def test_a_bare_object_parses_whole(self):
        assert _leading('{"a": 1}') == ({"a": 1}, '{"a": 1}')

    def test_a_raw_newline_inside_a_string_is_accepted(self):
        data, _ = _leading('{"a": "one\ntwo"}')
        assert data == {"a": "one\ntwo"}

    def test_a_fence_with_trailing_prose_is_unwrapped(self):
        data, retained = _leading('```json\n{"a": 1}\n```\nDone.')
        assert data == {"a": 1}
        assert retained == '{"a": 1}'

    def test_trailing_text_after_the_value_is_ignored(self):
        data, retained = _leading('{"a": 1} and that is all')
        assert data == {"a": 1}
        assert retained == '{"a": 1}'

    @pytest.mark.parametrize("text", ["Grade: 9/10", "", '{"a": ', "42 is the answer"])
    def test_text_with_no_leading_json_value_is_a_planner_parse_error(self, text):
        with pytest.raises(NoJsonValueError) as caught:
            _leading(text)
        assert caught.value.raw_output is not None

    def test_a_raw_newline_with_trailing_text_is_accepted(self):
        data, retained = _leading('{"a": "one\ntwo"} trailing')
        assert data == {"a": "one\ntwo"}
        assert retained == '{"a": "one\ntwo"}'

    def test_an_invalid_escape_with_trailing_prose_is_accepted(self):
        text = r'{"a": "Use \(x\) and \log_2 here"} Done.'
        data, retained = _leading(text)
        assert data == {"a": r"Use \(x\) and \log_2 here"}
        assert retained == r'{"a": "Use \(x\) and \log_2 here"}'
        assert text.startswith(retained)

    def test_an_invalid_escape_in_a_broken_value_keeps_the_first_error(self):
        with pytest.raises(PlannerParseError) as caught:
            _leading(r'{"a": "\(x\)", } Done.')
        assert "Invalid \\escape" in caught.value.__cause__.msg
        assert "Invalid \\escape" in str(caught.value)

    def test_deep_nesting_with_trailing_text_is_a_planner_parse_error(self):
        with pytest.raises(PlannerParseError):
            _leading("[" * 100000 + " trailing")


class TestReadFirstJsonValue:
    """read_first_json_value reads the first value of a text with safe_json_loads' leniency."""

    def test_the_whole_text_is_retained_when_it_is_one_value(self):
        assert _first(' {"a": 1} ') == ({"a": 1}, '{"a": 1}')

    def test_a_scalar_first_value_is_read(self):
        assert _first("42 is the answer") == (42, "42")

    def test_an_invalid_escape_before_a_sibling_value_is_accepted(self):
        data, _ = _first(r'{"a": "\(x\)"} {"b": 2}')
        assert data == {"a": r"\(x\)"}


_WRAPPERS = [safe_json_loads, _first, _leading]


class TestTheOneDecoderRefusesTyped:
    """Every wrapper of the one decoder raises only JSONDecodeError or PlannerParseError."""

    @pytest.mark.parametrize("read", _WRAPPERS)
    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("[" * 10000, "nesting too deep"),
            ('["\\q", ' + "[" * 10000, "nesting too deep"),
            ('{"n": ' + "9" * 5000 + "}", "number is too long"),
            ('{"q": "\\q", "n": ' + "9" * 5000 + "}", "number is too long"),
            ('{"a": 1, "a": 2}', "repeats the key 'a'"),
            ('{"x": {"a": 1, "a": 2}}', "repeats the key 'a'"),
            ('{"a": "\\q", "a": 1}', "repeats the key 'a'"),
        ],
    )
    def test_a_refused_value_is_a_planner_parse_error(self, read, text, message):
        with pytest.raises(PlannerParseError) as caught:
            read(text)
        assert message in str(caught.value)
        assert caught.value.raw_output is not None

    @pytest.mark.parametrize("read", [_first, _leading])
    def test_a_repeated_key_in_a_later_sibling_does_not_refuse_the_first_value(
        self, read
    ):
        assert read('{"a": 1} {"a": 1, "a": 2}')[0] == {"a": 1}

    @pytest.mark.parametrize(
        "text",
        [
            r'{"a": "\(x\)"} Done.',
            r'{"a": "\q\\\n\u0041\z"} {"b": 2}',
            r'  ["\alpha", "\beta"]  trailing \q',
        ],
    )
    def test_retained_is_the_model_text_the_value_was_read_from(self, text):
        value, retained = _first(text)
        assert text.lstrip().startswith(retained)
        assert safe_json_loads(retained) == value

    def test_the_sanitizer_matches_escapes_in_place(self, monkeypatch):
        """Each backslash is matched in the text itself, never in a copy of its rest."""
        import fairlib.core.json_utils as json_utils

        text = "\\q" * 100_000
        real = json_utils._VALID_JSON_ESCAPES
        seen: list[bool] = []

        class _Counting:
            def match(self, candidate, position=0):
                seen.append(candidate is text)
                return real.match(candidate, position)

        monkeypatch.setattr(json_utils, "_VALID_JSON_ESCAPES", _Counting())
        assert sanitize_json_string(text) == "\\\\q" * 100_000
        assert len(seen) == 100_000
        assert all(seen)


class TestTheDecoderBounds:
    """The depth bound and the mixed-escape refusal of the one decoder."""

    @pytest.mark.parametrize("read", _WRAPPERS)
    def test_nesting_at_the_bound_is_read_and_one_past_it_is_refused(self, read):
        from fairlib.core.json_utils import MAX_JSON_DEPTH

        at = "[" * MAX_JSON_DEPTH + "]" * MAX_JSON_DEPTH
        value = read(at)
        if read is not safe_json_loads:
            value = value[0]
        for _ in range(MAX_JSON_DEPTH - 1):
            value = value[0]
        assert value == []
        past = "[" * (MAX_JSON_DEPTH + 1) + "]" * (MAX_JSON_DEPTH + 1)
        with pytest.raises(PlannerParseError, match="nesting too deep"):
            read(past)

    def test_an_object_deep_inside_an_object_counts_its_depth(self):
        from fairlib.core.json_utils import MAX_JSON_DEPTH

        text = '{"a": ' * (MAX_JSON_DEPTH + 1) + "1" + "}" * (MAX_JSON_DEPTH + 1)
        with pytest.raises(PlannerParseError, match="nesting too deep"):
            safe_json_loads(text)

    @pytest.mark.parametrize(
        "text",
        [r'{"p": "\d+\b"}', r'{"p": "C:\dir\new.txt"}', r'{"p": "\u0041 \d"}'],
    )
    def test_mixed_escapes_are_reported_and_the_value_is_read(self, text):
        assert safe_json_loads(text)
        assert read_json_value(text)[1].mixed_within()

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (r'{"p": "\d+"}', {"p": r"\d+"}),
            (r'{"p": "a\nb"}', {"p": "a\nb"}),
            (r'{"p": "\\d \n"}', {"p": "\\d \n"}),
        ],
    )
    def test_text_with_only_one_kind_of_backslash_is_not_mixed(self, text, expected):
        value, escapes = read_json_value(text)
        assert value == expected
        assert not escapes.mixed_within()


class TestTheDepthBoundHoldsForEveryConsumer:
    """A value at MAX_JSON_DEPTH deep-copies, so defensive copies never share it."""

    def test_a_value_at_the_bound_deep_copies(self):
        import copy

        from fairlib.core.events import defensive_copy
        from fairlib.core.json_utils import MAX_JSON_DEPTH

        value = safe_json_loads("[" * MAX_JSON_DEPTH + "]" * MAX_JSON_DEPTH)
        assert copy.deepcopy(value) == value
        assert defensive_copy(value) is not value

    @pytest.mark.parametrize("read", _WRAPPERS)
    def test_nesting_past_the_bound_is_refused_on_the_sanitized_read_too(self, read):
        text = '["\\d", ' + "[" * 600 + "]" * 600 + "]"
        with pytest.raises(PlannerParseError, match="nesting too deep"):
            read(text)


class TestTheEscapeMixIsPlacedByPath:
    """The escape scan places each kind by its container path, with no in-band marks."""

    @pytest.mark.parametrize("mark", ["\ue000", "\ue001"])
    def test_a_private_use_character_in_the_text_does_not_move_the_mix(self, mark):
        text = (
            '{"thought": "note '
            + mark
            + '", "action": {"tool_input": '
            + r'{"pattern": "\d+\b"}}}'
        )
        _, escapes = read_json_value(text)
        assert escapes.mixed_within(("action", "tool_input"))
        assert not escapes.mixed_within(("thought",))

    def test_a_model_written_private_use_escape_is_a_letter_escape_where_it_is(self):
        text = r'{"thought": "a \ue000 b", "tool_input": {"pattern": "\d+"}}'
        value, escapes = read_json_value(text)
        assert value["thought"] == "a \ue000 b"
        assert escapes.mixed_within()
        assert not escapes.mixed_within(("tool_input",))
        assert not escapes.mixed_within(("thought",))

    def test_keys_and_indexes_lead_to_the_mixed_string(self):
        text = r'{"actions": [{"tool_input": "ok"}, {"tool_input": {"p": "\d\b"}}]}'
        _, escapes = read_json_value(text)
        assert escapes.mixed_within(("actions", 1, "tool_input", "p"))
        assert not escapes.mixed_within(("actions", 0, "tool_input"))

    def test_a_reply_deeper_than_the_bound_is_the_depth_refusal(self):
        text = '{"a": "\\d\\n", "b": ' + "[" * 900 + "]" * 900 + "}"
        with pytest.raises(PlannerParseError, match="nesting too deep"):
            read_json_value(text)

    def test_a_4mb_reply_250_deep_costs_a_small_multiple_of_the_lenient_read(self):
        import tracemalloc

        inner = ",".join([r'"\d\n"'] * 500_000)
        text = "[" * 250 + inner + "]" * 250
        tracemalloc.start()
        json.loads(sanitize_json_string(text), strict=False)
        lenient = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        tracemalloc.start()
        _, escapes = read_json_value(text)
        ours = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert escapes.mixed_within()
        assert ours < 3 * lenient

    def test_a_mix_nested_below_a_path_counts_for_it(self):
        text = r'{"tool_input": {"opts": {"pattern": "\d+\b"}}, "note": "ok"}'
        _, escapes = read_json_value(text)
        assert escapes.mixed_within(("tool_input",))
        assert escapes.mixed_within(("tool_input", "opts"))
        assert not escapes.mixed_within(("note",))

    def test_an_escape_in_a_key_is_placed_on_that_key(self):
        text = r'{"a\d": "x\n", "b": "y"}'
        _, escapes = read_json_value(text)
        assert escapes.mixed_within(("a\\d",))
        assert not escapes.mixed_within(("b",))


class TestTheReadersRaiseOneType:
    """read_first_json_value and read_leading_json raise PlannerParseError for every failure."""

    @pytest.mark.parametrize("read", [_first, _leading])
    @pytest.mark.parametrize("text", ["", "   ", "not json", '{"a": ', "}"])
    def test_text_with_no_json_value_is_a_planner_parse_error(self, read, text):
        with pytest.raises(NoJsonValueError) as caught:
            read(text)
        assert isinstance(caught.value, PlannerParseError)
        assert "No JSON value" in str(caught.value)

    @pytest.mark.parametrize("read", [_first, _leading])
    def test_a_refused_value_is_not_a_no_json_value_error(self, read):
        with pytest.raises(PlannerParseError) as caught:
            read('{"a": 1, "a": 2}')
        assert type(caught.value) is PlannerParseError

    def test_safe_json_loads_keeps_its_decode_error_for_text_that_is_not_json(self):
        with pytest.raises(json.JSONDecodeError):
            safe_json_loads("not json")
        with pytest.raises(json.JSONDecodeError):
            read_json_value("not json")


class TestTheEscapeMixOfATopLevelString:
    """A top-level JSON string carries its own escape kinds."""

    def test_a_top_level_string_mixing_escapes_is_mixed(self):
        value, escapes = read_json_value('"\\d\\n"')
        assert value == "\\d\n"
        assert escapes.mixed_within()

    def test_a_top_level_string_with_one_kind_is_not_mixed(self):
        _, escapes = read_json_value('"\\d \\q"')
        assert not escapes.mixed_within()


class TestTheStrictRead:
    """read_json_strict reads exactly one JSON value and repairs nothing."""

    @pytest.mark.parametrize(
        "text",
        [
            '{"a": "\\d"}',
            '{"a": "line\none"}',
            '{"a": 1, "a": 2}',
            '{"a": 1} trailing',
            '{"a": NaN}',
            '{"a": 1e400}',
            "[" * 100000,
            '{"a": ' + "9" * 5000 + "}",
        ],
        ids=[
            "invalid_escape",
            "raw_newline",
            "repeated_key",
            "trailing_text",
            "nan",
            "overflowing_number",
            "deep_text",
            "long_integer",
        ],
    )
    def test_what_the_repairing_read_takes_or_refuses_otherwise_is_a_parse_error(
        self, text
    ):
        with pytest.raises(PlannerParseError) as caught:
            read_json_strict(text)
        assert caught.value.raw_output is not None

    def test_one_value_with_surrounding_whitespace_is_read(self):
        assert read_json_strict(' \n{"a": [1, 2.5, "\\u00e9"]}\t') == {
            "a": [1, 2.5, "\u00e9"]
        }

    def test_nesting_is_counted_with_the_root_as_one(self):
        assert read_json_strict("[" * 256 + "]" * 256) is not None
        with pytest.raises(PlannerParseError):
            read_json_strict("[" * 257 + "]" * 257)

    def test_text_that_is_no_json_value_is_the_no_value_error(self):
        with pytest.raises(NoJsonValueError):
            read_json_strict("not json")

    @pytest.mark.parametrize(
        "text",
        [
            '{"a": Infinity}',
            '{"a": -Infinity}',
            '{"a": {"b": 1, "b": 2}}',
            '[{"a": 1, "a": 2}]',
        ],
        ids=[
            "infinity",
            "negative_infinity",
            "nested_repeated_key",
            "repeated_key_in_array",
        ],
    )
    def test_a_value_the_decoder_refuses_is_a_parse_error_not_the_no_value_error(
        self, text
    ):
        with pytest.raises(PlannerParseError) as caught:
            read_json_strict(text)
        assert not isinstance(caught.value, NoJsonValueError)

    @pytest.mark.parametrize(
        "text",
        ["", "   \n", '\ufeff{"a": 1}', '{"a": 1} trailing'],
        ids=["empty", "whitespace_only", "byte_order_mark", "trailing_text"],
    )
    def test_text_that_holds_no_single_json_value_is_the_no_value_error(self, text):
        with pytest.raises(NoJsonValueError):
            read_json_strict(text)

    def test_a_raw_control_character_names_where_it_is_once(self):
        with pytest.raises(NoJsonValueError) as caught:
            read_json_strict('"a\nb"')
        assert "Invalid control character at: line 1 column 3." in str(caught.value)
        assert "at at" not in str(caught.value)

    def test_a_lone_surrogate_escape_is_read_as_its_code_point(self):
        assert read_json_strict('"a\\ud800"') == "a\ud800"

    @pytest.mark.parametrize(
        ("text", "lenient", "read"),
        [
            ('{"a": "\\d"}', safe_json_loads, {"a": "\\d"}),
            ('{"a": "line\none"}', safe_json_loads, {"a": "line\none"}),
            ('{"a": 1} trailing', lambda text: _first(text)[0], {"a": 1}),
        ],
        ids=["invalid_escape", "raw_newline", "trailing_text"],
    )
    def test_the_lenient_readers_still_read_what_the_strict_reader_refuses(
        self, text, lenient, read
    ):
        with pytest.raises(PlannerParseError):
            read_json_strict(text)
        assert lenient(text) == read

    def test_the_lenient_reader_still_reads_nan(self):
        with pytest.raises(PlannerParseError):
            read_json_strict('{"a": NaN}')
        assert math.isnan(safe_json_loads('{"a": NaN}')["a"])
