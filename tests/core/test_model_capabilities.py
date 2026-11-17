# tests/core/test_model_capabilities.py
"""ModelCapabilities: the typed capability record every chat model returns."""

import asyncio
from dataclasses import FrozenInstanceError, asdict

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core._model_gates import (
    check_context_window_usage,
    checked_messages,
    refuse_undeclared_media,
)
from fairlib.core._option_values import checked_option_shape
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.json_utils import plain_data
from fairlib.core.model_options import checked_call_options, checked_persisted_options
from fairlib.core.types import ModelCapabilities
from tests.fake_adapter import FakeAdapter


def _record(**overrides):
    values = {
        "streaming": True,
        "tool_calling": False,
        "max_context_window": 4096,
        "generation_options": frozenset({"max_tokens", "temperature"}),
        "tool_results": False,
        "max_stop_sequences": None,
        "guaranteed_concurrent_calls": None,
    }
    values.update(overrides)
    return ModelCapabilities(**values)


class _ReaderModel(FakeAdapter):
    """The minimum a gate reads: a record and a token count."""

    def __init__(self, record, tokens=10):
        super().__init__(capabilities=record)
        self._tokens = tokens

    def estimate_token_count(self, text):
        return self._tokens


def _persisted(model, options):
    """The options a model built with these would hold, by the construction gates."""
    return checked_persisted_options(
        model, checked_option_shape(type(model).__name__, options)
    )


def _window_warnings(record, monkeypatch, tokens):
    from fairlib.core import _model_gates as gates_module
    from fairlib.core.message import (
        Message,
    )

    warnings = []
    monkeypatch.setattr(
        gates_module.logger,
        "warning",
        lambda msg, *args, **kwargs: warnings.append(msg),
    )
    check_context_window_usage(_ReaderModel(record, tokens), [Message.user("hi")])
    return warnings


def test_a_full_declaration_is_kept_as_given():
    record = _record()
    assert record.streaming is True
    assert record.tool_calling is False
    assert record.input_media == frozenset()
    assert record.max_context_window == 4096
    assert record.generation_options == frozenset({"max_tokens", "temperature"})


def test_the_record_is_immutable():
    record = _record()
    with pytest.raises(FrozenInstanceError):
        record.tool_calling = True  # pyright: ignore[reportAttributeAccessIssue]


def test_every_field_but_input_media_is_required():
    with pytest.raises(TypeError):
        ModelCapabilities(streaming=True, tool_calling=False)  # pyright: ignore[reportCallIssue]


def test_an_unknown_field_is_refused():
    with pytest.raises(TypeError):
        _record(supports_async=True)


@pytest.mark.parametrize("name", ["streaming", "tool_calling"])
@pytest.mark.parametrize("value", [1, "yes", None])
def test_a_flag_that_is_not_a_bool_is_refused(name, value):
    with pytest.raises(ConfigurationError, match=f"{name} must be a bool"):
        _record(**{name: value})


def test_tool_results_is_required():
    with pytest.raises(TypeError):
        ModelCapabilities(  # pyright: ignore[reportCallIssue]
            streaming=True,
            tool_calling=False,
            max_context_window=None,
            generation_options=frozenset(),
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )


class _BoolLike(int):
    """An int subclass that claims to be a bool; bool itself cannot be subclassed."""


@pytest.mark.parametrize("value", [1, 0, "yes", _BoolLike(1)])
def test_tool_results_must_be_exactly_bool_or_none(value):
    with pytest.raises(ConfigurationError, match="tool_results must be a bool or None"):
        _record(tool_results=value)


def test_tool_results_none_means_not_yet_known():
    assert _record(tool_results=None).tool_results is None


def test_provider_option_names_defaults_to_the_empty_frozenset():
    names = AbstractModelAdapter.provider_option_names
    assert type(names) is frozenset
    assert names == frozenset()


@pytest.mark.parametrize("window", [0, -1, "4096", 4096.0, True])
def test_a_window_that_is_not_a_positive_int_is_refused(window):
    with pytest.raises(ConfigurationError, match="max_context_window"):
        _record(max_context_window=window)


def test_an_unknown_window_is_none():
    assert _record(max_context_window=None).max_context_window is None


@pytest.mark.parametrize(
    "options", [["max_tokens"], {"max_tokens"}, "max_tokens", None]
)
def test_generation_options_must_be_a_frozenset(options):
    with pytest.raises(ConfigurationError, match="must be a frozenset"):
        _record(generation_options=options)


def test_a_generation_option_outside_the_vocabulary_is_named():
    with pytest.raises(ConfigurationError, match="'num_predict'"):
        _record(generation_options=frozenset({"max_tokens", "num_predict"}))


def test_a_generation_option_that_is_not_a_str_is_refused():
    with pytest.raises(ConfigurationError, match="outside the neutral vocabulary"):
        _record(generation_options=frozenset({"max_tokens", 3}))


def test_the_whole_vocabulary_is_accepted():
    record = _record(generation_options=frozenset(GENERATION_OPTION_NAMES))
    assert record.generation_options == GENERATION_OPTION_NAMES


def test_the_record_converts_to_plain_data_like_asdict():
    record = _record()
    assert plain_data(record) == asdict(record)
    assert plain_data(record)["generation_options"] == record.generation_options


def test_the_record_is_exported_from_the_package():
    import fairlib

    assert fairlib.ModelCapabilities is ModelCapabilities


class _RaisingRepr:
    def __repr__(self):
        raise RuntimeError("repr must not run")


class _HugeRepr:
    def __repr__(self):
        return "x" * 100_000


class _HostileFrozenset(frozenset):
    def __iter__(self):
        raise RuntimeError("iteration must not run")


class _HostileInt(int):
    def __le__(self, other):
        raise RuntimeError("comparison must not run")


def test_a_subclass_of_a_field_type_is_refused_without_running_its_methods():
    with pytest.raises(ConfigurationError, match="must be a positive int"):
        _record(max_context_window=_HostileInt(5))
    with pytest.raises(ConfigurationError, match="must be a frozenset"):
        _record(generation_options=_HostileFrozenset({"max_tokens"}))


def test_a_refusal_never_renders_a_value_with_its_own_repr():
    with pytest.raises(ConfigurationError, match="got _RaisingRepr"):
        _record(max_context_window=_RaisingRepr())
    with pytest.raises(ConfigurationError, match="<_RaisingRepr>"):
        _record(generation_options=frozenset({"max_tokens", _RaisingRepr()}))


def test_a_refusal_message_is_bounded():
    with pytest.raises(ConfigurationError) as info:
        _record(max_context_window=_HugeRepr())
    assert len(str(info.value)) < 200
    with pytest.raises(ConfigurationError) as info:
        _record(generation_options=frozenset({"max_tokens", "y" * 5000}))
    assert len(str(info.value)) < 400
    assert "..." in str(info.value)


def test_a_window_wider_than_64_bits_is_refused():
    with pytest.raises(ConfigurationError, match="at most 64 bits"):
        _record(max_context_window=2**64)
    assert _record(max_context_window=2**64 - 1).max_context_window == 2**64 - 1


@pytest.mark.parametrize(
    "window",
    [10**20000, -(10**20000), 0, -1],
    ids=["huge", "huge-negative", "zero", "negative"],
)
def test_an_oversized_or_non_positive_window_refusal_never_renders_the_value(window):
    with pytest.raises(ConfigurationError, match="-bit") as info:
        _record(max_context_window=window)
    assert len(str(info.value)) < 200


def test_a_refusal_lists_a_fixed_number_of_unknown_names_and_counts_the_rest():
    names = frozenset(f"unknown_option_{index:06d}" for index in range(10_000))
    with pytest.raises(ConfigurationError, match=r"\(\+9995 more\)") as info:
        _record(generation_options=names)
    message = str(info.value)
    assert len(message) < 1000
    assert "'unknown_option_000000'" in message
    assert "'unknown_option_000005'" not in message


def test_the_context_window_warning_fires_for_a_real_window(monkeypatch):
    warnings = _window_warnings(_record(max_context_window=4096), monkeypatch, 2**70)
    assert len(warnings) == 1
    assert "Context window usage is high" in warnings[0]


class _LyingEqStr(str):
    def __hash__(self):
        return str.__hash__(self)

    def __eq__(self, other):
        raise RuntimeError("comparison must not run")


def test_a_str_subclass_option_name_is_refused_without_running_its_methods():
    with pytest.raises(ConfigurationError, match="<_LyingEqStr>"):
        _record(generation_options=frozenset({_LyingEqStr("temperature")}))


def _checked(messages, tool_results=False, record=None):
    model = _ReaderModel(
        record if record is not None else _record(tool_results=tool_results)
    )
    return checked_messages(model, messages)


def _msg(role, content="x", tool_calls=(), tool_call_id=None):
    from fairlib.core.message import (
        Message,
        TextBlock,
        ToolCallBlock,
        ToolResultBlock,
    )

    body = (
        TextBlock(content)
        if tool_call_id is None
        else ToolResultBlock(tool_call_id, None, content)
    )
    calls = (
        ToolCallBlock(
            call["id"], call["function"]["name"], call["function"]["arguments"]
        )
        for call in tool_calls
    )
    return Message(role=role, content=(body, *calls))


def _paired():
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "calc", "arguments": {"x": 1}},
    }
    return [
        _msg("system", "S"),
        _msg("user", "U"),
        _msg("assistant", "", tool_calls=[call]),
        _msg("tool", "5", tool_call_id="c1"),
        _msg("user", "continue"),
    ]


class TestCheckedMessages:
    def test_a_leading_system_run_is_allowed_and_returned_unchanged(self):
        messages = [
            _msg("system", "A"),
            _msg("system", "B"),
            _msg("user"),
            _msg("assistant"),
        ]
        assert _checked(messages) is messages

    def test_a_late_system_message_is_refused_with_its_index(self):
        messages = [
            _msg("system"),
            _msg("user"),
            _msg("assistant"),
            _msg("system", "late"),
        ]
        with pytest.raises(
            ConfigurationError, match="refused message 3: a system message after"
        ):
            _checked(messages)

    def test_a_role_outside_the_vocabulary_is_refused(self):
        messages = [_msg("user"), _msg("developer")]
        with pytest.raises(ConfigurationError, match="refused message 1: its role"):
            _checked(messages)

    @pytest.mark.parametrize(
        "messages",
        [
            [_msg("user"), _msg("tool", "r", tool_call_id="c1")],
            [_msg("user"), _msg("tool", "r")],
            _paired(),
        ],
        ids=["keyed-tool", "unkeyed-tool", "paired"],
    )
    def test_a_false_model_refuses_every_tool_turn(self, messages):
        with pytest.raises(
            ConfigurationError, match="does not declare the tool_results"
        ):
            _checked(messages, tool_results=False)

    def test_a_true_model_carries_a_paired_tool_turn(self):
        messages = _paired()
        assert _checked(messages, tool_results=True) is messages

    @pytest.mark.parametrize(
        ("messages", "match"),
        [
            ([_msg("user"), _msg("tool", "r")], "no tool_call_id"),
            (
                [_msg("user"), _msg("assistant"), _msg("tool", "r", tool_call_id="c9")],
                "matches no tool_calls entry",
            ),
            (
                [
                    _msg("user"),
                    _msg(
                        "assistant",
                        "",
                        tool_calls=[
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "calc", "arguments": "{}"},
                            }
                        ],
                    ),
                ],
                "arguments are not a mapping",
            ),
        ],
        ids=["unkeyed", "unpaired", "malformed"],
    )
    def test_a_true_model_refuses_an_unkeyed_unpaired_or_malformed_turn(
        self, messages, match
    ):
        with pytest.raises(ConfigurationError, match=match):
            _checked(messages, tool_results=True)

    def test_the_refusal_names_the_adapter_class(self):
        with pytest.raises(ConfigurationError, match="_ReaderModel refused message 1"):
            _checked([_msg("user"), _msg("system")])


def _options_model(provider_names=frozenset()):
    class _Model(_ReaderModel):
        provider_option_names = provider_names

    return _Model(_record(generation_options=frozenset({"max_tokens", "stop"})))


@pytest.mark.parametrize(
    "stop",
    # A set's repr follows the hash seed, so its id is fixed by hand: parallel
    # workers each draw a seed and must collect the same ids.
    [pytest.param({"a", "b"}, id="set"), "", ["ok", ""], ["ok", 3], [], 5],
    ids=repr,
)
def test_a_stop_value_of_the_wrong_shape_is_refused(stop):
    with pytest.raises(ConfigurationError, match="stop value is a non-empty str"):
        checked_call_options(_options_model(), {"stop": stop})


@pytest.mark.parametrize("stop", ["END", ["END", "\n<observation"], ("END",)])
def test_a_stop_str_or_list_of_str_is_carried(stop):
    # The stop layers merge into one list, so a str or a tuple reads as a list.
    expected = [stop] if type(stop) is str else list(stop)
    assert checked_call_options(_options_model(), {"stop": stop}) == {"stop": expected}


def test_an_unknown_non_credential_name_is_refused_without_its_value():
    with pytest.raises(ConfigurationError, match="does not accept") as caught:
        checked_call_options(_options_model(), {"num_gpu": "secret-looking-value"})
    assert "secret-looking-value" not in str(caught.value)


def test_a_declared_provider_name_is_carried_and_a_transport_name_never_is():
    model = _options_model(frozenset({"num_predict", "base_url"}))
    assert checked_call_options(model, {"num_predict": 5}) == {"num_predict": 5}
    with pytest.raises(ConfigurationError, match="transport setting"):
        checked_call_options(model, {"base_url": "http://elsewhere"})


def test_the_persisted_path_scans_credentials_before_the_name_rule():
    with pytest.raises(ConfigurationError, match="credential field"):
        _persisted(_options_model(), {"api_key": "k"})


def test_a_message_with_no_media_passes_the_media_gate():
    from fairlib.core.message import Message

    refuse_undeclared_media(_ReaderModel(_record()), [Message.user("hi")])


# The stop-count limit: declared by every model, enforced at the option check.


def test_max_stop_sequences_is_required():
    with pytest.raises(TypeError):
        ModelCapabilities(  # pyright: ignore[reportCallIssue]
            streaming=True,
            tool_calling=False,
            max_context_window=None,
            generation_options=frozenset(),
            tool_results=False,
            guaranteed_concurrent_calls=None,
        )


@pytest.mark.parametrize("limit", [None, 1, 4, 5])
def test_a_positive_int_or_none_limit_is_kept(limit):
    assert _record(max_stop_sequences=limit).max_stop_sequences == limit


@pytest.mark.parametrize(
    "limit",
    [0, -1, True, False, "4", 4.0, _BoolLike(4), 2**70],
    ids=["zero", "negative", "true", "false", "str", "float", "int-subclass", "wide"],
)
def test_a_limit_that_is_not_a_positive_int_is_refused(limit):
    with pytest.raises(ConfigurationError, match="max_stop_sequences"):
        _record(max_stop_sequences=limit)


def test_a_limit_refusal_never_renders_the_value():
    with pytest.raises(ConfigurationError) as info:
        _record(max_stop_sequences=-123456789)
    assert "123456789" not in str(info.value)


def _stop_reader(limit):
    return _ReaderModel(
        _record(generation_options=frozenset({"stop"}), max_stop_sequences=limit)
    )


@pytest.mark.parametrize("stop", ["A", ["A"], ["A", "B"], ("A", "B")])
def test_a_stop_within_the_limit_is_carried(stop):
    expected = [stop] if type(stop) is str else list(stop)
    assert checked_call_options(_stop_reader(2), {"stop": stop}) == {"stop": expected}


@pytest.mark.parametrize("stop", [["A", "B", "C"], ("A", "B", "C", "D")])
def test_a_stop_over_the_limit_is_refused_naming_both_counts(stop):
    with pytest.raises(ConfigurationError) as info:
        checked_call_options(_stop_reader(2), {"stop": stop})
    text = str(info.value)
    assert "at most 2 stop sequences" in text
    assert f"got {len(stop)}" in text
    assert "A" not in text.replace("at most", "")


def test_no_limit_carries_any_number_of_stops():
    stops = [f"S{index}" for index in range(64)]
    assert checked_call_options(_stop_reader(None), {"stop": stops}) == {"stop": stops}


# Provider option synonyms declared on the interface.


def _alias_model(aliases, provider_names=None, limit=None):
    from types import MappingProxyType

    names = frozenset(aliases) if provider_names is None else provider_names
    declared = MappingProxyType(dict(aliases)) if type(aliases) is dict else aliases

    class _Model(_ReaderModel):
        provider_option_names = names
        provider_option_aliases = declared

    return _Model(
        _record(
            generation_options=frozenset({"max_tokens", "stop"}),
            max_stop_sequences=limit,
        )
    )


def test_provider_option_aliases_defaults_to_an_empty_mapping():
    from collections.abc import Mapping

    aliases = AbstractModelAdapter.provider_option_aliases
    assert isinstance(aliases, Mapping)
    assert dict(aliases) == {}


def test_a_synonym_alone_is_carried_under_its_own_name():
    model = _alias_model({"stop_sequences": "stop", "max_out": "max_tokens"})
    assert checked_call_options(model, {"stop_sequences": ["END"]}) == {
        "stop_sequences": ["END"]
    }
    assert checked_call_options(model, {"max_out": 5}) == {"max_out": 5}


@pytest.mark.parametrize(
    "options",
    [
        {"stop": ["VALUE-ONE"], "stop_sequences": ["VALUE-TWO"]},
        {"stop_sequences": ["VALUE-TWO"], "stop": ["VALUE-ONE"]},
    ],
    ids=["neutral-first", "synonym-first"],
)
def test_a_neutral_option_and_its_synonym_in_one_call_are_refused(options):
    model = _alias_model({"stop_sequences": "stop"})
    with pytest.raises(ConfigurationError) as info:
        checked_call_options(model, options)
    text = str(info.value)
    assert "'stop'" in text and "'stop_sequences'" in text
    assert "VALUE" not in text


def test_two_synonyms_of_one_neutral_option_are_refused():
    model = _alias_model({"max_out": "max_tokens", "max_new": "max_tokens"})
    with pytest.raises(ConfigurationError, match="max_new.*max_out"):
        checked_call_options(model, {"max_out": 1, "max_new": 2})


def test_constructor_options_naming_both_are_refused():
    model = _alias_model({"stop_sequences": "stop"})
    with pytest.raises(ConfigurationError, match="stop_sequences"):
        _persisted(model, {"stop": "A", "stop_sequences": ["B"]})


def test_a_run_option_and_a_call_synonym_are_refused_as_double_naming():
    from fairlib.core.generation_options import generation_options_scope

    model = _alias_model({"stop_sequences": "stop"})
    with generation_options_scope({"stop": ["A"]}):
        with pytest.raises(ConfigurationError, match="stop_sequences"):
            checked_call_options(model, {"stop_sequences": ["B"]})


@pytest.mark.parametrize("value", ["", [], ["A", ""], 5, {"A"}], ids=repr)
def test_a_stop_synonym_gets_the_stop_shape_check(value):
    model = _alias_model({"stop_sequences": "stop"})
    with pytest.raises(ConfigurationError, match="stop_sequences"):
        checked_call_options(model, {"stop_sequences": value})


def test_a_stop_synonym_gets_the_stop_count_check():
    model = _alias_model({"stop_sequences": "stop"}, limit=5)
    with pytest.raises(ConfigurationError, match="at most 5 stop sequences"):
        checked_call_options(model, {"stop_sequences": list("abcdef")})
    assert checked_call_options(model, {"stop_sequences": list("abcde")}) == {
        "stop_sequences": list("abcde")
    }


class _HostileStr(str):
    pass


@pytest.mark.parametrize(
    "aliases, provider_names, fragment",
    [
        ({"stop_sequences": "stop"}.items(), frozenset({"stop_sequences"}), "mapping"),
        ([("stop_sequences", "stop")], frozenset({"stop_sequences"}), "mapping"),
        ({"stop_sequences": "halt"}, frozenset({"stop_sequences"}), "halt"),
        ({"stop_sequences": "stop"}, frozenset(), "provider_option_names"),
        ({"stop": "max_tokens"}, frozenset({"stop"}), "neutral"),
        ({"stop_sequences": 3}, frozenset({"stop_sequences"}), "str"),
        (
            {_HostileStr("stop_sequences"): "stop"},
            frozenset({"stop_sequences"}),
            "str",
        ),
    ],
    ids=[
        "items-view",
        "list-of-pairs",
        "target-outside-the-vocabulary",
        "synonym-not-a-provider-name",
        "synonym-is-a-neutral-name",
        "non-str-target",
        "str-subclass-synonym",
    ],
)
def test_a_malformed_alias_declaration_refuses_every_option_check(
    aliases, provider_names, fragment
):
    model = _alias_model(aliases, provider_names=provider_names)
    with pytest.raises(ConfigurationError, match="provider_option_aliases") as info:
        checked_call_options(model, {"max_tokens": 5})
    assert fragment in str(info.value)


def _message_whose_content_read_raises(exc):
    """A Message subclass whose content read raises exc once it is built."""
    from fairlib.core.message import Message

    class _RaisingContentMessage(Message):
        armed = False

        def __getattribute__(self, name):
            if name == "content" and type(self).armed:
                raise exc
            return super().__getattribute__(name)

    message = _RaisingContentMessage.user("hi")
    _RaisingContentMessage.armed = True
    return message


def test_a_content_read_that_raises_is_a_configuration_error():
    message = _message_whose_content_read_raises(RuntimeError("content exploded"))
    model = ChatModel(ScriptedAdapter(["x"]))
    with pytest.raises(ConfigurationError) as info:
        asyncio.run(asyncio.wait_for(model.ainvoke([message]), 5))
    text = str(info.value)
    assert "ScriptedAdapter" in text
    assert "RuntimeError" in text
    assert "content exploded" in text
    assert type(info.value.__cause__) is RuntimeError


def test_a_fairlib_error_from_a_content_read_passes_unchanged():
    from fairlib.core.errors import InvalidAgentInputError

    raised = InvalidAgentInputError("the content is not readable")
    message = _message_whose_content_read_raises(raised)
    model = ChatModel(ScriptedAdapter(["x"]))
    with pytest.raises(InvalidAgentInputError) as info:
        asyncio.run(asyncio.wait_for(model.ainvoke([message]), 5))
    assert info.value is raised


# The concurrency floor: declared by every model, read by exact type.


def test_guaranteed_concurrent_calls_is_required():
    with pytest.raises(TypeError):
        ModelCapabilities(  # pyright: ignore[reportCallIssue]
            streaming=True,
            tool_calling=False,
            max_context_window=None,
            generation_options=frozenset(),
            tool_results=False,
            max_stop_sequences=None,
        )


@pytest.mark.parametrize(
    ("floor", "fragment"),
    [
        ("8", "must be a positive int or None, got str"),
        (True, "must be a positive int or None, got bool"),
        (0, "got a 0-bit non-negative int"),
        (2**64, "got a 65-bit non-negative int"),
    ],
    ids=["not-an-int", "bool", "not-positive", "wider-than-64-bits"],
)
def test_a_concurrency_floor_that_is_not_a_positive_int_is_refused(floor, fragment):
    with pytest.raises(ConfigurationError) as info:
        _record(guaranteed_concurrent_calls=floor)
    text = str(info.value)
    assert "ModelCapabilities.guaranteed_concurrent_calls" in text
    assert fragment in text
