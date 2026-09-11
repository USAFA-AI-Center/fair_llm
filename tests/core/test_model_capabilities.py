"""ModelCapabilities: the typed capability record every chat model returns."""

from dataclasses import FrozenInstanceError, asdict

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import ModelCapabilities
from fairlib.core.json_utils import plain_data


def _record(**overrides):
    values = dict(
        streaming=True,
        tool_calling=False,
        vision=False,
        max_context_window=4096,
        generation_options=frozenset({"max_tokens", "temperature"}),
    )
    values.update(overrides)
    return ModelCapabilities(**values)


def test_a_full_declaration_is_kept_as_given():
    record = _record()
    assert record.streaming is True
    assert record.tool_calling is False
    assert record.vision is False
    assert record.max_context_window == 4096
    assert record.generation_options == frozenset({"max_tokens", "temperature"})


def test_the_record_is_immutable():
    record = _record()
    with pytest.raises(FrozenInstanceError):
        record.vision = True  # type: ignore[misc]


def test_every_field_is_required():
    with pytest.raises(TypeError):
        ModelCapabilities(streaming=True, tool_calling=False, vision=False)  # type: ignore[call-arg]


def test_an_unknown_field_is_refused():
    with pytest.raises(TypeError):
        _record(supports_async=True)


@pytest.mark.parametrize("name", ["streaming", "tool_calling", "vision"])
@pytest.mark.parametrize("value", [1, "yes", None])
def test_a_flag_that_is_not_a_bool_is_refused(name, value):
    with pytest.raises(ConfigurationError, match=f"{name} must be a bool"):
        _record(**{name: value})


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
