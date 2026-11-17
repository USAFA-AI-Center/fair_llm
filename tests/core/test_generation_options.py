# tests/core/test_generation_options.py
"""The provider-neutral generation-option vocabulary of the agent channel."""

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.generation_options import (
    GENERATION_OPTION_NAMES,
    canonical_option_names,
    checked_generation_options,
)


def test_none_is_an_empty_dict():
    assert checked_generation_options(None) == {}


def test_every_neutral_name_passes_and_is_copied():
    options = {name: 1 for name in GENERATION_OPTION_NAMES}
    checked = checked_generation_options(options)
    assert checked == options
    assert checked is not options


@pytest.mark.parametrize(
    "name",
    [
        "extra_headers",
        "extra_body",
        "extra_query",
        "timeout",
        "http_options",
        "model",
        "tools",
    ],
)
def test_transport_header_and_structural_names_are_refused(name):
    with pytest.raises(ConfigurationError, match=f"refused: '{name}'"):
        checked_generation_options({"max_tokens": 5, name: {}})


def test_a_non_mapping_is_refused():
    with pytest.raises(ConfigurationError, match="must be a mapping"):
        checked_generation_options(["max_tokens"])  # pyright: ignore[reportArgumentType]


def test_a_non_str_key_is_refused():
    with pytest.raises(ConfigurationError, match="keys must be str"):
        checked_generation_options({1: 2})  # pyright: ignore[reportArgumentType]


def test_a_str_subclass_key_cannot_pass_as_another_name():
    class _Lying(str):
        def __eq__(self, other):
            return other == "seed"

        def __hash__(self):
            return hash("seed")

    with pytest.raises(ConfigurationError, match="refused: 'extra_headers'"):
        checked_generation_options({_Lying("extra_headers"): {"x-api-key": "k"}})


def test_checked_keys_are_plain_str():
    class _Sub(str):
        pass

    checked = checked_generation_options({_Sub("max_tokens"): 3})
    assert type(next(iter(checked))) is str


def test_a_mapping_whose_iteration_raises_is_refused_typed():
    from collections.abc import Mapping

    class _Hostile(Mapping):
        def __getitem__(self, key):
            raise RuntimeError("hostile getitem")

        def __iter__(self):
            raise RuntimeError("hostile iter")

        def __len__(self):
            return 1

    with pytest.raises(ConfigurationError, match="could not be read"):
        checked_generation_options(_Hostile())


def test_a_mapping_whose_items_are_not_pairs_is_refused_typed():
    from collections.abc import Mapping

    class _BadPairs(Mapping):
        """A mapping whose items() yields entries that are not two-tuples."""

        def __getitem__(self, key):
            raise KeyError(key)

        def __iter__(self):
            return iter(())

        def __len__(self):
            return 1

        def items(self):  # pyright: ignore[reportIncompatibleMethodOverride]
            return [("max_tokens", 1, "extra")]

    with pytest.raises(ConfigurationError, match="could not be read"):
        checked_generation_options(_BadPairs())


def test_a_mapping_whose_items_are_not_iterable_is_refused_typed():
    from collections.abc import Mapping

    class _NonIterableEntries(Mapping):
        def __getitem__(self, key):
            raise KeyError(key)

        def __iter__(self):
            return iter(())

        def __len__(self):
            return 1

        def items(self):  # pyright: ignore[reportIncompatibleMethodOverride]
            return [7]

    with pytest.raises(ConfigurationError, match="could not be read"):
        checked_generation_options(_NonIterableEntries())


class _DeniesEquality(str):
    """A str whose own equality denies every other string."""

    def __eq__(self, other):
        return False

    def __ne__(self, other):
        return True

    __hash__ = str.__hash__


def test_canonical_names_are_plain_str_whatever_the_key_says():
    canonical = canonical_option_names({_DeniesEquality("top_k"): 3})
    assert canonical == {"top_k": 3}
    assert type(next(iter(canonical))) is str


def test_two_keys_that_read_as_one_name_are_refused():
    with pytest.raises(ConfigurationError, match="option top_k twice"):
        canonical_option_names({_DeniesEquality("top_k"): 1, "top_k": 2})


def test_the_agent_channel_refuses_a_name_given_twice():
    with pytest.raises(ConfigurationError, match="option seed twice"):
        checked_generation_options({_DeniesEquality("seed"): 1, "seed": 2})


class _NameRaises(type):
    """A metaclass whose __name__ raises when read."""

    @property
    def __name__(cls):  # pyright: ignore[reportIncompatibleVariableOverride]
        raise RuntimeError("hostile __name__")


class _HostileKey(metaclass=_NameRaises):
    def __hash__(self):
        return 0


def test_a_key_whose_type_name_raises_is_refused_typed():
    with pytest.raises(ConfigurationError, match="keys must be str; got object"):
        checked_generation_options({_HostileKey(): 5})  # pyright: ignore[reportArgumentType]


def test_a_non_mapping_whose_type_name_raises_is_refused_typed():
    with pytest.raises(ConfigurationError, match="must be a mapping"):
        checked_generation_options(_HostileKey())  # pyright: ignore[reportArgumentType]


def test_canonical_names_refuse_a_non_str_key_under_the_owner():
    with pytest.raises(ConfigurationError, match="Model call options keys must be str"):
        canonical_option_names({1: 2}, "Model call options")  # pyright: ignore[reportArgumentType]


def test_a_refusal_lists_at_most_five_names_and_counts_the_rest():
    options = {f"unknown_option_{index:06d}": 1 for index in range(10_000)}
    with pytest.raises(ConfigurationError) as info:
        checked_generation_options(options)
    message = str(info.value)
    assert "'unknown_option_000000'" in message
    assert "'unknown_option_000005'" not in message
    assert "(+9995 more)" in message
    assert len(message) < 1000


def test_a_refusal_bounds_and_escapes_a_refused_name():
    name = "bad\x00name" + "y" * 5000
    with pytest.raises(ConfigurationError) as info:
        checked_generation_options({name: 1})
    message = str(info.value)
    assert "\\x00" in message
    assert "\x00" not in message
    assert len(message) < 400


class TestScope:
    """generation_options_scope sets, keeps and restores the run's options."""

    def test_none_keeps_the_enclosing_options(self):
        from fairlib.core.generation_options import (
            current_generation_options,
            generation_options_scope,
        )

        with generation_options_scope({"seed": 1}):
            with generation_options_scope(None) as inner:
                assert dict(inner) == {"seed": 1}
                assert dict(current_generation_options()) == {"seed": 1}
            assert dict(current_generation_options()) == {"seed": 1}

    def test_none_at_top_level_yields_the_empty_read_only_mapping(self):
        from fairlib.core.generation_options import generation_options_scope

        with generation_options_scope(None) as options:
            assert dict(options) == {}
            with pytest.raises(TypeError):
                options["seed"] = 1  # pyright: ignore[reportIndexIssue]

    def test_a_nested_mapping_replaces_and_the_outer_returns_after_a_raise(self):
        from fairlib.core.generation_options import (
            current_generation_options,
            generation_options_scope,
        )

        with generation_options_scope({"seed": 1}):
            with pytest.raises(ValueError):
                with generation_options_scope({"temperature": 0}):
                    assert dict(current_generation_options()) == {"temperature": 0}
                    raise ValueError("body failed")
            assert dict(current_generation_options()) == {"seed": 1}
        assert dict(current_generation_options()) == {}

    def test_a_list_value_is_copied_on_entry(self):
        from fairlib.core.generation_options import (
            current_generation_options,
            generation_options_scope,
        )

        stops = ["END"]
        with generation_options_scope({"stop": stops}):
            stops.append("MORE")
            assert current_generation_options()["stop"] == ["END"]
