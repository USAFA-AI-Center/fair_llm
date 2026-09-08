"""The provider-neutral generation-option vocabulary of the agent channel."""

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.generation_options import (
    GENERATION_OPTION_NAMES,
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
    with pytest.raises(ConfigurationError, match="refused: " + name):
        checked_generation_options({"max_tokens": 5, name: {}})


def test_a_non_mapping_is_refused():
    with pytest.raises(ConfigurationError, match="must be a mapping"):
        checked_generation_options(["max_tokens"])  # type: ignore[arg-type]


def test_a_non_str_key_is_refused():
    with pytest.raises(ConfigurationError, match="keys must be str"):
        checked_generation_options({1: 2})  # type: ignore[dict-item]


def test_a_str_subclass_key_cannot_pass_as_another_name():
    class _Lying(str):
        def __eq__(self, other):
            return other == "seed"

        def __hash__(self):
            return hash("seed")

    with pytest.raises(ConfigurationError, match="refused: extra_headers"):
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

        def items(self):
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

        def items(self):
            return [7]

    with pytest.raises(ConfigurationError, match="could not be read"):
        checked_generation_options(_NonIterableEntries())
