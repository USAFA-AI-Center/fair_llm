# tests/utils/test_chunking.py
"""The shipped chunkers: their exact output, their suite, and how a strategy resolves."""

import asyncio

import pytest

from fairlib.conformance import CheckStatus, ChunkerCase, check_conformance
from fairlib.core.errors import ConfigurationError
from fairlib.utils.chunking import fixed_size_chunks, resolve_chunking_strategy

_TEXT = (
    "Rivers flow to the sea. They carve valleys as they go!\n\n"
    "Lakes rest among the hills. Are their waters still?\n\n\n"
    "   A very-long-paragraph-without-breaks-that-a-small-width-must-cut-somewhere"
    " and more.   \n"
    "Glaciers move slowly."
)

# What reaches a vector store and then a model is cut here, so each strategy's
# output is held to the character.
_PINNED = {
    ("semantic", 20): [
        "Rivers flow to the s",
        "ea.",
        "They carve valleys a",
        "s they go!",
        "Lakes rest among the",
        "hills.",
        "Are their waters sti",
        "ll?",
        "A very-long-paragrap",
        "h-without-breaks-tha",
        "t-a-small-width-must",
        "-cut-somewhere and m",
        "ore.",
        "Glaciers move slowly",
        ".",
    ],
    ("semantic", 45): [
        "Rivers flow to the sea.",
        "They carve valleys as they go!",
        "Lakes rest among the hills.",
        "Are their waters still?",
        "A very-long-paragraph-without-breaks-that-a-s",
        "mall-width-must-cut-somewhere and more.",
        "Glaciers move slowly.",
    ],
    ("semantic", 80): [
        "Rivers flow to the sea. They carve valleys as they go!",
        "Lakes rest among the hills. Are their waters still?",
        "A very-long-paragraph-without-breaks-that-a-small-width-must-cut-somewhere and m",
        "ore.",
        "Glaciers move slowly.",
    ],
    ("semantic", 1000): [
        "Rivers flow to the sea. They carve valleys as they go! Lakes rest among the "
        "hills. Are their waters still? A very-long-paragraph-without-breaks-that-a-"
        "small-width-must-cut-somewhere and more.   \nGlaciers move slowly."
    ],
    ("sentence", 45): [
        "Rivers flow to the sea.",
        "They carve valleys as they go!",
        "Lakes rest among the hills.",
        "Are their waters still?",
        "A very-long-paragraph-without-breaks-that-a-s",
        "mall-width-must-cut-somewhere and more.",
        "Glaciers move slowly.",
    ],
    ("sentence", 80): [
        "Rivers flow to the sea. They carve valleys as they go!",
        "Lakes rest among the hills. Are their waters still?",
        "A very-long-paragraph-without-breaks-that-a-small-width-must-cut-somewhere and m",
        "ore.",
        "Glaciers move slowly.",
    ],
    ("sentence", 1000): [
        "Rivers flow to the sea. They carve valleys as they go! Lakes rest among the "
        "hills. Are their waters still? A very-long-paragraph-without-breaks-that-a-"
        "small-width-must-cut-somewhere and more. Glaciers move slowly."
    ],
    ("fixed", 20): [
        "Rivers flow to the s",
        "ea. They carve valle",
        "ys as they go!\n\nLake",
        "s rest among the hil",
        "ls. Are their waters",
        "still?\n\n\n   A very-",
        "long-paragraph-witho",
        "ut-breaks-that-a-sma",
        "ll-width-must-cut-so",
        "mewhere and more.",
        "Glaciers move slowl",
        "y.",
    ],
    ("fixed", 45): [
        "Rivers flow to the sea. They carve valleys as",
        "they go!\n\nLakes rest among the hills. Are th",
        "eir waters still?\n\n\n   A very-long-paragraph-",
        "without-breaks-that-a-small-width-must-cut-so",
        "mewhere and more.   \nGlaciers move slowly.",
    ],
    ("fixed", 80): [
        "Rivers flow to the sea. They carve valleys as they go!\n\nLakes rest among the hil",
        "ls. Are their waters still?\n\n\n   A very-long-paragraph-without-breaks-that-a-sma",
        "ll-width-must-cut-somewhere and more.   \nGlaciers move slowly.",
    ],
}


@pytest.mark.parametrize(("name", "max_chars"), sorted(_PINNED))
@pytest.mark.asyncio
async def test_a_named_strategy_gives_its_exact_chunks(name, max_chars):
    chunker = resolve_chunking_strategy(name)
    assert await chunker(_TEXT, max_chars) == _PINNED[(name, max_chars)]


_LIST = (
    "Rivers flow to the sea.\n\n## Core\n\nFour principles:\n* Modular. Parts swap.\n"
    "- Typed errors.\n+ Async calls.\n1. Observed runs.\n2) Secure tools."
)


@pytest.mark.parametrize(
    ("text", "max_chars", "chunks"),
    [
        (
            "Rivers flow to the sea.\n\n## Lakes\n\nLakes rest among the hills.",
            1000,
            ["Rivers flow to the sea.", "## Lakes Lakes rest among the hills."],
        ),
        (
            _LIST,
            120,
            [
                "Rivers flow to the sea.",
                "## Core Four principles: * Modular. Parts swap. - Typed errors. "
                "+ Async calls. 1. Observed runs. 2) Secure tools.",
            ],
        ),
        (
            _LIST,
            80,
            [
                "Rivers flow to the sea.",
                "## Core Four principles: * Modular. Parts swap. - Typed errors. "
                "+ Async calls.",
                "1. Observed runs. 2) Secure tools.",
            ],
        ),
        ("Run it.\n\n# set up\nx = 1", 1000, ["Run it. # set up\nx = 1"]),
    ],
)
@pytest.mark.asyncio
async def test_the_semantic_strategy_keeps_a_heading_with_its_list(
    text, max_chars, chunks
):
    """A heading paragraph starts a chunk and each list item line is a unit."""
    chunker = resolve_chunking_strategy("semantic")
    assert await chunker(text, max_chars) == chunks


def test_fixed_size_chunks_is_the_fixed_strategy():
    assert resolve_chunking_strategy("fixed") is fixed_size_chunks
    assert asyncio.run(fixed_size_chunks("abcdef", 4)) == ["abcd", "ef"]


@pytest.mark.parametrize("name", ["semantic", "sentence", "fixed"])
@pytest.mark.parametrize("blank", ["", "  \n "])
@pytest.mark.asyncio
async def test_blank_text_gives_no_chunks(name, blank):
    assert await resolve_chunking_strategy(name)(blank, 10) == []


@pytest.mark.parametrize("name", ["semantic", "sentence", "fixed"])
@pytest.mark.parametrize("max_chars", [0, -1])
@pytest.mark.asyncio
async def test_a_width_below_one_is_refused(name, max_chars):
    with pytest.raises(ConfigurationError, match="max_chars must be > 0"):
        await resolve_chunking_strategy(name)(_TEXT, max_chars)


@pytest.mark.parametrize("name", ["semantic", "sentence", "fixed"])
@pytest.mark.parametrize("sample", [None, _TEXT])
@pytest.mark.asyncio
async def test_a_shipped_chunker_conforms(name, sample):
    extra = {} if sample is None else {"sample": sample}
    report = await check_conformance(
        ChunkerCase(
            make=lambda: resolve_chunking_strategy(name),
            failing_arguments=("A sample.", 0),
            **extra,
        )
    )
    assert report.ok, report.render()
    assert report.findings[-1].status is CheckStatus.PASSED


def test_no_strategy_resolves_to_the_semantic_chunker():
    assert resolve_chunking_strategy(None) is resolve_chunking_strategy("semantic")


def test_a_callable_is_its_own_strategy():
    async def by_paragraph(text: str, max_chars: int) -> list[str]:
        return text.split("\n\n")

    assert resolve_chunking_strategy(by_paragraph) is by_paragraph


class _OnlySplitText:
    def split_text(self, text, *, max_chars):
        return [text]


@pytest.mark.parametrize("strategy", [_OnlySplitText(), "paragraph", "", 3, b"fixed"])
def test_anything_else_is_refused(strategy):
    with pytest.raises(ConfigurationError, match="chunking strategy"):
        resolve_chunking_strategy(strategy)
