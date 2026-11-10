# <NOT_REVIEWED>
# fairlib/core/_control_texts.py
"""The control-token gate: a declared text never reaches a model as that token.

ChatModel reads the declaration and neutralizes the messages on each entry, and
nothing here reaches the public surface.
"""

import dataclasses
import re
from typing import Any, Dict, List, Optional, Pattern, Sequence, Tuple

from fairlib.core._tool_call_data import plain_tool_call_data
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import bounded, exception_text, type_name
from fairlib.core.message import (
    Block,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
)

# The most of a malformed declared text a refusal quotes.
_DECLARED_TEXT_CHARS = 500


# A prefix-tree node: each next character maps to the node after it, or to
# _TEXT_END where a declared text ends.
_TEXT_END: Dict[str, Any] = {}


# The deepest nesting of branches the prefix-tree pattern is built with; a
# declaration that would nest deeper is matched by one flat alternation,
# which finds the same starts.
_PREFIX_TREE_DEPTH = 64


def _text_start_pattern(declared: frozenset[str]) -> Pattern[str]:
    """A lookahead that matches at every position where a declared text starts.

    The texts are laid out as a prefix tree, so the alternatives tried at a
    position are the next characters of the texts that share the prefix
    read so far: the cost at a position follows how many texts share a
    prefix there, not how many are declared. A text that a shorter declared
    text begins with is left out, because the lookahead asks only whether
    some text starts at a position and the shorter one already answers it.
    The positions it matches are those of one alternation of every
    declared text, which is used as it is for a declaration whose tree
    would nest deeper than _PREFIX_TREE_DEPTH branches.
    """
    tree: Dict[str, Any] = {}
    for text in sorted(declared, key=len):
        node = tree
        for index, character in enumerate(text):
            child = node.get(character)
            if child is _TEXT_END:
                break
            if index == len(text) - 1:
                node[character] = _TEXT_END
            else:
                if child is None:
                    child = node[character] = {}
                node = child

    def branches(node: Dict[str, Any], depth: int) -> Optional[str]:
        if depth > _PREFIX_TREE_DEPTH:
            return None
        alternatives = []
        for character in sorted(node):
            written = re.escape(character)
            child = node[character]
            while child is not _TEXT_END and len(child) == 1:
                ((character, child),) = child.items()
                written += re.escape(character)
            if child is not _TEXT_END:
                below = branches(child, depth + 1)
                if below is None:
                    return None
                written += below
            alternatives.append(written)
        if len(alternatives) == 1:
            return alternatives[0]
        return "(?:" + "|".join(alternatives) + ")"

    body = branches(tree, 1)
    if body is None:
        body = "(?:" + "|".join(map(re.escape, sorted(declared))) + ")"
    return re.compile("(?=" + body + ")")


def _space_after_first_characters(value: str, pattern: Pattern[str]) -> str:
    """Return value with an ASCII space after the first character of every text pattern finds.

    pattern matches, by a lookahead, at every position where a declared
    control-token text starts, nested and overlapping ones included.
    """
    cuts = sorted({match.start() + 1 for match in pattern.finditer(value)})
    if not cuts:
        return value
    return " ".join(
        value[start:end] for start, end in zip([0, *cuts], [*cuts, len(value)])
    )


def declared_control_texts(model: AbstractModelAdapter) -> frozenset[str]:
    """The adapter's control-token declaration, its refusal naming the adapter's class.

    Raises:
        ConfigurationError: When the adapter refuses with one.
    """
    try:
        return model.control_token_texts()
    except ConfigurationError as exc:
        if type(exc) is not ConfigurationError:
            raise
        raise ConfigurationError(f"{type_name(model)}: {exception_text(exc)}") from exc


def control_text_pattern(
    model: AbstractModelAdapter,
    cached: Optional[Tuple[frozenset, Optional[Pattern[str]]]],
) -> Tuple[frozenset, Optional[Pattern[str]]]:
    """The declared control-token texts and their pattern; the pattern is None for none.

    The declaration is read on every call and checked: an exact frozenset of
    exact str, each holding at least two characters and no whitespace character
    (str.isspace). The pattern is a lookahead that matches at every position
    where a declared text starts, nested and overlapping ones included
    (_text_start_pattern, a prefix tree whose cost at a position does not grow
    with the number of declared texts, except a declaration nesting deeper than
    _PREFIX_TREE_DEPTH branches, which uses one flat alternation whose cost
    does). cached is the pair this returned before, returned again when the
    declaration has the same value, so an adapter that returns a fresh equal
    frozenset on every call compiles once.

    Raises:
        ConfigurationError: When the declaration refuses or breaks that shape,
            naming the adapter.
    """
    declared = declared_control_texts(model)
    if cached is not None and type(declared) is frozenset and declared == cached[0]:
        return cached
    adapter = type_name(model)
    if type(declared) is not frozenset:
        raise ConfigurationError(
            f"{adapter}.control_token_texts returned a {type_name(declared)}; "
            "the control-token declaration is a frozenset of str."
        )
    for text in declared:
        if (
            type(text) is not str
            or len(text) < 2
            or any(character.isspace() for character in text)
        ):
            raise ConfigurationError(
                f"{adapter}.control_token_texts holds "
                f"{bounded(repr(text), _DECLARED_TEXT_CHARS)}; each control-token "
                "text is a str of at least two characters holding no whitespace."
            )
    return declared, _text_start_pattern(declared) if declared else None


def neutral_messages(
    model: AbstractModelAdapter,
    pattern: Optional[Pattern[str]],
    messages: Sequence[Message],
) -> List[Message]:
    """Return messages with every declared control-token text made inert.

    Every occurrence of every declared text, nested and overlapping
    ones included, in a message's content, name and tool_call_id, and
    in a tool call's id, function name and every string of its
    arguments, keys included, gets an ASCII space after its first
    character (<|im_end|> becomes < |im_end|>), in one pass. A tool
    call is read as plain JSON data (plain_tool_call_data): a str
    subclass is read as its text, any mapping as a dict and any list or
    tuple as a tuple, and a value of any other type is refused rather
    than passed to the template.

    One pass leaves no declared text. A declared text found in the
    result holds no whitespace, so no written space: it lies within one
    stretch of the input between two neighbouring cuts (an end of the
    input counting as a cut) and starts there
    at some position s. The input holds it at s as well, so the pass
    cut at s + 1, which lies inside that stretch because the text holds
    at least two characters; but no cut lies inside a stretch between
    neighbouring cuts, so no such text exists. The result is scanned
    once more all the same, and a text that still holds a declared
    text is refused rather than sent. That proof is about one text.
    Message.text joins a message's blocks with nothing between them, so
    a declared text split across two blocks is whole only in the join;
    each rebuilt message's text is scanned too and such a message is
    refused, its blocks never merged. Text holding no declared text is
    returned byte for byte, and with no declared text the messages
    come back unchanged. pattern is what control_text_pattern read. It runs
    after checked_messages.

    Raises:
        ConfigurationError: When a tool call holds data that
            is not JSON data or two keys that read alike once
            neutralized, naming the message and the field, or when a text
            or a message's joined text still holds a declared text after
            its pass.
    """
    if pattern is None:
        return list(messages)

    def refuse_declared(value: str) -> str:
        if pattern.search(value) is not None:
            raise ConfigurationError(
                f"{type_name(model)}: a text still holds a declared control-token "
                "text after its pass; it is refused rather than sent."
            )
        return value

    def text(value: str) -> str:
        return refuse_declared(_space_after_first_characters(value, pattern))

    def optional(value: Optional[str]) -> Optional[str]:
        return None if value is None else text(value)

    neutral: List[Message] = []
    for index, message in enumerate(messages):
        blocks: List[Block] = []
        calls = 0
        for block in message.content:
            if isinstance(block, TextBlock):
                blocks.append(TextBlock(text(block.text)))
            elif isinstance(block, ThinkingBlock):
                blocks.append(dataclasses.replace(block, text=text(block.text)))
            elif isinstance(block, ToolResultBlock):
                blocks.append(
                    ToolResultBlock(
                        optional(block.tool_call_id),
                        optional(block.name),
                        text(block.content),
                    )
                )
            elif isinstance(block, ToolCallBlock):
                walked = plain_tool_call_data(
                    plain_data(
                        {
                            "id": block.id,
                            "function": {
                                "name": block.name,
                                "arguments": block.arguments,
                            },
                        }
                    ),
                    f"message {index} tool_calls[{calls}]",
                    text,
                )
                calls += 1
                function = walked["function"]
                blocks.append(
                    ToolCallBlock(walked["id"], function["name"], function["arguments"])
                )
            else:
                blocks.append(block)
        rebuilt = dataclasses.replace(message, content=tuple(blocks))
        refuse_declared(rebuilt.text)
        neutral.append(rebuilt)
    return neutral
