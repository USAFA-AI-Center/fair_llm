# <NOT_REVIEWED>
# fairlib/core/_tool_call_data.py
"""Tool-call data read as plain JSON data, by one walk.

ToolCallBlock reads every tool call it is built with through
plain_tool_call_data, and the control-token neutralizer reads each call through
it again with its own leaf, so a stored turn holds only what a request can
carry.
"""

from __future__ import annotations

import collections.abc
import math
from typing import Any, Callable, Dict, List, Set

from fairlib.core.errors import ConfigurationError
from fairlib.core.json_utils import MAX_JSON_DEPTH
from fairlib.core.limits import bounded, exact_isinstance, exception_text, type_name

# A tool call nests at most this many containers: the entry and its
# function around arguments that nest at most MAX_JSON_DEPTH, the bound
# the strict reader reads a model's tool input under.
_TOOL_CALL_DEPTH = MAX_JSON_DEPTH + 2
# The most characters of a path a tool-call refusal quotes.
_TOOL_CALL_PATH_CHARS = 500


def plain_tool_call_data(value: Any, field: str, leaf: Callable[[str], str]) -> Any:
    """Return tool-call data as plain JSON data, with leaf applied to every str in it.

    The value is read by its real type. A str, a str subclass included,
    goes to leaf as an exact str; a mapping of any kind becomes a dict,
    its keys read the same way; a list or a tuple, a subclass included,
    becomes a tuple; None, a bool, and an int or a finite float (a subclass
    read as its exact base) are kept. Anything else (a set, bytes, a deque,
    any other object) can carry text that no template or scan reads safely,
    so it is refused rather than passed through, and so are NaN and the
    infinities, which no JSON request carries, and nesting deeper than
    _TOOL_CALL_DEPTH containers. ToolCallBlock reads every tool call it is
    built with through this walk, so a stored turn holds only what a
    request can carry, and the control-token neutralizer reads each call
    through it again with its own leaf. A MemoryError, and a BaseException
    that is not an Exception, propagates as raised.

    Raises:
        ConfigurationError: Naming field and the path to the value, for a
            value of any other type, a float that is not finite, a key that
            is not a str, two keys that
            read alike once leaf has rewritten them, a container that
            contains itself or nests too deep, or a container whose own
            methods fail while it is read.
    """
    active: Set[int] = set()

    def refused(path: str, problem: str) -> ConfigurationError:
        return ConfigurationError(
            f"{field}{bounded(path, _TOOL_CALL_PATH_CHARS)} {problem}; tool-call "
            "data is JSON data: a str, an int, a float, a bool, None, a mapping "
            "with str keys, or a list."
        )

    def walk(value: Any, path: str, depth: int) -> Any:
        if exact_isinstance(value, str):
            return leaf(str.__str__(value))
        if value is None or type(value) is bool:
            return value
        if exact_isinstance(value, int):
            return int.__int__(value)
        if exact_isinstance(value, float):
            number = float.__float__(value)
            if not math.isfinite(number):
                raise refused(path, f"is {number!r}, a float that is not finite")
            return number
        if not exact_isinstance(value, (collections.abc.Mapping, list, tuple)):
            raise refused(path, f"is a {type_name(value)}")
        if id(value) in active:
            raise refused(path, "contains itself")
        if depth > _TOOL_CALL_DEPTH:
            raise refused(path, f"nests deeper than {_TOOL_CALL_DEPTH} containers")
        active.add(id(value))
        try:
            if not exact_isinstance(value, collections.abc.Mapping):
                items: List[Any] = []
                for index, item in enumerate(value):
                    items.append(walk(item, f"{path}[{index}]", depth + 1))
                return tuple(items)
            plain: Dict[str, Any] = {}
            for key, item in list(value.items()):
                if not exact_isinstance(key, str):
                    raise refused(
                        f"{path}[<{type_name(key)}>]", "is a key that is not a str"
                    )
                where = f"{path}[{str.__str__(key)!r}]"
                name = leaf(str.__str__(key))
                if name in plain:
                    raise refused(where, "reads alike another key of its mapping")
                plain[name] = walk(item, where, depth + 1)
            return plain
        finally:
            active.discard(id(value))

    try:
        return walk(value, "", 1)
    except (ConfigurationError, MemoryError):
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"{field} could not be read as tool-call data: {exception_text(exc)}"
        ) from exc
