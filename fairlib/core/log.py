# fairlib/core/log.py
"""Loggers for fairlib modules, with opt-in safe logging.

Every fairlib module obtains its logger through get_logger. When
logging.safe_logs is on in settings.yml, a filter on that logger collapses
each record's message and string arguments to one bounded visible line
before any handler sees it, so text from a tool, document, or MCP server
cannot start a second log line that reads as a genuine record. The switch
is read per record, so configure_settings() at any time takes effect. A
traceback attached via exc_info or stack_info is rendered and collapsed the
same way, since an exception message can carry the same untrusted text.
"""

import logging
import operator
import traceback
from collections.abc import Mapping
from typing import Callable

from fairlib.core.limits import switch
from fairlib.core.text_hygiene import log_safe

__all__ = ["get_logger"]


def _render(value: object, convert: "Callable[[object], str]") -> str:
    """Render value with convert, collapsed to one line; never raises."""
    try:
        text = convert(value)
    except Exception:  # a hostile __str__ or __repr__ must not break the log call
        text = f"<unrenderable {type(value).__name__}>"
    return log_safe(text)


class _SafeRendering:
    """Stand-in for a log argument that renders as one bounded line.

    %s, %r, %a, and format() all go through the collapsed rendering of the
    wrapped object; the numeric conversions delegate to it so %d and %x keep
    working for an int-like object.
    """

    __slots__ = ("_value",)

    def __init__(self, value: object) -> None:
        self._value = value

    def __str__(self) -> str:
        return _render(self._value, str)

    def __repr__(self) -> str:
        return _render(self._value, repr)

    def __format__(self, spec: str) -> str:
        return _render(self._value, lambda v: format(v, spec))

    def __int__(self) -> int:
        return int(self._value)  # type: ignore[call-overload]

    def __float__(self) -> float:
        return float(self._value)  # type: ignore[arg-type]

    def __index__(self) -> int:
        return operator.index(self._value)  # type: ignore[arg-type]


def _safe_arg(value: object) -> object:
    """Return a message argument that renders as one bounded line.

    A string is collapsed in place. Every other value, numbers and bytes
    included, is wrapped in _SafeRendering: no type is exempt, because an
    isinstance check is satisfied by a subclass whose __str__ is anything at
    all. The wrapper delegates the numeric conversions, so %d and %x still
    work (they render the number itself, which is not a text cut), and a
    conversion that raises becomes a fixed token. A handler that reads
    record.args directly sees the wrapper, not the original object.
    """
    if isinstance(value, str):
        return log_safe(value)
    return _SafeRendering(value)


class _SafeLogFilter(logging.Filter):
    """Collapse a record's message and args when safe_logs is on."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not switch("logging", "safe_logs"):
            return True
        record.msg = _safe_arg(record.msg)
        args = record.args
        if isinstance(args, tuple):
            record.args = tuple(_safe_arg(a) for a in args)
        elif isinstance(args, Mapping):
            # logging dispatches a single Mapping arg (not only a dict) to
            # %(key)s lookups; rebuild it so every value is wrapped.
            record.args = {k: _safe_arg(v) for k, v in args.items()}
        if record.exc_info:
            # Render the traceback here and hand the formatter the collapsed
            # text through exc_text, which it prefers over re-rendering.
            record.exc_text = log_safe(
                "".join(traceback.format_exception(*record.exc_info))
            )
            record.exc_info = None
        if record.stack_info:
            record.stack_info = log_safe(record.stack_info)
        return True


def get_logger(name: str) -> logging.Logger:
    """Return the stdlib logger for name with the safe-logging filter attached once.

    A filter on a logger sees only records logged to that logger, not to
    its children, which is why each fairlib module calls this for its own
    name rather than relying on one filter on the package root.
    """
    logger = logging.getLogger(name)
    if not any(isinstance(f, _SafeLogFilter) for f in logger.filters):
        logger.addFilter(_SafeLogFilter())
    return logger
