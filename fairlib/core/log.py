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
import traceback

from fairlib.core.limits import switch
from fairlib.core.text_hygiene import log_safe

__all__ = ["get_logger"]


def _safe_arg(value: object) -> object:
    """Collapse a message argument whose text would not render as one line.

    A string is always collapsed. Any other object (an exception, a path, a
    number) is rendered with str(); when that rendering already reads as one
    bounded line the object is left as it is, so numeric format codes such
    as %d keep working, otherwise the collapsed text takes its place.
    """
    if isinstance(value, str):
        return log_safe(value)
    rendered = str(value)
    collapsed = log_safe(rendered)
    return value if collapsed == rendered else collapsed


class _SafeLogFilter(logging.Filter):
    """Collapse a record's message and args when safe_logs is on."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not switch("logging", "safe_logs"):
            return True
        record.msg = _safe_arg(record.msg)
        args = record.args
        if isinstance(args, tuple):
            record.args = tuple(_safe_arg(a) for a in args)
        elif isinstance(args, dict):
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
