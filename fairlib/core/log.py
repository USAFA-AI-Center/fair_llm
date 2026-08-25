# fairlib/core/log.py
"""Loggers for fairlib modules, with opt-in safe logging.

Every fairlib module obtains its logger through get_logger. When
logging.safe_logs is on in settings.yml, a filter on that logger collapses
each record's message and string arguments to one bounded visible line
before any handler sees it, so text from a tool, document, or MCP server
cannot start a second log line that reads as a genuine record. The switch
is read per record, so configure_settings() at any time takes effect.
The filter does not touch exception tracebacks attached via exc_info.
"""

import logging

from fairlib.core.limits import switch
from fairlib.core.text_hygiene import log_safe

__all__ = ["get_logger"]


class _SafeLogFilter(logging.Filter):
    """Collapse a record's message and string args when safe_logs is on."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not switch("logging", "safe_logs"):
            return True
        if isinstance(record.msg, str):
            record.msg = log_safe(record.msg)
        args = record.args
        if isinstance(args, tuple):
            record.args = tuple(log_safe(a) if isinstance(a, str) else a for a in args)
        elif isinstance(args, dict):
            record.args = {
                k: (log_safe(v) if isinstance(v, str) else v) for k, v in args.items()
            }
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
