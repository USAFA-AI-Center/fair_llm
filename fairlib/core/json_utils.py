"""JSON parsing with recovery from the invalid backslash escapes LLM output often contains.

LaTeX such as \\(x\\) or \\log_2 is not a valid JSON escape, so json.loads
rejects it. The sanitizer doubles those backslashes before a retry so the
structure is recovered without losing content.
"""

import json
import re
from typing import Any

from fairlib.core.errors import PlannerParseError
from fairlib.core.log import get_logger

logger = get_logger(__name__)

# The escape sequences JSON allows after a backslash.
_VALID_JSON_ESCAPES = re.compile(
    r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})'
)


def sanitize_json_string(text: str) -> str:
    """Double every backslash that does not start a valid JSON escape.

    LaTeX such as \\(x\\) becomes \\\\(x\\\\); valid escapes like \\n and
    \\" are left untouched.
    """
    if '\\' not in text:
        return text

    result = []
    i = 0
    while i < len(text):
        if text[i] == '\\':
            remaining = text[i:]
            match = _VALID_JSON_ESCAPES.match(remaining)
            if match:
                result.append(match.group())
                i += match.end()
            else:
                result.append('\\\\')
                i += 1
        else:
            result.append(text[i])
            i += 1

    return ''.join(result)


def safe_json_loads(text: str) -> Any:
    """Parse JSON, retrying once on sanitized text when the first pass fails.

    Args:
        text: JSON string to parse.

    Returns:
        The parsed JSON value.

    Raises:
        json.JSONDecodeError: If the text cannot be parsed even after sanitization.
        PlannerParseError: If the text is nested too deeply to parse; the typed
            error routes model output through the planner retry path instead
            of a bare RecursionError.
    """
    # One RecursionError handler covers both parse attempts.
    try:
        try:
            return json.loads(text)
        except json.JSONDecodeError as original_error:
            if '\\' in text:
                sanitized = sanitize_json_string(text)
                try:
                    result = json.loads(sanitized)
                    logger.debug(
                        "Recovered JSON after sanitizing invalid backslash escapes"
                    )
                    return result
                except json.JSONDecodeError:
                    pass
            raise original_error
    except RecursionError as exc:
        raise PlannerParseError(
            "JSON nesting too deep to parse safely.",
            raw_output=text,
        ) from exc
