# <NOT_REVIEWED>
# tests/review_marker.py
"""What a byte pin compares: a pinned file with its review marker line taken off.

The maintainer's every-file review keeps a marker on line 1 of each tracked text
file, which a pin of that file's bytes would otherwise read as a change. This
goes when the markers go; tests/test_review_marker.py fails to say so.
"""

import re

_TOKEN = "(?:NOT_REVIEWED|REVIEWED_APPROVED|NEEDS_WORK|DELETE)"
_MARKER_LINE = re.compile(f"(?:# <{_TOKEN}>|<!-- <{_TOKEN}> -->)\n")


def without_review_marker(text: str) -> str:
    """Text without its line 1 when that line is exactly one marker, else unchanged."""
    marker = _MARKER_LINE.match(text)
    return text[marker.end() :] if marker else text
