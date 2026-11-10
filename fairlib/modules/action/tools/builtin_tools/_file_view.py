# <NOT_REVIEWED>
# fairlib/modules/action/tools/builtin_tools/_file_view.py

"""
How the file tools number a file's lines and show its text in a result.

A line ends where str.splitlines ends one, the rule read_file numbers lines
by, so a line number a file tool prints is the start_line read_file reads
that line at. The edit, replace and write tools show the file as it now
reads: the whole file when it has 100 lines or fewer, otherwise 100 lines
around the lines a call changed, fewer when those would exceed the character
cap. The text shown is the file's own, line ends included, without line
numbers, so a following edit can copy from it. WrittenFile, which written
builds, is the result of a tool that writes a file's whole text: the replace
and write tools.
"""

from bisect import bisect_right
from typing import ClassVar, List, Optional, Tuple, Type, TypeVar

from fairlib.core.types import ToolOutput

HINT_MAX_CHARS = 8000
"""The most characters of the file's text a refusal or a result shows. A
longer block is named by its lines and how to read them, never cut mid-line."""

WINDOW_LINES = 100
"""The most lines of the file a result shows. A file this long or shorter is
shown whole; a longer one as this many lines around the changed lines."""


def span(first: int, last: int) -> str:
    """The name of the lines first to last, numbered from 1: line 4 or lines 4-6."""
    return f"line {first}" if first == last else f"lines {first}-{last}"


def reading(first: int, last: int) -> str:
    """How to read lines first to last: lines 4-6 (start_line 4, limit 3)."""
    return f"{span(first, last)} (start_line {first}, limit {last - first + 1})"


def marked(first: int, last: int, text: str) -> str:
    """text, the file's lines first to last, between marker lines that name them."""
    return "\n".join([f"--- {span(first, last)} ---", text, "--- end ---"])


def listed(items: List[str]) -> str:
    """items joined as prose: a, a and b, or a, b and c."""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def line_breaks(text: str) -> List[int]:
    """The offsets in text just past each line end, in order."""
    breaks = []
    at = 0
    for line in text.splitlines(keepends=True):
        at += len(line)
        if line.splitlines()[0] != line:
            breaks.append(at)
    return breaks


def line_at(breaks: List[int], offset: int) -> int:
    """The number, from 1, of the line that holds offset, given the text's line_breaks.

    An offset past a final line end is the number one past the last line.
    """
    return bisect_right(breaks, offset) + 1


def lines_of(text: str, start: int, end: int) -> Tuple[int, int]:
    """The first and last line, numbered from 1, that hold text[start:end]."""
    breaks = line_breaks(text)
    return line_at(breaks, start), line_at(breaks, max(start, end - 1))


def edited_lines(text: str, start: int, cut: int, placed: str) -> Tuple[int, int]:
    """The first and last line of the edited file, numbered from 1, that the edit changed.

    The edit put placed at start in place of text[start:cut]; the lines are
    the ones that hold placed. With nothing put in, they are the line that
    holds the cut, unless whole lines were removed: then the range is empty,
    last is first - 1, and first is the number the line after the cut now has.
    """
    updated = text[:start] + placed + text[cut:]
    breaks = line_breaks(updated)
    first = line_at(breaks, start)
    if placed:
        return first, line_at(breaks, start + len(placed) - 1)
    starts = line_breaks(text)
    at_line_start = start == 0 or start in starts
    if at_line_start and (cut == len(text) or cut in starts):
        return first, first - 1
    return first, first


def anchor(first: int, last: int, total: int) -> Tuple[int, int]:
    """The lines a result's window is built around: the changed lines, at most WINDOW_LINES of them.

    For removed whole lines it is the line after the cut, or the file's last
    line when the cut is at its end.
    """
    if first > last:
        line = min(first, total)
        return line, line
    return first, min(last, first + WINDOW_LINES - 1, total)


def _text(lines: List[str], first: int, last: int) -> str:
    """Lines first to last, numbered from 1, as the file holds them, without the last one's line end."""
    shown = lines[first - 1 : last]
    return "".join(shown[:-1]) + shown[-1].splitlines()[0]


def _size(lines: List[str], first: int, last: int) -> int:
    """How many characters lines first to last hold, line ends included."""
    return sum(len(line) for line in lines[first - 1 : last])


def _shrunk(lines: List[str], low: int, high: int) -> Tuple[int, int]:
    """The widest window around lines low to high whose text fits HINT_MAX_CHARS.

    The window starts at line low and takes the lines up to high while they
    fit; once it holds them all, it takes one line before and one after in
    turn, each side until its next line does not fit, up to WINDOW_LINES
    lines. Line low itself must fit.
    """
    first = last = low
    used = len(lines[low - 1])
    while last < high and used + len(lines[last]) <= HINT_MAX_CHARS:
        used += len(lines[last])
        last += 1
    if last < high:
        return first, last
    before = after = True
    while (before or after) and last - first + 1 < WINDOW_LINES:
        if before:
            before = first > 1 and used + len(lines[first - 2]) <= HINT_MAX_CHARS
            if before:
                first -= 1
                used += len(lines[first - 1])
        if after and last - first + 1 < WINDOW_LINES:
            after = last < len(lines) and used + len(lines[last]) <= HINT_MAX_CHARS
            if after:
                used += len(lines[last])
                last += 1
    return first, last


def window(updated: str, first: int, last: int) -> Tuple[int, int, int, Optional[str]]:
    """The file's line count, and the lines a result shows and their text.

    first and last are the changed lines. The window is the whole file when
    it has WINDOW_LINES lines or fewer. Otherwise it is WINDOW_LINES lines
    that hold the anchor, centred on it where the file allows. When the
    window's text, line ends included, is longer than HINT_MAX_CHARS, it
    shrinks around the anchor until it fits, and holds the anchor's first
    lines when the anchor alone does not fit. The text is None only when the
    anchor's first line alone is too long to show; the window is then that
    line. An empty file has no lines to show.
    """
    lines = updated.splitlines(keepends=True)
    total = len(lines)
    if not total:
        return 0, 1, 0, ""
    low, high = anchor(first, last, total)
    if total <= WINDOW_LINES:
        shown_first = 1
    else:
        before = (WINDOW_LINES - (high - low + 1)) // 2
        shown_first = max(1, min(low - before, total - WINDOW_LINES + 1))
    shown_last = min(shown_first + WINDOW_LINES - 1, total)
    if _size(lines, shown_first, shown_last) > HINT_MAX_CHARS:
        if len(lines[low - 1]) > HINT_MAX_CHARS:
            return total, low, low, None
        shown_first, shown_last = _shrunk(lines, low, high)
    return total, shown_first, shown_last, _text(lines, shown_first, shown_last)


def shown_file(
    head: str, total: int, first: int, last: int, excerpt: str, changed_last: int = 0
) -> str:
    """head, then lines first to last of the file as they now read, then how to read the rest.

    changed_last is the last changed line; changed lines after last are named
    first, then the rest of the file not shown.
    """
    block = marked(first, last, excerpt)
    if first == 1 and last == total:
        return f"{head} The whole file now reads:\n{block}"
    tail = []
    if changed_last > last:
        hidden = last + 1
        one = hidden == changed_last
        tail.append(
            f"The edited {span(hidden, changed_last)} {'is' if one else 'are'} not "
            f"shown: read {'it' if one else 'them'} (start_line {hidden}, "
            f"limit {changed_last - hidden + 1})."
        )
    rest = []
    if first > 1:
        rest.append(reading(1, first - 1))
    after = max(last, changed_last) + 1
    if after <= total:
        rest.append(reading(after, total))
    if rest:
        tail.append(f"The rest of the file is not shown: read {listed(rest)}.")
    verb = "reads" if first == last else "read"
    return (
        f"{head} The file has {total} lines; {span(first, last)} now {verb}:\n"
        f"{block}\n" + " ".join(tail)
    )


class WrittenFile(ToolOutput):
    """A file written whole: its new byte size and the file as it now reads.

    verb names the write at the start of the rendered result. total_lines is
    the file's line count. excerpt holds lines shown_first to shown_last as
    they now read, without line numbers, so a following edit can copy its
    old_string from them: the whole file when it has 100 lines or fewer,
    otherwise its first 100 lines, fewer when those are too long to show. It
    is None when the first line alone is too long to show.
    """

    verb: ClassVar[str]
    path: str
    bytes_written: int
    total_lines: int
    shown_first: int
    shown_last: int
    excerpt: Optional[str]

    def render(self) -> str:
        head = f"{self.verb} {self.path} ({self.bytes_written} bytes)."
        if not self.total_lines:
            return f"{head} The file is now empty."
        if self.excerpt is None:
            where = reading(self.shown_first, self.shown_last)
            return f"{head} The file's text is too long to show here: read {where}."
        return shown_file(
            head, self.total_lines, self.shown_first, self.shown_last, self.excerpt
        )


_Written = TypeVar("_Written", bound=WrittenFile)


def written(
    result: Type[_Written], path: str, bytes_written: int, text: str
) -> _Written:
    """The result, of the given WrittenFile type, of writing text as the whole file at path."""
    total, shown_first, shown_last, excerpt = window(text, 1, len(text.splitlines()))
    return result(
        path=path,
        bytes_written=bytes_written,
        total_lines=total,
        shown_first=shown_first,
        shown_last=shown_last,
        excerpt=excerpt,
    )
