# <NOT_REVIEWED>
# fairlib/modules/action/tools/builtin_tools/edit_file.py

"""
The edit tool: replace one substring in an existing text file.

old_string must occur exactly once; zero or several matches are refused, so
an edit either lands on the intended spot or does not happen. An exact match
puts new_string in its place as written. So a one-line old_string that
starts after whitespace that begins its line is refused when new_string
would leave that line's indentation as written: its first line starts with
other whitespace than old_string does, or, when it holds a line break, a
later line of it does not start with the indentation that begins the line.
The refusal names the indentation and the lines, and shows the line last.
When old_string does not occur as written but occurs at exactly one place
once the same indentation is added to each of its lines, the edit applies
there, with new_string indented the same way, and the result says so, unless
new_string holds the line that opens the block the place sits in more times
than old_string does: indented the same way, the edit would put a second
copy of that line inside its own block, so it is refused, naming the line.
An edit whose old_string equals its new_string is refused, since it would
change nothing, and a binary file is refused. When old_string is not found,
a line of it that reads as the file's lines once two backslashes are read as
one and a backslash and an n as a line break is named in the hint, with the
same text in new_string, and an old_string that is the file's end but for a
final line break the file lacks is named as that; nothing is applied. A
refusal names the lines it is about and shows the file's own text there
whole, so the model can copy it.
An applied edit's observation names the edited lines and shows the file as
it now reads: whole when it has 100 lines or fewer, otherwise the 100 lines
around the edit, fewer when those are too long to show, with the lines not
shown named and how to read them. Lines are numbered as read_file numbers
them. A file whose line ends are all CRLF is edited as if they were LF, in
old_string and new_string too, and written back with CRLF; any other file is
read with each CR or CRLF line end as LF and written so.
"""

import asyncio
import difflib
from collections import Counter
from itertools import groupby
from pathlib import Path
from typing import Annotated, Dict, List, NamedTuple, Optional, Tuple

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.types import ToolCallContext, ToolOutput
from fairlib.modules.action.tools._rooted import (
    RootedWriteTool,
    checked_relative_path,
    is_binary_file,
    os_failure_text,
)
from fairlib.modules.action.tools.builtin_tools._file_view import (
    HINT_MAX_CHARS,
    anchor,
    edited_lines,
    line_at,
    line_breaks,
    lines_of,
    listed,
    marked,
    reading,
    shown_file,
    span,
    window,
)

_SHOWN_PLACES = 5
"""The most places of an old_string that occurs several times a refusal shows."""

_COMPARE_CHARS = 400
"""The most characters of a line the closeness search compares, so its cost
stays bounded on a file of very long lines."""

_COMPARE_LINES = 20
"""The most lines of old_string the closeness search compares with the file,
so its cost stays bounded on a long old_string."""

_CLOSE_RATIO = 0.6
"""How alike, by difflib's ratio, a line of the file must be to a line of
old_string to be shown as the closest text."""


def _numbered(numbers: List[int]) -> str:
    """Ascending line numbers as prose, consecutive ones as one range: lines 1 and 3-5."""
    runs: List[List[int]] = []
    for number in numbers:
        if runs and number == runs[-1][1] + 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    names = [str(a) if a == b else f"{a}-{b}" for a, b in runs]
    noun = "line" if len(numbers) == 1 else "lines"
    return f"{noun} {listed(names)}"


def _as_lf(raw: str) -> Tuple[str, bool]:
    """raw with each CRLF or lone CR read as LF, and whether raw has line ends and all are CRLF."""
    crlf = raw.count("\r\n")
    all_crlf = bool(crlf) and crlf == raw.count("\r") == raw.count("\n")
    return raw.replace("\r\n", "\n").replace("\r", "\n"), all_crlf


def _occurrences(text: str, old_string: str) -> List[int]:
    """The offsets where old_string starts in text, without overlaps, as str.count counts them."""
    starts = []
    at = text.find(old_string)
    while at >= 0:
        starts.append(at)
        at = text.find(old_string, at + len(old_string))
    return starts


class _Shifted(NamedTuple):
    """One place where old_string occurs with an indentation added to its lines.

    start and end bound the text the edit replaces. shift is the indentation
    added; mid_line is true when old_string's first line starts mid-line, so
    the indentation applies to its other lines only. first_line and
    last_line are the lines matched, numbered from 1.
    """

    start: int
    end: int
    shift: str
    mid_line: bool
    first_line: int
    last_line: int


def _one_kind(shift: str) -> bool:
    """True when shift is a non-empty run of spaces only or of tabs only."""
    return bool(shift) and len(set(shift)) == 1 and shift[0] in " \t"


def _other_kind(shift: str) -> str:
    """The whitespace character shift is not made of: a tab for spaces, a space for tabs."""
    return "\t" if shift[0] == " " else " "


def _shifted_line_matches(line: str, piece: str, shift: str) -> bool:
    """True when the file's line is piece with shift added; a blank piece matches a blank line.

    A piece that starts with the other kind of whitespace than shift never
    matches, so a shift never mixes tabs and spaces.
    """
    if not piece.strip():
        return not line.strip()
    return not piece.startswith(_other_kind(shift)) and line == shift + piece


def _shifted_places(text: str, old_string: str) -> List[_Shifted]:
    """Every place where old_string occurs with one indentation added to its non-blank lines.

    The indentation is a run of spaces or of tabs. old_string's first line
    matches the end of its line of the file: when only whitespace precedes it
    there, that whitespace is the indentation; otherwise the first line starts
    mid-line, and the indentation is the one its next non-blank line shows.
    Each other line equals its line of the file whole, and a blank line
    matches a blank line. old_string needs two lines or more, with a
    non-blank first line.
    """
    lines = text.split("\n")
    pieces = old_string.split("\n")
    ends_line = len(pieces) > 1 and pieces[-1] == ""
    if ends_line:
        pieces.pop()
    if len(pieces) < 2 or not pieces[0].strip():
        return []
    offsets = [0]
    for line in lines[:-1]:
        offsets.append(offsets[-1] + len(line) + 1)
    breaks = line_breaks(text)
    places = []
    for i in range(len(lines) - len(pieces) + 1):
        last = i + len(pieces) - 1
        if ends_line and last == len(lines) - 1:
            continue  # old_string ends with a newline the file's last line lacks
        if not lines[i].endswith(pieces[0]):
            continue
        before = lines[i][: len(lines[i]) - len(pieces[0])]
        mid_line = bool(before.strip())
        shift = _next_shift(lines, i, pieces) if mid_line else before
        if not _one_kind(shift):
            continue
        if not mid_line and pieces[0].startswith(_other_kind(shift)):
            continue
        if not all(
            _shifted_line_matches(lines[i + j], pieces[j], shift)
            for j in range(1, len(pieces))
        ):
            continue
        start = offsets[i] + (len(before) if mid_line else 0)
        places.append(
            _Shifted(
                start=start,
                end=offsets[last] + len(lines[last]) + (1 if ends_line else 0),
                shift=shift,
                mid_line=mid_line,
                first_line=line_at(breaks, start),
                last_line=line_at(breaks, offsets[last] + max(len(lines[last]) - 1, 0)),
            )
        )
    return places


def _next_shift(lines: List[str], i: int, pieces: List[str]) -> str:
    """The indentation the first non-blank piece after the first shows at line i, or empty."""
    for j in range(1, len(pieces)):
        if pieces[j].strip():
            line = lines[i + j]
            if not line.endswith(pieces[j]):
                return ""
            return line[: len(line) - len(pieces[j])]
    return ""


def _shifted_new_string(new_string: str, place: _Shifted) -> str:
    """new_string with the place's indentation added to its non-blank lines.

    Its first line takes none when old_string's first line started mid-line,
    and its blank lines stay as they are.
    """
    pieces = new_string.split("\n")
    return "\n".join(
        piece
        if (n == 0 and place.mid_line) or not piece.strip()
        else place.shift + piece
        for n, piece in enumerate(pieces)
    )


def _mixes_kinds(new_string: str, place: _Shifted) -> bool:
    """True when a line of new_string that takes the place's indentation starts with the other kind."""
    other = _other_kind(place.shift)
    return any(
        piece.startswith(other)
        for n, piece in enumerate(new_string.split("\n"))
        if piece.strip() and not (n == 0 and place.mid_line)
    )


def _added(place: _Shifted) -> str:
    """How a shifted place's indentation was added: with 4 more spaces on each line."""
    count = len(place.shift)
    unit = "space" if place.shift[0] == " " else "tab"
    noun = unit if count == 1 else unit + "s"
    lines = "each line after the first" if place.mid_line else "each line"
    return f"with {count} more {noun} on {lines}"


def _shift_note(place: _Shifted) -> str:
    """The sentence an applied edit gives when old_string matched with an indentation added."""
    return (
        f"old_string matched {span(place.first_line, place.last_line)} "
        f"{_added(place)}; new_string was indented the same way."
    )


def _leading(line: str) -> str:
    """The spaces and tabs line starts with."""
    return line[: len(line) - len(line.lstrip(" \t"))]


def _named_indentation(indentation: str) -> str:
    """An indentation named by its runs in order: 4 spaces, 2 tabs, 1 tab and 4 spaces, or no indentation."""
    names = []
    for char, run in groupby(indentation):
        count = len(list(run))
        unit = {" ": "space", "\t": "tab"}.get(char, f"U+{ord(char):04X} character")
        names.append(f"{count} {unit}" + ("" if count == 1 else "s"))
    return listed(names) if names else "no indentation"


def _shown_line(number: int, text: str) -> str:
    """Line number's text between marker lines, or how to read it when it is too long to show."""
    if len(text) <= HINT_MAX_CHARS:
        return marked(number, number, text)
    return f"(too long to show here: read {reading(number, number)})"


class _Misplaced(NamedTuple):
    """How new_string, placed as written for an exact one-line old_string, leaves its line's indentation.

    before is the whitespace before old_string on its line, and indentation
    the whitespace the line begins with: before and the whitespace
    old_string starts with. outside lists new_string's later lines,
    numbered from 1, that are not blank and do not start with indentation.
    first is the whitespace new_string's first line starts with when it
    differs from the whitespace old_string starts with, otherwise None.
    """

    before: str
    indentation: str
    outside: List[int]
    first: Optional[str]


def _misplaced(
    text: str, start: int, old_string: str, new_string: str
) -> Optional[_Misplaced]:
    """How new_string leaves the indentation of the line an exact one-line old_string at start is on, or None.

    The rule holds for an old_string with no line break but at most one at
    its end, which only whitespace, and some, precedes on its line. Placed
    as written, new_string's first line begins with that whitespace
    followed by its own, and each later line begins as written. So
    new_string leaves the line's indentation when its first line starts
    with other whitespace than old_string does, or, when it holds a line
    break, when a later line does not start with that indentation. A blank
    line, first or later, places no text, so it is not checked. None when
    the rule does not hold or new_string keeps the indentation.
    """
    if "\n" in old_string.removesuffix("\n"):
        return None
    before = text[text.rfind("\n", 0, start) + 1 : start]
    if not before or before.strip():
        return None
    own = _leading(old_string)
    indentation = before + own
    pieces = new_string.split("\n")
    outside = [
        n
        for n, piece in enumerate(pieces[1:], 2)
        if piece.strip() and not piece.startswith(indentation)
    ]
    first = _leading(pieces[0]) if pieces[0].strip() else own
    if not outside and first == own:
        return None
    return _Misplaced(before, indentation, outside, None if first == own else first)


def _after_indentation(
    line: int, line_text: str, misplaced: _Misplaced, path: str
) -> str:
    """The refusal of a one-line old_string on line whose new_string leaves its indentation, line_text shown."""
    before, indentation, outside, first = misplaced
    named = _named_indentation(indentation)
    if before == indentation:
        head = (
            f"old_string starts after the indentation that begins line {line} "
            f"of '{path}': {named}."
        )
    else:
        head = (
            f"old_string starts after {_named_indentation(before)} of the "
            f"indentation that begins line {line} of '{path}', which is {named}."
        )
    sentences = [head]
    if outside:
        verb, them = ("does", "it") if len(outside) == 1 else ("do", "they")
        sentences.append(
            f"new_string's {_numbered(outside)} {verb} not start with that "
            f"indentation, so as written {them} would sit outside line {line}'s "
            "indentation."
        )
    if first is not None:
        own = indentation[len(before) :]
        sentences.append(
            f"new_string's line 1 starts with {_named_indentation(first)} where "
            f"old_string starts with {_named_indentation(own)}, so as written it "
            f"would begin with {_named_indentation(before + first)} where line "
            f"{line} begins with {named}."
        )
    sentences.append(
        f"An old_string that starts at the beginning of line {line}, with its "
        "indentation, places new_string's lines exactly as written."
    )
    sentences.append(f"Line {line} reads:\n{_shown_line(line, line_text)}")
    return " ".join(sentences)


def _enclosing_line(text: str, place: _Shifted) -> Optional[Tuple[int, str]]:
    """The number and text of the line that opens the block a shifted place sits in, or None.

    It is the nearest non-blank line before the line the match starts on
    whose indentation is shorter than the place's shift. A match on the
    file's first line, or one with no such line before it, has none. A
    comment line between the block's opening line and the match, indented
    less than the shift, is the enclosing line itself.
    """
    lines = text.split("\n")
    offset = text.rfind("\n", 0, place.start) + 1
    for index in range(text.count("\n", 0, offset) - 1, -1, -1):
        line = lines[index]
        offset -= len(line) + 1
        if line.strip() and len(_leading(line)) < len(place.shift):
            return line_at(line_breaks(text), offset), line
    return None


def _holds(text: str, line: str) -> int:
    """How many lines of text equal line, both without their leading whitespace."""
    wanted = line.lstrip()
    return sum(1 for piece in text.split("\n") if piece.lstrip() == wanted)


def _nested(
    place: _Shifted, number: int, line: str, held: Tuple[int, int], path: str
) -> str:
    """The refusal of a shifted edit whose new_string holds its enclosing line more often than old_string.

    held is how many times new_string and old_string hold the line. The
    rule has known limits. A comment line between the opening line and the
    match is the enclosing line, so a new_string that re-types the opening
    line above it applies. A new_string that adds a nested block opening on
    the same line as its enclosing block, a try inside a try, is refused as
    well; the same new_string written with the file's own indentation, from
    the start of its lines, applies exactly. A new_string whose first line
    is relative and whose later lines are absolute, re-typing no enclosing
    line, is shifted as a whole and applies.
    """
    shown = _shown_line(number, line)
    new_count, old_count = held
    counts = ""
    if old_count:
        times = "time" if old_count == 1 else "times"
        counts = f" {new_count} times and old_string {old_count} {times}"
    return (
        f"old_string matches {span(place.first_line, place.last_line)} of "
        f"'{path}' {_added(place)}, inside the block that line {number} opens:\n"
        f"{shown}\nnew_string holds that line{counts}, so the edit, which indents "
        "new_string the same way, would put a second copy of it inside that "
        "block. An old_string "
        f"that starts at line {number} replaces that line too."
    )


def _squeezed(line: str) -> str:
    """line with its leading and trailing whitespace dropped and each inner run one space."""
    return " ".join(line.split())


def _whitespace_matches(lines: List[str], wanted: List[str]) -> List[int]:
    """The indexes of the lines where wanted starts when whitespace is ignored.

    lines and wanted are squeezed. A single wanted line matches inside a
    line; several match when the first ends a line, the last starts the
    line after the middle ones, and each middle one equals its line.
    """
    count = len(wanted)
    if count == 1:
        return [i for i, line in enumerate(lines) if wanted[0] in line]
    starts = []
    for i in range(len(lines) - count + 1):
        if (
            lines[i].endswith(wanted[0])
            and lines[i + 1 : i + count - 1] == wanted[1:-1]
            and lines[i + count - 1].startswith(wanted[-1])
        ):
            starts.append(i)
    return starts


def _differs_exactly(lines: List[str], start: int, pieces: List[str]) -> List[int]:
    """The indexes of the pieces that differ from the file's lines from start, as written.

    The comparison follows substring matching: the first piece may end its
    line, the last may start its line, and a single piece may sit anywhere
    in its line; every other piece must equal its line.
    """
    last = len(pieces) - 1
    differ = []
    for j, piece in enumerate(pieces):
        line = lines[start + j]
        if last == 0:
            same = piece in line
        elif j == 0:
            same = line.endswith(piece)
        elif j == last:
            same = line.startswith(piece)
        else:
            same = line == piece
        if not same:
            differ.append(j)
    return differ


def _best_block(lines: List[str], wanted: List[str]) -> Optional[int]:
    """Where wanted lines up with the most lines of the file, or None when no line equals one.

    lines and wanted are squeezed, and blank lines do not count. The result
    is the index in lines of wanted's first line, which may fall before the
    file's first line when old_string has lines the file lacks; the first of
    equally good places wins.
    """
    positions: Dict[str, List[int]] = {}
    for p, line in enumerate(lines):
        if line:
            positions.setdefault(line, []).append(p)
    votes: Counter = Counter()
    for j, line in enumerate(wanted):
        for p in positions.get(line, ()) if line else ():
            votes[p - j] += 1
    if not votes:
        return None
    best = max(votes.values())
    return min(start for start, count in votes.items() if count == best)


def _closest_line(lines: List[str], anchor: str) -> Tuple[int, float]:
    """The index of the first line most like anchor and its ratio, or -1 when none is close.

    Both are compared squeezed and cut to _COMPARE_CHARS; a line counts as
    close at difflib's ratio _CLOSE_RATIO or more.
    """
    matcher = difflib.SequenceMatcher(None, autojunk=False)
    matcher.set_seq2(anchor[:_COMPARE_CHARS])
    best, best_ratio = -1, _CLOSE_RATIO
    for i, line in enumerate(lines):
        matcher.set_seq1(line[:_COMPARE_CHARS])
        if matcher.real_quick_ratio() < best_ratio:
            continue
        if matcher.quick_ratio() < best_ratio:
            continue
        ratio = matcher.ratio()
        if ratio > best_ratio or (best < 0 and ratio >= best_ratio):
            best, best_ratio = i, ratio
    return best, best_ratio


def _closest_block(lines: List[str], wanted: List[str]) -> Optional[int]:
    """Where wanted's first line falls when its line most like a line of the file sits there.

    Only the first _COMPARE_LINES non-blank lines of wanted are compared;
    None when no line of the file is close to any of them.
    """
    found, found_ratio = None, 0.0
    compared = [(j, line) for j, line in enumerate(wanted) if line][:_COMPARE_LINES]
    for j, line in compared:
        index, ratio = _closest_line(lines, line)
        if index >= 0 and ratio > found_ratio:
            found, found_ratio = index - j, ratio
    return found


def _file_text(lines: List[str], first: int, last: int) -> str:
    """The file's lines from index first up to last for the model to copy old_string from.

    The lines are shown whole between marker lines, so the text itself is
    unmistakable. When they hold more than HINT_MAX_CHARS characters they
    are named with how to read them instead, never shown in part.
    """
    shown = lines[first:last]
    if sum(len(line) + 1 for line in shown) > HINT_MAX_CHARS:
        them = "it" if last - first == 1 else "them"
        return (
            f"The file's text there is too long to show here: read "
            f"{reading(first + 1, last)} and copy old_string from {them}."
        )
    block = marked(first + 1, last, "\n".join(shown))
    return f"The file's text there reads exactly:\n{block}\nCopy old_string from that text."


def _lacks_last_line_end(text: str, old_string: str) -> bool:
    """Whether old_string is the end of text but for a final line break that text lacks."""
    return (
        old_string.endswith("\n")
        and not text.endswith("\n")
        and text.endswith(old_string[:-1])
    )


def _not_found_hint(text: str, old_string: str) -> str:
    """Where in text an old_string that does not occur in it was likely meant.

    When old_string is the end of the file but for a final line break the
    file lacks, the hint says so and names the last line. When old_string
    matches with whitespace ignored (indentation, spacing, line ends), the
    hint names those lines and which of old_string's lines differ there.
    Otherwise it names the block of the file that lines up with
    the most of old_string's lines, with whitespace ignored, and which of
    old_string's lines differ from it; with no line in common, the block
    around the line most like one of old_string's, by difflib's ratio, or
    that none is close. The file's text there is shown whole. Nothing is
    applied, and the hint is deterministic.
    """
    lines = text.splitlines()
    pieces = old_string.splitlines()
    lead = 0
    while lead < len(pieces) and not pieces[lead].strip():
        lead += 1
    pieces = pieces[lead:]
    trail = 0
    while pieces and not pieces[-1].strip():
        pieces.pop()
        trail += 1
    retry = "Read the file again and copy old_string from its current text."
    if not pieces:
        return f"old_string holds only whitespace. {retry}"
    if _lacks_last_line_end(text, old_string):
        return (
            f"old_string ends with a line break, and line {len(lines)} is the "
            "file's last line, which has none. "
            f"{_file_text(lines, len(lines) - trail - len(pieces), len(lines))}"
        )
    wanted = [_squeezed(piece) for piece in pieces]
    squeezed = [_squeezed(line) for line in lines]

    matches = _whitespace_matches(squeezed, wanted)
    if matches:
        start = matches[0]
        differ = [lead + j + 1 for j in _differs_exactly(lines, start, pieces)]
        where = f" at its {_numbered(differ)}" if differ else ""
        places = (
            f" It matches {len(matches)} places that way; the first is shown."
            if len(matches) > 1
            else ""
        )
        return (
            f"It matches {span(start + 1, start + len(pieces))} when whitespace "
            f"is ignored, so its indentation or spacing differs from the "
            f"file's{where}.{places} {_file_text(lines, start, start + len(pieces))}"
        )

    start = _best_block(squeezed, wanted)
    if start is None:
        start = _closest_block(squeezed, wanted)
        if start is None:
            return f"No line of the file resembles a line of old_string. {retry}"
        relation = "none of old_string's lines matches it, even with whitespace ignored"
    else:
        differ = [
            lead + j + 1
            for j, line in enumerate(wanted)
            if line
            and not (0 <= start + j < len(lines) and squeezed[start + j] == line)
        ]
        others = sum(1 for line in wanted if line) - len(differ)
        verb = "differs" if len(differ) == 1 else "differ"
        rest = "line matches" if others == 1 else "lines match"
        relation = (
            f"old_string's {_numbered(differ)} {verb} from it, and its other "
            f"{rest} it when whitespace is ignored"
        )
    first, last = max(start, 0), min(start + len(wanted), len(lines))
    return (
        f"The closest text in the file is at {span(first + 1, last)}; {relation}. "
        f"{_file_text(lines, first, last)}"
    )


def _times(count: int) -> str:
    """How many times, after a comma, when more than once: ", 9 times"."""
    return f", {count} times" if count > 1 else ""


def _read_once(line: str) -> Tuple[List[str], List[int], int]:
    """line read once more, two backslashes as one and a backslash and an n as a line break.

    The line is read left to right, so three backslashes and an n read as
    one backslash and an n. The result is the pieces the line breaks make,
    how many backslash pairs each piece held, and how many line breaks were
    read.
    """
    pieces: List[str] = []
    pairs = [0]
    chars: List[str] = []
    breaks = at = 0
    while at < len(line):
        two = line[at : at + 2]
        if two == "\\\\":
            chars.append("\\")
            pairs[-1] += 1
            at += 2
        elif two == "\\n":
            pieces.append("".join(chars))
            chars = []
            pairs.append(0)
            breaks += 1
            at += 2
        else:
            chars.append(line[at])
            at += 1
    pieces.append("".join(chars))
    return pieces, pairs, breaks


def _consecutive(squeezed: List[str], wanted: List[str]) -> Optional[int]:
    """The index of the first of the file's lines from which wanted equals consecutive lines."""
    count = len(wanted)
    for i in range(len(squeezed) - count + 1):
        if squeezed[i : i + count] == wanted:
            return i
    return None


def _escape_hint(text: str, old_string: str, new_string: str) -> List[str]:
    """Sentences naming old_string's lines that read as the file's lines once read once more.

    Each line of old_string that does not occur in text is read once more
    by _read_once. When the pieces it makes, blank ones at either end
    dropped, equal consecutive lines of the file with whitespace ignored,
    and the line as written equals none, a sentence names the escapes and
    the file's lines, and says so when the indentation or spacing differs
    too. new_string is named when it holds the same escapes: its lines with
    two backslashes, and for a backslash and an n only when it holds no line
    break, so a new_string that writes a backslash and an n in a string
    literal among real lines is never named. Only these two escapes are
    read; a quote written for the file's other quote gets no sentence.
    """
    lines = text.splitlines()
    squeezed = [_squeezed(line) for line in lines]
    known = set(squeezed)
    sentences: List[str] = []
    any_pairs = any_breaks = False
    for number, raw in enumerate(old_string.splitlines(), 1):
        pieces, pairs, breaks = _read_once(raw)
        if (not breaks and not any(pairs)) or raw in text:
            continue
        low, high = 0, len(pieces)
        while low < high and not pieces[low].strip():
            low += 1
        while high > low and not pieces[high - 1].strip():
            high -= 1
        if low == high or _squeezed(raw) in known:
            continue
        at = _consecutive(squeezed, [_squeezed(piece) for piece in pieces[low:high]])
        if at is None:
            continue
        facts = []
        if breaks:
            facts.append(
                f"a backslash and an n where the file has a line break{_times(breaks)}"
            )
        paired = [at + i - low + 1 for i in range(low, high) if pairs[i]]
        if paired:
            hold = "holds" if len(paired) == 1 else "hold"
            facts.append(
                f"two backslashes where the file's {_numbered(paired)} {hold} "
                f"one{_times(sum(pairs))}"
            )
        sentence = f"old_string's line {number} holds " + (
            ", and " if breaks > 1 else " and "
        ).join(facts)
        if breaks:
            sentence += (
                f"; read with line breaks there, it is the file's "
                f"{span(at + 1, at + high - low)}"
            )
        sentences.append(sentence + ".")
        if lines[at : at + high - low] != pieces[low:high]:
            sentences.append(
                "Its indentation or spacing differs from the file's there too."
            )
        any_pairs = any_pairs or bool(paired)
        any_breaks = any_breaks or bool(breaks)
    if any_breaks and "\n" not in new_string:
        breaks = _read_once(new_string)[2]
        if breaks:
            times = f", {breaks} times," if breaks > 1 else ""
            sentences.append(
                f"new_string holds a backslash and an n{times} and no line break."
            )
    if any_pairs:
        paired = [
            n
            for n, piece in enumerate(new_string.splitlines(), 1)
            if any(_read_once(piece)[1])
        ]
        if paired:
            sentences.append(
                f"new_string holds two backslashes at its {_numbered(paired)}."
            )
    return sentences


def _ambiguous(text: str, starts: List[int], path: str) -> str:
    """The refusal of an old_string found at several starts: where each is, with the line before it."""
    lines = text.splitlines()
    breaks = line_breaks(text)
    numbers = [line_at(breaks, at) for at in starts]
    shown = numbers[:_SHOWN_PLACES]
    names = [str(n) for n in shown]
    if len(numbers) > len(shown):
        names.append(f"{len(numbers) - len(shown)} more")
    blocks: List[str] = []
    for number in shown:
        first = max(number - 1, 1)
        blocks += [f"--- {span(first, number)} ---", *lines[first - 1 : number]]
    if len(shown) == len(numbers):
        intro = "Each place is shown with the line before it:"
    else:
        intro = (
            f"The first {len(shown)} places are shown, each with the line before it:"
        )
    shown_text = f"{intro}\n" + "\n".join([*blocks, "--- end ---"])
    if len(shown_text) > HINT_MAX_CHARS:
        shown_text = "Those lines are too long to show here."
    return (
        f"old_string appears {len(numbers)} times in '{path}', starting at lines "
        f"{listed(names)}; it must be unique. {shown_text}\n"
        "Add the lines before or after it to old_string so that it matches one "
        "place only."
    )


def _unchanged(spans: List[Tuple[int, int]], path: str) -> str:
    """The refusal of an edit whose old_string equals its new_string, naming the lines that already read so."""
    shown = spans[:_SHOWN_PLACES]
    names = [str(a) if a == b else f"{a}-{b}" for a, b in shown]
    if len(spans) > len(shown):
        names.append(f"{len(spans) - len(shown)} more places")
    one_line = len(spans) == 1 and spans[0][0] == spans[0][1]
    noun, verb = ("line", "reads") if one_line else ("lines", "read")
    return (
        "old_string and new_string are the same, so this edit would change "
        f"nothing; {noun} {listed(names)} of '{path}' already {verb} so."
    )


class EditFileInput(BaseModel):
    """A path within the root and the exact substring swap to apply."""

    path: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        description="File path relative to the tool's root directory."
    )
    old_string: str = Field(
        description=(
            "The exact text to replace, copied from the file with its "
            "indentation; must occur exactly once."
        )
    )
    new_string: str = Field(description="The text to put in its place.")


def _where_edited(first: int, last: int, total: int) -> str:
    """The sentence that names the edited lines, or where whole lines were removed."""
    if first <= last:
        return f"The edit is at {span(first, last)}."
    if first == 1:
        return "The edit removed whole lines at the start of the file."
    if first > total:
        return "The edit removed whole lines at the end of the file."
    return f"The edit removed whole lines between line {first - 1} and line {first}."


class EditResult(ToolOutput):
    """An applied edit: the file, its new byte size, the edited lines and the file as it now reads.

    edited_first and edited_last are the lines, numbered from 1, that hold
    new_string; for a deletion, the line that holds the cut, or an empty range
    (edited_last is edited_first - 1) when whole lines were removed, with
    edited_first the number of the line after the cut. total_lines is the
    edited file's line count. excerpt holds lines shown_first to shown_last
    as they now read, without line numbers, so a following edit can copy its
    old_string from them: the whole file when it has 100 lines or fewer,
    otherwise 100 lines around the edit, fewer when those are too long to
    show. It is None when the first edited line alone is too long to show.
    note says how old_string was matched when it did not occur
    as written: the lines it matched and the indentation added to it and to
    new_string. It is empty for an exact match.
    """

    path: str
    bytes_written: int
    edited_first: int
    edited_last: int
    total_lines: int
    shown_first: int
    shown_last: int
    excerpt: Optional[str]
    note: str = ""

    def render(self) -> str:
        head = f"Edited {self.path} ({self.bytes_written} bytes)."
        if self.note:
            head += f" {self.note}"
        total = self.total_lines
        if not total:
            return f"{head} The file is now empty."
        first, last = self.edited_first, self.edited_last
        head += f" {_where_edited(first, last, total)}"
        if self.excerpt is None:
            where = reading(*anchor(first, last, total))
            return (
                f"{head} The file's text there is too long to show here: read {where}."
            )
        return shown_file(
            head, total, self.shown_first, self.shown_last, self.excerpt, last
        )


class EditFileTool(RootedWriteTool):
    """Replace one unique substring in an existing text file within the root."""

    name = "edit_file"
    description = (
        "Edit an existing text file within the allowed directory by replacing an "
        "exact substring. Fails if the target text is missing from the file or "
        "appears more than once. Binary files are not edited."
    )
    input_schema = EditFileInput
    output_schema = EditResult

    async def acall(
        self, tool_input: EditFileInput, context: ToolCallContext
    ) -> ToolOutput:
        target = self._resolve(tool_input.path)
        if not target.exists() or not target.is_file():
            raise self._missing("File", tool_input.path)
        if not tool_input.old_string:
            raise ToolInvocationError(
                "old_string must not be empty.", tool_name=self.name
            )
        # Read and write block; a thread keeps the event loop free meanwhile.
        return await asyncio.to_thread(self._edit_file, target, tool_input)

    def _edit_file(self, target: Path, tool_input: EditFileInput) -> EditResult:
        if is_binary_file(target):
            raise ToolInvocationError(
                f"File '{tool_input.path}' appears to be binary; refusing to edit.",
                tool_name=self.name,
            )
        try:
            raw = target.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            reason = os_failure_text(exc)
            raise ToolInvocationError(
                f"Could not read '{tool_input.path}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc

        text, crlf = _as_lf(raw)
        old, new = tool_input.old_string, tool_input.new_string
        if crlf:
            old, new = old.replace("\r\n", "\n"), new.replace("\r\n", "\n")
        starts = _occurrences(text, old)
        note = ""
        if starts:
            if old == new:
                spans = [lines_of(text, at, at + len(old)) for at in starts]
                raise self._refused(_unchanged(spans, tool_input.path))
            if len(starts) > 1:
                raise self._refused(_ambiguous(text, starts, tool_input.path))
            start, cut, placed = starts[0], starts[0] + len(old), new
            misplaced = _misplaced(text, start, old, new)
            if misplaced is not None:
                line = line_at(line_breaks(text), start)
                line_text = text.splitlines()[line - 1]
                raise self._refused(
                    _after_indentation(line, line_text, misplaced, tool_input.path)
                )
        else:
            places = [
                place
                for place in _shifted_places(text, old)
                if not _mixes_kinds(new, place)
            ]
            if len(places) != 1:
                hint = " ".join(
                    [*_escape_hint(text, old, new), _not_found_hint(text, old)]
                )
                raise self._refused(
                    f"old_string was not found in '{tool_input.path}'. {hint}"
                )
            place = places[0]
            if old == new:
                spans = [(place.first_line, place.last_line)]
                raise self._refused(_unchanged(spans, tool_input.path))
            enclosing = _enclosing_line(text, place)
            if enclosing is not None:
                number, line = enclosing
                held = (_holds(new, line), _holds(old, line))
                if held[0] > held[1]:
                    raise self._refused(
                        _nested(place, number, line, held, tool_input.path)
                    )
            start, cut = place.start, place.end
            placed = _shifted_new_string(new, place)
            note = _shift_note(place)

        updated = text[:start] + placed + text[cut:]
        data = (updated.replace("\n", "\r\n") if crlf else updated).encode("utf-8")
        self._check_size(data, tool_input.path)
        try:
            target.write_bytes(data)
        except OSError as exc:
            reason = os_failure_text(exc)
            raise ToolInvocationError(
                f"Could not write '{tool_input.path}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc
        edited_first, edited_last = edited_lines(text, start, cut, placed)
        total, shown_first, shown_last, excerpt = window(
            updated, edited_first, edited_last
        )
        return EditResult(
            path=self._relative(target),
            bytes_written=len(data),
            edited_first=edited_first,
            edited_last=edited_last,
            total_lines=total,
            shown_first=shown_first,
            shown_last=shown_last,
            excerpt=excerpt,
            note=note,
        )

    def _refused(self, message: str) -> ToolInvocationError:
        """A refusal of this edit carrying message; the file is unchanged."""
        return ToolInvocationError(message, tool_name=self.name)
