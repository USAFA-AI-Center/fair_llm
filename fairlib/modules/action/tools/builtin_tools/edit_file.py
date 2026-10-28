# <NOT_REVIEWED>
# action/tools/builtin_tools/edit_file.py

"""
The edit tool: replace one substring in an existing text file.

old_string must occur exactly once; zero or several matches are refused, so
an edit either lands on the intended spot or does not happen. When old_string
does not occur as written but occurs at exactly one place once the same
indentation is added to each of its lines, the edit applies there, with
new_string indented the same way, and the result says so. An edit whose
old_string equals its new_string is refused, since it would change nothing,
and a binary file is refused. A refusal names the lines it is about and shows
the file's own text there whole, so the model can copy it. An applied edit's
observation names the edited lines and shows the file as it now reads: whole
when it has 100 lines or fewer, otherwise the 100 lines around the edit,
fewer when those are too long to show, with the lines not shown named and
how to read them. Lines are numbered as read_file numbers them.
"""

import asyncio
import difflib
from collections import Counter
from pathlib import Path
from typing import Annotated, Dict, List, NamedTuple, Optional, Tuple

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import ToolOutput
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


def _shift_note(place: _Shifted) -> str:
    """The sentence an applied edit gives when old_string matched with an indentation added."""
    count = len(place.shift)
    unit = "space" if place.shift[0] == " " else "tab"
    noun = unit if count == 1 else unit + "s"
    lines = "each line after the first" if place.mid_line else "each line"
    return (
        f"old_string matched {span(place.first_line, place.last_line)} with "
        f"{count} more {noun} on {lines}; new_string was indented the same way."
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


def _not_found_hint(text: str, old_string: str) -> str:
    """Where in text an old_string that does not occur in it was likely meant.

    When old_string matches with whitespace ignored (indentation, spacing,
    line ends), the hint names those lines and which of old_string's lines
    differ there. Otherwise it names the block of the file that lines up with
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
    while pieces and not pieces[-1].strip():
        pieces.pop()
    retry = "Read the file again and copy old_string from its current text."
    if not pieces:
        return f"old_string holds only whitespace. {retry}"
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

    async def acall(self, tool_input: EditFileInput) -> ToolOutput:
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
            text = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            reason = os_failure_text(exc)
            raise ToolInvocationError(
                f"Could not read '{tool_input.path}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from exc

        old, new = tool_input.old_string, tool_input.new_string
        starts = _occurrences(text, old)
        note = ""
        if starts:
            if old == new:
                spans = [lines_of(text, at, at + len(old)) for at in starts]
                raise self._refused(_unchanged(spans, tool_input.path))
            if len(starts) > 1:
                raise self._refused(_ambiguous(text, starts, tool_input.path))
            start, cut, placed = starts[0], starts[0] + len(old), new
        else:
            places = [
                place
                for place in _shifted_places(text, old)
                if not _mixes_kinds(new, place)
            ]
            if len(places) != 1:
                hint = _not_found_hint(text, old)
                raise self._refused(
                    f"old_string was not found in '{tool_input.path}'. {hint}"
                )
            place = places[0]
            if old == new:
                spans = [(place.first_line, place.last_line)]
                raise self._refused(_unchanged(spans, tool_input.path))
            start, cut = place.start, place.end
            placed = _shifted_new_string(new, place)
            note = _shift_note(place)

        updated = text[:start] + placed + text[cut:]
        data = updated.encode("utf-8")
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
