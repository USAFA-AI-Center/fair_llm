# <NOT_REVIEWED>
# action/tools/builtin_tools/edit_file.py

"""
The edit tool: replace one exact substring in an existing text file.

old_string must occur exactly once; zero or several matches are refused, so
an edit either lands on the intended spot or does not happen. A binary file
is refused. The refusal of an old_string the file lacks shows the file's own
text where the edit was likely meant, so the model can copy it, and an
applied edit's observation shows the file around the edit as it now reads.
"""

import asyncio
import difflib
from pathlib import Path
from typing import Annotated, List, Tuple

from pydantic import AfterValidator, BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import ToolOutput
from fairlib.core.limits import bounded
from fairlib.modules.action.tools._rooted import (
    RootedWriteTool,
    checked_relative_path,
    is_binary_file,
    os_failure_text,
)

_HINT_MAX_LINES = 12
"""The most lines of the file a not-found refusal shows."""

_HINT_LINE_CHARS = 200
"""The most characters of each line a not-found refusal shows."""

_COMPARE_CHARS = 400
"""The most characters of a line the closeness search compares, so its cost
stays bounded on a file of very long lines."""

_CLOSE_RATIO = 0.6
"""How alike, by difflib's ratio, a line of the file must be to the first
line of old_string to be shown as the closest text."""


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


def _closest_line(lines: List[str], anchor: str) -> int:
    """The index of the first line most like anchor, or -1 when none is close.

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
    return best


def _shown(lines: List[str], start: int, count: int) -> Tuple[str, str]:
    """The span name of count lines from start and those lines as the file has them.

    At most _HINT_MAX_LINES lines are shown, each cut to _HINT_LINE_CHARS
    characters, between marker lines, so the text itself is unmistakable.
    """
    end = min(start + count, len(lines))
    span = f"line {start + 1}" if end - start == 1 else f"lines {start + 1}-{end}"
    shown = [
        bounded(line, _HINT_LINE_CHARS)
        for line in lines[start : min(end, start + _HINT_MAX_LINES)]
    ]
    rest = end - start - len(shown)
    if rest:
        shown.append(f"[{rest} more lines]")
    return span, "\n".join([f"--- {span} ---", *shown, "--- end ---"])


def _not_found_hint(text: str, old_string: str) -> str:
    """Where in text an old_string that does not occur in it was likely meant.

    When old_string matches with whitespace ignored (indentation, spacing,
    line ends), the hint names those lines and shows them as the file has
    them; otherwise it shows the lines from the one closest to old_string's
    first line, by difflib's ratio, or says that none is close. Only lines
    are shown, nothing is applied, and the hint is bounded and deterministic.
    """
    lines = text.splitlines()
    wanted = [_squeezed(line) for line in old_string.splitlines()]
    while wanted and not wanted[0]:
        wanted.pop(0)
    while wanted and not wanted[-1]:
        wanted.pop()
    retry = "Read the file again and copy old_string from its current text."
    if not wanted:
        return f"old_string holds only whitespace. {retry}"
    squeezed = [_squeezed(line) for line in lines]
    matches = _whitespace_matches(squeezed, wanted)
    if matches:
        span, block = _shown(lines, matches[0], len(wanted))
        places = (
            f" It matches {len(matches)} places that way; the first is shown."
            if len(matches) > 1
            else ""
        )
        return (
            f"It matches {span} when whitespace is ignored, so its indentation "
            f"or spacing differs from the file's.{places} The file's text there "
            f"reads exactly:\n{block}\nCopy old_string from that text."
        )
    closest = _closest_line(squeezed, wanted[0])
    if closest < 0:
        return f"No line of the file resembles its first line. {retry}"
    span, block = _shown(lines, closest, len(wanted))
    return (
        f"The closest text in the file is at {span}, which reads exactly:\n"
        f"{block}\n{retry}"
    )


class EditFileInput(BaseModel):
    """A path within the root and the exact substring swap to apply."""

    path: Annotated[str, AfterValidator(checked_relative_path)] = Field(
        description="File path relative to the tool's root directory."
    )
    old_string: str = Field(
        description="The exact text to replace; must occur exactly once."
    )
    new_string: str = Field(description="The text to put in its place.")


def _excerpt(text: str, start: int, end: int) -> str:
    """The lines of text that hold text[start:end], with one line before and one after.

    An empty span (a deletion) names the cut at start, so the lines are the
    one that holds the cut and its neighbors. Lines split at newlines only
    and carry no line numbers, so the excerpt is the file's own text; a line
    beyond the start or the end of the file is not shown.
    """
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()  # the empty piece after a final newline is not a line
    first = text.count("\n", 0, start)
    last = text.count("\n", 0, max(start, end - 1))
    return "\n".join(lines[max(first - 1, 0) : last + 2])


class EditResult(ToolOutput):
    """An applied edit: the file, its new byte size, and its text around the edit.

    excerpt holds the lines of the updated file that hold new_string, with
    one line before and one after where the file has them, as they now read
    and without line numbers, so a following edit can copy its old_string
    from them. For a deletion it holds the lines around the cut.
    """

    path: str
    bytes_written: int
    excerpt: str

    def render(self) -> str:
        return (
            f"Edited {self.path} ({self.bytes_written} bytes). The file around "
            f"the edit now reads:\n{self.excerpt}"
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

        occurrences = text.count(tool_input.old_string)
        if occurrences == 0:
            hint = _not_found_hint(text, tool_input.old_string)
            raise ToolInvocationError(
                f"old_string was not found in '{tool_input.path}'. {hint}",
                tool_name=self.name,
            )
        if occurrences > 1:
            raise ToolInvocationError(
                f"old_string appears {occurrences} times in '{tool_input.path}'; it "
                "must be unique. Add surrounding context to disambiguate.",
                tool_name=self.name,
            )

        start = text.find(tool_input.old_string)
        end = start + len(tool_input.new_string)
        updated = (
            text[:start]
            + tool_input.new_string
            + text[start + len(tool_input.old_string) :]
        )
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
        return EditResult(
            path=self._relative(target),
            bytes_written=len(data),
            excerpt=_excerpt(updated, start, end),
        )
