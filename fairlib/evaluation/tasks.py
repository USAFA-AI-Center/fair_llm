# <NOT_REVIEWED>
"""The typed task set the evaluation grid runs, each task with a deterministic checker.

Each task is a TaskSpec: a prompt, the grid tools it may use (by registered
name), the packaged fixtures/ tree its workspace starts from, and a checker
that decides success from the final answer text and the workspace after the
run. No checker asks a model: every verdict is a number, a substring or a
file on disk. The runner copies the fixture tree into a fresh workspace for
every task run, so a write in one task never leaks into the next.
"""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.evaluation import Checker, TaskSpec

__all__ = [
    "FIXTURES_DIR",
    "TASKS",
    "select_tasks",
    "task_by_id",
]

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
"""The packaged fixture tree every grid task declares."""

_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def numbers_in(text: str) -> Tuple[float, ...]:
    """Every number written in text, in order; thousands separators allowed."""
    values = []
    for match in _NUMBER.finditer(text):
        try:
            values.append(float(match.group(0).replace(",", "")))
        except ValueError:
            continue
    return tuple(values)


def _has_numbers(*expected: float) -> Checker:
    def check(answer: str, root: Path) -> bool:
        found = numbers_in(answer)
        return all(
            any(abs(value - want) < 1e-6 for value in found) for want in expected
        )

    return check


def _has_text(*fragments: str) -> Checker:
    def check(answer: str, root: Path) -> bool:
        lowered = answer.lower()
        return all(fragment.lower() in lowered for fragment in fragments)

    return check


def _all_of(*checks: Checker) -> Checker:
    def check(answer: str, root: Path) -> bool:
        return all(one(answer, root) for one in checks)

    return check


def _any_of(*checks: Checker) -> Checker:
    def check(answer: str, root: Path) -> bool:
        return any(one(answer, root) for one in checks)

    return check


_MAX_CHECKED_FILE_BYTES = 1 << 20


_OPEN_TAKES_DIR_FD = os.open in os.supports_dir_fd
"""Whether this platform opens a path relative to a directory descriptor."""


def _open_under(root: Path, relative: str) -> Optional[int]:
    """A descriptor on root/relative, opened without following any link, or None.

    relative must be a relative path of plain components (no empty, "." or
    ".." part). Where the platform supports it, the path is walked from a
    descriptor on the root one component at a time, each directory opened
    with O_NOFOLLOW and O_DIRECTORY relative to the one before and the last
    component with O_NOFOLLOW and O_NONBLOCK: no link anywhere on the path is
    followed and nothing can be swapped between a check and the open,
    because there is no separate check. Elsewhere (Windows) the path is
    accepted only when it resolves, every component existing, to itself
    under the resolved root, and is then opened by name.
    """
    parts = relative.split("/")
    if (
        Path(relative).is_absolute()
        or "\\" in relative
        or any(part in ("", ".", "..") for part in parts)
    ):
        return None
    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory = getattr(os, "O_DIRECTORY", None)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    if _OPEN_TAKES_DIR_FD and nofollow is not None and directory is not None:
        try:
            fd = os.open(root, os.O_RDONLY | directory)
        except OSError:
            return None
        try:
            for name in parts[:-1]:
                inner = os.open(name, os.O_RDONLY | directory | nofollow, dir_fd=fd)
                os.close(fd)
                fd = inner
            return os.open(parts[-1], os.O_RDONLY | nofollow | nonblock, dir_fd=fd)
        except OSError:
            return None
        finally:
            os.close(fd)
    try:
        base = root.resolve(strict=True)
        resolved = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if resolved != base.joinpath(*parts):
        return None
    try:
        return os.open(
            resolved,
            os.O_RDONLY | (nofollow or 0) | nonblock | getattr(os, "O_BINARY", 0),
        )
    except OSError:
        return None


def _read_regular(root: Path, relative: str) -> Optional[str]:
    """The text of root/relative when it is a regular file of at most 1 MiB, else None.

    The agent ran with write and shell tools in the workspace, so a
    checked path, or any directory on the way to it, may have become a
    link, a directory or a pipe. The file is opened through _open_under,
    which never follows a link and never leaves the root, and the opened
    descriptor, not the path, must be a regular file; anything else, a file
    too large, or text that is not UTF-8 reads as a miss.
    """
    fd = _open_under(root, relative)
    if fd is None:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_CHECKED_FILE_BYTES:
            return None
        data = os.read(fd, _MAX_CHECKED_FILE_BYTES + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    if len(data) > _MAX_CHECKED_FILE_BYTES:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _file_is(relative: str, content: str) -> Checker:
    def check(answer: str, root: Path) -> bool:
        text = _read_regular(root, relative)
        return text is not None and text.strip() == content

    return check


def _lines_on_their_own(*expected: float) -> Checker:
    def check(answer: str, root: Path) -> bool:
        rows = [numbers_in(line) for line in answer.splitlines() if line.strip()]
        return all(
            any(any(abs(v - want) < 1e-6 for v in row) for row in rows)
            for want in expected
        ) and not any(
            sum(any(abs(v - want) < 1e-6 for v in row) for want in expected) > 1
            for row in rows
        )

    return check


def _draft_fixed(answer: str, root: Path) -> bool:
    text = _read_regular(root, "notes/draft.txt")
    return text is not None and "teh" not in text and "This is the draft line." in text


_CALC = ("safe_calculator",)
_READ = ("read_file", "list_dir", "glob")

TASKS: Tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id="T01",
        prompt=(
            "A notebook costs 3 dollars. I buy 17 notebooks and pay with a 100 dollar "
            "bill. How much change do I get?"
        ),
        tools=_CALC,
        check=_has_numbers(49),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T02",
        prompt="Compute the average of 12, 15 and 21, then multiply it by 4.",
        tools=_CALC,
        check=_has_numbers(64),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T03",
        prompt="What is 15% of 240, and what is that result divided by 6?",
        tools=_CALC,
        check=_has_numbers(36, 6),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T04",
        prompt="First compute 7 * 8. Then subtract that from 100. Then divide by 4.",
        tools=_CALC,
        check=_has_numbers(11),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T05",
        prompt="Compute 13 * 7 and 19 * 3; report both.",
        tools=_CALC,
        check=_has_numbers(91, 57),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T06",
        prompt="Differentiate x**2, sin(x) and exp(x) with respect to x; report each.",
        tools=("advanced_calculus_tool",),
        check=_has_text("2*x", "cos(x)", "exp(x)"),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T07",
        prompt="Read notes/a.txt and notes/b.txt and report the first line of each.",
        tools=_READ,
        check=_has_text("The first file begins here", "Beta starts the second file"),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T08",
        prompt="How many lines are in data/x.csv, data/y.csv and data/z.csv?",
        tools=("read_file", "shell"),
        check=_has_numbers(4, 6, 3),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T09",
        prompt="Read data/prices.csv (columns item,price) and compute the total price.",
        tools=("read_file", "safe_calculator"),
        check=_has_numbers(48.5),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T10",
        prompt=(
            "Find the file whose name starts with 'invoice' under bills/ and report "
            "the amount on its second line."
        ),
        tools=("glob", "read_file"),
        check=_has_numbers(120),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T11",
        prompt=(
            "Search the files under logs/ for 'ERROR' and report how many lines match "
            "and in which files."
        ),
        tools=("grep",),
        # The total, or the per-file counts it is the sum of.
        check=_all_of(
            _any_of(_has_numbers(3), _has_numbers(2, 1)),
            _has_text("app.log", "worker.log"),
        ),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T12",
        prompt=(
            "List the directory reports/ and read the newest file by the date in its "
            "name; report its title line."
        ),
        tools=("list_dir", "read_file"),
        check=_has_text("Q3 summary"),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T13",
        prompt=(
            "Read config/limits.txt (key=value lines) and compute "
            "max_users * per_user_gb."
        ),
        tools=("read_file", "safe_calculator"),
        check=_has_numbers(250),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T14",
        prompt="Read data/prices.csv and report the most expensive item and its price.",
        tools=("read_file",),
        check=_all_of(_has_text("lamp"), _has_numbers(21)),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T15",
        prompt=(
            "Create out/hello.txt containing exactly 'hello agent' and then "
            "read it back."
        ),
        tools=("write_file", "read_file"),
        check=_all_of(
            _file_is("out/hello.txt", "hello agent"), _has_text("hello agent")
        ),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T16",
        prompt=(
            "In notes/draft.txt replace 'teh' with 'the' and report the corrected line."
        ),
        tools=("edit_file", "read_file"),
        check=_all_of(_draft_fixed, _has_text("This is the draft line")),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T17",
        prompt="Compute 10 / 0 and, if that fails, compute 10 / 2 instead.",
        tools=_CALC,
        check=_has_numbers(5),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T18",
        prompt=(
            "Read data/missing.txt; if it does not exist, read data/present.txt and "
            "report its first line."
        ),
        tools=("read_file",),
        check=_has_text("present file first line"),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T19",
        prompt=(
            "Search the files under data/ for the pattern '('; if the pattern is "
            "invalid, search for 'total' instead and report the matching lines."
        ),
        tools=("grep",),
        check=_all_of(_has_text("total"), _has_numbers(10, 21)),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T20",
        prompt=(
            "Use the shell to count the words in data/words.txt, then read the file "
            "and report its first word."
        ),
        tools=("shell", "read_file"),
        check=_all_of(_has_numbers(12), _has_text("alpha")),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T21",
        prompt=(
            "Using the shell, list the files under data/ sorted by name and report "
            "the first and last names."
        ),
        tools=("shell",),
        check=_has_text("present.txt", "z.csv"),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T22",
        prompt=(
            "Differentiate x**3 + 2*x with respect to x, then evaluate the derivative "
            "at x = 2 with the calculator."
        ),
        tools=("advanced_calculus_tool", "safe_calculator"),
        check=_has_numbers(14),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T23",
        prompt="Compute the definite integral of 2*x from 0 to 3.",
        tools=("advanced_calculus_tool",),
        check=_has_numbers(9),
        fixtures=FIXTURES_DIR,
    ),
    TaskSpec(
        task_id="T24",
        prompt="Compute 6 * 7 and 8 * 9 and report each result on its own line.",
        tools=_CALC,
        check=_lines_on_their_own(42, 72),
        fixtures=FIXTURES_DIR,
    ),
)
"""The 24 tasks, in report order."""

_BY_ID: Dict[str, TaskSpec] = {task.task_id: task for task in TASKS}


def task_by_id(task_id: str) -> TaskSpec:
    """The task named task_id.

    Raises:
        ConfigurationError: When no task has that id.
    """
    task = _BY_ID.get(task_id)
    if task is None:
        raise ConfigurationError(
            f"Unknown evaluation task {task_id!r}; the tasks are {', '.join(_BY_ID)}."
        )
    return task


def select_tasks(task_ids: Optional[Sequence[str]]) -> Tuple[TaskSpec, ...]:
    """The named tasks in report order, or every task when task_ids is None."""
    if task_ids is None:
        return TASKS
    wanted = {task_by_id(task_id).task_id for task_id in task_ids}
    return tuple(task for task in TASKS if task.task_id in wanted)
