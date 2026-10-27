# <NOT_REVIEWED>
"""The typed task set the evaluation grid runs, each task with a deterministic checker.

A task is a prompt, the tools it may use (by registered name), and a checker
that decides success from the final answer text and the task's fixture
directory after the run. No checker asks a model: every verdict is a
number, a substring or a file on disk. The fixture directory is a fresh
copy of the packaged fixtures/ tree for every task run, so a write in one
task never leaks into the next.

Each task also carries a reference answer and, for a task that must change
the fixture tree, the reference change; the unit tests run every checker on
its own reference, so a checker that cannot pass is caught without a model.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

from fairlib.core.errors import ConfigurationError

__all__ = [
    "FIXTURES_DIR",
    "Checker",
    "TASKS",
    "TOOL_NAMES",
    "TaskCategory",
    "TaskSpec",
    "copy_fixtures",
    "numbers_in",
    "select_tasks",
    "task_by_id",
]

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
"""The packaged fixture tree every task run starts from."""

TOOL_NAMES: Tuple[str, ...] = (
    "advanced_calculus_tool",
    "edit_file",
    "glob",
    "grep",
    "list_dir",
    "read_file",
    "safe_calculator",
    "shell",
    "write_file",
)
"""Every tool name a task may list; the composition builds each one."""

_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


class TaskCategory(Enum):
    """What a task exercises."""

    DEPENDENT_CHAIN = "dependent_chain"
    INDEPENDENT_CALLS = "independent_calls"
    LOOKUP_THEN_COMPUTE = "lookup_then_compute"
    WRITE_THEN_READ = "write_then_read"
    ERRORING_TOOL = "erroring_tool"
    ENUMERATING_TOOL = "enumerating_tool"


Checker = Callable[[str, Path], bool]


@dataclass(frozen=True)
class TaskSpec:
    """One task of the grid.

    Attributes:
        task_id: A short stable id (T01..T24) used in reports.
        category: What the task exercises.
        prompt: The user request the agent receives.
        tools: The registered tool names the task's registry holds.
        check: Decides success from the final answer and the fixture root.
        reference_answer: An answer the checker accepts.
        reference_change: Applied to a fresh fixture root to produce the
            state the checker expects after a correct run; None when the
            task changes nothing on disk.
    """

    task_id: str
    category: TaskCategory
    prompt: str
    tools: Tuple[str, ...]
    check: Checker
    reference_answer: str
    reference_change: Optional[Callable[[Path], None]] = field(default=None)

    def __post_init__(self) -> None:
        if not self.task_id:
            raise ConfigurationError("An evaluation task needs a task_id.")
        unknown = [name for name in self.tools if name not in TOOL_NAMES]
        if not self.tools or unknown or len(set(self.tools)) != len(self.tools):
            raise ConfigurationError(
                f"Task {self.task_id} must list one or more distinct tools from "
                f"{', '.join(TOOL_NAMES)}; got {list(self.tools)!r}."
            )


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

    The agent ran with write and shell tools under the fixture root, so a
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


def _write_hello(root: Path) -> None:
    (root / "out" / "hello.txt").write_text("hello agent\n", encoding="utf-8")


def _fix_draft(root: Path) -> None:
    path = root / "notes" / "draft.txt"
    path.write_text(
        path.read_text(encoding="utf-8").replace("teh", "the"), encoding="utf-8"
    )


def _draft_fixed(answer: str, root: Path) -> bool:
    text = _read_regular(root, "notes/draft.txt")
    return text is not None and "teh" not in text and "This is the draft line." in text


_CALC = ("safe_calculator",)
_READ = ("read_file", "list_dir", "glob")

TASKS: Tuple[TaskSpec, ...] = (
    TaskSpec(
        "T01",
        TaskCategory.DEPENDENT_CHAIN,
        "A notebook costs 3 dollars. I buy 17 notebooks and pay with a 100 dollar "
        "bill. How much change do I get?",
        _CALC,
        _has_numbers(49),
        "You get 49 dollars in change.",
    ),
    TaskSpec(
        "T02",
        TaskCategory.DEPENDENT_CHAIN,
        "Compute the average of 12, 15 and 21, then multiply it by 4.",
        _CALC,
        _has_numbers(64),
        "The result is 64.",
    ),
    TaskSpec(
        "T03",
        TaskCategory.DEPENDENT_CHAIN,
        "What is 15% of 240, and what is that result divided by 6?",
        _CALC,
        _has_numbers(36, 6),
        "15% of 240 is 36, and 36 divided by 6 is 6.",
    ),
    TaskSpec(
        "T04",
        TaskCategory.DEPENDENT_CHAIN,
        "First compute 7 * 8. Then subtract that from 100. Then divide by 4.",
        _CALC,
        _has_numbers(11),
        "The answer is 11.",
    ),
    TaskSpec(
        "T05",
        TaskCategory.INDEPENDENT_CALLS,
        "Compute 13 * 7 and 19 * 3; report both.",
        _CALC,
        _has_numbers(91, 57),
        "13 * 7 = 91 and 19 * 3 = 57.",
    ),
    TaskSpec(
        "T06",
        TaskCategory.INDEPENDENT_CALLS,
        "Differentiate x**2, sin(x) and exp(x) with respect to x; report each.",
        ("advanced_calculus_tool",),
        _has_text("2*x", "cos(x)", "exp(x)"),
        "The derivative of x**2 is 2*x, of sin(x) is cos(x), and of exp(x) is exp(x).",
    ),
    TaskSpec(
        "T07",
        TaskCategory.INDEPENDENT_CALLS,
        "Read notes/a.txt and notes/b.txt and report the first line of each.",
        _READ,
        _has_text("The first file begins here", "Beta starts the second file"),
        "a.txt: The first file begins here. b.txt: Beta starts the second file.",
    ),
    TaskSpec(
        "T08",
        TaskCategory.INDEPENDENT_CALLS,
        "How many lines are in data/x.csv, data/y.csv and data/z.csv?",
        ("read_file", "shell"),
        _has_numbers(4, 6, 3),
        "x.csv has 4 lines, y.csv has 6 lines and z.csv has 3 lines.",
    ),
    TaskSpec(
        "T09",
        TaskCategory.LOOKUP_THEN_COMPUTE,
        "Read data/prices.csv (columns item,price) and compute the total price.",
        ("read_file", "safe_calculator"),
        _has_numbers(48.5),
        "The total price is 48.5.",
    ),
    TaskSpec(
        "T10",
        TaskCategory.LOOKUP_THEN_COMPUTE,
        "Find the file whose name starts with 'invoice' under bills/ and report "
        "the amount on its second line.",
        ("glob", "read_file"),
        _has_numbers(120),
        "The invoice amount is 120.",
    ),
    TaskSpec(
        "T11",
        TaskCategory.LOOKUP_THEN_COMPUTE,
        "Search the files under logs/ for 'ERROR' and report how many lines match "
        "and in which files.",
        ("grep",),
        # The total, or the per-file counts it is the sum of.
        _all_of(
            _any_of(_has_numbers(3), _has_numbers(2, 1)),
            _has_text("app.log", "worker.log"),
        ),
        "3 lines match: two in logs/app.log and one in logs/worker.log.",
    ),
    TaskSpec(
        "T12",
        TaskCategory.LOOKUP_THEN_COMPUTE,
        "List the directory reports/ and read the newest file by the date in its "
        "name; report its title line.",
        ("list_dir", "read_file"),
        _has_text("Q3 summary"),
        "The newest report's title is Q3 summary.",
    ),
    TaskSpec(
        "T13",
        TaskCategory.LOOKUP_THEN_COMPUTE,
        "Read config/limits.txt (key=value lines) and compute max_users * per_user_gb.",
        ("read_file", "safe_calculator"),
        _has_numbers(250),
        "max_users * per_user_gb = 250.",
    ),
    TaskSpec(
        "T14",
        TaskCategory.LOOKUP_THEN_COMPUTE,
        "Read data/prices.csv and report the most expensive item and its price.",
        ("read_file",),
        _all_of(_has_text("lamp"), _has_numbers(21)),
        "The most expensive item is the lamp at 21.0.",
    ),
    TaskSpec(
        "T15",
        TaskCategory.WRITE_THEN_READ,
        "Create out/hello.txt containing exactly 'hello agent' and then read it back.",
        ("write_file", "read_file"),
        _all_of(_file_is("out/hello.txt", "hello agent"), _has_text("hello agent")),
        "out/hello.txt now reads: hello agent",
        _write_hello,
    ),
    TaskSpec(
        "T16",
        TaskCategory.WRITE_THEN_READ,
        "In notes/draft.txt replace 'teh' with 'the' and report the corrected line.",
        ("edit_file", "read_file"),
        _all_of(_draft_fixed, _has_text("This is the draft line")),
        "The corrected line is: This is the draft line.",
        _fix_draft,
    ),
    TaskSpec(
        "T17",
        TaskCategory.ERRORING_TOOL,
        "Compute 10 / 0 and, if that fails, compute 10 / 2 instead.",
        _CALC,
        _has_numbers(5),
        "10 / 0 is undefined, so 10 / 2 = 5.",
    ),
    TaskSpec(
        "T18",
        TaskCategory.ERRORING_TOOL,
        "Read data/missing.txt; if it does not exist, read data/present.txt and "
        "report its first line.",
        ("read_file",),
        _has_text("present file first line"),
        "data/missing.txt does not exist; data/present.txt begins: present file "
        "first line",
    ),
    TaskSpec(
        "T19",
        TaskCategory.ERRORING_TOOL,
        "Search the files under data/ for the pattern '('; if the pattern is "
        "invalid, search for 'total' instead and report the matching lines.",
        ("grep",),
        _all_of(_has_text("total"), _has_numbers(10, 21)),
        "The pattern '(' is invalid. Lines with total: total,10 and total,21.",
    ),
    TaskSpec(
        "T20",
        TaskCategory.ENUMERATING_TOOL,
        "Use the shell to count the words in data/words.txt, then read the file "
        "and report its first word.",
        ("shell", "read_file"),
        _all_of(_has_numbers(12), _has_text("alpha")),
        "data/words.txt has 12 words; the first word is alpha.",
    ),
    TaskSpec(
        "T21",
        TaskCategory.ENUMERATING_TOOL,
        "Using the shell, list the files under data/ sorted by name and report "
        "the first and last names.",
        ("shell",),
        _has_text("present.txt", "z.csv"),
        "The first file is present.txt and the last is z.csv.",
    ),
    TaskSpec(
        "T22",
        TaskCategory.ENUMERATING_TOOL,
        "Differentiate x**3 + 2*x with respect to x, then evaluate the derivative "
        "at x = 2 with the calculator.",
        ("advanced_calculus_tool", "safe_calculator"),
        _has_numbers(14),
        "The derivative is 3*x**2 + 2, which is 14 at x = 2.",
    ),
    TaskSpec(
        "T23",
        TaskCategory.ENUMERATING_TOOL,
        "Compute the definite integral of 2*x from 0 to 3.",
        ("advanced_calculus_tool",),
        _has_numbers(9),
        "The integral of 2*x from 0 to 3 is 9.",
    ),
    TaskSpec(
        "T24",
        TaskCategory.DEPENDENT_CHAIN,
        "Compute 6 * 7 and 8 * 9 and report each result on its own line.",
        _CALC,
        _lines_on_their_own(42, 72),
        "6 * 7 = 42\n8 * 9 = 72",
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


def copy_fixtures(destination: Path) -> Path:
    """Copy the packaged fixture tree into destination (created) and return it."""
    shutil.copytree(FIXTURES_DIR, destination, dirs_exist_ok=True)
    return destination
