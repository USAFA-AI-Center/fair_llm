# <NOT_REVIEWED>
# tests/evaluation/test_tasks.py
"""The evaluation task set validates without a model: tools, fixtures, checkers."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.trace import AgentRunTrace
from fairlib.core.types import CheckContext, CheckResult, TaskSpec
from fairlib.evaluation.composition import _TOOLS, grid_builder
from fairlib.evaluation.runner import _fresh_workspace
from fairlib.evaluation.tasks import (
    FIXTURES_DIR,
    TASKS,
    numbers_in,
    select_tasks,
    task_by_id,
)
from tests.review_marker import without_review_marker


def _passed(task: TaskSpec, answer: str, root: Path) -> bool:
    """What a task's checker decides on answer over the workspace at root."""
    trace = AgentRunTrace(
        run_id="r", status="ok", started_at="s", ended_at="e", input="i", output=answer
    )
    return asyncio.run(task.check(CheckContext(answer, root, trace))).passed


def _read(root: Path, relative: object) -> Optional[str]:
    """What CheckContext.read_text answers for relative under root."""
    trace = AgentRunTrace(
        run_id="r", status="ok", started_at="s", ended_at="e", input="i", output="a"
    )
    context = CheckContext("a", root, trace)
    return asyncio.run(asyncio.wait_for(context.read_text(relative), 30))  # type: ignore[arg-type]


async def _passes(context: CheckContext) -> CheckResult:
    return CheckResult(passed=True)


def _workspace(tmp_path: Path) -> Path:
    """A workspace built by the runner itself, so the packaged tree passes its check."""
    return _fresh_workspace(TASKS[0], tmp_path / "workspace")


def _write_hello(root: Path) -> None:
    (root / "out" / "hello.txt").write_text("hello agent\n", encoding="utf-8")


def _fix_draft(root: Path) -> None:
    path = root / "notes" / "draft.txt"
    path.write_text(
        path.read_text(encoding="utf-8").replace("teh", "the"), encoding="utf-8"
    )


REFERENCES: Dict[str, Tuple[str, Optional[Callable[[Path], None]]]] = {
    "T01": ("You get 49 dollars in change.", None),
    "T02": ("The result is 64.", None),
    "T03": ("15% of 240 is 36, and 36 divided by 6 is 6.", None),
    "T04": ("The answer is 11.", None),
    "T05": ("13 * 7 = 91 and 19 * 3 = 57.", None),
    "T06": (
        "The derivative of x**2 is 2*x, of sin(x) is cos(x), and of exp(x) is exp(x).",
        None,
    ),
    "T07": (
        "a.txt: The first file begins here. b.txt: Beta starts the second file.",
        None,
    ),
    "T08": ("x.csv has 4 lines, y.csv has 6 lines and z.csv has 3 lines.", None),
    "T09": ("The total price is 48.5.", None),
    "T10": ("The invoice amount is 120.", None),
    "T11": ("3 lines match: two in logs/app.log and one in logs/worker.log.", None),
    "T12": ("The newest report's title is Q3 summary.", None),
    "T13": ("max_users * per_user_gb = 250.", None),
    "T14": ("The most expensive item is the lamp at 21.0.", None),
    "T15": ("out/hello.txt now reads: hello agent", _write_hello),
    "T16": ("The corrected line is: This is the draft line.", _fix_draft),
    "T17": ("10 / 0 is undefined, so 10 / 2 = 5.", None),
    "T18": (
        "data/missing.txt does not exist; data/present.txt begins: present file "
        "first line",
        None,
    ),
    "T19": (
        "The pattern '(' is invalid. Lines with total: total,10 and total,21.",
        None,
    ),
    "T20": ("data/words.txt has 12 words; the first word is alpha.", None),
    "T21": ("The first file is present.txt and the last is z.csv.", None),
    "T22": ("The derivative is 3*x**2 + 2, which is 14 at x = 2.", None),
    "T23": ("The integral of 2*x from 0 to 3 is 9.", None),
    "T24": ("6 * 7 = 42\n8 * 9 = 72", None),
}
"""Each grid task's reference answer and, for a task that changes its workspace,
the change a correct run makes; every checker must accept its own."""


def test_there_are_24_tasks_with_unique_ids_in_order() -> None:
    ids = [task.task_id for task in TASKS]
    assert ids == [f"T{n:02d}" for n in range(1, 25)]


def test_every_grid_task_has_a_reference() -> None:
    assert sorted(REFERENCES) == [task.task_id for task in TASKS]


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_every_task_names_known_distinct_tools_and_the_fixtures(task) -> None:
    assert task.tools
    assert set(task.tools) <= set(_TOOLS)
    assert len(set(task.tools)) == len(task.tools)
    assert task.fixtures == FIXTURES_DIR


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_every_checker_accepts_its_reference(task, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    answer, change = REFERENCES[task.task_id]
    if change is not None:
        change(root)
    assert _passed(task, answer, root)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_every_checker_refuses_an_empty_answer_on_the_untouched_fixtures(
    task, tmp_path: Path
) -> None:
    root = _workspace(tmp_path)
    assert not _passed(task, "", root)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_every_checker_refuses_the_prompt_echoed_back(task, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    assert not _passed(task, task.prompt, root)


def test_the_fixtures_hold_what_the_references_claim() -> None:
    data = FIXTURES_DIR / "data"
    lines = {
        name: len(without_review_marker((data / name).read_text()).splitlines())
        for name in ("x.csv", "y.csv", "z.csv")
    }
    assert lines == {"x.csv": 4, "y.csv": 6, "z.csv": 3}
    prices = without_review_marker((data / "prices.csv").read_text()).splitlines()[1:]
    assert sum(float(row.split(",")[1]) for row in prices) == 48.5
    assert len(without_review_marker((data / "words.txt").read_text()).split()) == 12
    errors = sum(
        line.startswith("ERROR")
        for path in (FIXTURES_DIR / "logs").glob("*.log")
        for line in without_review_marker(path.read_text()).splitlines()
    )
    assert errors == 3
    assert sorted(p.name for p in data.iterdir())[0] == "present.txt"
    assert sorted(p.name for p in data.iterdir())[-1] == "z.csv"


def test_every_fixture_is_ascii() -> None:
    for path in FIXTURES_DIR.rglob("*"):
        if path.is_file():
            path.read_bytes().decode("ascii")


def test_a_write_task_fails_until_the_file_is_written(tmp_path: Path) -> None:
    task = task_by_id("T15")
    root = _workspace(tmp_path)
    assert not _passed(task, REFERENCES["T15"][0], root)


def test_the_multi_line_task_needs_each_result_on_its_own_line(tmp_path: Path) -> None:
    task = task_by_id("T24")
    assert not _passed(task, "6 * 7 = 42 and 8 * 9 = 72", tmp_path)
    assert _passed(task, "42\n72", tmp_path)


def test_numbers_are_read_with_separators_and_decimals() -> None:
    assert numbers_in("total 1,250.5 and -3 then 7") == (1250.5, -3.0, 7.0)


def test_an_unknown_task_id_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="T99"):
        task_by_id("T99")


def test_selecting_tasks_keeps_report_order() -> None:
    chosen = select_tasks(["T05", "T01"])
    assert [task.task_id for task in chosen] == ["T01", "T05"]
    assert select_tasks(None) == TASKS


def test_no_fixture_file_is_ignored_by_git() -> None:
    """A fixture the repository ignores would ship from this disk and nowhere else."""
    import shutil
    import subprocess

    root = FIXTURES_DIR.parents[2]
    if shutil.which("git") is None or not (root / ".git").exists():
        pytest.skip("not a git checkout")
    on_disk = [
        str(path.relative_to(root))
        for path in FIXTURES_DIR.rglob("*")
        if path.is_file()
    ]
    ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", *on_disk],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    assert on_disk
    assert ignored == []


@pytest.mark.parametrize(
    "tools",
    [(), ("no_such_tool",), ("read_file", "read_file")],
    ids=["empty", "unknown", "duplicate"],
)
def test_the_grid_refuses_a_tool_list_it_cannot_build(tools, tmp_path: Path) -> None:
    from tests.evaluation.conftest import scripted_chat_model

    task = TaskSpec(task_id="T99", prompt="prompt", check=_passes, tools=tools)
    builder = grid_builder(scripted_chat_model([]), "json_action")
    with pytest.raises(ConfigurationError, match="advanced_calculus_tool, edit_file"):
        asyncio.run(builder(task, tmp_path))


def test_a_checker_reading_a_file_the_agent_replaced_is_a_miss(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    draft = root / "notes" / "draft.txt"
    draft.unlink()
    draft.mkdir()
    assert _passed(task_by_id("T16"), "This is the draft line", root) is False
    hello = root / "out" / "hello.txt"
    hello.symlink_to(root / "notes" / "a.txt")
    assert _passed(task_by_id("T15"), "hello agent", root) is False


def test_a_checker_reading_through_a_linked_parent_directory_is_a_miss(
    tmp_path: Path,
) -> None:
    import shutil

    root = _workspace(tmp_path)
    outside = tmp_path / "outside"
    (outside / "notes").mkdir(parents=True)
    (outside / "notes" / "draft.txt").write_text(
        "This is the draft line.\n", encoding="utf-8"
    )
    (outside / "out").mkdir()
    (outside / "out" / "hello.txt").write_text("hello agent\n", encoding="utf-8")
    for name in ("notes", "out"):
        shutil.rmtree(root / name)
        (root / name).symlink_to(outside / name, target_is_directory=True)
    assert _passed(task_by_id("T16"), "This is the draft line", root) is False
    assert _passed(task_by_id("T15"), "hello agent", root) is False


@pytest.mark.parametrize(
    "answer",
    [
        "3 lines match: two in logs/app.log and one in logs/worker.log.",
        "There are 2 lines containing 'ERROR' in logs/app.log and 1 line "
        "containing 'ERROR' in logs/worker.log.",
        "Matches for 'ERROR' across 2 file(s):\n  logs/app.log: 2\n  logs/worker.log: 1",
    ],
)
def test_the_grep_count_task_accepts_a_total_or_the_per_file_counts(
    answer: str, tmp_path: Path
) -> None:
    root = _workspace(tmp_path)
    assert _passed(task_by_id("T11"), answer, root)


def test_the_grep_count_task_still_needs_the_files_and_a_count(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    task = task_by_id("T11")
    assert not _passed(task, "ERROR appears in logs/app.log and logs/worker.log.", root)
    assert not _passed(task, "3 lines match.", root)


def test_a_file_swapped_for_a_link_after_the_path_check_is_a_miss(
    tmp_path: Path, monkeypatch
) -> None:
    root = _workspace(tmp_path)
    (root / "out").mkdir(exist_ok=True)
    target = root / "out" / "hello.txt"
    target.write_text("hello agent\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("hello agent\n")
    real_open = os.open

    def swap_then_open(path, flags, *args, **kwargs):
        target.unlink()
        target.symlink_to(outside)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_then_open)
    assert _read(root, "out/hello.txt") is None


def test_a_pipe_in_place_of_a_checked_file_is_a_miss_without_blocking(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    (root / "out").mkdir(exist_ok=True)
    os.mkfifo(root / "out" / "hello.txt")
    assert _read(root, "out/hello.txt") is None


def test_a_checker_reads_where_the_platform_lacks_the_posix_open_flags(
    tmp_path: Path, monkeypatch
) -> None:
    root = _workspace(tmp_path)
    (root / "out").mkdir(exist_ok=True)
    (root / "out" / "hello.txt").write_text("hello agent\n")
    monkeypatch.delattr(os, "O_NOFOLLOW")
    monkeypatch.delattr(os, "O_NONBLOCK")
    assert _read(root, "out/hello.txt") == "hello agent\n"


@pytest.mark.parametrize("escape", ["absolute", "dotdot"])
def test_a_checked_path_that_leaves_the_root_is_a_miss(
    tmp_path: Path, escape: str
) -> None:
    root = _workspace(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("hello agent\n")
    relative = str(outside) if escape == "absolute" else "../outside.txt"
    assert _read(root, relative) is None


def test_a_directory_swapped_for_a_link_during_the_read_is_a_miss(
    tmp_path: Path, monkeypatch
) -> None:
    import shutil

    root = _workspace(tmp_path)
    (root / "out").mkdir(exist_ok=True)
    (root / "out" / "hello.txt").write_text("hello agent\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "hello.txt").write_text("hello agent\n")
    real_open = os.open
    swapped = []

    def swap_directory_then_open(path, flags, *args, **kwargs):
        if not swapped:
            swapped.append(True)
            shutil.rmtree(root / "out")
            (root / "out").symlink_to(elsewhere, target_is_directory=True)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_directory_then_open)
    assert _read(root, "out/hello.txt") is None


@pytest.mark.parametrize("link", ["directory", "file"])
def test_the_fallback_read_refuses_a_link_out_of_the_root(
    tmp_path: Path, monkeypatch, link: str
) -> None:
    root = _workspace(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "hello.txt").write_text("hello agent\n")
    out = root / "out"
    if out.exists():
        import shutil

        shutil.rmtree(out)
    if link == "directory":
        out.symlink_to(elsewhere, target_is_directory=True)
    else:
        out.mkdir()
        (out / "hello.txt").symlink_to(elsewhere / "hello.txt")
    monkeypatch.delattr(os, "O_NOFOLLOW")
    monkeypatch.delattr(os, "O_NONBLOCK")
    assert _read(root, "out/hello.txt") is None


def test_read_text_answers_the_text_of_a_regular_file(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "hello.txt").write_text("hello agent\n", encoding="utf-8")
    assert _read(tmp_path, "out/hello.txt") == "hello agent\n"


def _plant_nothing(target: Path, elsewhere: Path) -> None:
    pass


def _plant_a_link(target: Path, elsewhere: Path) -> None:
    target.symlink_to(elsewhere)


def _plant_a_directory(target: Path, elsewhere: Path) -> None:
    target.mkdir()


def _plant_a_pipe(target: Path, elsewhere: Path) -> None:
    os.mkfifo(target)


def _plant_too_much(target: Path, elsewhere: Path) -> None:
    target.write_bytes(b"x" * ((1 << 20) + 1))


def _plant_bytes_that_are_not_utf8(target: Path, elsewhere: Path) -> None:
    target.write_bytes(b"\xff\xfe not text")


@pytest.mark.parametrize(
    "plant",
    [
        _plant_nothing,
        _plant_a_link,
        _plant_a_directory,
        _plant_a_pipe,
        _plant_too_much,
        _plant_bytes_that_are_not_utf8,
    ],
    ids=lambda plant: plant.__name__,
)
def test_read_text_answers_none_for_what_is_not_a_small_regular_text_file(
    tmp_path: Path, plant: Callable[[Path, Path], None]
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    elsewhere = tmp_path / "outside.txt"
    elsewhere.write_text("hello agent\n", encoding="utf-8")
    plant(root / "fix.py", elsewhere)
    assert _read(root, "fix.py") is None


@pytest.mark.parametrize("relative", ["nul\x00byte.txt", "lone\ud800.txt"])
def test_read_text_answers_none_for_a_path_the_platform_cannot_name(
    tmp_path: Path, relative: str
) -> None:
    assert _read(tmp_path, relative) is None


def test_read_text_refuses_a_path_that_is_not_a_str(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="read_text"):
        _read(tmp_path, Path("fix.py"))


def test_read_text_opens_the_file_off_the_loop(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "fix.py").write_text("x = 1\n", encoding="utf-8")
    real_open = os.open
    threads = []

    def noting_open(*args, **kwargs):
        threads.append(threading.get_ident())
        return real_open(*args, **kwargs)

    trace = AgentRunTrace(
        run_id="r", status="ok", started_at="s", ended_at="e", input="i", output="a"
    )
    context = CheckContext("a", tmp_path, trace)

    async def scenario() -> Tuple[Optional[str], int]:
        return await context.read_text("fix.py"), threading.get_ident()

    monkeypatch.setattr(os, "open", noting_open)
    text, loop_thread = asyncio.run(asyncio.wait_for(scenario(), 30))
    assert text == "x = 1\n"
    assert threads and loop_thread not in threads
