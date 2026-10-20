# <NOT_REVIEWED>
"""The evaluation task set validates without a model: tools, fixtures, checkers."""

from __future__ import annotations

from pathlib import Path

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.evaluation.tasks import (
    FIXTURES_DIR,
    TASKS,
    TOOL_NAMES,
    copy_fixtures,
    numbers_in,
    select_tasks,
    task_by_id,
)


def test_there_are_24_tasks_with_unique_ids_in_order() -> None:
    ids = [task.task_id for task in TASKS]
    assert ids == [f"T{n:02d}" for n in range(1, 25)]


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_every_task_names_only_known_tools(task) -> None:
    from fairlib.evaluation.composition import _TOOLS

    assert task.tools
    assert set(task.tools) <= set(TOOL_NAMES)
    assert set(TOOL_NAMES) == set(_TOOLS)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_every_checker_accepts_its_reference(task, tmp_path: Path) -> None:
    root = copy_fixtures(tmp_path / "workspace")
    if task.reference_change is not None:
        task.reference_change(root)
    assert task.check(task.reference_answer, root)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_every_checker_refuses_an_empty_answer_on_the_untouched_fixtures(
    task, tmp_path: Path
) -> None:
    root = copy_fixtures(tmp_path / "workspace")
    assert not task.check("", root)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_every_checker_refuses_the_prompt_echoed_back(task, tmp_path: Path) -> None:
    root = copy_fixtures(tmp_path / "workspace")
    assert not task.check(task.prompt, root)


def test_the_fixtures_hold_what_the_references_claim() -> None:
    data = FIXTURES_DIR / "data"
    lines = {
        name: len((data / name).read_text().splitlines())
        for name in ("x.csv", "y.csv", "z.csv")
    }
    assert lines == {"x.csv": 4, "y.csv": 6, "z.csv": 3}
    prices = (data / "prices.csv").read_text().splitlines()[1:]
    assert sum(float(row.split(",")[1]) for row in prices) == 48.5
    assert len((data / "words.txt").read_text().split()) == 12
    errors = sum(
        line.startswith("ERROR")
        for path in (FIXTURES_DIR / "logs").glob("*.log")
        for line in path.read_text().splitlines()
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
    root = copy_fixtures(tmp_path / "workspace")
    assert not task.check(task.reference_answer, root)


def test_the_multi_line_task_needs_each_result_on_its_own_line(tmp_path: Path) -> None:
    task = task_by_id("T24")
    assert not task.check("6 * 7 = 42 and 8 * 9 = 72", tmp_path)
    assert task.check("42\n72", tmp_path)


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
def test_a_task_refuses_a_tool_list_the_composition_cannot_build(tools) -> None:
    from fairlib.evaluation.tasks import TaskCategory, TaskSpec

    with pytest.raises(ConfigurationError):
        TaskSpec(
            "T99",
            TaskCategory.DEPENDENT_CHAIN,
            "prompt",
            tools,
            lambda answer, root: True,
            "answer",
        )


def test_a_checker_reading_a_file_the_agent_replaced_is_a_miss(tmp_path: Path) -> None:
    root = copy_fixtures(tmp_path / "workspace")
    draft = root / "notes" / "draft.txt"
    draft.unlink()
    draft.mkdir()
    assert task_by_id("T16").check("This is the draft line", root) is False
    hello = root / "out" / "hello.txt"
    hello.symlink_to(root / "notes" / "a.txt")
    assert task_by_id("T15").check("hello agent", root) is False


def test_a_checker_reading_through_a_linked_parent_directory_is_a_miss(
    tmp_path: Path,
) -> None:
    import shutil

    root = copy_fixtures(tmp_path / "workspace")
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
    assert task_by_id("T16").check("This is the draft line", root) is False
    assert task_by_id("T15").check("hello agent", root) is False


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
    root = copy_fixtures(tmp_path / "workspace")
    assert task_by_id("T11").check(answer, root)


def test_the_grep_count_task_still_needs_the_files_and_a_count(tmp_path: Path) -> None:
    root = copy_fixtures(tmp_path / "workspace")
    check = task_by_id("T11").check
    assert not check("ERROR appears in logs/app.log and logs/worker.log.", root)
    assert not check("3 lines match.", root)


def test_a_file_swapped_for_a_link_after_the_path_check_is_a_miss(
    tmp_path: Path, monkeypatch
) -> None:
    import os

    from fairlib.evaluation import tasks as tasks_mod

    root = copy_fixtures(tmp_path / "workspace")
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

    monkeypatch.setattr(tasks_mod.os, "open", swap_then_open)
    assert tasks_mod._read_regular(root, "out/hello.txt") is None


def test_a_pipe_in_place_of_a_checked_file_is_a_miss_without_blocking(
    tmp_path: Path,
) -> None:
    import os

    from fairlib.evaluation import tasks as tasks_mod

    root = copy_fixtures(tmp_path / "workspace")
    (root / "out").mkdir(exist_ok=True)
    os.mkfifo(root / "out" / "hello.txt")
    assert tasks_mod._read_regular(root, "out/hello.txt") is None


def test_a_checker_reads_where_the_platform_lacks_the_posix_open_flags(
    tmp_path: Path, monkeypatch
) -> None:
    import os

    from fairlib.evaluation import tasks as tasks_mod

    root = copy_fixtures(tmp_path / "workspace")
    (root / "out").mkdir(exist_ok=True)
    (root / "out" / "hello.txt").write_text("hello agent\n")
    monkeypatch.delattr(os, "O_NOFOLLOW")
    monkeypatch.delattr(os, "O_NONBLOCK")
    assert tasks_mod._read_regular(root, "out/hello.txt") == "hello agent\n"


@pytest.mark.parametrize("escape", ["absolute", "dotdot"])
def test_a_checked_path_that_leaves_the_root_is_a_miss(
    tmp_path: Path, escape: str
) -> None:
    from fairlib.evaluation import tasks as tasks_mod

    root = copy_fixtures(tmp_path / "workspace")
    outside = tmp_path / "outside.txt"
    outside.write_text("hello agent\n")
    relative = str(outside) if escape == "absolute" else "../outside.txt"
    assert tasks_mod._read_regular(root, relative) is None


def test_a_directory_swapped_for_a_link_during_the_read_is_a_miss(
    tmp_path: Path, monkeypatch
) -> None:
    import os
    import shutil

    from fairlib.evaluation import tasks as tasks_mod

    root = copy_fixtures(tmp_path / "workspace")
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

    monkeypatch.setattr(tasks_mod.os, "open", swap_directory_then_open)
    assert tasks_mod._read_regular(root, "out/hello.txt") is None


@pytest.mark.parametrize("link", ["directory", "file"])
def test_the_fallback_read_refuses_a_link_out_of_the_root(
    tmp_path: Path, monkeypatch, link: str
) -> None:
    import os

    from fairlib.evaluation import tasks as tasks_mod

    root = copy_fixtures(tmp_path / "workspace")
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
    assert tasks_mod._read_regular(root, "out/hello.txt") is None
