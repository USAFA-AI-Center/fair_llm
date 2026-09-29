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
