"""Two fixed evidence directories aggregate into the expected SUMMARY and DIFF tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.evaluation.report import (
    load_cells,
    render_diff,
    render_summary,
    write_report,
)


def _row(task_id: str, success: bool, **counts) -> Dict[str, object]:
    row: Dict[str, object] = {
        "task_id": task_id,
        "success": success,
        "gap": False,
        "model_calls": 3,
        "first_attempt_parse_failures": 0,
        "parse_retries": 0,
        "truncated_turns": 0,
        "repaired_inputs": 0,
        "refused_inputs": 0,
        "tool_errors": 0,
        "steps": 2,
        "batch_sizes": [1],
        "prompt_tokens": 10,
        "completion_tokens": 2,
    }
    row.update(counts)
    return row


def _write(
    root: Path, condition: str, route: str, planner: str, rep: int, rows: List[dict]
) -> None:
    cell = root / condition / route / planner / f"rep{rep}"
    cell.mkdir(parents=True)
    identity = {
        "condition": condition,
        "route": route,
        "planner": planner,
        "repetition": rep,
    }
    with (cell / "tasks.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps({**identity, **row}) + "\n")


def _baseline(root: Path) -> None:
    _write(
        root,
        "C0",
        "hf",
        "react",
        1,
        [
            _row("T01", True),
            _row("T02", True),
            _row("T03", True, parse_retries=1, first_attempt_parse_failures=1),
            _row("T04", False),
        ],
    )
    _write(root, "C0", "hf", "simple_react", 1, [_row("T01", True)])


def test_summary_counts_one_row_per_cell(tmp_path: Path) -> None:
    _baseline(tmp_path)
    table = render_summary(load_cells(tmp_path))
    assert "| C0 | hf | react | 1 | 3/4 | 0 | 0.08 (1/12) | 1 |" in table
    assert "| T04 |" in table
    assert "| C0 | hf | simple_react | 1 | 1/1 | 0 |" in table


def test_a_cell_run_twice_is_reported_by_its_worse_repetition(tmp_path: Path) -> None:
    _write(tmp_path, "C0", "api", "react", 1, [_row("T01", True), _row("T02", True)])
    _write(tmp_path, "C0", "api", "react", 2, [_row("T01", True), _row("T02", False)])
    table = render_summary(load_cells(tmp_path))
    assert "| C0 | api | react | 2 | 1/2 |" in table


def test_gaps_are_excluded_and_too_many_mark_a_cell_incomplete(tmp_path: Path) -> None:
    rows = [_row(f"T{n:02d}", False, gap=True) for n in range(1, 5)]
    rows.append(_row("T05", True))
    _write(tmp_path, "C0", "api", "react", 1, rows)
    (cell,) = load_cells(tmp_path)
    assert cell.gaps == 4
    assert cell.successes == 1
    assert cell.incomplete
    assert "1/1 (incomplete) | 4 |" in render_summary([cell])


def test_diff_flags_a_success_drop_over_the_margin(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _baseline(before)
    _write(
        after,
        "S1",
        "hf",
        "react",
        1,
        [_row("T01", True), _row("T02", False), _row("T03", False), _row("T04", False)],
    )
    _write(after, "S1", "hf", "simple_react", 1, [_row("T01", True)])
    table = render_diff(load_cells(before), load_cells(after))
    assert "| hf | react | 3 | 1 | 1 | 0 | 8 | 8 | REGRESSED |" in table
    assert "| hf | simple_react | 1 | 1 | 0 | 0 | 2 | 2 | ok |" in table


def test_diff_flags_a_retry_rise_at_equal_success(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _write(before, "C0", "hf", "react", 1, [_row("T01", True)])
    _write(after, "C1", "hf", "react", 1, [_row("T01", True, parse_retries=4)])
    assert "REGRESSED" in render_diff(load_cells(before), load_cells(after))


def test_diff_leaves_a_task_that_is_a_gap_on_either_side_out_of_both(
    tmp_path: Path,
) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _write(
        before,
        "C0",
        "api",
        "react",
        1,
        [_row("T01", True), _row("T02", True), _row("T03", True)],
    )
    _write(
        after,
        "C1",
        "api",
        "react",
        1,
        [_row("T01", True), _row("T02", False, gap=True), _row("T03", False, gap=True)],
    )
    assert "| api | react | 1 | 1 | 0 | 0 | 2 | 2 | ok |" in render_diff(
        load_cells(before), load_cells(after)
    )


def test_write_report_writes_summary_and_diff(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _baseline(before)
    _baseline(after)
    written = write_report(after, before=before)
    assert [path.name for path in written] == ["SUMMARY.md", "DIFF.md"]
    assert (after / "SUMMARY.md").read_text().startswith("# Grid summary")


def test_an_empty_or_malformed_evidence_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="No grid evidence"):
        load_cells(tmp_path)
    cell = tmp_path / "C0" / "r" / "p" / "rep1"
    cell.mkdir(parents=True)
    (cell / "tasks.jsonl").write_text("{not json\n")
    with pytest.raises(ConfigurationError, match="not a JSON line"):
        load_cells(tmp_path)
