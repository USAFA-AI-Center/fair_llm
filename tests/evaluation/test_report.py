# <NOT_REVIEWED>
# tests/evaluation/test_report.py
"""Two fixed evidence directories aggregate into the expected SUMMARY and DIFF tables."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.evaluation.report import (
    load_cells,
    render_diff,
    render_summary,
    summarize,
    write_report,
)
from tests.evaluation.conftest import _deadline


def _row(task_id: str, success: bool, **counts) -> Dict[str, object]:
    row: Dict[str, object] = {
        "task_id": task_id,
        "success": success,
        "gap": False,
        "model_calls": 3,
        "first_attempt_parse_failures": 0,
        "parse_retries": 0,
        "truncated_turns": 0,
        "refused_inputs": 0,
        "tool_errors": 0,
        "steps": 2,
        "batch_sizes": [1],
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "schema_calls": 0,
        "declined_calls": 0,
        "truncated_final_answers": 0,
        "placeholder_inputs": 0,
    }
    row.update(counts)
    return row


def _write(
    root: Path,
    label: str,
    rep: int,
    rows: List[dict],
    *,
    condition: Optional[str] = "C0",
    finished: bool = True,
) -> Path:
    cell = root if condition is None else root / condition
    cell = cell / label / f"rep{rep}"
    cell.mkdir(parents=True)
    identity = {"label": label, "condition": condition, "repetition": rep}
    with (cell / "tasks.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps({**identity, **row}) + "\n")
    if finished:
        (cell / "cell.json").write_text(json.dumps({**identity, "tasks": len(rows)}))
    return cell


def _baseline(root: Path) -> None:
    _write(
        root,
        "hf.json_action",
        1,
        [
            _row("T01", True),
            _row("T02", True),
            _row("T03", True, parse_retries=1, first_attempt_parse_failures=1),
            _row("T04", False),
        ],
    )
    _write(root, "hf.key_value", 1, [_row("T01", True)])


def test_summary_counts_one_row_per_cell(tmp_path: Path) -> None:
    _baseline(tmp_path)
    table = render_summary(load_cells(tmp_path))
    assert "| hf.json_action | C0 | 1 | 3/4 | 0 | 0.08 (1/12) | 1 |" in table
    assert "| T04 |" in table
    assert "| hf.key_value | C0 | 1 | 1/1 | 0 |" in table


def test_a_cell_run_twice_is_reported_by_its_worse_repetition(tmp_path: Path) -> None:
    _write(tmp_path, "api", 1, [_row("T01", True), _row("T02", True)])
    _write(tmp_path, "api", 2, [_row("T01", True), _row("T02", False)])
    table = render_summary(load_cells(tmp_path))
    assert "| api | C0 | 2 | 1/2 |" in table


def test_gaps_are_excluded_and_too_many_mark_a_cell_incomplete(tmp_path: Path) -> None:
    rows = [_row(f"T{n:02d}", False, gap=True) for n in range(1, 5)]
    rows.append(_row("T05", True))
    _write(tmp_path, "api", 1, rows)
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
        "hf.json_action",
        1,
        [_row("T01", True), _row("T02", False), _row("T03", False), _row("T04", False)],
        condition="S1",
    )
    _write(after, "hf.key_value", 1, [_row("T01", True)], condition="S1")
    table = render_diff(load_cells(before), load_cells(after))
    assert "| hf.json_action | 3 | 1 | 1 | 0 | 8 | 8 | REGRESSED |" in table
    assert "| hf.key_value | 1 | 1 | 0 | 0 | 2 | 2 | ok |" in table


def test_diff_flags_a_retry_rise_at_equal_success(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _write(before, "hf", 1, [_row("T01", True)])
    _write(after, "hf", 1, [_row("T01", True, parse_retries=4)], condition="C1")
    assert "REGRESSED" in render_diff(load_cells(before), load_cells(after))


def test_diff_leaves_a_task_that_is_a_gap_on_either_side_out_of_both(
    tmp_path: Path,
) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _write(before, "api", 1, [_row("T01", True), _row("T02", True), _row("T03", True)])
    _write(
        after,
        "api",
        1,
        [_row("T01", True), _row("T02", False, gap=True), _row("T03", False, gap=True)],
        condition="C1",
    )
    assert "| api | 1 | 1 | 0 | 0 | 2 | 2 | ok |" in render_diff(
        load_cells(before), load_cells(after)
    )


def test_write_report_writes_summary_and_diff(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _baseline(before)
    _baseline(after)
    written = write_report(after, before=before)
    assert [path.name for path in written] == ["SUMMARY.md", "DIFF.md"]
    assert (after / "SUMMARY.md").read_text().startswith("# Evaluation summary")


def test_an_empty_or_malformed_evidence_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="No evaluation evidence"):
        load_cells(tmp_path)
    cell = tmp_path / "C0" / "r" / "rep1"
    cell.mkdir(parents=True)
    (cell / "tasks.jsonl").write_text("{not json\n")
    with pytest.raises(ConfigurationError, match="not a JSON line"):
        load_cells(tmp_path)


def _diff_row(tmp_path: Path, before_rows: List[dict], after_rows: List[dict]) -> str:
    before, after = tmp_path / "before", tmp_path / "after"
    _write(before, "r", 1, before_rows)
    _write(after, "r", 1, after_rows, condition="C1")
    table = render_diff(load_cells(before), load_cells(after))
    return table.splitlines()[-1]


def test_a_success_drop_of_exactly_the_margin_is_ok(tmp_path: Path) -> None:
    before = [_row("T01", True), _row("T02", True), _row("T03", True)]
    after = [_row("T01", True), _row("T02", True), _row("T03", False)]
    assert _diff_row(tmp_path, before, after).endswith("| ok |")


def test_a_retry_rise_of_exactly_the_margin_is_ok(tmp_path: Path) -> None:
    before = [_row("T01", True)]
    after = [_row("T01", True, parse_retries=3)]
    assert _diff_row(tmp_path, before, after).endswith("| ok |")


def test_a_retry_rise_with_a_success_drop_inside_the_margin_is_ok(
    tmp_path: Path,
) -> None:
    before = [_row("T01", True), _row("T02", True)]
    after = [_row("T01", True, parse_retries=9), _row("T02", False)]
    assert _diff_row(tmp_path, before, after).endswith("| ok |")


def test_a_cell_in_one_run_only_is_missing(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _write(before, "r", 1, [_row("T01", True)])
    _write(after, "q", 1, [_row("T01", True)], condition="C1")
    table = render_diff(load_cells(before), load_cells(after))
    assert table.count("| MISSING |") == 2


def test_a_diff_refuses_a_run_holding_two_conditions(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _write(before, "r", 1, [_row("T01", True)])
    _write(after, "r", 1, [_row("T01", True)], condition="C1")
    _write(after, "r", 1, [_row("T01", True)], condition="C2")
    with pytest.raises(ConfigurationError, match="one condition"):
        render_diff(load_cells(before), load_cells(after))


def test_the_worse_repetition_breaks_a_success_tie_on_retries(tmp_path: Path) -> None:
    _write(tmp_path, "api", 1, [_row("T01", True, parse_retries=1)])
    _write(tmp_path, "api", 2, [_row("T01", True, parse_retries=5)])
    assert "| api | C0 | 2 | 1/1 | 0 | 0.00 (0/3) | 5 |" in render_summary(
        load_cells(tmp_path)
    )


def test_an_unfinished_cell_is_incomplete(tmp_path: Path) -> None:
    _write(tmp_path, "r", 1, [_row("T01", True)], finished=False)
    (cell,) = load_cells(tmp_path)
    assert cell.incomplete
    empty = tmp_path / "C0" / "q" / "rep1"
    empty.mkdir(parents=True)
    (empty / "tasks.jsonl").write_text("")
    bare = tmp_path / "s" / "rep2"
    bare.mkdir(parents=True)
    (bare / "tasks.jsonl").write_text("")
    cells = {c.key: c for c in load_cells(tmp_path)}
    assert cells[("q", "C0")].tasks == 0 and cells[("q", "C0")].incomplete
    assert cells[("s", None)].tasks == 0 and cells[("s", None)].incomplete


def test_a_row_with_a_missing_or_ill_typed_field_is_refused(tmp_path: Path) -> None:
    row = _row("T01", True)
    del row["parse_retries"]
    _write(tmp_path, "r", 1, [row])
    with pytest.raises(ConfigurationError, match="parse_retries"):
        load_cells(tmp_path)


def test_rows_naming_two_cells_are_refused() -> None:
    identity = {"condition": "C0", "repetition": 1}
    rows = [
        {**identity, "label": "r", **_row("T01", True)},
        {**identity, "label": "x", **_row("T02", True)},
    ]
    with pytest.raises(ConfigurationError, match="two cells"):
        summarize(rows)


@pytest.mark.parametrize("name", ["tasks.jsonl", "cell.json"])
def test_evidence_that_is_not_utf8_is_a_configuration_error(
    tmp_path: Path, name: str
) -> None:
    cell = tmp_path / "C0" / "r" / "rep1"
    cell.mkdir(parents=True)
    (cell / "tasks.jsonl").write_text("")
    (cell / "cell.json").write_text('{"tasks": 0}')
    (cell / name).write_bytes(b"\xff\xfe\n")
    with pytest.raises(ConfigurationError, match="not UTF-8"):
        load_cells(tmp_path)


def test_the_summary_shows_the_decoding_and_placeholder_columns(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "hf.json_action",
        1,
        [
            _row(
                "T01",
                True,
                schema_calls=3,
                declined_calls=1,
                truncated_final_answers=1,
                placeholder_inputs=2,
            )
        ],
        condition="C3",
    )
    _write(tmp_path, "ollama.json_action", 1, [_row("T01", True)], condition="C3")
    summary = render_summary(load_cells(tmp_path))
    header = next(line for line in summary.splitlines() if line.startswith("| label"))
    for column in (
        "constrained",
        "declined_calls",
        "truncated_final_answers",
        "placeholder_inputs",
    ):
        assert f"| {column} |" in header
    hf = next(line for line in summary.splitlines() if "| hf." in line)
    ollama = next(line for line in summary.splitlines() if "| ollama." in line)
    assert hf.endswith("| 3/3 | 1 | 1 | 2 |")
    assert ollama.endswith("| 0/3 | 0 | 0 | 0 |")


@pytest.mark.parametrize(
    "field_value",
    [
        {"placeholder_inputs": "2"},
        {"declined_calls": True},
        {"schema_calls": None},
    ],
)
def test_an_ill_typed_decoding_count_is_refused(tmp_path: Path, field_value) -> None:
    _write(tmp_path, "hf", 1, [_row("T01", True, **field_value)])
    with pytest.raises(ConfigurationError, match=next(iter(field_value))):
        load_cells(tmp_path)


@pytest.mark.parametrize(
    "key",
    ["schema_calls", "declined_calls", "truncated_final_answers", "placeholder_inputs"],
)
def test_a_row_without_a_decoding_count_is_refused(tmp_path: Path, key: str) -> None:
    row = _row("T01", True)
    del row[key]
    _write(tmp_path, "hf", 1, [row])
    with pytest.raises(ConfigurationError, match=key):
        load_cells(tmp_path)


def _summary_value(table: str, column: str) -> str:
    """The first row's value under column in a SUMMARY table."""
    lines = [line for line in table.splitlines() if line.startswith("|")]
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    first = [cell.strip() for cell in lines[2].strip("|").split("|")]
    return first[header.index(column)]


def test_an_unjudged_placeholder_count_loads_and_shows_a_dash(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "hf",
        1,
        [_row("T01", True, placeholder_inputs=None), _row("T02", True)],
    )
    (cell,) = load_cells(tmp_path)
    assert cell.placeholder_inputs is None
    assert _summary_value(render_summary([cell]), "placeholder_inputs") == "-"


def test_a_cell_with_no_condition_loads_and_shows_a_dash(tmp_path: Path) -> None:
    _write(tmp_path, "calculator", 1, [_row("change", True)], condition=None)
    (cell,) = load_cells(tmp_path)
    assert cell.key == ("calculator", None)
    assert not cell.incomplete
    table = render_summary([cell])
    assert _summary_value(table, "label") == "calculator"
    assert _summary_value(table, "condition") == "-"


def test_a_run_and_a_conditioned_run_load_side_by_side(tmp_path: Path) -> None:
    _write(tmp_path, "calc", 1, [_row("T01", True)], condition=None)
    _write(tmp_path, "calc", 1, [_row("T01", False)], condition="C0")
    cells = {cell.key: cell for cell in load_cells(tmp_path)}
    assert sorted(cells, key=str) == [("calc", "C0"), ("calc", None)]
    assert (cells[("calc", None)].successes, cells[("calc", "C0")].successes) == (1, 0)
    lines = render_summary(list(cells.values())).splitlines()
    shown = [line.split(" | ")[:4] for line in lines if line.startswith("| calc |")]
    # No condition sorts before every named condition.
    assert shown == [
        ["| calc", "-", "1", "1/1"],
        ["| calc", "C0", "1", "0/1"],
    ]


def test_a_diff_refuses_a_run_mixing_no_condition_and_a_condition(
    tmp_path: Path,
) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _write(before, "r", 1, [_row("T01", True)])
    _write(after, "r", 1, [_row("T01", True)], condition=None)
    _write(after, "q", 1, [_row("T01", True)], condition="C0")
    with pytest.raises(ConfigurationError, match="one condition"):
        render_diff(load_cells(before), load_cells(after))


def test_a_diff_between_two_runs_without_a_condition_matches_by_label(
    tmp_path: Path,
) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _write(before, "calc", 1, [_row("T01", True)], condition=None)
    _write(after, "calc", 1, [_row("T01", True)], condition=None)
    table = render_diff(load_cells(before), load_cells(after))
    assert "| label | success before |" in table
    assert "| calc | 1 | 1 | 0 | 0 | 2 | 2 | ok |" in table


@pytest.mark.parametrize(
    "field_value",
    [{"label": "a|b"}, {"condition": "C0\n"}, {"task_id": "T01|x"}, {"label": 7}],
    ids=["pipe-label", "newline-condition", "pipe-task-id", "int-label"],
)
def test_a_row_whose_names_are_not_plain_is_refused(
    tmp_path: Path, field_value
) -> None:
    cell = _write(tmp_path, "r", 1, [_row("T01", True)])
    row = json.loads((cell / "tasks.jsonl").read_text())
    (cell / "tasks.jsonl").write_text(json.dumps({**row, **field_value}) + "\n")
    with pytest.raises(ConfigurationError, match=next(iter(field_value))):
        load_cells(tmp_path)


@pytest.mark.parametrize(
    "field_value",
    [{"label": "other"}, {"condition": "C9"}, {"condition": None}, {"repetition": 2}],
    ids=["label", "condition", "no-condition", "repetition"],
)
def test_a_row_that_disagrees_with_its_directory_is_refused(
    tmp_path: Path, field_value
) -> None:
    cell = _write(tmp_path, "r", 1, [_row("T01", True)])
    row = json.loads((cell / "tasks.jsonl").read_text())
    (cell / "tasks.jsonl").write_text(json.dumps({**row, **field_value}) + "\n")
    with pytest.raises(ConfigurationError, match="directory"):
        load_cells(tmp_path)


@pytest.mark.parametrize("label", ["SUMMARY.md", "DIFF.md", "plan_C0_hf.json"])
def test_a_cell_directory_named_like_a_report_file_is_refused(
    tmp_path: Path, label: str
) -> None:
    _write(tmp_path, label, 1, [_row("T01", True)], condition=None)
    with pytest.raises(ConfigurationError, match="report file"):
        load_cells(tmp_path)


@pytest.mark.parametrize("name", ["rep0", "rep01", "repx"])
def test_a_repetition_directory_that_is_not_rep_k_is_refused(
    tmp_path: Path, name: str
) -> None:
    empty = tmp_path / "r" / name
    empty.mkdir(parents=True)
    (empty / "tasks.jsonl").write_text("")
    with pytest.raises(ConfigurationError, match="rep<k>"):
        load_cells(tmp_path)


def test_a_diff_title_names_the_evaluation(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    _baseline(before)
    _baseline(after)
    write_report(after, before=before)
    assert (after / "DIFF.md").read_text().startswith("# Evaluation diff")


def test_a_repetition_directory_name_is_echoed_bounded(tmp_path: Path) -> None:
    name = "rep" + "x" * 197
    empty = tmp_path / "r" / name
    empty.mkdir(parents=True)
    (empty / "tasks.jsonl").write_text("")
    with pytest.raises(ConfigurationError, match="rep<k>") as caught:
        load_cells(tmp_path)
    assert name not in str(caught.value)
    assert len(str(caught.value)) < len(str(tmp_path)) + 200


def test_a_task_id_repeated_in_one_cell_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "r", 1, [_row("T01", True), _row("T01", False)])
    with pytest.raises(ConfigurationError, match="T01 twice"):
        load_cells(tmp_path)
    identity = {"label": "r", "condition": "C0", "repetition": 1}
    rows = [{**identity, **_row("T01", True)}, {**identity, **_row("T01", True)}]
    with pytest.raises(ConfigurationError, match="T01 twice"):
        summarize(rows)


@pytest.mark.parametrize("name", ["tasks.jsonl", "cell.json"])
def test_a_pipe_in_place_of_evidence_is_refused_without_blocking(
    tmp_path: Path, name: str
) -> None:
    cell = _write(tmp_path, "r", 1, [_row("T01", True)], finished=False)
    (cell / name).unlink(missing_ok=True)
    os.mkfifo(cell / name)
    try:
        with _deadline(5), pytest.raises(ConfigurationError, match="regular files"):
            load_cells(tmp_path)
    finally:
        (cell / name).unlink()


@pytest.mark.parametrize("name", ["tasks.jsonl", "cell.json"])
def test_a_directory_in_place_of_evidence_is_refused_typed(
    tmp_path: Path, name: str
) -> None:
    cell = _write(tmp_path, "r", 1, [_row("T01", True)], finished=False)
    (cell / name).unlink(missing_ok=True)
    (cell / name).mkdir()
    with pytest.raises(ConfigurationError, match="regular files"):
        load_cells(tmp_path)


@pytest.mark.parametrize("linked", ["tasks.jsonl", "cell.json", "label", "condition"])
def test_evidence_reached_through_a_link_is_refused(
    tmp_path: Path, linked: str
) -> None:
    root, outside = tmp_path / "root", tmp_path / "outside"
    cell = _write(outside, "r", 1, [_row("T01", True)])
    if linked == "condition":
        root.mkdir()
        (root / "C0").symlink_to(outside / "C0", target_is_directory=True)
    elif linked == "label":
        (root / "C0").mkdir(parents=True)
        (root / "C0" / "r").symlink_to(outside / "C0" / "r", target_is_directory=True)
    else:
        mine = _write(root, "r", 1, [_row("T01", True)])
        (mine / linked).unlink()
        (mine / linked).symlink_to(cell / linked)
    with pytest.raises(ConfigurationError, match="link"):
        load_cells(root)


def test_a_summary_link_is_replaced_and_its_target_left_as_it_was(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    _baseline(root)
    victim = tmp_path / "victim.txt"
    victim.write_text("precious\n")
    (root / "SUMMARY.md").symlink_to(victim)
    (root / "DIFF.md").symlink_to(victim)
    write_report(root, before=root)
    assert victim.read_text() == "precious\n"
    for name in ("SUMMARY.md", "DIFF.md"):
        assert not (root / name).is_symlink()
        assert (root / name).read_text().startswith("# Evaluation")


def test_the_summary_legend_explains_every_count_column():
    lines = render_summary([]).splitlines()
    legend, header = lines[2].lower(), lines[4]
    columns = [column.strip() for column in header.strip("|").split("|")]
    named = {"label", "reps", "success"}
    assert [c for c in columns if c not in named and c not in legend] == []
