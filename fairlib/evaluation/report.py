# <NOT_REVIEWED>
"""Aggregate a grid's evidence into the per-cell SUMMARY table and a DIFF between two runs.

The report reads only the tasks.jsonl and cell.json files the runner wrote,
and refuses a row with a missing or ill-typed field. A cell is one
(condition, route, planner); a cell run more than once (a route that is not
deterministic at temperature 0) is reported by its worse repetition: fewer
successes, then more parse retries. A task whose run met an operational
provider failure (the runner's OPERATIONAL_FAILURE_KINDS) is a gap: it is excluded from its cell's success and parse counts and
reported beside them. A cell with more than MAX_GAPS gaps, or one that did
not finish (no cell.json, or fewer rows than it records), is incomplete.
Every row carries the decoding counts (schema_calls, declined_calls,
truncated_final_answers, placeholder_inputs); placeholder_inputs is None
when the copies could not be judged (the agent has no tool executor, or a
tool's input has no JSON Schema), and the cell then shows "-" there.

A cell regresses from one run to another when its successes fall by more
than SUCCESS_MARGIN tasks, or its parse retries rise by more than
RETRY_MARGIN while its successes are unchanged; tasks that are a gap in
either run are left out of both sides of that comparison. A cell present in
only one run is MISSING, which a reader treats as failing the comparison.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Dict,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

from fairlib.core.errors import ConfigurationError

__all__ = [
    "MAX_GAPS",
    "RETRY_MARGIN",
    "SUCCESS_MARGIN",
    "CellSummary",
    "load_cells",
    "render_diff",
    "render_summary",
    "summarize",
    "write_report",
]

MAX_GAPS = 3
"""A cell with more gaps than this is incomplete and never gates a decision."""

SUCCESS_MARGIN = 1
"""A fall in successes larger than this is a regression."""

RETRY_MARGIN = 3
"""A rise in parse retries larger than this, at equal successes, is a regression."""

CellKey = Tuple[str, str, str]

_COUNT_KEYS = (
    "model_calls",
    "first_attempt_parse_failures",
    "parse_retries",
    "truncated_turns",
    "refused_inputs",
    "tool_errors",
    "steps",
    "prompt_tokens",
    "completion_tokens",
    "schema_calls",
    "declined_calls",
    "truncated_final_answers",
)
"""The integer counts every task row carries; the token counts are checked as
evidence, though no summary column reads them."""

_IDENTITY_KEYS = ("condition", "route", "planner", "repetition")


class TaskOutcome(NamedTuple):
    """One non-gap task as the DIFF compares it."""

    task_id: str
    success: bool
    parse_retries: int
    steps: int


@dataclass(frozen=True)
class CellSummary:
    """One cell's totals: tasks counts every row, every other count excludes gaps.

    expected_tasks is the task count the runner recorded in cell.json when
    the cell finished; None when it never finished.
    """

    condition: str
    route: str
    planner: str
    tasks: int
    successes: int
    gaps: int
    gap_tasks: Tuple[str, ...]
    failed_tasks: Tuple[str, ...]
    model_calls: int
    first_attempt_parse_failures: int
    parse_retries: int
    truncated_turns: int
    refused_inputs: int
    tool_errors: int
    steps: int
    batch_sizes: Tuple[int, ...]
    schema_calls: int
    declined_calls: int
    truncated_final_answers: int
    placeholder_inputs: Optional[int]
    outcomes: Tuple[TaskOutcome, ...] = ()
    expected_tasks: Optional[int] = None

    @property
    def key(self) -> CellKey:
        return (self.condition, self.route, self.planner)

    @property
    def incomplete(self) -> bool:
        """Too many gaps, or the cell did not finish every task it started."""
        return (
            self.gaps > MAX_GAPS
            or self.expected_tasks is None
            or self.expected_tasks != self.tasks
        )

    @property
    def first_attempt_failure_rate(self) -> float:
        """First-attempt parse failures per model call (every call is a plan call)."""
        return (
            self.first_attempt_parse_failures / self.model_calls
            if self.model_calls
            else 0.0
        )


def _evidence_text(path: Path) -> str:
    """The text of an evidence file; one that is not UTF-8 is malformed evidence."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigurationError(f"{path} is not UTF-8 text") from exc


def _rows(path: Path) -> List[Dict[str, object]]:
    rows = []
    for number, line in enumerate(_evidence_text(path).splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"{path}:{number} is not a JSON line: {exc.msg}"
            ) from exc
        if not isinstance(row, dict):
            raise ConfigurationError(f"{path}:{number} is not a JSON object")
        _check_row(row, f"{path}:{number}")
        rows.append(row)
    return rows


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_row(row: Mapping[str, object], where: str) -> None:
    """Refuse a task row with a missing or ill-typed field, naming where and which."""
    problems = [key for key in _COUNT_KEYS if not _is_int(row.get(key))]
    # None records placeholder copies that could not be judged; the key is required.
    placeholders = row.get("placeholder_inputs")
    if "placeholder_inputs" not in row or not (
        placeholders is None or _is_int(placeholders)
    ):
        problems.append("placeholder_inputs")
    problems += [
        key for key in ("success", "gap") if not isinstance(row.get(key), bool)
    ]
    problems += [
        key
        for key in ("task_id", "condition", "route", "planner")
        if not isinstance(row.get(key), str)
    ]
    if not _is_int(row.get("repetition")):
        problems.append("repetition")
    sizes = row.get("batch_sizes")
    if not isinstance(sizes, list) or not all(_is_int(size) for size in sizes):
        problems.append("batch_sizes")
    if problems:
        raise ConfigurationError(
            f"{where} is not a task row: missing or ill-typed {', '.join(problems)}"
        )


def _count(row: Mapping[str, object], key: str) -> int:
    value = row[key]
    return value if isinstance(value, int) else 0


def _optional_total(rows: Sequence[Mapping[str, object]], key: str) -> Optional[int]:
    """The sum of key over rows, or None when a row records None (not judged)."""
    if any(row[key] is None for row in rows):
        return None
    return sum(_count(row, key) for row in rows)


def summarize(
    rows: Sequence[Mapping[str, object]], *, expected_tasks: Optional[int] = None
) -> CellSummary:
    """One cell's summary from its checked task rows.

    Raises:
        ConfigurationError: When there are no rows, or the rows name more
            than one cell.
    """
    if not rows:
        raise ConfigurationError("A cell with no task rows cannot be summarized.")
    first = rows[0]
    identity = tuple(first[key] for key in _IDENTITY_KEYS)
    for row in rows[1:]:
        if tuple(row[key] for key in _IDENTITY_KEYS) != identity:
            raise ConfigurationError(
                f"Task rows of one cell name two cells: {identity} and "
                f"{tuple(row[key] for key in _IDENTITY_KEYS)}."
            )
    kept = [row for row in rows if not row["gap"]]
    batch: List[int] = []
    for row in kept:
        sizes = row["batch_sizes"]
        if isinstance(sizes, list):
            batch.extend(size for size in sizes if _is_int(size))
    return CellSummary(
        condition=str(first["condition"]),
        route=str(first["route"]),
        planner=str(first["planner"]),
        tasks=len(rows),
        successes=sum(1 for row in kept if row["success"] is True),
        gaps=len(rows) - len(kept),
        gap_tasks=tuple(str(row["task_id"]) for row in rows if row["gap"]),
        failed_tasks=tuple(
            str(row["task_id"]) for row in kept if row["success"] is not True
        ),
        model_calls=sum(_count(row, "model_calls") for row in kept),
        first_attempt_parse_failures=sum(
            _count(row, "first_attempt_parse_failures") for row in kept
        ),
        parse_retries=sum(_count(row, "parse_retries") for row in kept),
        truncated_turns=sum(_count(row, "truncated_turns") for row in kept),
        refused_inputs=sum(_count(row, "refused_inputs") for row in kept),
        tool_errors=sum(_count(row, "tool_errors") for row in kept),
        steps=sum(_count(row, "steps") for row in kept),
        batch_sizes=tuple(batch),
        schema_calls=sum(_count(row, "schema_calls") for row in kept),
        declined_calls=sum(_count(row, "declined_calls") for row in kept),
        truncated_final_answers=sum(
            _count(row, "truncated_final_answers") for row in kept
        ),
        placeholder_inputs=_optional_total(kept, "placeholder_inputs"),
        outcomes=tuple(
            TaskOutcome(
                str(row["task_id"]),
                row["success"] is True,
                _count(row, "parse_retries"),
                _count(row, "steps"),
            )
            for row in kept
        ),
        expected_tasks=expected_tasks,
    )


def _expected_tasks(directory: Path) -> Optional[int]:
    """The task count cell.json records, or None when the cell never finished."""
    path = directory / "cell.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(_evidence_text(path))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"{path} is not JSON: {exc.msg}") from exc
    tasks = data.get("tasks") if isinstance(data, dict) else None
    if not _is_int(tasks):
        raise ConfigurationError(f"{path} records no task count.")
    return tasks if isinstance(tasks, int) else None


def load_cells(root: Path) -> List[CellSummary]:
    """Every cell under root, one summary per repetition, in path order.

    A cell whose tasks.jsonl holds no rows (it stopped before its first
    task finished) is summarized from its path as an empty, incomplete cell.

    Raises:
        ConfigurationError: When root holds no tasks.jsonl, or a row or a
            cell.json is malformed.
    """
    paths = sorted(Path(root).glob("*/*/*/rep*/tasks.jsonl"))
    if not paths:
        raise ConfigurationError(f"No grid evidence (tasks.jsonl) under {root}.")
    cells = []
    for path in paths:
        directory = path.parent
        expected = _expected_tasks(directory)
        rows = _rows(path)
        if rows:
            cells.append(summarize(rows, expected_tasks=expected))
            continue
        cells.append(
            CellSummary(
                condition=directory.parents[2].name,
                route=directory.parents[1].name,
                planner=directory.parent.name,
                tasks=0,
                successes=0,
                gaps=0,
                gap_tasks=(),
                failed_tasks=(),
                model_calls=0,
                first_attempt_parse_failures=0,
                parse_retries=0,
                truncated_turns=0,
                refused_inputs=0,
                tool_errors=0,
                steps=0,
                batch_sizes=(),
                schema_calls=0,
                declined_calls=0,
                truncated_final_answers=0,
                placeholder_inputs=0,
                expected_tasks=expected if expected else None,
            )
        )
    return cells


def _worse(cells: Iterable[CellSummary]) -> Dict[CellKey, CellSummary]:
    """One summary per cell: the worse repetition (fewer successes, then more retries)."""
    chosen: Dict[CellKey, CellSummary] = {}
    for cell in cells:
        held = chosen.get(cell.key)
        if held is None or (cell.successes, -cell.parse_retries) < (
            held.successes,
            -held.parse_retries,
        ):
            chosen[cell.key] = cell
    return chosen


def _shown(value: Optional[int]) -> str:
    return "-" if value is None else str(value)


def render_summary(cells: Sequence[CellSummary]) -> str:
    """The per-cell SUMMARY table as Markdown, one row per (condition, route, planner)."""
    reps: Dict[CellKey, int] = {}
    for cell in cells:
        reps[cell.key] = reps.get(cell.key, 0) + 1
    lines = [
        "# Grid summary",
        "",
        "A cell run more than once is shown by its worse repetition. Gaps are "
        "tasks that ended on an operational provider failure (rate limit, "
        "timeout, connection, server error, quota, auth, open circuit); they "
        "are excluded from every "
        f"other column. A cell with more than {MAX_GAPS} gaps is incomplete. "
        "constrained is the calls that carried a response_schema of all calls; "
        "declined_calls are calls a declaring route could not constrain; "
        "truncated_final_answers are answers returned although the output "
        "budget cut them off; placeholder_inputs are tool calls whose input "
        "copies the Example call's placeholder, a dash when the copies could "
        "not be judged (the agent has no tool executor, or a tool's input has "
        "no JSON Schema).",
        "",
        "| condition | route | planner | reps | success | gaps | first-attempt "
        "parse failure rate | parse retries | truncated | refused | "
        "tool errors | steps | calls | batch sizes (max) | failed tasks | "
        "constrained | declined_calls | truncated_final_answers | "
        "placeholder_inputs |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, cell in sorted(_worse(cells).items()):
        scored = cell.tasks - cell.gaps
        batch_max = max(cell.batch_sizes) if cell.batch_sizes else 0
        status = " (incomplete)" if cell.incomplete else ""
        lines.append(
            f"| {cell.condition} | {cell.route} | {cell.planner} | {reps[key]} | "
            f"{cell.successes}/{scored}{status} | {cell.gaps} | "
            f"{cell.first_attempt_failure_rate:.2f} "
            f"({cell.first_attempt_parse_failures}/{cell.model_calls}) | "
            f"{cell.parse_retries} | {cell.truncated_turns} | "
            f"{cell.refused_inputs} | {cell.tool_errors} | "
            f"{cell.steps} | {cell.model_calls} | {batch_max} | "
            f"{', '.join(cell.failed_tasks) or '-'} | "
            f"{cell.schema_calls}/{cell.model_calls} | {cell.declined_calls} | "
            f"{cell.truncated_final_answers} | {_shown(cell.placeholder_inputs)} |"
        )
    return "\n".join(lines) + "\n"


def _compared(cell: CellSummary, excluded: Iterable[str]) -> Tuple[int, int, int]:
    """(successes, parse retries, steps) over the cell's tasks not in excluded."""
    skip = set(excluded)
    kept = [o for o in cell.outcomes if o.task_id not in skip]
    return (
        sum(1 for o in kept if o.success),
        sum(o.parse_retries for o in kept),
        sum(o.steps for o in kept),
    )


def _regressed(before: Tuple[int, int, int], after: Tuple[int, int, int]) -> bool:
    if after[0] < before[0] - SUCCESS_MARGIN:
        return True
    return after[0] == before[0] and after[1] > before[1] + RETRY_MARGIN


def render_diff(before: Sequence[CellSummary], after: Sequence[CellSummary]) -> str:
    """The DIFF table between two runs, matched by (route, planner), with a regression flag.

    The two runs may use different condition names (a baseline against a
    later condition); cells are matched on route and planner.
    """
    for side, cells in (("before", before), ("after", after)):
        conditions = sorted({cell.condition for cell in cells})
        if len(conditions) > 1:
            raise ConfigurationError(
                f"The {side} run holds conditions {', '.join(conditions)}; a DIFF "
                "compares one condition per run directory."
            )
    old = {(c.route, c.planner): c for c in _worse(before).values()}
    new = {(c.route, c.planner): c for c in _worse(after).values()}
    lines = [
        "# Grid diff",
        "",
        f"A cell regresses when its successes fall by more than {SUCCESS_MARGIN} "
        f"task(s), or its parse retries rise by more than {RETRY_MARGIN} at equal "
        "successes. An incomplete cell never gates.",
        "",
        "| route | planner | success before | success after | retries before | "
        "retries after | steps before | steps after | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(set(old) | set(new)):
        a: Optional[CellSummary] = old.get(key)
        b: Optional[CellSummary] = new.get(key)
        if a is None or b is None:
            lines.append(
                f"| {key[0]} | {key[1]} | "
                f"{a.successes if a else '-'} | {b.successes if b else '-'} | "
                f"{a.parse_retries if a else '-'} | {b.parse_retries if b else '-'} | "
                f"{a.steps if a else '-'} | {b.steps if b else '-'} | MISSING |"
            )
            continue
        # A task that is a gap on either side is left out of both.
        excluded = set(a.gap_tasks) | set(b.gap_tasks)
        was = _compared(a, excluded)
        now = _compared(b, excluded)
        if a.incomplete or b.incomplete:
            verdict = "incomplete"
        elif _regressed(was, now):
            verdict = "REGRESSED"
        else:
            verdict = "ok"
        lines.append(
            f"| {key[0]} | {key[1]} | {was[0]} | {now[0]} | {was[1]} | {now[1]} | "
            f"{was[2]} | {now[2]} | {verdict} |"
        )
    return "\n".join(lines) + "\n"


def write_report(root: Path, *, before: Optional[Path] = None) -> List[Path]:
    """Write SUMMARY.md under root, and DIFF.md when before names an earlier run.

    Returns:
        The paths written.
    """
    root = Path(root)
    cells = load_cells(root)
    written = [root / "SUMMARY.md"]
    written[0].write_text(render_summary(cells), encoding="utf-8")
    if before is not None:
        diff = root / "DIFF.md"
        diff.write_text(render_diff(load_cells(Path(before)), cells), encoding="utf-8")
        written.append(diff)
    return written
