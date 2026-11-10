# <NOT_REVIEWED>
# fairlib/evaluation/report.py
"""Aggregate an evaluation's evidence into the per-cell SUMMARY table and a DIFF between two runs.

The report reads only the tasks.jsonl and cell.json files the runner wrote,
at the two depths its layout has (label/rep<k> and condition/label/rep<k>),
and refuses a row with a missing or ill-typed field, a label, condition or
task_id that is not a plain name, a task_id repeated within a cell, or an
identity that disagrees with the directory the row is in. Evidence is read
only from regular files under the root, without following any link on the
way (a link, a pipe or a directory in place of an evidence file is
refused), and SUMMARY.md and DIFF.md are written whole, replacing a link
at their path rather than writing through it. A cell is one (label, condition), the condition
None for a cell run without one; a cell run more than once (a route that is not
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
import os
import re
import stat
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
from fairlib.core.limits import bounded
from fairlib.core.persistence import read_capped, write_text_atomic
from fairlib.core.safe_files import open_under
from fairlib.core.types import plain_name
from fairlib.evaluation.runner import cell_directory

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

CellKey = Tuple[str, Optional[str]]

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

_IDENTITY_KEYS = ("label", "condition", "repetition")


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

    label: str
    condition: Optional[str]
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
        return (self.label, self.condition)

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


def _evidence_bytes(root: Path, path: Path, *, missing_ok: bool) -> Optional[bytes]:
    """The bytes of the evidence file path under root, read without following a link.

    The file is opened through open_under and must be a regular file; it
    is read under limits.persistence.max_document_bytes (0, the default,
    reads everything). None only when missing_ok and nothing is at path.

    Raises:
        ConfigurationError: When path, or a directory on the way to it, is
            a link, path is not a regular file or cannot be read, or the
            file is longer than the cap.
    """
    fd = open_under(root, path.relative_to(root).as_posix())
    if fd is None:
        if missing_ok and not os.path.lexists(path):
            return None
        raise ConfigurationError(
            f"{path} is a link, a special file or unreadable; evidence is read "
            f"only from regular files under {root}."
        )
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ConfigurationError(
                f"{path} is not a regular file; evidence is read only from "
                f"regular files under {root}."
            )
        return read_capped(fd, str(path))
    finally:
        os.close(fd)


def _evidence_text(root: Path, path: Path, *, missing_ok: bool) -> Optional[str]:
    """The text of an evidence file (_evidence_bytes); one not UTF-8 is malformed.

    Raises:
        ConfigurationError: When _evidence_bytes refuses the file, or its
            bytes are not strict UTF-8.
    """
    data = _evidence_bytes(root, path, missing_ok=missing_ok)
    if data is None:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigurationError(f"{path} is not UTF-8 text") from exc


def _rows(root: Path, path: Path) -> List[Dict[str, object]]:
    rows = []
    text = _evidence_text(root, path, missing_ok=False) or ""
    for number, line in enumerate(text.splitlines(), 1):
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


def _is_plain(value: object) -> bool:
    try:
        plain_name(value, "A name")
    except ConfigurationError:
        return False
    return True


def _check_row(row: Mapping[str, object], where: str) -> None:
    """Refuse a task row with a missing or ill-typed field, naming where and which.

    label and task_id are plain names, and condition is a plain name or
    None: they are path components and table text.
    """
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
    problems += [key for key in ("label", "task_id") if not _is_plain(row.get(key))]
    if "condition" not in row or not (
        row["condition"] is None or _is_plain(row["condition"])
    ):
        problems.append("condition")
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
        ConfigurationError: When there are no rows, the rows name more than
            one cell, or they name one task_id twice (the DIFF is keyed by
            it).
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
    seen: set[object] = set()
    for row in rows:
        if row["task_id"] in seen:
            raise ConfigurationError(
                f"Task rows of the cell {identity} name "
                f"{bounded(str(row['task_id']), 80)} twice; "
                "a cell runs every task once."
            )
        seen.add(row["task_id"])
    kept = [row for row in rows if not row["gap"]]
    batch: List[int] = []
    for row in kept:
        sizes = row["batch_sizes"]
        if isinstance(sizes, list):
            batch.extend(size for size in sizes if _is_int(size))
    condition = first["condition"]
    return CellSummary(
        label=str(first["label"]),
        condition=None if condition is None else str(condition),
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


def _expected_tasks(root: Path, directory: Path) -> Optional[int]:
    """The task count cell.json records, or None when the cell never finished.

    Nothing at cell.json is a cell that never finished; a link, a pipe or a
    directory there is refused (_evidence_bytes).
    """
    path = directory / "cell.json"
    text = _evidence_text(root, path, missing_ok=True)
    if text is None:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"{path} is not JSON: {exc.msg}") from exc
    tasks = data.get("tasks") if isinstance(data, dict) else None
    if not _is_int(tasks):
        raise ConfigurationError(f"{path} records no task count.")
    return tasks if isinstance(tasks, int) else None


_REPETITION_DIRECTORY = re.compile(r"rep([1-9][0-9]*)")


def _directory_identity(root: Path, directory: Path) -> Tuple[str, Optional[str], int]:
    """The (label, condition, repetition) a cell directory under root names.

    The identity is read from the path: label/rep<k> has no condition,
    condition/label/rep<k> has one.

    Raises:
        ConfigurationError: When the last part is not rep<k> (k at least 1,
            no leading zero), or a name is not one the runner writes
            (cell_directory: a plain name, never a report file's name).
    """
    parts = directory.relative_to(root).parts
    matched = _REPETITION_DIRECTORY.fullmatch(parts[-1])
    if matched is None:
        raise ConfigurationError(
            f"A directory under {root} is not a cell directory: its last part "
            f"{bounded(repr(parts[-1]), 80)} is not rep<k>."
        )
    label = parts[-2]
    condition = parts[0] if len(parts) == 3 else None
    repetition = int(matched.group(1))
    cell_directory(root, label, condition=condition, repetition=repetition)
    return (label, condition, repetition)


def load_cells(root: Path) -> List[CellSummary]:
    """Every cell under root, one summary per repetition, in path order.

    A cell whose tasks.jsonl holds no rows (it stopped before its first
    task finished) is summarized from its path as an empty, incomplete cell.

    Raises:
        ConfigurationError: When root holds no tasks.jsonl; a row or a
            cell.json is malformed; a directory is not one the runner writes
            (_directory_identity); or a row names a cell other than its
            directory's.
    """
    root = Path(root)
    # The two depths cannot match the same file.
    paths = sorted(
        [*root.glob("*/rep*/tasks.jsonl"), *root.glob("*/*/rep*/tasks.jsonl")]
    )
    if not paths:
        raise ConfigurationError(f"No evaluation evidence (tasks.jsonl) under {root}.")
    cells = []
    for path in paths:
        directory = path.parent
        identity = _directory_identity(root, directory)
        expected = _expected_tasks(root, directory)
        rows = _rows(root, path)
        for row in rows:
            named = tuple(row[key] for key in _IDENTITY_KEYS)
            if named != identity:
                raise ConfigurationError(
                    f"{path} holds a row for the cell {named}, but its directory "
                    f"is the cell {identity}."
                )
        if rows:
            cells.append(summarize(rows, expected_tasks=expected))
            continue
        label, condition, _ = identity
        cells.append(
            CellSummary(
                label=label,
                condition=condition,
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


def _shown(value: object) -> str:
    return "-" if value is None else str(value)


def _order(key: CellKey) -> Tuple[str, bool, str]:
    """A sort key for cells: by label, then a cell without a condition first."""
    return (key[0], key[1] is not None, key[1] or "")


def render_summary(cells: Sequence[CellSummary]) -> str:
    """The per-cell SUMMARY table as Markdown, one row per (label, condition)."""
    reps: Dict[CellKey, int] = {}
    for cell in cells:
        reps[cell.key] = reps.get(cell.key, 0) + 1
    lines = [
        "# Evaluation summary",
        "",
        "condition is the name of the variant a cell ran, a dash for none. "
        "A cell run more than once is shown by its worse repetition. Gaps are "
        "tasks that ended on an operational provider failure (rate limit, "
        "timeout, connection, server error, quota, auth, open circuit); they "
        "are excluded from every "
        f"other column. A cell with more than {MAX_GAPS} gaps is incomplete. "
        "first-attempt parse failure rate is the first-attempt parse failures "
        "per model call; parse retries are the turns asked again after a parse "
        "failure; truncated is the turns that failed to parse because the output "
        "budget cut them off; refused is the tool calls whose input failed "
        "validation, tool errors the other failed tool calls; steps are agent "
        "steps and calls model calls; batch sizes (max) is the most tool calls "
        "one turn scheduled; failed tasks are the ids of the tasks scored and "
        "not successful. "
        "constrained is the calls that carried a response_schema of all calls; "
        "declined_calls are calls a declaring route could not constrain; "
        "truncated_final_answers are answers returned although the output "
        "budget cut them off; placeholder_inputs are tool calls whose input "
        "copies the Example call's placeholder, a dash when the copies could "
        "not be judged (the agent has no tool executor, or a tool's input has "
        "no JSON Schema).",
        "",
        "| label | condition | reps | success | gaps | first-attempt "
        "parse failure rate | parse retries | truncated | refused | "
        "tool errors | steps | calls | batch sizes (max) | failed tasks | "
        "constrained | declined_calls | truncated_final_answers | "
        "placeholder_inputs |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, cell in sorted(_worse(cells).items(), key=lambda item: _order(item[0])):
        scored = cell.tasks - cell.gaps
        batch_max = max(cell.batch_sizes) if cell.batch_sizes else 0
        status = " (incomplete)" if cell.incomplete else ""
        lines.append(
            f"| {cell.label} | {_shown(cell.condition)} | {reps[key]} | "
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
    """The DIFF table between two runs, matched by label, with a regression flag.

    The two runs may use different condition names (a baseline against a
    later condition); cells are matched on label. Each run holds one
    condition, a run without one counting as its own.
    """
    for side, cells in (("before", before), ("after", after)):
        conditions = sorted(
            {cell.condition for cell in cells}, key=lambda name: _order(("", name))
        )
        if len(conditions) > 1:
            raise ConfigurationError(
                f"The {side} run holds conditions "
                f"{', '.join(_shown(name) for name in conditions)}; a DIFF "
                "compares one condition per run directory."
            )
    old = {c.label: c for c in _worse(before).values()}
    new = {c.label: c for c in _worse(after).values()}
    lines = [
        "# Evaluation diff",
        "",
        f"A cell regresses when its successes fall by more than {SUCCESS_MARGIN} "
        f"task(s), or its parse retries rise by more than {RETRY_MARGIN} at equal "
        "successes. An incomplete cell never gates.",
        "",
        "| label | success before | success after | retries before | "
        "retries after | steps before | steps after | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(set(old) | set(new)):
        a: Optional[CellSummary] = old.get(key)
        b: Optional[CellSummary] = new.get(key)
        if a is None or b is None:
            lines.append(
                f"| {key} | "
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
            f"| {key} | {was[0]} | {now[0]} | {was[1]} | {now[1]} | "
            f"{was[2]} | {now[2]} | {verdict} |"
        )
    return "\n".join(lines) + "\n"


def write_report(root: Path, *, before: Optional[Path] = None) -> List[Path]:
    """Write SUMMARY.md under root, and DIFF.md when before names an earlier run.

    Each file is written whole (write_text_atomic): a link at its path is
    replaced by the file, and the file it named is left as it was.

    Returns:
        The paths written.
    """
    root = Path(root)
    cells = load_cells(root)
    written = [
        write_text_atomic(root / "SUMMARY.md", render_summary(cells), mode=0o666)
    ]
    if before is not None:
        diff = render_diff(load_cells(Path(before)), cells)
        written.append(write_text_atomic(root / "DIFF.md", diff, mode=0o666))
    return written
