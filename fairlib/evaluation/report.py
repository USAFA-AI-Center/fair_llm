"""Aggregate a grid's evidence into the per-cell SUMMARY table and a DIFF between two runs.

The report reads only the tasks.jsonl files the runner wrote. A cell is one
(condition, route, planner); a cell run more than once (a route that is not
deterministic at temperature 0) is reported by its worse repetition: fewer
successes, then more parse retries. A task whose run ended on a provider
failure is a gap: it is excluded from its cell's success and parse counts
and reported beside them, and a cell with more than MAX_GAPS gaps is marked
incomplete.

A cell regresses from one run to another when its successes fall by more
than SUCCESS_MARGIN tasks, or its parse retries rise by more than
RETRY_MARGIN while its successes are unchanged; tasks that are a gap in
either run are left out of both sides of that comparison.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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


@dataclass(frozen=True)
class CellSummary:
    """One cell's totals over its tasks (gaps excluded from every count but gaps)."""

    condition: str
    route: str
    planner: str
    repetition: int
    tasks: int
    successes: int
    gaps: int
    gap_tasks: Tuple[str, ...]
    failed_tasks: Tuple[str, ...]
    model_calls: int
    first_attempt_parse_failures: int
    parse_retries: int
    truncated_turns: int
    repaired_inputs: int
    refused_inputs: int
    tool_errors: int
    steps: int
    batch_sizes: Tuple[int, ...]
    prompt_tokens: int
    completion_tokens: int
    outcomes: Tuple[Tuple[str, bool, int, int], ...] = ()
    """(task_id, success, parse retries, steps) per non-gap task."""

    @property
    def key(self) -> CellKey:
        return (self.condition, self.route, self.planner)

    @property
    def incomplete(self) -> bool:
        return self.gaps > MAX_GAPS

    @property
    def first_attempt_failure_rate(self) -> float:
        """First-attempt parse failures per model call (every call is a plan call)."""
        return (
            self.first_attempt_parse_failures / self.model_calls
            if self.model_calls
            else 0.0
        )


def _rows(path: Path) -> List[Dict[str, object]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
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
        rows.append(row)
    return rows


def _int(row: Mapping[str, object], key: str) -> int:
    value = row.get(key, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def summarize(rows: Sequence[Mapping[str, object]]) -> CellSummary:
    """One cell's summary from its task rows."""
    if not rows:
        raise ConfigurationError("A cell with no task rows cannot be summarized.")
    first = rows[0]
    kept = [row for row in rows if not row.get("gap")]
    gaps = tuple(str(row.get("task_id")) for row in rows if row.get("gap"))
    batch: List[int] = []
    for row in kept:
        sizes = row.get("batch_sizes")
        if isinstance(sizes, list):
            batch.extend(size for size in sizes if isinstance(size, int))
    return CellSummary(
        condition=str(first.get("condition")),
        route=str(first.get("route")),
        planner=str(first.get("planner")),
        repetition=_int(first, "repetition"),
        tasks=len(rows),
        successes=sum(1 for row in kept if row.get("success") is True),
        gaps=len(gaps),
        gap_tasks=gaps,
        failed_tasks=tuple(
            str(row.get("task_id")) for row in kept if row.get("success") is not True
        ),
        model_calls=sum(_int(row, "model_calls") for row in kept),
        first_attempt_parse_failures=sum(
            _int(row, "first_attempt_parse_failures") for row in kept
        ),
        parse_retries=sum(_int(row, "parse_retries") for row in kept),
        truncated_turns=sum(_int(row, "truncated_turns") for row in kept),
        repaired_inputs=sum(_int(row, "repaired_inputs") for row in kept),
        refused_inputs=sum(_int(row, "refused_inputs") for row in kept),
        tool_errors=sum(_int(row, "tool_errors") for row in kept),
        steps=sum(_int(row, "steps") for row in kept),
        batch_sizes=tuple(batch),
        prompt_tokens=sum(_int(row, "prompt_tokens") for row in kept),
        completion_tokens=sum(_int(row, "completion_tokens") for row in kept),
        outcomes=tuple(
            (
                str(row.get("task_id")),
                row.get("success") is True,
                _int(row, "parse_retries"),
                _int(row, "steps"),
            )
            for row in kept
        ),
    )


def load_cells(root: Path) -> List[CellSummary]:
    """Every cell under root, one summary per repetition, in path order.

    Raises:
        ConfigurationError: When root holds no tasks.jsonl, or one is malformed.
    """
    paths = sorted(Path(root).glob("*/*/*/rep*/tasks.jsonl"))
    if not paths:
        raise ConfigurationError(f"No grid evidence (tasks.jsonl) under {root}.")
    cells = []
    for path in paths:
        rows = _rows(path)
        if rows:
            cells.append(summarize(rows))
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


def render_summary(cells: Sequence[CellSummary], *, title: str = "Grid summary") -> str:
    """The per-cell SUMMARY table as Markdown, one row per (condition, route, planner)."""
    reps: Dict[CellKey, int] = {}
    for cell in cells:
        reps[cell.key] = reps.get(cell.key, 0) + 1
    lines = [
        f"# {title}",
        "",
        "A cell run more than once is shown by its worse repetition. Gaps are "
        "tasks that ended on a provider failure; they are excluded from every "
        f"other column. A cell with more than {MAX_GAPS} gaps is incomplete.",
        "",
        "| condition | route | planner | reps | success | gaps | first-attempt "
        "parse failure rate | parse retries | truncated | repaired | refused | "
        "tool errors | steps | calls | batch sizes (max) | failed tasks |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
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
            f"{cell.repaired_inputs} | {cell.refused_inputs} | {cell.tool_errors} | "
            f"{cell.steps} | {cell.model_calls} | {batch_max} | "
            f"{', '.join(cell.failed_tasks) or '-'} |"
        )
    return "\n".join(lines) + "\n"


def _compared(cell: CellSummary, excluded: Iterable[str]) -> Tuple[int, int, int]:
    """(successes, parse retries, steps) over the cell's tasks not in excluded."""
    skip = set(excluded)
    kept = [o for o in cell.outcomes if o[0] not in skip]
    return (
        sum(1 for o in kept if o[1]),
        sum(o[2] for o in kept),
        sum(o[3] for o in kept),
    )


def _regressed(before: Tuple[int, int, int], after: Tuple[int, int, int]) -> bool:
    if after[0] < before[0] - SUCCESS_MARGIN:
        return True
    return after[0] == before[0] and after[1] > before[1] + RETRY_MARGIN


def render_diff(
    before: Sequence[CellSummary],
    after: Sequence[CellSummary],
    *,
    title: str = "Grid diff",
) -> str:
    """The DIFF table between two runs, matched by (route, planner), with a regression flag.

    The two runs may use different condition names (a baseline against a
    later condition); cells are matched on route and planner.
    """
    old = {(c.route, c.planner): c for c in _worse(before).values()}
    new = {(c.route, c.planner): c for c in _worse(after).values()}
    lines = [
        f"# {title}",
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
                f"{a.steps if a else '-'} | {b.steps if b else '-'} | unmatched |"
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
