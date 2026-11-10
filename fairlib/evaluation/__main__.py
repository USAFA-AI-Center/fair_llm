# <NOT_REVIEWED>
# fairlib/evaluation/__main__.py
"""Command line for the evaluation grid and the load instrument: python -m fairlib.evaluation.

run executes grid cells (route x planner over the task set, under one
condition's settings overlay) and writes each cell's evidence under
OUT/<condition>/<route>.<planner>/rep<k>; report writes SUMMARY.md (and
DIFF.md against an earlier run). load run measures one route under
concurrent calls, one cell (a level and an entry) at a time, and with a
baseline compares each gated cell to it; load merge folds repetitions into a
report and a baseline; load compare checks a run's cells against a baseline
again. The load commands exit 0 when every invariant holds and every gated
timing is inside the margin, 1 when a timing is outside it, 3 when an
invariant breaks, and 2 for refused input (an input file that cannot be read
or is not UTF-8, a fingerprint that differs from the baseline's, a
comparison against a baseline that measures no cell of a gated level, or a
declared concurrency floor that is neither a positive int nor None
included).

Progress goes to the log on stderr; results go to files.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.limits import exception_text, exception_type_name
from fairlib.core.log import get_logger
from fairlib.evaluation import _load_files as files
from fairlib.evaluation import load
from fairlib.evaluation.composition import (
    PLANNERS,
    GridRoutes,
    grid_builder,
    load_routes,
)
from fairlib.evaluation.conditions import CONDITIONS, applied, condition_by_name
from fairlib.evaluation.report import write_report
from fairlib.evaluation.runner import arun_cell, cell_directory
from fairlib.evaluation.tasks import select_tasks

logger = get_logger("fairlib.evaluation")


def _names(text: Optional[str]) -> Optional[List[str]]:
    if text is None:
        return None
    names = [name.strip() for name in text.split(",") if name.strip()]
    return names or None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fairlib.evaluation", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run grid cells and write their evidence")
    run.add_argument("--out", type=Path, required=True, help="evidence directory")
    run.add_argument(
        "--condition",
        default="C0",
        help="condition name, one of "
        f"{', '.join(condition.name for condition in CONDITIONS)} (default C0)",
    )
    run.add_argument("--routes", help="comma-separated route aliases (default all)")
    run.add_argument(
        "--planners",
        help=f"comma-separated planners (default all: {', '.join(PLANNERS)})",
    )
    run.add_argument("--tasks", help="comma-separated task ids (default all)")
    run.add_argument(
        "--repeat", type=int, default=1, help="repetitions per cell (default 1)"
    )
    run.add_argument(
        "--routes-file", type=Path, help="routes settings document (default packaged)"
    )
    run.add_argument(
        "--task-delay",
        type=float,
        default=0.0,
        help="seconds between tasks, for a route with a request quota",
    )
    run.add_argument(
        "--task-timeout",
        type=float,
        default=0.0,
        help="seconds a task's build, run and check may each take (0 = none)",
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the selection and write the plan file; build no model",
    )
    report = commands.add_parser("report", help="write SUMMARY.md (and DIFF.md)")
    report.add_argument("root", type=Path, help="evidence directory of a run")
    report.add_argument("--diff", type=Path, help="an earlier run to diff against")
    _load_parser(commands)
    return parser


def _load_parser(commands: argparse._SubParsersAction) -> None:
    measure = commands.add_parser(
        "load", help="measure one route under concurrent calls"
    )
    actions = measure.add_subparsers(dest="load_command", required=True)
    gated = ",".join(str(level) for level in load.GATED_LEVELS)
    run = actions.add_parser("run", help="run load cells and write their reports")
    run.add_argument("--routes-file", type=Path, required=True, help="routes document")
    run.add_argument("--route", required=True, help="the route alias to measure")
    run.add_argument("--levels", help="comma-separated concurrency levels")
    run.add_argument(
        "--entries",
        default=",".join(load.ENTRIES),
        help=f"comma-separated entries (default {','.join(load.ENTRIES)})",
    )
    run.add_argument(
        "--cell",
        action="append",
        default=[],
        help="one LEVEL:ENTRY cell to run, instead of --levels (repeatable)",
    )
    run.add_argument("--reps", type=int, default=1, help="repetitions per cell")
    run.add_argument("--out", type=Path, required=True, help="evidence directory")
    run.add_argument("--baseline", type=Path, help="a baseline file to compare to")
    run.add_argument(
        "--fingerprint",
        action="append",
        default=[],
        help="KEY=VALUE identifying the environment (repeatable)",
    )
    run.add_argument(
        "--latency-objective",
        type=float,
        default=load.LATENCY_OBJECTIVE_SECONDS,
        help="the p95 in seconds a sustained level stays within",
    )
    run.add_argument(
        "--gated-levels",
        default=gated,
        help=f"levels whose timings are compared (default {gated})",
    )
    merge = actions.add_parser(
        "merge", help="merge repetitions into a report and a baseline"
    )
    merge.add_argument("dirs", type=Path, nargs="+", help="evidence directories")
    merge.add_argument("--report", type=Path, required=True, help="Markdown report")
    merge.add_argument(
        "--write-baseline", type=Path, required=True, help="baseline file to write"
    )
    merge.add_argument(
        "--latency-objective",
        type=float,
        default=load.LATENCY_OBJECTIVE_SECONDS,
        help="the p95 in seconds a sustained level stays within",
    )
    compare = actions.add_parser("compare", help="compare a run to a baseline")
    compare.add_argument("dir", type=Path, help="evidence directory of a load run")
    compare.add_argument("--baseline", type=Path, required=True, help="baseline file")
    compare.add_argument(
        "--gated-levels",
        default=gated,
        help=f"levels whose timings are compared (default {gated})",
    )


def _levels(text: str, option: str) -> List[int]:
    levels: List[int] = []
    for name in _names(text) or []:
        # ASCII digits only: str.isdigit is true of superscripts, which int
        # refuses, and int reads other scripts' digits.
        if not (name.isascii() and name.isdigit()) or int(name) < 1:
            raise ConfigurationError(f"{option} takes positive integers; got {name!r}.")
        levels.append(int(name))
    if not levels:
        raise ConfigurationError(f"{option} names no level.")
    return levels


def _load_cells(args: argparse.Namespace) -> List[Tuple[int, str]]:
    if args.cell:
        if args.levels:
            raise ConfigurationError("Give --cell or --levels, not both.")
        cells: List[Tuple[int, str]] = []
        for text in args.cell:
            level, sep, entry = text.partition(":")
            if not sep or not entry:
                raise ConfigurationError(
                    f"--cell {text} names no entry; write LEVEL:ENTRY, the entries "
                    f"are {', '.join(load.ENTRIES)}."
                )
            cells.append((_levels(level, "--cell")[0], entry))
    elif args.levels:
        entries = _names(args.entries) or []
        cells = [
            (level, entry)
            for level in _levels(args.levels, "--levels")
            for entry in entries
        ]
    else:
        raise ConfigurationError("Give --levels or --cell.")
    unknown = sorted({entry for _, entry in cells} - set(load.ENTRIES))
    if unknown or not cells:
        raise ConfigurationError(
            f"Unknown entry {', '.join(unknown) or '(none)'}; the entries are "
            f"{', '.join(load.ENTRIES)}."
        )
    return cells


def _pairs(texts: Sequence[str]) -> Dict[str, str]:
    pairs: Dict[str, str] = {}
    for text in texts:
        key, sep, value = text.partition("=")
        if not sep or not key.strip():
            raise ConfigurationError(f"--fingerprint takes KEY=VALUE; got {text!r}.")
        pairs[key.strip()] = value.strip()
    return pairs


def _report_verdict(code: int, lines: Sequence[str]) -> int:
    for line in lines:
        logger.error("%s", line)
    logger.info(
        "load verdict: %s",
        {0: "pass", 1: "timing outside the margin", 3: "invariant breach"}[code],
    )
    return code


async def _load_run(args: argparse.Namespace) -> int:
    cells = _load_cells(args)
    if args.reps < 1:
        raise ConfigurationError("--reps must be at least 1.")
    marks = _pairs(args.fingerprint)
    gated = _levels(args.gated_levels, "--gated-levels")
    baseline = files.read_baseline(args.baseline) if args.baseline else None
    model = GridRoutes(load_routes(args.routes_file)).route(args.route)
    reports: List[load.LoadReport] = []
    for level, entry in cells:
        for _ in range(args.reps):
            profile = load.LoadProfile(concurrency=level, entry=entry)
            report = await load.run_load(
                model, profile, route=args.route, fingerprint=marks
            )
            path = files.write_cell(args.out, report)
            logger.info(
                "%s: %d calls, %.2f replies/s, p95 %s s, outcomes %s",
                path.name,
                report.calls,
                report.throughput_rps,
                files.seconds(report.latency_p95_s),
                files.outcome_text(report.outcomes),
            )
            reports.append(report)
    for line in files.capacity_lines(reports, args.latency_objective):
        logger.info("%s", line)
    return _report_verdict(*files.verdict(reports, baseline, gated))


def _load_merge(args: argparse.Namespace) -> int:
    merged = files.merge(files.read_cells(args.dirs))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        files.render(merged, args.latency_objective), encoding="utf-8"
    )
    files.write_baseline(args.write_baseline, merged)
    logger.info("wrote %s and %s", args.report, args.write_baseline)
    return _report_verdict(*files.verdict(merged, None, ()))


def _load_compare(args: argparse.Namespace) -> int:
    reports = files.read_cells([args.dir])
    baseline = files.read_baseline(args.baseline)
    gated = _levels(args.gated_levels, "--gated-levels")
    return _report_verdict(*files.verdict(reports, baseline, gated))


# The transport loggers that write one INFO line per request; a load run
# sends thousands, so the command quiets them for its own length.
_TRANSPORT_LOGGERS = ("httpx", "httpcore")


def _load(args: argparse.Namespace) -> int:
    quieted = [logging.getLogger(name) for name in _TRANSPORT_LOGGERS]
    levels = [quiet.level for quiet in quieted]
    for quiet in quieted:
        quiet.setLevel(logging.WARNING)
    try:
        return _load_command(args)
    finally:
        for quiet, level in zip(quieted, levels):
            quiet.setLevel(level)


def _load_command(args: argparse.Namespace) -> int:
    try:
        if args.load_command == "merge":
            return _load_merge(args)
        if args.load_command == "compare":
            return _load_compare(args)
        return asyncio.run(_load_run(args))
    except ConfigurationError:
        raise
    except FairlibError as exc:
        # A route that cannot be built or reached is refused input, never a
        # timing or an invariant verdict.
        raise ConfigurationError(
            f"the load run could not start: {exception_type_name(exc)}: "
            f"{exception_text(exc)}"
        ) from exc


async def _run(args: argparse.Namespace) -> int:
    condition = condition_by_name(args.condition)
    grid = GridRoutes(load_routes(args.routes_file))
    routes = _names(args.routes) or list(grid.route_names)
    unknown = sorted(set(routes) - set(grid.route_names))
    if unknown:
        raise ConfigurationError(
            f"Unknown route(s) {', '.join(unknown)}; the routes are "
            f"{', '.join(grid.route_names)}."
        )
    planners = _names(args.planners) or list(PLANNERS)
    unknown = sorted(set(planners) - set(PLANNERS))
    if unknown:
        raise ConfigurationError(
            f"Unknown planner(s) {', '.join(unknown)}; the planners are "
            f"{', '.join(PLANNERS)}."
        )
    if args.repeat < 1:
        raise ConfigurationError("--repeat must be at least 1.")
    tasks = select_tasks(_names(args.tasks))
    # Every cell's label is checked before the plan file is written.
    for route in routes:
        for planner_name in planners:
            cell_directory(
                args.out, f"{route}.{planner_name}", condition=condition.name
            )
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {
        "condition": condition.name,
        "overlay": dict(condition.overlay),
        "routes": routes,
        "planners": planners,
        "tasks": [task.task_id for task in tasks],
        "repeat": args.repeat,
        "task_delay_seconds": args.task_delay,
        "task_timeout_seconds": args.task_timeout,
    }
    (args.out / f"plan_{condition.name}_{'_'.join(routes)}.json").write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf-8"
    )
    if args.dry_run:
        logger.info(
            "dry run: %d cell(s) x %d task(s) validated",
            len(routes) * len(planners) * args.repeat,
            len(tasks),
        )
        return 0
    for route in routes:
        llm = grid.route(route)
        # The route's capability record; a route that does not declare it
        # runs every planner on the text path.
        logger.info(
            "route %s %s response_schema",
            route,
            "declares"
            if "response_schema" in llm.get_model_capabilities().generation_options
            else "does not declare",
        )
        for planner_name in planners:
            builder = grid_builder(llm, planner_name)
            for repetition in range(1, args.repeat + 1):
                # The condition's overlay is entered before the cell's
                # evidence is touched, so a refused overlay leaves it as it was.
                with applied(condition):
                    cell = await arun_cell(
                        builder,
                        tasks,
                        out_dir=args.out,
                        label=f"{route}.{planner_name}",
                        condition=condition.name,
                        repetition=repetition,
                        task_delay_seconds=args.task_delay,
                        task_timeout_seconds=args.task_timeout,
                    )
                logger.info(
                    "cell %s: %d/%d", cell.directory, cell.successes, len(cell.tasks)
                )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; returns the process exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        if args.command == "report":
            for path in write_report(args.root, before=args.diff):
                logger.info("wrote %s", path)
            return 0
        if args.command == "load":
            return _load(args)
        return asyncio.run(_run(args))
    except ConfigurationError as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
