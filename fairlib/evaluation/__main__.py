"""Command line for the evaluation grid: python -m fairlib.evaluation run|report.

run executes cells (route x planner x condition over the task set) and
writes their evidence; report writes SUMMARY.md (and DIFF.md against an
earlier run). Progress goes to the log on stderr; results go to files.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from fairlib.core.errors import ConfigurationError
from fairlib.core.log import get_logger
from fairlib.evaluation.composition import PLANNERS, GridComposition, load_routes
from fairlib.evaluation.conditions import CONDITIONS, condition_by_name
from fairlib.evaluation.report import write_report
from fairlib.evaluation.runner import run_cell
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
        help="seconds one task run may take before it is a timed-out miss (0 = none)",
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the selection and write the plan file; build no model",
    )
    report = commands.add_parser("report", help="write SUMMARY.md (and DIFF.md)")
    report.add_argument("root", type=Path, help="evidence directory of a run")
    report.add_argument("--diff", type=Path, help="an earlier run to diff against")
    return parser


async def _run(args: argparse.Namespace) -> int:
    condition = condition_by_name(args.condition)
    composition = GridComposition(load_routes(args.routes_file))
    routes = _names(args.routes) or list(composition.route_names)
    unknown = sorted(set(routes) - set(composition.route_names))
    if unknown:
        raise ConfigurationError(
            f"Unknown route(s) {', '.join(unknown)}; the routes are "
            f"{', '.join(composition.route_names)}."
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
        llm = composition.route(route)
        for planner_name in planners:
            for repetition in range(1, args.repeat + 1):
                cell = await run_cell(
                    composition,
                    llm,
                    route=route,
                    planner_name=planner_name,
                    condition=condition,
                    tasks=tasks,
                    out_dir=args.out,
                    repetition=repetition,
                    task_delay_seconds=args.task_delay,
                    task_timeout_seconds=args.task_timeout,
                )
                logger.info(
                    "cell %s/%s/%s rep%d: %d/%d",
                    condition.name,
                    route,
                    planner_name,
                    repetition,
                    cell.successes,
                    len(cell.tasks),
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
        return asyncio.run(_run(args))
    except ConfigurationError as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
