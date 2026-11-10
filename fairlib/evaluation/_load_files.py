# <NOT_REVIEWED>
# fairlib/evaluation/_load_files.py
"""The files of the load command line: cells, baselines, the merge and the report.

python -m fairlib.evaluation load writes each run of a cell as
cells/<level>-<entry>-rep<k>.json (the LoadReport) beside a .jsonl of its
calls, merges repetitions into one report per cell, writes and reads the
baseline file, decides a run's exit code against a baseline, and renders
the Markdown report with each route's capacity. Private to the evaluation
package: the public surface is run_load, LoadProfile and LoadReport.
"""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.json_utils import read_json_strict
from fairlib.core.limits import exception_text
from fairlib.evaluation.load import BASELINE_FORMAT, LoadReport

_SPREAD_METRICS = ("throughput_rps", "latency_p95_s", "latency_p99_s")


def _cell_stem(report: LoadReport) -> str:
    return f"{report.level}-{report.entry}"


def write_cell(out: Path, report: LoadReport) -> Path:
    """Write report as out/cells/<level>-<entry>-rep<k>.json and its calls as .jsonl.

    k is one more than the highest repetition of that cell already there,
    so runs into one directory accumulate repetitions.
    """
    cells = out / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    stem = _cell_stem(report)
    taken = [
        int(path.stem.rsplit("-rep", 1)[1])
        for path in cells.glob(f"{stem}-rep*.json")
        if path.stem.rsplit("-rep", 1)[1].isdigit()
    ]
    rep = max(taken, default=0) + 1
    path = cells / f"{stem}-rep{rep}.json"
    path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    lines = "".join(json.dumps(record) + "\n" for record in report.records)
    path.with_suffix(".jsonl").write_text(lines, encoding="utf-8")
    return path


def _read_json(path: Path) -> object:
    """The one JSON value in the file at path.

    Raises:
        ConfigurationError: When the file cannot be read (missing, a
            directory, not permitted), is not UTF-8, or is not one JSON
            value; the message names the path.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigurationError(f"{path} is not UTF-8 text.") from exc
    except OSError as exc:
        raise ConfigurationError(
            f"{path} cannot be read: {exception_text(exc)}"
        ) from exc
    try:
        return read_json_strict(text)
    except FairlibError as exc:
        raise ConfigurationError(
            f"{path} is not one JSON value: {exception_text(exc)}"
        ) from exc


def read_cells(directories: Iterable[Path]) -> List[LoadReport]:
    """Every cell report under each directory's cells/ folder.

    Raises:
        ConfigurationError: When a directory holds no cell, or a cell file
            is not a load report.
    """
    reports: List[LoadReport] = []
    for directory in directories:
        paths = sorted((directory / "cells").glob("*.json"))
        if not paths:
            raise ConfigurationError(f"No load cells under {directory / 'cells'}.")
        for path in paths:
            try:
                reports.append(LoadReport.from_dict(_read_json(path)))
            except ConfigurationError as exc:
                raise ConfigurationError(f"{path}: {exception_text(exc)}") from exc
    return reports


def read_baseline(path: Path) -> Dict[Tuple[str, str, int], LoadReport]:
    """The baseline's cells by (route, entry, level).

    Raises:
        ConfigurationError: When the file is not a baseline.
    """
    data = _read_json(path)
    if (
        not isinstance(data, dict)
        or data.get("format") != BASELINE_FORMAT
        or data.get("version") != 1
        or not isinstance(data.get("cells"), list)
    ):
        raise ConfigurationError(f"{path} is not a version 1 {BASELINE_FORMAT} file.")
    cells: Dict[Tuple[str, str, int], LoadReport] = {}
    for item in data["cells"]:
        report = LoadReport.from_dict(item)
        cells[(report.route, report.entry, report.level)] = report
    return cells


def verdict(
    reports: Sequence[LoadReport],
    baseline: Optional[Mapping[Tuple[str, str, int], LoadReport]],
    gated_levels: Sequence[int],
) -> Tuple[int, List[str]]:
    """The exit code of a run or comparison, and the lines that explain it.

    3 when any report breaks an invariant; else 1 when a gated cell has a
    baseline and every repetition of it falls outside the margin; else 0.
    With a baseline, every gated level is measured: a comparison that
    holds no report of a gated level is refused, never a pass.

    Raises:
        ConfigurationError: When a baseline is given and a gated level has
            no report among reports (the message names the levels), a
            gated cell has no baseline cell, or a fingerprint differs from
            its baseline's.
    """
    lines: List[str] = []
    for report in reports:
        for breach in report.invariant_breaches:
            lines.append(
                f"{report.route} {report.entry} level {report.level}: {breach}"
            )
    breached = bool(lines)
    timing = False
    if baseline is not None:
        measured = {report.level for report in reports}
        missing = [str(level) for level in gated_levels if level not in measured]
        if missing:
            plural = "s" if len(missing) > 1 else ""
            raise ConfigurationError(
                f"No cell of gated level{plural} {', '.join(missing)} is in the "
                "run, so the baseline compares nothing there; run that level, or "
                "name the levels to gate with --gated-levels."
            )
        groups: Dict[Tuple[str, str, int], List[LoadReport]] = {}
        for report in reports:
            if report.level in gated_levels:
                key = (report.route, report.entry, report.level)
                groups.setdefault(key, []).append(report)
        for key, group in sorted(groups.items()):
            base = baseline.get(key)
            if base is None:
                raise ConfigurationError(
                    f"The baseline has no cell for {key[0]} {key[1]} level {key[2]}."
                )
            findings = [report.compare(base) for report in group]
            if all(findings):
                timing = True
                for finding in findings[-1]:
                    lines.append(f"{key[0]} {key[1]} level {key[2]}: {finding}")
    return (3 if breached else 1 if timing else 0), lines


def merge(reports: Sequence[LoadReport]) -> List[LoadReport]:
    """One report per (route, entry, level): the median of its repetitions.

    The counts come from the repetition with the median throughput; the
    timings are medians; spread is each timing's coefficient of variation
    across the repetitions; invariant_breaches collects every repetition's.

    Raises:
        ConfigurationError: When the repetitions of a cell differ in fingerprint.
    """
    groups: Dict[Tuple[str, str, int], List[LoadReport]] = {}
    for report in reports:
        groups.setdefault((report.route, report.entry, report.level), []).append(report)
    merged: List[LoadReport] = []
    for key, group in sorted(groups.items()):
        if any(report.fingerprint != group[0].fingerprint for report in group):
            raise ConfigurationError(
                f"The repetitions of {key[0]} {key[1]} level {key[2]} differ in fingerprint."
            )
        ordered = sorted(group, key=lambda report: report.throughput_rps)
        middle = ordered[(len(ordered) - 1) // 2]

        def median(name: str) -> Optional[float]:
            values = [getattr(r, name) for r in group if getattr(r, name) is not None]
            return float(statistics.median(values)) if values else None

        spread: Dict[str, float] = {}
        for name in _SPREAD_METRICS:
            values = [getattr(r, name) for r in group if getattr(r, name) is not None]
            mean = statistics.fmean(values) if values else 0.0
            if len(values) > 1 and mean > 0:
                spread[name] = statistics.pstdev(values) / mean
        breaches = tuple(dict.fromkeys(b for r in group for b in r.invariant_breaches))
        merged.append(
            LoadReport(
                route=key[0],
                entry=key[1],
                level=key[2],
                calls=middle.calls,
                outcomes=middle.outcomes,
                duration_s=median("duration_s") or 0.0,
                throughput_rps=median("throughput_rps") or 0.0,
                latency_p50_s=median("latency_p50_s"),
                latency_p95_s=median("latency_p95_s"),
                latency_p99_s=median("latency_p99_s"),
                ttft_p50_s=median("ttft_p50_s"),
                ttft_p95_s=median("ttft_p95_s"),
                ttft_simulated=middle.ttft_simulated,
                peak_in_flight=middle.peak_in_flight,
                declared_floor=middle.declared_floor,
                events=middle.events,
                spent_usd=middle.spent_usd,
                owed_usd=middle.owed_usd,
                reserved_usd=middle.reserved_usd,
                invariant_breaches=breaches,
                fingerprint=middle.fingerprint,
                reps=sum(report.reps for report in group),
                spread=spread,
            )
        )
    return merged


def write_baseline(path: Path, reports: Sequence[LoadReport]) -> None:
    data = {
        "format": BASELINE_FORMAT,
        "version": 1,
        "cells": [report.to_dict() for report in reports],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def seconds(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.3f}"


def outcome_text(outcomes: Mapping[str, int]) -> str:
    return ", ".join(f"{kind} {n}" for kind, n in sorted(outcomes.items())) or "none"


def capacity_lines(reports: Sequence[LoadReport], objective_s: float) -> List[str]:
    """What each route and entry sustains, where its throughput stops growing, and past it.

    Sustained is the highest level whose p95 is within objective_s with no
    typed error; when every level is, saturation is not reached at the
    highest. The knee is the lowest level whose throughput is within 10% of
    the highest. Each level past the knee says what happens there: typed
    refusal, naming the kinds, when a call failed typed, otherwise calls
    queue, with the p95 against the knee's; and a level above the declared
    floor is named.
    """
    lines: List[str] = []
    groups: Dict[Tuple[str, str], List[LoadReport]] = {}
    for report in reports:
        groups.setdefault((report.route, report.entry), []).append(report)
    for (route, entry), group in sorted(groups.items()):
        group = sorted(group, key=lambda report: report.level)
        top = group[-1].level
        within = [
            r
            for r in group
            if r.latency_p95_s is not None
            and r.latency_p95_s <= objective_s
            and r.typed_errors == 0
        ]
        if not within:
            sustained = (
                f"no level is sustained (p95 within {objective_s:g} s, no typed error)"
            )
        elif len(within) == len(group):
            sustained = f"sustained {top}; saturation not reached at {top}"
        else:
            sustained = (
                f"sustained {within[-1].level} (p95 within {objective_s:g} s, "
                "no typed error)"
            )
        best = max(r.throughput_rps for r in group)
        knee = next(r for r in group if r.throughput_rps >= 0.9 * best)
        lines.append(
            f"- {route} {entry}: {sustained}. Throughput knee at level {knee.level} "
            f"({knee.throughput_rps:.2f}/s; the highest is {best:.2f}/s)."
        )
        for report in group:
            if report.level <= knee.level:
                continue
            held = (
                "every call ended in a reply or a typed error"
                if not report.invariant_breaches
                else "invariants broken: " + "; ".join(report.invariant_breaches)
            )
            if report.typed_errors:
                refusals = {k: n for k, n in report.outcomes.items() if k != "reply"}
                past = (
                    f"typed refusal ({outcome_text(refusals)}), p95 "
                    f"{seconds(report.latency_p95_s)} s"
                )
            else:
                past = (
                    f"calls queue (p95 {seconds(report.latency_p95_s)} s against "
                    f"{seconds(knee.latency_p95_s)} s at the knee)"
                )
            lines.append(
                f"  - level {report.level}: {past}, outcomes "
                f"{outcome_text(report.outcomes)}; {held}."
            )
        for report in group:
            if (
                report.declared_floor is not None
                and report.level > report.declared_floor
            ):
                lines.append(
                    f"  - level {report.level} exceeds the declared floor of "
                    f"{report.declared_floor}."
                )
    return lines


def render(reports: Sequence[LoadReport], objective_s: float) -> str:
    """The Markdown report of merged cells: one table row per cell, then capacity."""
    lines = [
        "# Load report",
        "",
        f"Written {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. "
        "Each row is the median of its repetitions; spread is the coefficient of "
        "variation of throughput and p95 across them. Latency is over replies, "
        "in seconds; TTFT is the time to the first content of a stream.",
        "",
    ]
    # The pairs every cell shares; a pair that differs per cell (calls) is
    # in the table.
    shared = set(reports[0].fingerprint.items()) if reports else set()
    for report in reports[1:]:
        shared &= set(report.fingerprint.items())
    lines.append("Fingerprint: " + ", ".join(f"{k}={v}" for k, v in sorted(shared)))
    floors = sorted({str(r.declared_floor) for r in reports})
    lines.append(f"Declared guaranteed_concurrent_calls: {', '.join(floors)}")
    lines += [
        "",
        "| route | entry | level | reps | calls | outcomes | throughput/s | p50 | p95 "
        "| p99 | TTFT p50 | TTFT p95 | peak in flight | spread tput / p95 | invariants |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(reports, key=lambda r: (r.route, r.entry, r.level)):
        ttft50 = "simulated" if r.ttft_simulated else seconds(r.ttft_p50_s)
        ttft95 = "simulated" if r.ttft_simulated else seconds(r.ttft_p95_s)
        spread = (
            f"{r.spread.get('throughput_rps', 0.0):.1%} / "
            f"{r.spread.get('latency_p95_s', 0.0):.1%}"
        )
        held = "held" if not r.invariant_breaches else "; ".join(r.invariant_breaches)
        lines.append(
            f"| {r.route} | {r.entry} | {r.level} | {r.reps} | {r.calls} "
            f"| {outcome_text(r.outcomes)} | {r.throughput_rps:.2f} "
            f"| {seconds(r.latency_p50_s)} | {seconds(r.latency_p95_s)} "
            f"| {seconds(r.latency_p99_s)} | {ttft50} | {ttft95} "
            f"| {r.peak_in_flight} | {spread} | {held} |"
        )
    lines += ["", "## Capacity", ""]
    lines += capacity_lines(reports, objective_s)
    return "\n".join(lines) + "\n"
