#!/usr/bin/env python3
# scripts/pyright_baseline.py
"""Hold pyright's errors on fairlib/ and tests/ to a committed, ratcheting baseline.

The check runs pyright in standard mode with this interpreter, using the
tool.pyright table in pyproject.toml, keeps error-severity diagnostics, and
reduces each to a key of repo-relative path, rule and message, with whitespace
collapsed and line and column dropped, so a key survives edits that only move
code. The multiset of keys must equal scripts/pyright-baseline.txt: a new error
or a higher count is new debt, and a missing entry or a lower count is a fix
the file has not recorded yet. Any error under fairlib/core/interfaces/ or in
fairlib/__init__.py fails regardless of the file, because that surface stays
clean.

With --update the file is rewritten to record fixes. Adding an entry also needs
--accept-new, so growth is a deliberate, visible diff; while any contract-layer
error exists nothing is written. The check-verifytypes subcommand reads a
pyright --verifytypes JSON report and confirms that the package inside a given
venv ships its py.typed marker, then prints the completeness score; with
--floor it also refuses a score below the committed floor
(scripts/pyright-floor.txt), which is raised by hand as completeness improves
and never lowered.

Exit codes: 0 pass, 1 gate failure, 2 unusable input (pyright produced no
usable report, or the baseline file is missing or malformed).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_FILE = Path(__file__).resolve().parent / "pyright-baseline.txt"
FLOOR_FILE = Path(__file__).resolve().parent / "pyright-floor.txt"
CONTRACT_PREFIX = "fairlib/core/interfaces/"
CONTRACT_FILE = "fairlib/__init__.py"
HEADER = (
    "# pyright standard-mode errors on fairlib/ and tests/. One entry per line:\n"
    "# count, path, rule and message, separated by tabs. Record fixes with\n"
    "# python scripts/pyright_baseline.py --update\n"
)
NO_MARKER = "No py.typed file found"

Key = tuple[str, str, str]


def load_json(text: str) -> tuple[object | None, str | None]:
    """Parse a JSON report. Returns (data, error_message)."""
    if not text.strip():
        return None, "the JSON report is empty"
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, f"the JSON report is not valid JSON: {exc}"


def normalize_report(
    report: object, root: Path
) -> tuple[Counter[Key] | None, str | None]:
    """Reduce a pyright --outputjson report to counted error keys."""
    if not isinstance(report, dict):
        return None, "the pyright report is not a JSON object"
    diagnostics = report.get("generalDiagnostics")
    summary = report.get("summary")
    if not isinstance(diagnostics, list) or not isinstance(summary, dict):
        return None, "the pyright report has no generalDiagnostics or summary"
    analyzed = summary.get("filesAnalyzed")
    if not isinstance(analyzed, int) or analyzed <= 0:
        return None, "pyright analyzed no files"
    root = root.resolve()
    counts: Counter[Key] = Counter()
    for item in diagnostics:
        if not isinstance(item, dict) or item.get("severity") != "error":
            continue
        file_text = str(item.get("file") or "")
        if file_text:
            candidate = Path(file_text).resolve()
            if not candidate.is_relative_to(root):
                return None, f"a diagnostic is outside the repository: {file_text}"
            path = candidate.relative_to(root).as_posix()
        else:
            path = "-"
        message = " ".join(str(item.get("message", "")).replace(str(root), "").split())
        counts[(path, str(item.get("rule") or "-"), message)] += 1
    return counts, None


def parse_baseline(text: str) -> tuple[Counter[Key] | None, str | None]:
    """Parse baseline file text into counted keys."""
    counts: Counter[Key] = Counter()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 4 or not fields[0].isdecimal() or int(fields[0]) <= 0:
            return None, (
                f"baseline line {number} is not a positive count, path, rule and "
                "message separated by tabs"
            )
        key = (fields[1], fields[2], fields[3])
        if key in counts:
            return None, f"baseline line {number} repeats an earlier entry"
        counts[key] = int(fields[0])
    return counts, None


def render_baseline(counts: Counter[Key]) -> str:
    """Render counted keys as baseline file text, sorted by key."""
    lines = [
        f"{count}\t{path}\t{rule}\t{message}\n"
        for (path, rule, message), count in sorted(counts.items())
        if count > 0
    ]
    return HEADER + "".join(lines)


def is_contract_path(path: str) -> bool:
    """True for the public contract surface that must carry no errors."""
    return path.startswith(CONTRACT_PREFIX) or path == CONTRACT_FILE


def check_verifytypes(report: object, venv: Path) -> tuple[float | None, str | None]:
    """Confirm a verifytypes report describes a marked package inside venv."""
    if not isinstance(report, dict):
        return None, "the verifytypes report is not a JSON object"
    completeness = report.get("typeCompleteness")
    if not isinstance(completeness, dict):
        return None, "the verifytypes report has no typeCompleteness"
    for item in report.get("generalDiagnostics") or []:
        if isinstance(item, dict) and NO_MARKER in str(item.get("message", "")):
            return None, "the installed fairlib ships no py.typed marker"
    venv_root = venv.resolve()
    for field in ("pyTypedPath", "moduleRootDirectory"):
        value = completeness.get(field)
        if not isinstance(value, str) or not Path(value).resolve().is_relative_to(
            venv_root
        ):
            return None, f"verifytypes {field} is not inside {venv_root}: {value}"
    score = completeness.get("completenessScore")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None, "the verifytypes report has no completenessScore"
    return float(score), None


def parse_floor(text: str) -> tuple[float | None, str | None]:
    """Parse the floor file: one completeness fraction in (0, 1], comments allowed."""
    values = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if len(values) != 1:
        return None, "the floor file must hold exactly one completeness fraction"
    try:
        floor = float(values[0])
    except ValueError:
        return None, f"the floor is not a number: {values[0]!r}"
    if not 0 < floor <= 1:
        return None, f"the floor must be a fraction in (0, 1]: {values[0]!r}"
    return floor, None


def compare_to_floor(score: float, floor: float) -> str | None:
    """An error when score is below floor; None when it holds or improves."""
    if score < floor:
        return (
            f"type completeness {score:.4f} is below the committed floor "
            f"{floor:.4f}; complete the types that regressed"
        )
    return None


def run_pyright() -> tuple[object | None, str | None]:
    """Run pyright on the configured include set and return its JSON report."""
    cmd = [
        sys.executable,
        "-m",
        "pyright",
        "--outputjson",
        "--pythonpath",
        sys.executable,
    ]
    env = dict(os.environ, PYRIGHT_PYTHON_IGNORE_WARNINGS="1")
    try:
        proc = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, check=False, env=env
        )
    except OSError as exc:
        return None, f"pyright failed to start: {exc}"
    if proc.returncode not in (0, 1):
        detail = (proc.stderr.strip() or proc.stdout.strip())[:2000]
        return None, f"pyright exited {proc.returncode}: {detail}"
    return load_json(proc.stdout)


def _read_file(path: Path) -> tuple[str | None, str | None]:
    try:
        return path.read_text(encoding="utf-8"), None
    except OSError as exc:
        return None, f"cannot read {path}: {exc}"


def _write_baseline(path: Path, text: str) -> str | None:
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=".pyright-baseline-", suffix=".txt"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except OSError as exc:
        return f"cannot write {path}: {exc}"
    return None


def _describe(label: str, counts: Counter[Key]) -> str:
    return "".join(
        f"{label} {count}x {path} [{rule}] {message}\n"
        for (path, rule, message), count in sorted(counts.items())
    )


def _verify_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="pyright_baseline.py check-verifytypes",
        description="Confirm a verifytypes report shows a py.typed marker in a venv.",
    )
    parser.add_argument("report", type=Path)
    parser.add_argument("venv", type=Path)
    parser.add_argument(
        "--floor",
        type=Path,
        default=None,
        help="refuse a completeness score below the fraction in this file",
    )
    args = parser.parse_args(argv)
    text, error = _read_file(args.report)
    data, error = (None, error) if text is None else load_json(text)
    score, error = (
        (None, error) if error is not None else check_verifytypes(data, args.venv)
    )
    if error is None and score is not None and args.floor is not None:
        floor_text, error = _read_file(args.floor)
        floor, error = (None, error) if floor_text is None else parse_floor(floor_text)
        if error is None and floor is not None:
            error = compare_to_floor(score, floor)
    if error is not None or score is None:
        sys.stderr.write(f"check-verifytypes: {error}\n")
        return 1
    sys.stdout.write(f"fairlib ships py.typed; type completeness {score:.1%}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    args_list = sys.argv[1:] if argv is None else list(argv)
    if args_list[:1] == ["check-verifytypes"]:
        return _verify_command(args_list[1:])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--baseline", type=Path, default=BASELINE_FILE)
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="read a saved pyright --outputjson report instead of running pyright",
    )
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--accept-new", action="store_true")
    args = parser.parse_args(args_list)

    if args.report is not None:
        text, error = _read_file(args.report)
        report, error = (None, error) if text is None else load_json(text)
    else:
        report, error = run_pyright()
    current, error = (
        (None, error) if error is not None else normalize_report(report, ROOT)
    )
    if error is not None or current is None:
        sys.stderr.write(f"pyright baseline: {error}\n")
        return 2

    if args.baseline.exists():
        text, error = _read_file(args.baseline)
        baseline, error = (None, error) if text is None else parse_baseline(text)
        if error is not None or baseline is None:
            sys.stderr.write(f"pyright baseline: {error}\n")
            return 2
    elif args.update and args.accept_new:
        baseline = Counter()
    else:
        sys.stderr.write(
            f"pyright baseline: {args.baseline} not found; create it with "
            "--update --accept-new\n"
        )
        return 2

    contract = Counter({k: n for k, n in current.items() if is_contract_path(k[0])})
    listed_contract = Counter(
        {k: n for k, n in baseline.items() if is_contract_path(k[0])}
    )
    new = current - baseline
    stale = baseline - current
    if contract or (listed_contract and not args.update):
        sys.stderr.write(_describe("contract-layer error", contract + listed_contract))
        sys.stderr.write(
            "pyright baseline: fairlib/core/interfaces/ and fairlib/__init__.py "
            "must carry no errors\n"
        )
        return 1
    if args.update:
        if new and not args.accept_new:
            sys.stderr.write(_describe("new", new))
            sys.stderr.write(
                "pyright baseline: refusing to record new errors without --accept-new\n"
            )
            return 1
        error = _write_baseline(args.baseline, render_baseline(current))
        if error is not None:
            sys.stderr.write(f"pyright baseline: {error}\n")
            return 2
        sys.stderr.write(
            f"pyright baseline: wrote {sum(current.values())} errors in "
            f"{len(current)} entries (removed {sum(stale.values())}, "
            f"added {sum(new.values())})\n"
        )
        return 0
    if new or stale:
        sys.stderr.write(
            _describe("new", new) + _describe("fixed, not recorded", stale)
        )
        sys.stderr.write(
            "pyright baseline: fix the new errors, or record fixes with --update\n"
        )
        return 1
    sys.stderr.write(
        f"pyright baseline: {sum(current.values())} errors match the baseline\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
