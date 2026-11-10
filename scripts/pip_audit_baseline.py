#!/usr/bin/env python3
# <NOT_REVIEWED>
# scripts/pip_audit_baseline.py
"""Run pip-audit against the uv.lock-resolved [all,test] set.

IDs in scripts/pip-audit-ignore.txt must match a strict allowlist. Optional
trailing comments (ID  # package==version  expires=YYYY-MM-DD) are allowed; the
gate requires an expires= date on every entry and refuses one whose date has
passed, so a suppression is re-reviewed or removed by its date. pip-audit runs
once with no ignore flags and a JSON report; the gate fails on a finding that
no ignore id names (by id or alias) and on an ignore id that no finding names
any more, so a fixed suppression is removed. The argv is built as a Python
list so ignore lines cannot reach a shell.

The audited set is the locked uv export for extras all and test, not whatever
happens to be installed in the current environment. Ignore-list growth is a
CODEOWNERS diff-review decision, not a CI gate.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE_FILE = Path(__file__).resolve().parent / "pip-audit-ignore.txt"

# CVE-YYYY-N+, GHSA-xxxx-xxxx-xxxx, PYSEC-YYYY-N+ - no spaces or shell meta.
_ID_RE = re.compile(
    r"^(?:"
    r"CVE-\d{4}-\d{4,}"
    r"|GHSA-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}"
    r"|PYSEC-\d{4}-\d+"
    r")$"
)


_EXPIRES_RE = re.compile(r"(?:^|\s)expires=(\S*)")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class AuditReportError(Exception):
    """pip-audit's JSON report is not the shape the gate reads."""


def parse_ignore_ids_from_text(
    text: str, *, today: date | None = None, require_expiry: bool = False
) -> tuple[list[str], str | None]:
    """Parse ignore IDs from file text. Returns (ids, error_message).

    Lines may carry an attribution comment after the ID:
      CVE-2025-66034  # fonttools==4.58.5  expires=2026-12-29
    With require_expiry, an entry without an expires= date is an error; with
    today, an entry whose expires= date is before today is an error.
    """
    ids: list[str] = []
    seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        id_part, _, comment = line.partition("#")
        id_part = id_part.strip()
        if not _ID_RE.fullmatch(id_part):
            return [], f"invalid pip-audit ignore id: {line!r}"
        if id_part in seen:
            return [], f"duplicate pip-audit ignore id: {id_part!r}"
        expiries = _EXPIRES_RE.findall(comment)
        if len(expiries) > 1:
            return [], f"more than one expires= date for {id_part!r}: {line!r}"
        if not expiries:
            if require_expiry:
                return [], f"pip-audit ignore id has no expires= date: {id_part!r}"
        else:
            invalid = f"invalid expires= date for {id_part!r}: {line!r}"
            if not _DATE_RE.fullmatch(expiries[0]):
                return [], invalid
            try:
                expires = date.fromisoformat(expiries[0])
            except ValueError:
                return [], invalid
            if today is not None and expires < today:
                return [], (
                    f"pip-audit ignore id {id_part!r} expired on {expires}; "
                    "re-review it (upgrade, or renew with a reason) or remove it"
                )
        seen.add(id_part)
        ids.append(id_part)
    return ids, None


def load_ignore_ids(
    path: Path = IGNORE_FILE, *, today: date | None = None
) -> tuple[list[str], str | None]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return [], f"pip-audit ignore file not found: {path}"
    except OSError as exc:
        return [], f"pip-audit ignore file unreadable: {path}: {exc}"
    return parse_ignore_ids_from_text(text, today=today, require_expiry=True)


def audit_verdict(
    report: object, ids: list[str]
) -> tuple[list[dict[str, str]], list[str]]:
    """Compare pip-audit's JSON report with the ignore ids.

    Returns (unignored, stale): the findings whose id and aliases no ignore
    id names, as package, version and id, and the ignore ids no finding
    names by id or alias, which are fixed and must be removed.

    Raises:
        AuditReportError: When the report is not pip-audit's JSON shape.
    """
    if not isinstance(report, dict) or not isinstance(report.get("dependencies"), list):
        raise AuditReportError("pip-audit report has no dependencies list")
    ignored = set(ids)
    reported: set[str] = set()
    unignored: list[dict[str, str]] = []
    for dependency in report["dependencies"]:
        if not isinstance(dependency, dict):
            raise AuditReportError("pip-audit dependency entry is not an object")
        for vuln in dependency.get("vulns", []):
            vid = vuln.get("id") if isinstance(vuln, dict) else None
            aliases = vuln.get("aliases", []) if isinstance(vuln, dict) else None
            if not isinstance(vid, str) or not isinstance(aliases, list):
                raise AuditReportError("pip-audit vuln entry has no id or aliases")
            names = {vid, *(a for a in aliases if isinstance(a, str))}
            reported |= names
            if not names & ignored:
                unignored.append(
                    {
                        "package": str(dependency.get("name")),
                        "version": str(dependency.get("version")),
                        "id": vid,
                    }
                )
    stale = [vid for vid in ids if vid not in reported]
    return unignored, stale


def export_locked_requirements() -> tuple[str | None, str | None]:
    """Return (requirements_text, error). Uses the same interpreter's uv module."""
    cmd = [
        sys.executable,
        "-m",
        "uv",
        "export",
        "--locked",
        "--extra",
        "all",
        "--extra",
        "test",
        "--no-emit-project",
        "--no-hashes",
    ]
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or "uv export failed"
        return None, err
    return proc.stdout, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pip-audit",
        default=None,
        help=(
            "pip-audit executable override. Default: run "
            f"{Path(sys.executable).name} -m pip_audit in this interpreter."
        ),
    )
    parser.add_argument(
        "--ignore-file",
        type=Path,
        default=IGNORE_FILE,
        help="path to ignore baseline",
    )
    args = parser.parse_args(argv)

    ids, err = load_ignore_ids(args.ignore_file, today=date.today())
    if err is not None:
        sys.stderr.write(err + "\n")
        return 1

    req_text, export_err = export_locked_requirements()
    if export_err is not None:
        sys.stderr.write(f"uv export failed: {export_err}\n")
        return 1

    with tempfile.TemporaryDirectory(prefix="fairlib-pip-audit-") as tmp:
        req_path = Path(tmp) / "locked-reqs.txt"
        report_path = Path(tmp) / "report.json"
        req_path.write_text(req_text, encoding="utf-8")
        # No --ignore-vuln: the gate needs every finding to tell a covered
        # finding from an ignore id that nothing reports any more.
        audit_args = [
            "-r",
            str(req_path),
            "--no-deps",
            "--aliases",
            "on",
            "-f",
            "json",
            "-o",
            str(report_path),
        ]
        if args.pip_audit:
            cmd = [args.pip_audit, *audit_args]
            label = args.pip_audit
        else:
            cmd = [sys.executable, "-m", "pip_audit", *audit_args]
            label = f"{sys.executable} -m pip_audit"
        sys.stderr.write(
            "+ uv export --locked --extra all --extra test --no-emit-project "
            f"--no-hashes | {label} -r <locked> --no-deps -f json "
            f"({len(ids)} ignore ids)\n"
        )
        try:
            subprocess.call(cmd)
        except FileNotFoundError:
            sys.stderr.write(f"pip-audit executable not found: {label}\n")
            return 1
        except OSError as exc:
            sys.stderr.write(f"pip-audit failed to start ({label}): {exc}\n")
            return 1
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            unignored, stale = audit_verdict(report, ids)
        except (OSError, ValueError, AuditReportError) as exc:
            sys.stderr.write(f"pip-audit report unreadable: {exc}\n")
            return 1
    for finding in unignored:
        sys.stderr.write(
            f"{finding['package']}=={finding['version']}: {finding['id']} "
            "is not in the ignore baseline\n"
        )
    for vid in stale:
        sys.stderr.write(
            f"{vid} is in the ignore baseline but pip-audit no longer reports "
            "it; remove it\n"
        )
    if unignored or stale:
        return 1
    sys.stderr.write(
        f"pip-audit: every finding is in the baseline ({len(ids)} ids, none stale)\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
