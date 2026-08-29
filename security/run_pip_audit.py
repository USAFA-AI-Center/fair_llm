#!/usr/bin/env python3
"""Run pip-audit with a validated ignore baseline (no shell metacharacters).

IDs in security/pip-audit-ignore.txt must match a strict allowlist. The argv is
built as a Python list so ignore lines cannot inject shell commands via Make.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE_FILE = Path(__file__).resolve().parent / "pip-audit-ignore.txt"

# CVE-YYYY-N+, GHSA-xxxx-xxxx-xxxx, PYSEC-YYYY-N+ — no spaces or shell meta.
_ID_RE = re.compile(
    r"^(?:"
    r"CVE-\d{4}-\d{4,}"
    r"|GHSA-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}"
    r"|PYSEC-\d{4}-\d+"
    r")$"
)


def parse_ignore_ids_from_text(text: str) -> tuple[list[str], str | None]:
    """Parse ignore IDs from file text. Returns (ids, error_message)."""
    ids: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not _ID_RE.fullmatch(line):
            return [], f"invalid pip-audit ignore id: {line!r}"
        ids.append(line)
    return ids, None


def load_ignore_ids(path: Path = IGNORE_FILE) -> tuple[list[str], str | None]:
    return parse_ignore_ids_from_text(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pip-audit",
        default="pip-audit",
        help="pip-audit executable (default: pip-audit on PATH)",
    )
    parser.add_argument(
        "--ignore-file",
        type=Path,
        default=IGNORE_FILE,
        help="path to ignore baseline",
    )
    parser.add_argument(
        "--baseline-ref",
        default=None,
        help=(
            "If set (e.g. PR base SHA), fail when this branch adds new ignore IDs "
            "relative to that git ref. First introduction of the file is allowed."
        ),
    )
    args = parser.parse_args(argv)

    ids, err = load_ignore_ids(args.ignore_file)
    if err is not None:
        sys.stderr.write(err + "\n")
        return 1

    if args.baseline_ref:
        proc = subprocess.run(
            ["git", "show", f"{args.baseline_ref}:security/pip-audit-ignore.txt"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            base_ids, base_err = parse_ignore_ids_from_text(proc.stdout)
            if base_err is not None:
                sys.stderr.write(
                    f"baseline ignore file invalid ({args.baseline_ref}): {base_err}\n"
                )
                return 1
            added = sorted(set(ids) - set(base_ids))
            if added:
                sys.stderr.write(
                    "pip-audit ignore list grew vs "
                    f"{args.baseline_ref}; new IDs require explicit review:\n"
                )
                for item in added:
                    sys.stderr.write(f"  + {item}\n")
                return 2
        # Missing file on baseline (first introduction) → allow current set.

    cmd = [args.pip_audit, *[item for vid in ids for item in ("--ignore-vuln", vid)]]
    sys.stderr.write("+ " + " ".join(cmd) + "\n")
    return int(subprocess.call(cmd))


if __name__ == "__main__":
    sys.exit(main())
