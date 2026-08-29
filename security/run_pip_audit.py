#!/usr/bin/env python3
"""Run pip-audit against the uv.lock-resolved [all,test] set.

IDs in security/pip-audit-ignore.txt must match a strict allowlist. Optional
trailing comments (ID  # package==version) are allowed. The argv is built as
a Python list so ignore lines cannot inject shell commands via Make.

The audited set is the locked uv export for extras all and test, not whatever
happens to be installed in the current environment.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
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


def parse_ignore_ids_from_text(text: str) -> tuple[list[str], str | None]:
    """Parse ignore IDs from file text. Returns (ids, error_message).

    Lines may carry an attribution comment after the ID:
      CVE-2025-66034  # fonttools==4.58.5
    """
    ids: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        id_part = line.split("#", 1)[0].strip()
        if not _ID_RE.fullmatch(id_part):
            return [], f"invalid pip-audit ignore id: {line!r}"
        ids.append(id_part)
    return ids, None


def load_ignore_ids(path: Path = IGNORE_FILE) -> tuple[list[str], str | None]:
    return parse_ignore_ids_from_text(path.read_text(encoding="utf-8"))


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
        # Missing file on baseline (first introduction) -> allow current set.

    req_text, export_err = export_locked_requirements()
    if export_err is not None:
        sys.stderr.write(f"uv export failed: {export_err}\n")
        return 1

    ignore_args = [item for vid in ids for item in ("--ignore-vuln", vid)]
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".txt",
        prefix="fairlib-locked-reqs-",
        delete=False,
        encoding="utf-8",
    ) as tmp:
        tmp.write(req_text)
        tmp_path = tmp.name

    cmd = [
        args.pip_audit,
        "-r",
        tmp_path,
        "--no-deps",
        *ignore_args,
    ]
    sys.stderr.write(
        "+ uv export --locked --extra all --extra test --no-emit-project "
        f"--no-hashes | {args.pip_audit} -r <locked> --no-deps "
        f"({len(ids)} ignore ids)\n"
    )
    try:
        return int(subprocess.call(cmd))
    finally:
        Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
