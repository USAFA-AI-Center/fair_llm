#!/usr/bin/env python3
"""Run pip-audit against the uv.lock-resolved [all,test] set.

IDs in scripts/pip-audit-ignore.txt must match a strict allowlist. Optional
trailing comments (ID  # package==version  expires=YYYY-MM-DD) are allowed; the
gate requires an expires= date on every entry and refuses one whose date has
passed, so a suppression is re-reviewed or removed by its date. The argv is
built as a Python list so ignore lines cannot inject shell commands via Make.

The audited set is the locked uv export for extras all and test, not whatever
happens to be installed in the current environment. Ignore-list growth is a
CODEOWNERS diff-review decision, not a CI gate.
"""

from __future__ import annotations

import argparse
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


_EXPIRES_RE = re.compile(r"(?:^|\s)expires=(\d{4}-\d{2}-\d{2})(?:\s|$)")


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
        expiry = _EXPIRES_RE.search(comment)
        if expiry is None:
            if require_expiry:
                return [], f"pip-audit ignore id has no expires= date: {id_part!r}"
        else:
            try:
                expires = date.fromisoformat(expiry.group(1))
            except ValueError:
                return [], f"invalid expires= date for {id_part!r}: {line!r}"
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

    if args.pip_audit:
        cmd = [args.pip_audit, "-r", tmp_path, "--no-deps", *ignore_args]
        label = args.pip_audit
    else:
        cmd = [
            sys.executable,
            "-m",
            "pip_audit",
            "-r",
            tmp_path,
            "--no-deps",
            *ignore_args,
        ]
        label = f"{sys.executable} -m pip_audit"
    sys.stderr.write(
        "+ uv export --locked --extra all --extra test --no-emit-project "
        f"--no-hashes | {label} -r <locked> --no-deps "
        f"({len(ids)} ignore ids)\n"
    )
    try:
        return int(subprocess.call(cmd))
    except FileNotFoundError:
        sys.stderr.write(f"pip-audit executable not found: {label}\n")
        return 1
    except OSError as exc:
        sys.stderr.write(f"pip-audit failed to start ({label}): {exc}\n")
        return 1
    finally:
        Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
