#!/usr/bin/env python3
"""Run pip-audit against the uv.lock-resolved [all,test] set.

IDs in scripts/pip-audit-ignore.txt must match a strict allowlist. Optional
trailing comments (ID  # package==version) are allowed. The argv is built as
a Python list so ignore lines cannot inject shell commands via Make.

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
_ATTR_RE = re.compile(
    r"^("
    r"CVE-\d{4}-\d{4,}"
    r"|GHSA-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}"
    r"|PYSEC-\d{4}-\d+"
    r")\s+#\s*([A-Za-z0-9_.-]+)==(\S+)\s*$"
)


def parse_ignore_entries_from_text(
    text: str,
) -> tuple[list[tuple[str, str | None, str | None]], str | None]:
    """Parse ignore rows as (id, package_or_None, version_or_None)."""
    entries: list[tuple[str, str | None, str | None]] = []
    seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        attr = _ATTR_RE.fullmatch(line)
        if attr is not None:
            vid, package, version = attr.group(1), attr.group(2), attr.group(3)
        else:
            id_part = line.split("#", 1)[0].strip()
            if not _ID_RE.fullmatch(id_part):
                return [], f"invalid pip-audit ignore id: {line!r}"
            vid, package, version = id_part, None, None
        if vid in seen:
            return [], f"duplicate pip-audit ignore id: {vid!r}"
        seen.add(vid)
        entries.append((vid, package, version))
    return entries, None


def parse_ignore_ids_from_text(text: str) -> tuple[list[str], str | None]:
    """Parse ignore IDs from file text. Returns (ids, error_message).

    Lines may carry an attribution comment after the ID:
      CVE-2025-66034  # fonttools==4.58.5
    """
    entries, err = parse_ignore_entries_from_text(text)
    if err is not None:
        return [], err
    return [vid for vid, _pkg, _ver in entries], None


def locked_package_versions(req_text: str) -> dict[str, str]:
    """Map normalized package name -> version from a uv export requirements text."""
    versions: dict[str, str] = {}
    for raw in req_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        # name==version or name[extra]==version
        if "==" not in line:
            continue
        left, _, version = line.partition("==")
        name = left.split("[", 1)[0].strip().lower().replace("_", "-")
        version = version.split(";", 1)[0].strip()
        if name and version:
            versions[name] = version
    return versions


def active_ignore_ids(
    entries: list[tuple[str, str | None, str | None]],
    locked: dict[str, str],
) -> list[str]:
    """Keep only IDs whose package==version still matches the lock (or lack attribution)."""
    active: list[str] = []
    for vid, package, version in entries:
        if package is None or version is None:
            active.append(vid)
            continue
        key = package.lower().replace("_", "-")
        if locked.get(key) == version:
            active.append(vid)
    return active


def load_ignore_ids(path: Path = IGNORE_FILE) -> tuple[list[str], str | None]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return [], f"pip-audit ignore file not found: {path}"
    except OSError as exc:
        return [], f"pip-audit ignore file unreadable: {path}: {exc}"
    return parse_ignore_ids_from_text(text)


def load_active_ignore_ids(
    path: Path, req_text: str
) -> tuple[list[str], str | None]:
    """Load ignore IDs, dropping attributions that no longer match the lock."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return [], f"pip-audit ignore file not found: {path}"
    except OSError as exc:
        return [], f"pip-audit ignore file unreadable: {path}: {exc}"
    entries, err = parse_ignore_entries_from_text(text)
    if err is not None:
        return [], err
    return active_ignore_ids(entries, locked_package_versions(req_text)), None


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

    ids, err = load_ignore_ids(args.ignore_file)
    if err is not None:
        sys.stderr.write(err + "\n")
        return 1

    req_text, export_err = export_locked_requirements()
    if export_err is not None:
        sys.stderr.write(f"uv export failed: {export_err}\n")
        return 1

    active_ids, active_err = load_active_ignore_ids(args.ignore_file, req_text)
    if active_err is not None:
        sys.stderr.write(active_err + "\n")
        return 1
    dropped = len(ids) - len(active_ids)
    if dropped:
        sys.stderr.write(
            f"Dropped {dropped} stale pip-audit ignore id(s) whose "
            "package==version no longer matches the lock.\n"
        )

    ignore_args = [
        item for vid in active_ids for item in ("--ignore-vuln", vid)
    ]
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
        f"({len(active_ids)} active ignore ids; {len(ids)} listed)\n"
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
