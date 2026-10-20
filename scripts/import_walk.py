#!/usr/bin/env python3
# <NOT_REVIEWED>
"""Import every fairlib module and check each optional-dependency refusal.

An extra counts as installed when every requirement pyproject declares for
it, followed through fair-llm[...] references, is installed at a version it
admits. Every module must import, or raise MissingExtraError naming an extra
this environment does not install. A MissingExtraError naming an installed
extra, one naming no extra (a missing base package), and any other import
failure fail the walk. --require NAME also fails it when the named extra is
not installed, so a job cannot pass on an install that left its extra out.

Usage: python scripts/import_walk.py [--require NAME ...]
Exit 0 on a clean walk, 1 otherwise.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import sys
import tomllib
from pathlib import Path
from typing import Mapping, Optional, Sequence

from packaging.requirements import Requirement

# The help text, held apart from the docstring, which python -OO strips.
DESCRIPTION = "Import every fairlib module and check each optional-dependency refusal."
ROOT = Path(__file__).resolve().parents[1]
SELF = "fair-llm"


def _satisfied(requirement: Requirement, extra: str) -> bool:
    if requirement.marker is not None and not requirement.marker.evaluate(
        {"extra": extra}
    ):
        return True
    try:
        version = importlib.metadata.version(requirement.name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return requirement.specifier.contains(version, prereleases=True)


def installed_extras(extras: Mapping[str, Sequence[str]]) -> frozenset[str]:
    """Return the extras whose whole requirement closure is installed."""

    def complete(name: str, seen: frozenset[str]) -> bool:
        if name in seen or name not in extras:
            return False
        for text in extras[name]:
            requirement = Requirement(text)
            if requirement.name == SELF:
                if not all(
                    complete(inner, seen | {name}) for inner in requirement.extras
                ):
                    return False
            elif not _satisfied(requirement, name):
                return False
        return True

    return frozenset(name for name in extras if complete(name, frozenset()))


def module_names(package: str) -> list[str]:
    """Return the package and every module under it, sorted, without __main__."""
    root = importlib.import_module(package)
    names = {package}
    for base in map(Path, root.__path__):
        for path in base.rglob("*.py"):
            parts = path.relative_to(base).with_suffix("").parts
            if parts[-1] == "__main__":
                continue
            if parts[-1] == "__init__":
                parts = parts[:-1]
            names.add(".".join((package, *parts)))
    return sorted(names)


def walk(
    package: str, installed: frozenset[str]
) -> tuple[list[str], dict[str, list[str]]]:
    """Import every module of package; return the failures and the refusals by extra."""
    from fairlib.core.optional_deps import MissingExtraError

    failures: list[str] = []
    refused: dict[str, list[str]] = {}
    for name in module_names(package):
        try:
            importlib.import_module(name)
        except MissingExtraError as exc:
            if exc.extra is None:
                failures.append(f"{name}: refused for a missing base package: {exc}")
            elif exc.extra in installed:
                failures.append(
                    f"{name}: refused naming extra {exc.extra!r}, which is installed: {exc}"
                )
            else:
                refused.setdefault(exc.extra, []).append(name)
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
    return failures, refused


def _declared_extras() -> dict[str, list[str]]:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]["optional-dependencies"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument(
        "--require",
        action="append",
        default=[],
        metavar="NAME",
        help="an extra this environment must install (repeatable)",
    )
    args = parser.parse_args(argv)
    installed = installed_extras(_declared_extras())
    sys.stdout.write(f"installed extras: {', '.join(sorted(installed)) or 'none'}\n")
    missing = sorted(set(args.require) - installed)
    if missing:
        sys.stdout.write(f"FAIL: required extras not installed: {', '.join(missing)}\n")
        return 1
    failures, refused = walk("fairlib", installed)
    for extra, modules in sorted(refused.items()):
        sys.stdout.write(f"refused for extra {extra}: {', '.join(modules)}\n")
    for line in failures:
        sys.stdout.write(f"FAIL: {line}\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
