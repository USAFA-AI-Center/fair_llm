#!/usr/bin/env python3
# <NOT_REVIEWED>
# scripts/release_checks.py
"""The release workflow's guards and the build-constraints generator.

tag-version TAG: refuse unless TAG is v followed by the PEP 440-normalized
version pyproject declares (so a release-candidate tag names a
release-candidate version, and a local version is never released).

ci-green SHA RUNS_JSON: read the answer of the GitHub API's runs listing for
the Tests workflow and refuse unless the latest push-to-main run of
.github/workflows/tests.yml for exactly SHA completed with success. A pull
request run, a run for another branch or commit, a run still in progress and
an absent run all refuse; there is no fallback.

build-constraints [-o FILE]: write the build backend's requirements, from
pyproject's [build-system] requires, pinned to the versions uv.lock records,
with every hash the lock lists, for uv build --build-constraints
--require-hashes. make qa-integrity compares this file with uv.lock.

Exit 0 when the check passes, 1 with the reason on stderr when it refuses.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

# The help text, held apart from the docstring, which python -OO strips.
DESCRIPTION = "The release workflow's guards and the build-constraints generator."
ROOT = Path(__file__).resolve().parents[1]
TESTS_WORKFLOW = ".github/workflows/tests.yml"


class BuildConstraintsError(Exception):
    """uv.lock cannot pin a build requirement to one hashed version."""


def tag_refusal(tag: str, version: str) -> Optional[str]:
    """Return why tag does not name version, or None when it does."""
    if not tag.startswith("v"):
        return f"the tag {tag!r} is not a release tag: a release tag starts with v"
    try:
        tagged = Version(tag[1:])
        declared = Version(version)
    except InvalidVersion as exc:
        return f"the tag {tag!r} or the version {version!r} is not PEP 440: {exc}"
    if declared.local is not None or tagged.local is not None:
        return f"{declared} carries a local version label, which is never released"
    if tagged.is_prerelease != declared.is_prerelease:
        return (
            f"the tag {tag!r} and the version {declared} disagree on being a "
            "release candidate"
        )
    if tag[1:] != str(declared):
        return (
            f"the tag {tag!r} does not name v{declared}, the version pyproject declares"
        )
    return None


def ci_green_refusal(payload: Any, sha: str) -> Optional[str]:
    """Return why the runs listing does not show sha green on main, or None."""
    runs = payload.get("workflow_runs") if isinstance(payload, Mapping) else None
    if not isinstance(runs, list) or not all(isinstance(r, Mapping) for r in runs):
        return "the runs listing is unreadable"
    ours = [
        run
        for run in runs
        if run.get("head_sha") == sha
        and run.get("event") == "push"
        and run.get("head_branch") == "main"
        and run.get("path") == TESTS_WORKFLOW
    ]
    if any(run.get("status") != "completed" for run in ours):
        return f"a push-to-main Tests run for {sha} is still in progress"
    if not ours:
        return (
            f"no completed push-to-main Tests run exists for {sha}; "
            "a pull request run is not accepted"
        )
    latest = max(
        ours, key=lambda run: (run.get("run_number", 0), run.get("run_attempt", 0))
    )
    conclusion = latest.get("conclusion")
    if conclusion != "success":
        return f"the latest push-to-main Tests run for {sha} concluded {conclusion}"
    return None


def build_constraints(lock: Mapping[str, Any], requires: Sequence[str]) -> str:
    """Pin each build requirement to its uv.lock version with every lock hash."""
    lines = [
        "# The build backend for uv build --build-constraints --require-hashes,",
        "# pinned from uv.lock by make build-constraints. Do not edit by hand.",
    ]
    for text in requires:
        requirement = Requirement(text)
        name = canonicalize_name(requirement.name)
        entries = [
            package
            for package in lock.get("package", [])
            if canonicalize_name(package["name"]) == name
            and "registry" in package.get("source", {})
        ]
        if not entries:
            raise BuildConstraintsError(f"{requirement.name} is not in uv.lock")
        if len(entries) > 1:
            raise BuildConstraintsError(
                f"uv.lock holds more than one version of {requirement.name}"
            )
        package = entries[0]
        if not requirement.specifier.contains(package["version"], prereleases=True):
            raise BuildConstraintsError(
                f"uv.lock holds {requirement.name} {package['version']}, "
                f"outside {requirement.specifier}"
            )
        hashes = [package["sdist"]["hash"]] if "sdist" in package else []
        hashes += [wheel["hash"] for wheel in package.get("wheels", [])]
        if not hashes:
            raise BuildConstraintsError(f"uv.lock lists no hash for {requirement.name}")
        lines.append(f"{name}=={package['version']} \\")
        lines += [f"    --hash={value} \\" for value in hashes[:-1]]
        lines.append(f"    --hash={hashes[-1]}")
    return "\n".join(lines) + "\n"


def _load_toml(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    commands = parser.add_subparsers(dest="command", required=True)
    tag = commands.add_parser("tag-version")
    tag.add_argument("tag")
    green = commands.add_parser("ci-green")
    green.add_argument("sha")
    green.add_argument("runs_json", type=Path)
    constraints = commands.add_parser("build-constraints")
    constraints.add_argument("-o", "--output", type=Path)
    args = parser.parse_args(argv)

    if args.command == "tag-version":
        version = _load_toml(ROOT / "pyproject.toml")["project"]["version"]
        refusal = tag_refusal(args.tag, version)
    elif args.command == "ci-green":
        try:
            payload = json.loads(args.runs_json.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            payload = None
            sys.stderr.write(f"ci-green: {exc}\n")
        refusal = ci_green_refusal(payload, args.sha)
    else:
        requires = _load_toml(ROOT / "pyproject.toml")["build-system"]["requires"]
        try:
            text = build_constraints(_load_toml(ROOT / "uv.lock"), requires)
        except BuildConstraintsError as exc:
            sys.stderr.write(f"build-constraints: {exc}\n")
            return 1
        if args.output is None:
            sys.stdout.write(text)
        else:
            args.output.write_text(text, encoding="utf-8")
        return 0
    if refusal is not None:
        sys.stderr.write(f"{args.command}: {refusal}\n")
        return 1
    sys.stdout.write(f"{args.command}: ok\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
