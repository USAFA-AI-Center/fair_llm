# <NOT_REVIEWED>
# tests/scripts/test_release_checks.py
"""The release workflow's guards: the tag names the version, CI passed on main,
and the build backend is pinned with hashes from the lock."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from scripts.release_checks import (
    BuildConstraintsError,
    build_constraints,
    ci_green_refusal,
    tag_refusal,
)
from tests.review_marker import without_review_marker

ROOT = Path(__file__).resolve().parents[2]
SHA = "d" * 40
OTHER = "e" * 40
TESTS = ".github/workflows/tests.yml"


@pytest.mark.parametrize(
    ("tag", "version"),
    [
        ("v1.2.3", "1.2.3"),
        ("v1.0.0rc1", "1.0.0rc1"),
        ("v0.7.0rc1", "0.7.0-rc.1"),
        ("v2.0.0.post1", "2.0.0.post1"),
    ],
)
def test_a_tag_naming_the_normalized_version_passes(tag: str, version: str) -> None:
    assert tag_refusal(tag, version) is None


@pytest.mark.parametrize(
    ("tag", "version", "said"),
    [
        ("v1.2.4", "1.2.3", "1.2.3"),
        ("v1.0.0rc1", "1.0.0", "release candidate"),
        ("v1.0.0", "1.0.0rc1", "release candidate"),
        ("v1.0.0-rc.1", "1.0.0rc1", "1.0.0rc1"),
        ("v1.0", "1.0.0", "1.0.0"),
        ("1.2.3", "1.2.3", "starts with v"),
        ("vnext", "1.2.3", "PEP 440"),
        ("v1.2.3+local", "1.2.3+local", "local"),
    ],
)
def test_a_tag_that_does_not_name_the_version_is_refused(
    tag: str, version: str, said: str
) -> None:
    refusal = tag_refusal(tag, version)
    assert refusal is not None
    assert said in refusal


def _run(**fields: Any) -> dict:
    run = {
        "head_sha": SHA,
        "event": "push",
        "head_branch": "main",
        "path": TESTS,
        "status": "completed",
        "conclusion": "success",
        "run_number": 10,
        "run_attempt": 1,
    }
    run.update(fields)
    return run


def test_a_successful_push_to_main_run_for_the_sha_passes() -> None:
    assert ci_green_refusal({"workflow_runs": [_run()]}, SHA) is None


@pytest.mark.parametrize(
    ("runs", "said"),
    [
        ([], "no completed"),
        ([_run(event="pull_request", head_branch="257-a-branch")], "no completed"),
        ([_run(head_branch="257-a-branch")], "no completed"),
        ([_run(head_sha=OTHER)], "no completed"),
        ([_run(path=".github/workflows/other.yml")], "no completed"),
        ([_run(conclusion="failure")], "failure"),
        ([_run(conclusion="cancelled")], "cancelled"),
        ([_run(status="in_progress", conclusion=None)], "in progress"),
        (
            [_run(run_number=10), _run(run_number=11, conclusion="failure")],
            "failure",
        ),
        (
            [_run(), _run(run_number=11, status="queued", conclusion=None)],
            "in progress",
        ),
    ],
)
def test_ci_green_refuses_without_a_successful_push_to_main_run(
    runs: list, said: str
) -> None:
    refusal = ci_green_refusal({"workflow_runs": runs}, SHA)
    assert refusal is not None
    assert said in refusal


def test_a_pull_request_run_is_never_a_fallback() -> None:
    runs = [
        _run(event="pull_request", head_branch="257-a-branch", run_number=12),
        _run(conclusion="failure"),
    ]
    refusal = ci_green_refusal({"workflow_runs": runs}, SHA)
    assert refusal is not None and "failure" in refusal


def test_the_latest_attempt_decides() -> None:
    runs = [_run(run_number=10, conclusion="failure"), _run(run_number=11)]
    assert ci_green_refusal({"workflow_runs": runs}, SHA) is None


@pytest.mark.parametrize("payload", [{}, {"workflow_runs": "x"}, []])
def test_an_unreadable_answer_is_refused(payload: Any) -> None:
    refusal = ci_green_refusal(payload, SHA)
    assert refusal is not None and "unreadable" in refusal


_LOCK = {
    "package": [
        {
            "name": "setuptools",
            "version": "84.0.0",
            "source": {"registry": "https://pypi.org/simple"},
            "sdist": {"hash": "sha256:" + "1" * 64},
            "wheels": [{"hash": "sha256:" + "2" * 64}],
        },
        {
            "name": "two-versions",
            "version": "1.0",
            "source": {"registry": "https://pypi.org/simple"},
            "wheels": [{"hash": "sha256:" + "3" * 64}],
        },
        {
            "name": "two-versions",
            "version": "2.0",
            "source": {"registry": "https://pypi.org/simple"},
            "wheels": [{"hash": "sha256:" + "4" * 64}],
        },
    ]
}


def test_the_constraints_pin_each_backend_requirement_with_every_lock_hash() -> None:
    text = build_constraints(_LOCK, ["setuptools>=77"])
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    assert lines == [
        "setuptools==84.0.0 \\",
        "    --hash=sha256:" + "1" * 64 + " \\",
        "    --hash=sha256:" + "2" * 64,
    ]


@pytest.mark.parametrize(
    ("requires", "said"),
    [
        (["setuptools>=90"], "84.0.0"),
        (["not-locked>=1"], "not in uv.lock"),
        (["two-versions"], "more than one"),
    ],
)
def test_a_backend_requirement_the_lock_cannot_pin_is_refused(
    requires: list, said: str
) -> None:
    with pytest.raises(BuildConstraintsError, match=said):
        build_constraints(_LOCK, requires)


def test_the_committed_constraints_are_the_ones_the_lock_gives() -> None:
    with (ROOT / "uv.lock").open("rb") as handle:
        lock = tomllib.load(handle)
    with (ROOT / "pyproject.toml").open("rb") as handle:
        requires = tomllib.load(handle)["build-system"]["requires"]
    committed = without_review_marker(
        (ROOT / "build-constraints.txt").read_text(encoding="utf-8")
    )
    assert committed == build_constraints(lock, requires)


def test_the_command_line_refuses_with_exit_one(tmp_path: Path) -> None:
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({"workflow_runs": []}))
    script = str(ROOT / "scripts" / "release_checks.py")
    done = subprocess.run(
        [sys.executable, script, "ci-green", SHA, str(runs)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 1
    assert "no completed" in done.stderr
    done = subprocess.run(
        [sys.executable, script, "tag-version", "v0.0.0-not-this"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 1


def test_the_command_line_runs_with_docstrings_stripped() -> None:
    """Under python -OO the module has no docstring; the help still prints."""
    done = subprocess.run(
        [sys.executable, "-OO", str(ROOT / "scripts" / "release_checks.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "guards" in done.stdout
