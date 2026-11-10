# <NOT_REVIEWED>
# tests/test_parallel_suite.py
"""The suite runs in parallel workers and keeps its wall-clock tests serial."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _makefile_recipe(target: str) -> str:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    start = makefile.index(f"\n{target}:") + 1
    rest = makefile[start:]
    end = rest.find("\n\n")
    return rest if end < 0 else rest[:end]


def test_pytest_xdist_is_a_test_dependency() -> None:
    names = {
        Requirement(r).name
        for r in _pyproject()["project"]["optional-dependencies"]["test"]
    }
    assert "pytest-xdist" in names


def test_the_serial_marker_is_registered() -> None:
    markers = _pyproject()["tool"]["pytest"]["ini_options"]["markers"]
    assert any(m.split(":")[0].strip() == "serial" for m in markers)


def test_the_ledger_contention_tests_carry_the_serial_marker() -> None:
    from tests.core import test_budget_ledger_contention as module

    marks = module.pytestmark
    marks = marks if isinstance(marks, list) else [marks]
    assert "serial" in {mark.name for mark in marks}


def test_make_qa_runs_a_parallel_pass_then_the_serial_pass() -> None:
    runs = _makefile_recipe("qa").split("$(PYTEST)")[1:]
    assert len(runs) == 2
    parallel, serial = runs
    assert '-m "not serial"' in parallel
    assert "-n $(PYTEST_WORKERS)" in parallel
    assert "--cov-fail-under" not in parallel
    assert "-m serial" in serial
    assert "-n " not in serial
    assert "--cov-append" in serial
    assert "--cov-fail-under=$(COV_FAIL_UNDER)" in serial


def _collected_ids(seed: str) -> list[str]:
    env = dict(os.environ, PYTHONHASHSEED=seed)
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/core/test_model_capabilities.py",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return [line for line in done.stdout.splitlines() if "::" in line]


def test_test_ids_do_not_depend_on_the_hash_seed() -> None:
    """Parallel workers each draw a hash seed; their collected ids must agree."""
    first = _collected_ids("0")
    assert first
    for seed in ("1", "2", "3", "4", "5"):
        assert _collected_ids(seed) == first, seed
