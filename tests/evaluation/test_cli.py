# <NOT_REVIEWED>
"""python -m fairlib.evaluation: help, a dry run that builds no model, report."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from fairlib.evaluation.__main__ import main

_ROUTES = """
api_keys: {}
default_model: fake-route
models:
  fake-route:
    provider: no-such-provider
    model_name: scripted
"""


def test_help_exits_zero_and_names_the_commands() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "fairlib.evaluation", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "run" in completed.stdout and "report" in completed.stdout


def test_a_dry_run_validates_the_selection_and_builds_no_model(tmp_path: Path) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    out = tmp_path / "out"
    code = main(
        [
            "run",
            "--dry-run",
            "--routes-file",
            str(routes),
            "--planners",
            "json_action,key_value",
            "--tasks",
            "T01,T24",
            "--out",
            str(out),
        ]
    )
    # The route's provider does not exist: a dry run never builds it.
    assert code == 0
    (plan_file,) = out.glob("plan_*.json")
    plan = json.loads(plan_file.read_text())
    assert plan["routes"] == ["fake-route"]
    assert plan["planners"] == ["json_action", "key_value"]
    assert plan["tasks"] == ["T01", "T24"]
    assert plan["condition"] == "C0"


@pytest.mark.parametrize(
    "extra",
    [
        ["--routes", "missing"],
        ["--planners", "nope"],
        ["--planners", "simple_react"],
        ["--tasks", "T99"],
        ["--condition", "C9"],
        ["--repeat", "0"],
    ],
)
def test_a_bad_selection_exits_2(tmp_path: Path, extra) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    code = main(
        [
            "run",
            "--dry-run",
            "--routes-file",
            str(routes),
            "--out",
            str(tmp_path / "out"),
            *extra,
        ]
    )
    assert code == 2


def test_report_on_an_empty_directory_exits_2(tmp_path: Path) -> None:
    assert main(["report", str(tmp_path)]) == 2


def test_a_dry_run_under_a_decoding_condition_records_its_overlay(
    tmp_path: Path,
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_ROUTES)
    out = tmp_path / "out"
    code = main(
        [
            "run",
            "--dry-run",
            "--condition",
            "C3",
            "--routes-file",
            str(routes),
            "--tasks",
            "T01",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    (plan_file,) = out.glob("plan_C3_*.json")
    plan = json.loads(plan_file.read_text())
    assert plan["overlay"]["planner.constrained_decoding"] is True
    completed = subprocess.run(
        [sys.executable, "-m", "fairlib.evaluation", "run", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "C0, C0P, C2, C3" in " ".join(completed.stdout.split())


_SCRIPTED_ROUTES = """
api_keys: {}
default_model: fake-route
models:
  fake-route:
    provider: scripted-fake
    model_name: scripted
"""


@pytest.mark.parametrize("declaring", [False, True], ids=["text-only", "declaring"])
def test_a_run_logs_each_routes_response_schema_declaration_once(
    tmp_path: Path, monkeypatch, caplog, declaring: bool
) -> None:
    import logging

    from fairlib.modules.mal import model_manager
    from tests.evaluation.conftest import (
        ScriptedChatModel,
        _DeclaringScriptedModel,
        _final,
    )

    model = (_DeclaringScriptedModel if declaring else ScriptedChatModel)(
        [_final("49")]
    )
    monkeypatch.setitem(
        model_manager._PROVIDERS,
        "scripted-fake",
        lambda model_name, options=None, timeout=None: model,
    )
    routes = tmp_path / "routes.yml"
    routes.write_text(_SCRIPTED_ROUTES)
    caplog.set_level(logging.INFO, logger="fairlib.evaluation")
    code = main(
        [
            "run",
            "--routes-file",
            str(routes),
            "--planners",
            "key_value",
            "--tasks",
            "T01",
            "--repeat",
            "2",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0
    declared = [
        record.getMessage()
        for record in caplog.records
        if "response_schema" in record.getMessage()
    ]
    verb = "declares" if declaring else "does not declare"
    assert declared == [f"route fake-route {verb} response_schema"]
