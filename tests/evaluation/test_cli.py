# <NOT_REVIEWED>
# tests/evaluation/test_cli.py
"""python -m fairlib.evaluation: help, a dry run that builds no model, report."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

from fairlib.evaluation.__main__ import main
from tests.evaluation.conftest import (
    ScriptedProvider,
    _call,
    _declaring_scripted_adapter,
    _final,
    scripted_adapter,
)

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
    kwargs:
      capture_rendered_prompt: true
"""


@pytest.mark.parametrize("declaring", [False, True], ids=["text-only", "declaring"])
def test_a_run_logs_each_routes_response_schema_declaration_once(
    tmp_path: Path, cli_provider: ScriptedProvider, caplog, declaring: bool
) -> None:
    import logging

    if declaring:
        cli_provider.adapter_class = _declaring_scripted_adapter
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


def _run_c2(tmp_path: Path) -> int:
    routes = tmp_path / "routes.yml"
    routes.write_text(_SCRIPTED_ROUTES)
    return main(
        [
            "run",
            "--routes-file",
            str(routes),
            "--planners",
            "key_value",
            "--condition",
            "C2",
            "--tasks",
            "T01",
            "--out",
            str(tmp_path / "out"),
        ]
    )


def _lines(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_a_run_writes_each_cell_under_its_condition_and_route_planner_label(
    tmp_path: Path, cli_provider: ScriptedProvider
) -> None:
    import fairlib.core.config as config_mod

    seen: List[bool] = []

    async def probe(index: int) -> None:
        seen.append(config_mod.settings.planner.constrained_decoding)

    bare = "Thought: t\nAction:\ntool_name: simple_calculator\ntool_input: 2 + 3"
    cli_provider.adapter_class = lambda replies: scripted_adapter(replies, before=probe)
    cli_provider.script = [bare, _call("100 - 3 * 17"), _final("49")]
    assert _run_c2(tmp_path) == 0
    # The condition's overlay is live for every call and restored after.
    assert seen == [False, False, False]
    assert config_mod.settings.planner.constrained_decoding is not False
    directory = tmp_path / "out" / "C2" / "fake-route.key_value" / "rep1"
    (row,) = _lines(directory / "tasks.jsonl")
    assert (row["label"], row["condition"], row["repetition"]) == (
        "fake-route.key_value",
        "C2",
        1,
    )
    assert row["success"] is True
    # C2 runs the text path, where a bare tool_input is a parse failure.
    assert row["parse_failures"] == 1
    cell = json.loads((directory / "cell.json").read_text())
    assert (cell["label"], cell["condition"], cell["tasks"]) == (
        "fake-route.key_value",
        "C2",
        1,
    )


def test_a_run_under_an_active_overlay_exits_2_and_leaves_the_cell_untouched(
    tmp_path: Path, cli_provider: ScriptedProvider, caplog
) -> None:
    from fairlib.core.config import settings_overlay

    assert _run_c2(tmp_path) == 0
    directory = tmp_path / "out" / "C2" / "fake-route.key_value" / "rep1"
    before = {
        name: (directory / name).read_bytes()
        for name in ("calls.jsonl", "tasks.jsonl", "cell.json")
    }
    with settings_overlay({}):
        assert _run_c2(tmp_path) == 2
    assert "already active" in caplog.text
    assert {name: (directory / name).read_bytes() for name in before} == before


_LONG_ROUTE = "r" * 120


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "run"])
def test_a_route_planner_label_past_the_name_cap_exits_2_before_any_file(
    tmp_path: Path, cli_provider: ScriptedProvider, caplog, dry_run: bool
) -> None:
    routes = tmp_path / "routes.yml"
    routes.write_text(_SCRIPTED_ROUTES.replace("fake-route", _LONG_ROUTE))
    out = tmp_path / "out"
    code = main(
        [
            "run",
            *(["--dry-run"] if dry_run else []),
            "--routes-file",
            str(routes),
            "--planners",
            "key_value",
            "--tasks",
            "T01",
            "--out",
            str(out),
        ]
    )
    # The alias alone is a plain name; the label it starts is past the cap.
    assert code == 2
    assert "label must be a plain name" in caplog.text
    assert not out.exists() or list(out.iterdir()) == []
    assert cli_provider.built == []
