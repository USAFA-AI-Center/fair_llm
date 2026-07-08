"""The editable-text vs parser-contract boundary, enforced.

The shipped prompt files hold only freely rewritable content; each planner's
MANDATORY format instructions live in code and merge ahead of builder content
on every build. If a mandatory block leaks into a prompt file, the contract
exists twice and the copies drift. This test pins the boundary: no mandatory
instruction marker (its first line) appears in the planner's shipped file.
"""

import json
from importlib import resources

import pytest

from fairlib.modules.planning.manager_planner import ManagerPlanner
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


def _shipped_text(filename: str) -> str:
    return (
        resources.files("fairlib.modules.planning")
        .joinpath("prompts")
        .joinpath(filename)
        .read_text(encoding="utf-8")
    )


def _mandatory_markers(planner) -> list:
    return [fi.text.splitlines()[0] for fi in planner._mandatory_instructions()]


CASES = [
    (ReActPlanner.__new__(ReActPlanner), "react_planner.json"),
    (SimpleReActPlanner.__new__(SimpleReActPlanner), "simple_react_planner.json"),
    (ManagerPlanner.__new__(ManagerPlanner), "manager_planner.json"),
]


@pytest.mark.parametrize("planner,filename", CASES, ids=lambda c: str(c))
def test_mandatory_blocks_stay_out_of_prompt_files(planner, filename):
    text = _shipped_text(filename)
    for marker in _mandatory_markers(planner):
        assert marker not in text, (
            f"mandatory instruction marker {marker!r} leaked into {filename}"
        )


def test_multi_action_mandatory_blocks_stay_out_of_prompt_file():
    # MultiActionReActPlanner parameterizes its mandatory text, so it needs a
    # real instance for the ceiling attribute.
    planner = MultiActionReActPlanner.__new__(MultiActionReActPlanner)
    planner._max_actions_per_turn = 4
    text = _shipped_text("multi_action_planner.json")
    for marker in _mandatory_markers(planner):
        assert marker not in text


def test_prompt_files_contain_no_mandatory_heading_anywhere():
    # Belt and suspenders: the MANDATORY heading convention itself must not
    # appear in any shipped file, whatever planner it came from.
    for filename in (
        "react_planner.json",
        "simple_react_planner.json",
        "multi_action_planner.json",
        "manager_planner.json",
    ):
        data = json.loads(_shipped_text(filename))
        for fi in data.get("format_instructions", []):
            assert "MANDATORY" not in fi, (
                f"a mandatory-format block leaked into {filename}"
            )


def test_load_shipped_builder_rejects_path_traversal() -> None:
    """filename is a bare name inside the package's prompts dir; separators
    and traversal segments must report as typed failures, never resolve
    outside the package (joinpath would happily follow them)."""
    import pytest

    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.planning.base_react_planner import load_shipped_builder

    for bad in ("/etc/passwd", "../../../etc/passwd", "a/b.json", "..", ""):
        with pytest.raises(ConfigurationError):
            load_shipped_builder(bad)
