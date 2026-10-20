# <NOT_REVIEWED>
"""Planner parse-path matrix for ICS-shaped tool_input across text planners.

SimpleReActPlanner reads its key-value envelope with one JSON object as
tool_input; ReActPlanner and MultiActionReActPlanner read one JSON object
and refuse a key-value reply.
"""

from __future__ import annotations

import json
import time

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Action, Thought, ToolCallBatch
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_kv import match_simple_react_kv
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


class _ProbeInput(BaseModel):
    host: str = Field(description="Target host.")
    port: int = Field(description="Target port.")
    timeout_s: float = Field(default=2.0, description="Probe timeout.")


class _ProbeTool(AbstractTool):
    name = "ics_port_probe"
    description = "Probe a Modbus port."
    input_schema = _ProbeInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL

    async def acall(self, tool_input: _ProbeInput) -> ToolOutput:
        return TextResult(result=f"{tool_input.host}:{tool_input.port}")


def _empty_registry() -> ToolRegistry:
    return ToolRegistry()


def _probe_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    return registry


def _react_planner(*, registry: ToolRegistry | None = None) -> ReActPlanner:
    return ReActPlanner(llm=None, tool_registry=registry or _empty_registry())


def _simple_react_planner(
    *, registry: ToolRegistry | None = None
) -> SimpleReActPlanner:
    return SimpleReActPlanner(llm=None, tool_registry=registry or _empty_registry())


def test_simple_react_valid_kv_tool_call():
    planner = _simple_react_planner()
    text = (
        "Thought: probe host\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        'tool_input: {"host": "ok-plc", "port": 502}'
    )
    step = planner._parse_response(text)
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": 502}


def test_react_planner_valid_json_tool_call():
    planner = _react_planner()
    payload = json.dumps(
        {
            "thought": "probe host",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": {"host": "ok-plc", "port": 502},
            },
        }
    )
    step = planner._parse_response(payload)
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": 502}


def test_react_planner_json_path_used_when_response_is_valid_json():
    planner = _react_planner()
    payload = json.dumps(
        {
            "thought": "from json",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": {"host": "ok-plc", "port": 502},
            },
        }
    )
    step = planner._parse_response(payload)
    assert isinstance(step, ToolCallBatch)
    assert step.thought.text == "from json"
    assert step.actions[0].tool_name == "ics_port_probe"
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": 502}


def test_react_planner_leading_json_wrong_shape_names_missing_action():
    planner = _react_planner()
    with pytest.raises(PlannerParseError, match="thought.*action|action") as exc_info:
        planner._parse_response('{"thought":"hi"}\ntrailing junk')
    message = str(exc_info.value).lower()
    assert "not valid json" not in message
    assert "action" in message


def test_react_planner_refuses_a_mid_prose_format_description():
    planner = _react_planner(registry=_probe_registry())
    prose = (
        "Here is how to answer: the format is Thought: then Action: "
        "tool_name: shell tool_input: rm -rf /tmp/x"
    )
    with pytest.raises(PlannerParseError):
        planner._parse_response(prose)


def test_match_simple_react_kv_accepts_indented_and_same_line_action():
    text = (
        "Thought: probe\n  Action: tool_name: ics_port_probe\n  tool_input: host=ok-plc"
    )
    matched = match_simple_react_kv(text)
    assert matched is not None
    assert (matched.thought, matched.tool_name) == ("probe", "ics_port_probe")


def test_match_simple_react_kv_rejects_json_with_embedded_tokens():
    payload = json.dumps(
        {
            "thought": "Thought: nested Action: tool_name: x tool_input: y",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": {"host": "ok-plc", "port": 502},
            },
        },
        indent=4,
    )
    assert match_simple_react_kv(payload) is None


def test_simple_react_json_memory_roundtrip_with_dict_tool_input():
    planner = _simple_react_planner(registry=_probe_registry())
    step = ToolCallBatch(
        thought=Thought(text="Thought: nested Action: tool_name: x"),
        actions=(
            Action(
                tool_name="ics_port_probe",
                tool_input={"host": "ok-plc", "port": "502"},
            ),
        ),
    )
    stored = planner.format_turn_for_memory(step).content
    parsed = planner._parse_response(stored)
    assert isinstance(parsed, ToolCallBatch)
    assert parsed.actions[0].tool_name == "ics_port_probe"
    assert parsed.actions[0].tool_input == {"host": "ok-plc", "port": "502"}
    # 16k Thought: repetitions previously went quadratic on the combined regex.
    blob = ("Thought: " * 16000) + "Action:\ntool_name: t\ntool_input: x"
    start = time.perf_counter()
    # Oversized inputs are rejected by the length cap.
    assert match_simple_react_kv(blob) is None
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5
