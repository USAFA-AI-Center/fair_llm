# <NOT_REVIEWED>
# tests/modules/planning/test_planner_parse_matrix.py
"""Planner parse-path matrix for ICS-shaped tool_input across reply formats.

A key-value ReActPlanner reads its envelope with one JSON object as
tool_input; a JSON ReActPlanner reads one JSON object and refuses a
key-value reply.
"""

from __future__ import annotations

import json
import time

import pytest
from pydantic import BaseModel, Field

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import ToolCallBatch
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, TextResult, ToolCallContext, ToolOutput
from fairlib.modules.planning.key_value_reply import match_key_value_reply
from fairlib.modules.planning.react_planner import ReActPlanner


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

    async def acall(
        self, tool_input: _ProbeInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"{tool_input.host}:{tool_input.port}")


def _empty_registry() -> ToolRegistry:
    return ToolRegistry()


def _probe_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    return registry


def _react_planner(*, registry: ToolRegistry | None = None) -> ReActPlanner:
    return ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=registry or _empty_registry()
    )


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


def test_match_key_value_reply_accepts_indented_and_same_line_action():
    text = (
        "Thought: probe\n  Action: tool_name: ics_port_probe\n  tool_input: host=ok-plc"
    )
    matched = match_key_value_reply(text)
    assert matched is not None
    assert (matched.thought, matched.tool_name) == ("probe", "ics_port_probe")


def test_match_key_value_reply_rejects_json_with_embedded_tokens():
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
    assert match_key_value_reply(payload) is None


def test_match_key_value_reply_declines_a_label_flood_in_linear_time():
    # 16k Thought: repetitions previously went quadratic on the combined regex.
    blob = ("Thought: " * 16000) + "Action:\ntool_name: t\ntool_input: x"
    start = time.perf_counter()
    # Oversized inputs are rejected by the length cap.
    assert match_key_value_reply(blob) is None
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5
