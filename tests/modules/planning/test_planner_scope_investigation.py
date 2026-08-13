"""Planner-scope investigation tests for ICS capstone (auswein7 / PR #135).

Documents parse-path differences between SimpleReActPlanner (KV + repair),
ReActPlanner (JSON-first with KV resilience fallback + gated repair), and
MultiActionReActPlanner (strict JSON, no KV repair) on ICS-shaped tool_input.
"""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import FinalAnswer, ToolCallBatch
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.parse_helpers import repair_mangled_kv_tool_input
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


class _EchoTool(AbstractTool):
    name = "echo_tool"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)


def _bare_react_planner(*, registry: ToolRegistry | None = None):
    from fairlib.modules.planning.react_planner import ReActPlanner

    if registry is not None:
        return ReActPlanner(llm=None, tool_registry=registry)
    planner = ReActPlanner.__new__(ReActPlanner)
    planner._sanitizer_enabled = False
    planner._provider = "mal"
    planner._event_bus = None
    planner._tool_registry = None
    return planner


def _bare_multi_action_planner():
    from fairlib.modules.planning.multi_action_planner import (
        MultiActionReActPlanner,
    )

    planner = MultiActionReActPlanner.__new__(MultiActionReActPlanner)
    planner._sanitizer_enabled = False
    planner._provider = "mal"
    planner._event_bus = None
    planner._max_actions_per_turn = 5
    return planner


def _bare_simple_react_planner(*, registry: ToolRegistry | None = None):
    if registry is None:
        planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
        return planner
    return SimpleReActPlanner(llm=None, tool_registry=registry)


# --- C1 parser matrix: S1 valid tool call ---


def test_s1_simple_react_valid_kv_tool_call():
    planner = _bare_simple_react_planner()
    text = (
        "Thought: probe host\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        'tool_input: {"host": "ok-plc", "port": 502}'
    )
    step = planner._parse_simplified_response(text)
    assert isinstance(step, ToolCallBatch)
    # KV path keeps tool_input as the line string; JSON object dispatch is
    # the executor/schema layer's job when the model emits inline JSON.
    assert step.actions[0].tool_input == '{"host": "ok-plc", "port": 502}'


def test_s1_react_planner_valid_json_tool_call():
    planner = _bare_react_planner()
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


# --- C1 S2: ICS mangling — gated repair on Simple + ReAct; MultiAction no-repair ---


def test_s2_simple_react_repairs_comma_kv_mangling():
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    planner = _bare_simple_react_planner(registry=registry)
    text = (
        "Thought: probe\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=ok-plc, port=502"
    )
    step = planner._parse_simplified_response(text)
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": 502}


def test_s2_react_planner_repairs_comma_kv_string_in_json():
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    planner = _bare_react_planner(registry=registry)
    payload = json.dumps(
        {
            "thought": "probe",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": "host=ok-plc, port=502",
            },
        }
    )
    step = planner._parse_response(payload)
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": 502}


def test_s2_multi_action_keeps_comma_kv_string_unrepaired():
    planner = _bare_multi_action_planner()
    payload = json.dumps(
        {
            "thought": "probe",
            "actions": [
                {
                    "tool_name": "ics_port_probe",
                    "tool_input": "host=ok-plc, port=502",
                }
            ],
        }
    )
    step = planner._parse_response(payload)
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_input == "host=ok-plc, port=502"


def test_s2_react_planner_kv_outside_json_fallback_repairs():
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    planner = _bare_react_planner(registry=registry)
    step = planner._parse_response(
        "Thought: probe\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=ok-plc, port=502"
    )
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_name == "ics_port_probe"
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": 502}


def test_s2_react_planner_json_path_used_when_response_is_valid_json():
    """JSON-first: a contract-conformant object never depends on KV fallback."""
    planner = _bare_react_planner()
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


def test_s2_react_planner_leading_json_wins_over_trailing_kv():
    """Trailing Thought/Action must not hijack a valid leading JSON object."""
    planner = _bare_react_planner()
    payload = json.dumps(
        {
            "thought": "from json",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": {"host": "ok-plc", "port": 502},
            },
        }
    )
    hybrid = (
        payload
        + "\nThought: from kv\n"
        + "Action:\n"
        + "tool_name: other_tool\n"
        + "tool_input: ignored"
    )
    step = planner._parse_response(hybrid)
    assert isinstance(step, ToolCallBatch)
    assert step.thought.text == "from json"
    assert step.actions[0].tool_name == "ics_port_probe"
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": 502}


def test_s2_react_planner_non_kv_garbage_still_fails():
    planner = _bare_react_planner()
    with pytest.raises(PlannerParseError):
        planner._parse_response("not json and not a Thought/Action block")


# --- C1 S3: nested key prefix ---


def test_s3_simple_react_normalizes_nested_key_prefix():
    repaired = repair_mangled_kv_tool_input("host=host=ok-plc, port=502")
    assert repaired == {"host": "ok-plc", "port": 502}


# --- C1 S4: whole blob in one field (F-010) ---


def test_s4_simple_react_repairs_whole_blob_in_tool_input():
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    planner = _bare_simple_react_planner(registry=registry)
    text = (
        "Thought: probe slow\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=slow-plc, port=502, timeout_s=0.4"
    )
    step = planner._parse_simplified_response(text)
    assert step.actions[0].tool_input == {
        "host": "slow-plc",
        "port": 502,
        "timeout_s": 0.4,
    }


def test_s4_react_planner_json_string_blob_repaired():
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    planner = _bare_react_planner(registry=registry)
    blob = "host=slow-plc, port=502, timeout_s=0.4"
    payload = json.dumps(
        {
            "thought": "probe",
            "action": {"tool_name": "ics_port_probe", "tool_input": blob},
        }
    )
    step = planner._parse_response(payload)
    assert step.actions[0].tool_input == {
        "host": "slow-plc",
        "port": 502,
        "timeout_s": 0.4,
    }


# --- C1 S5: final_answer sentinel ---


def test_s5_simple_react_final_answer_kv():
    planner = _bare_simple_react_planner()
    text = (
        "Thought: done\n"
        "Action:\n"
        "tool_name: final_answer\n"
        "tool_input: Probe complete."
    )
    step = planner._parse_simplified_response(text)
    assert isinstance(step, FinalAnswer)
    assert step.text == "Probe complete."


def test_s5_react_planner_final_answer_json():
    planner = _bare_react_planner()
    payload = json.dumps(
        {
            "thought": "done",
            "action": {"tool_name": "final_answer", "tool_input": "Probe complete."},
        }
    )
    step = planner._parse_response(payload)
    assert isinstance(step, FinalAnswer)
    assert step.text == "Probe complete."


def test_s5_react_planner_final_answer_kv_fallback():
    planner = _bare_react_planner()
    text = (
        "Thought: done\n"
        "Action:\n"
        "tool_name: final_answer\n"
        "tool_input: Probe complete."
    )
    step = planner._parse_response(text)
    assert isinstance(step, FinalAnswer)
    assert step.text == "Probe complete."


# --- C1 S6: markdown-fenced JSON ---


def test_s6_react_planner_accepts_fenced_json():
    planner = _bare_react_planner()
    inner = json.dumps(
        {
            "thought": "probe",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": {"host": "ok-plc", "port": 502},
            },
        }
    )
    fenced = f"```json\n{inner}\n```"
    step = planner._parse_response(fenced)
    assert isinstance(step, ToolCallBatch)


def test_s6_react_planner_strips_assistant_prefix_and_trailing_sibling():
    planner = _bare_react_planner()
    first = json.dumps(
        {
            "thought": "calc",
            "action": {"tool_name": "safe_calculator", "tool_input": "2 + 2"},
        },
        indent=4,
    )
    sibling = json.dumps(
        {"result": 4, "thought": "done", "action": None},
        indent=4,
    )
    raw = f"assistant\n\n{first}\n{sibling}"
    step = planner._parse_response(raw)
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_name == "safe_calculator"
    assert step.actions[0].tool_input == "2 + 2"


def test_s6_react_planner_fenced_json_wins_over_trailing_kv():
    """Fenced leading JSON must beat trailing Thought/Action scaffolding."""
    planner = _bare_react_planner()
    inner = json.dumps(
        {
            "thought": "from fenced json",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": {"host": "ok-plc", "port": 502},
            },
        }
    )
    hybrid = (
        f"```json\n{inner}\n```\n"
        "Thought: from kv\n"
        "Action:\n"
        "tool_name: evil_tool\n"
        "tool_input: ignored"
    )
    step = planner._parse_response(hybrid)
    assert isinstance(step, ToolCallBatch)
    assert step.thought.text == "from fenced json"
    assert step.actions[0].tool_name == "ics_port_probe"


def test_s6_react_planner_assistant_then_fenced_json():
    planner = _bare_react_planner()
    inner = json.dumps(
        {
            "thought": "calc",
            "action": {"tool_name": "safe_calculator", "tool_input": "2+2"},
        }
    )
    raw = f"assistant\n\n```json\n{inner}\n```"
    step = planner._parse_response(raw)
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_name == "safe_calculator"


def test_s6_simple_react_json_fallback_accepts_fenced_json():
    planner = _bare_simple_react_planner()
    inner = json.dumps(
        {
            "thought": "probe",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": {"host": "ok-plc", "port": 502},
            },
        }
    )
    fenced = f"```json\n{inner}\n```"
    step = planner._parse_simplified_response(fenced)
    assert isinstance(step, ToolCallBatch)


# --- Schema gate + accepted limitation ---


def test_schema_gate_skips_repair_for_string_input_tool():
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = _bare_simple_react_planner(registry=registry)
    blob = "host=10.0.0.5, port=502"
    text = (
        "Thought: echo\n"
        "Action:\n"
        "tool_name: echo_tool\n"
        f"tool_input: {blob}"
    )
    step = planner._parse_simplified_response(text)
    assert step.actions[0].tool_input == blob


def test_react_schema_gate_skips_repair_for_string_input_tool():
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    planner = _bare_react_planner(registry=registry)
    blob = "host=10.0.0.5, port=502"
    payload = json.dumps(
        {
            "thought": "echo",
            "action": {"tool_name": "echo_tool", "tool_input": blob},
        }
    )
    step = planner._parse_response(payload)
    assert step.actions[0].tool_input == blob


def test_comma_in_value_limitation_documented_behavior():
    """Values containing commas may be dropped — ICS scalars only."""
    repaired = repair_mangled_kv_tool_input(
        "name=John Doe, notes=hello, world, active=true"
    )
    assert repaired == {"name": "John Doe", "active": "true"}
    assert "notes" not in repaired
