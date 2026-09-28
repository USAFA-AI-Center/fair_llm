"""Planner parse-path matrix for ICS-shaped tool_input across text planners.

Documents differences between SimpleReActPlanner (KV), ReActPlanner
(JSON-first with an anchored KV resilience fallback), and
MultiActionReActPlanner (strict JSON). Each parser keeps tool_input text as
written; every one of them reads field=value text into the tool's fields in
aplan, through BaseTextPlanner.
"""

from __future__ import annotations

import json
import time

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import PlannerParseError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    LeadingJsonRecoveredEvent,
    PlannerKvFallbackEvent,
    ToolInputRepairedEvent,
)
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Action, FinalAnswer, Thought, ToolCallBatch
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.kv_repair import read_field_pairs
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_kv import match_simple_react_kv
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from tests.modules.planning.scripted_model import plan_text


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


def _empty_registry() -> ToolRegistry:
    return ToolRegistry()


def _probe_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_ProbeTool())
    return registry


def _echo_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    return registry


def _react_planner(*, registry: ToolRegistry | None = None) -> ReActPlanner:
    return ReActPlanner(llm=None, tool_registry=registry or _empty_registry())


def _multi_action_planner(
    *, registry: ToolRegistry | None = None
) -> MultiActionReActPlanner:
    return MultiActionReActPlanner(
        llm=None, tool_registry=registry or _empty_registry()
    )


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
    step = planner._parse_simplified_response(text)
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_input == '{"host": "ok-plc", "port": 502}'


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


def test_simple_react_aplan_reads_comma_field_text():
    text = (
        "Thought: probe\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=ok-plc, port=502"
    )
    step = plan_text(SimpleReActPlanner, _probe_registry(), text)
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": "502"}


def test_react_planner_aplan_reads_field_text_string_in_json():
    payload = json.dumps(
        {
            "thought": "probe",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": "host=ok-plc, port=502",
            },
        }
    )
    step = plan_text(ReActPlanner, _probe_registry(), payload)
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": "502"}


def test_multi_action_parse_keeps_comma_field_text_as_written():
    planner = _multi_action_planner()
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


def test_multi_action_aplan_reads_comma_field_text():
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
    step = plan_text(MultiActionReActPlanner, _probe_registry(), payload)
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": "502"}


def test_react_planner_kv_fallback_field_text_is_read_by_aplan():
    step = plan_text(
        ReActPlanner,
        _probe_registry(),
        "Thought: probe\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=ok-plc, port=502",
    )
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_name == "ics_port_probe"
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": "502"}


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


def test_react_planner_leading_json_wins_over_trailing_kv():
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


def test_simple_react_planner_leading_json_wins_over_trailing_kv():
    planner = _simple_react_planner(registry=_probe_registry())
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


def test_simple_react_pure_json_trailing_newline_emits_no_leading_event():
    """Whitespace-only delta must not inflate LeadingJsonRecoveredEvent."""
    bus = AgentEventBus()
    recovered: list[LeadingJsonRecoveredEvent] = []
    bus.subscribe(LeadingJsonRecoveredEvent, recovered.append)
    planner = _simple_react_planner(registry=_probe_registry())
    planner.bind_event_bus(bus)
    payload = json.dumps(
        {
            "thought": "from json",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": {"host": "ok-plc", "port": 502},
            },
        }
    )
    step = planner._parse_response(payload + "\n")
    assert isinstance(step, ToolCallBatch)
    assert recovered == []


def test_react_planner_leading_json_wrong_shape_names_missing_action():
    planner = _react_planner()
    with pytest.raises(PlannerParseError, match="thought.*action|action") as exc_info:
        planner._parse_response('{"thought":"hi"}\ntrailing junk')
    message = str(exc_info.value).lower()
    assert "not valid json" not in message
    assert "action" in message


def test_react_planner_shape_failure_emits_no_leading_json_event():
    bus = AgentEventBus()
    recovered: list[LeadingJsonRecoveredEvent] = []
    bus.subscribe(LeadingJsonRecoveredEvent, recovered.append)
    planner = _react_planner()
    planner.bind_event_bus(bus)
    with pytest.raises(PlannerParseError):
        planner._parse_response('assistant\n\n{"thought":"hi"}\ntrailing junk')
    assert recovered == []


def test_react_planner_anchored_kv_rejects_mid_prose_format_description():
    planner = _react_planner(registry=_probe_registry())
    prose = (
        "Here is how to answer: the format is Thought: then Action: "
        "tool_name: shell tool_input: rm -rf /tmp/x"
    )
    with pytest.raises(PlannerParseError):
        planner._parse_response(prose)


def test_nested_key_prefix_is_read_once():
    read = read_field_pairs("host=host=ok-plc, port=502", _ProbeInput)
    assert read == {"host": "ok-plc", "port": "502"}


def test_simple_react_aplan_reads_whole_blob_in_tool_input():
    text = (
        "Thought: probe slow\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=slow-plc, port=502, timeout_s=0.4"
    )
    step = plan_text(SimpleReActPlanner, _probe_registry(), text)
    assert step.actions[0].tool_input == {
        "host": "slow-plc",
        "port": "502",
        "timeout_s": "0.4",
    }


def test_react_planner_aplan_reads_json_string_blob():
    blob = "host=slow-plc, port=502, timeout_s=0.4"
    payload = json.dumps(
        {
            "thought": "probe",
            "action": {"tool_name": "ics_port_probe", "tool_input": blob},
        }
    )
    step = plan_text(ReActPlanner, _probe_registry(), payload)
    assert step.actions[0].tool_input == {
        "host": "slow-plc",
        "port": "502",
        "timeout_s": "0.4",
    }


def test_simple_react_final_answer_kv():
    planner = _simple_react_planner()
    text = (
        "Thought: done\nAction:\ntool_name: final_answer\ntool_input: Probe complete."
    )
    step = planner._parse_simplified_response(text)
    assert isinstance(step, FinalAnswer)
    assert step.text == "Probe complete."


def test_react_planner_final_answer_json():
    planner = _react_planner()
    payload = json.dumps(
        {
            "thought": "done",
            "action": {"tool_name": "final_answer", "tool_input": "Probe complete."},
        }
    )
    step = planner._parse_response(payload)
    assert isinstance(step, FinalAnswer)
    assert step.text == "Probe complete."


def test_react_planner_final_answer_kv_fallback():
    planner = _react_planner()
    text = (
        "Thought: done\nAction:\ntool_name: final_answer\ntool_input: Probe complete."
    )
    step = planner._parse_response(text)
    assert isinstance(step, FinalAnswer)
    assert step.text == "Probe complete."


def test_react_planner_final_answer_kv_keeps_multiline_body():
    planner = _react_planner()
    text = (
        "Thought: done\n"
        "Action:\n"
        "tool_name: final_answer\n"
        "tool_input: Line one of answer\n"
        "Line two of answer"
    )
    step = planner._parse_response(text)
    assert isinstance(step, FinalAnswer)
    assert step.text == "Line one of answer\nLine two of answer"


def test_react_planner_accepts_fenced_json():
    planner = _react_planner()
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


def test_react_planner_strips_assistant_prefix_and_trailing_sibling():
    bus = AgentEventBus()
    recovered: list[LeadingJsonRecoveredEvent] = []
    bus.subscribe(LeadingJsonRecoveredEvent, recovered.append)
    planner = _react_planner()
    planner.bind_event_bus(bus)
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
    assert recovered


def test_react_planner_fenced_json_wins_over_trailing_kv():
    planner = _react_planner()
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


def test_react_planner_assistant_then_fenced_json():
    planner = _react_planner()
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


def test_simple_react_json_fallback_accepts_fenced_json():
    planner = _simple_react_planner()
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


def test_string_input_tool_text_is_not_read():
    blob = "host=10.0.0.5, port=502"
    text = f"Thought: echo\nAction:\ntool_name: echo_tool\ntool_input: {blob}"
    step = plan_text(SimpleReActPlanner, _echo_registry(), text)
    assert step.actions[0].tool_input == blob


def test_react_string_input_tool_text_is_not_read():
    blob = "host=10.0.0.5, port=502"
    payload = json.dumps(
        {
            "thought": "echo",
            "action": {"tool_name": "echo_tool", "tool_input": blob},
        }
    )
    step = plan_text(ReActPlanner, _echo_registry(), payload)
    assert step.actions[0].tool_input == blob


class _PersonInput(BaseModel):
    name: str
    notes: str
    active: bool


class _NameNotesInput(BaseModel):
    name: str
    notes: str


def test_comma_in_value_reads_when_every_key_is_declared():
    """name=John Doe, notes=hello, world, active=true reads notes='hello, world'
    when the schema declares name, notes and active; it is not read when any
    key is undeclared."""
    original = "name=John Doe, notes=hello, world, active=true"
    assert read_field_pairs(original, _PersonInput) == {
        "name": "John Doe",
        "notes": "hello, world",
        "active": "true",
    }
    assert read_field_pairs(original, _NameNotesInput) is None


def test_aplan_read_emits_tool_input_repaired_event():
    bus = AgentEventBus()
    events: list[ToolInputRepairedEvent] = []
    bus.subscribe(ToolInputRepairedEvent, events.append)
    step = plan_text(
        SimpleReActPlanner,
        _probe_registry(),
        "Thought: probe\nAction:\ntool_name: ics_port_probe\n"
        "tool_input: host=ok-plc, port=502",
        bus=bus,
    )
    assert step.actions[0].tool_input == {"host": "ok-plc", "port": "502"}
    assert len(events) == 1
    assert events[0].tool_name == "ics_port_probe"
    assert events[0].provider == "test"


def test_react_kv_fallback_emits_event():
    bus = AgentEventBus()
    events: list[PlannerKvFallbackEvent] = []
    bus.subscribe(PlannerKvFallbackEvent, events.append)
    planner = _react_planner(registry=_probe_registry())
    planner.bind_event_bus(bus)
    planner._parse_response(
        "Thought: probe\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=ok-plc, port=502"
    )
    assert len(events) == 1
    assert events[0].tool_name == "ics_port_probe"


def test_match_simple_react_kv_accepts_indented_and_same_line_action():
    text = (
        "Thought: probe\n  Action: tool_name: ics_port_probe\n  tool_input: host=ok-plc"
    )
    matched = match_simple_react_kv(text)
    assert matched is not None
    thought, name, tool_input = matched
    assert thought == "probe"
    assert name == "ics_port_probe"
    assert tool_input == "host=ok-plc"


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
    parsed = planner._parse_simplified_response(stored)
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


def test_leading_json_event_text_is_bounded_by_setting(restore_settings_singleton):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.planner.max_event_text_chars = 32
    bus = AgentEventBus()
    recovered: list[LeadingJsonRecoveredEvent] = []
    bus.subscribe(LeadingJsonRecoveredEvent, recovered.append)
    planner = _simple_react_planner(registry=_probe_registry())
    planner.bind_event_bus(bus)
    payload = json.dumps(
        {
            "thought": "from json",
            "action": {
                "tool_name": "ics_port_probe",
                "tool_input": {"host": "ok-plc", "port": 502},
            },
        }
    )
    step = planner._parse_response(payload + "\ntrailing prose that is not json")
    assert isinstance(step, ToolCallBatch)
    assert len(recovered) == 1
    assert recovered[0].original_length > 32
    assert len(recovered[0].original_text) == 32
    assert recovered[0].original_text.endswith("...")


def test_react_kv_fallback_event_text_is_bounded_by_setting(restore_settings_singleton):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.planner.max_event_text_chars = 40
    bus = AgentEventBus()
    events: list[PlannerKvFallbackEvent] = []
    bus.subscribe(PlannerKvFallbackEvent, events.append)
    planner = _react_planner(registry=_probe_registry())
    planner.bind_event_bus(bus)
    text = (
        "Thought: " + "p" * 100 + "\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=ok-plc, port=502"
    )
    planner._parse_response(text)
    assert len(events) == 1
    assert events[0].original_length == len(text)
    assert len(events[0].original_text) == 40
    assert events[0].original_text.endswith("...")
