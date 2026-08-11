"""Repair comma-separated key=value tool_input blobs from small local models."""

from fairlib.modules.planning.simple_react_planner import (
    SimpleReActPlanner,
    repair_mangled_kv_tool_input,
)


def test_repair_mangled_kv_tool_input_parses_multi_field_blob():
    repaired = repair_mangled_kv_tool_input(
        "host=slow-plc, port=502, timeout_s=0.4"
    )
    assert repaired == {
        "host": "slow-plc",
        "port": 502,
        "timeout_s": 0.4,
    }


def test_repair_mangled_kv_tool_input_leaves_scalar_unchanged():
    assert repair_mangled_kv_tool_input("2+2") == "2+2"


def test_repair_mangled_kv_tool_input_leaves_single_pair_unchanged():
    assert repair_mangled_kv_tool_input("host=ok-plc") == "host=ok-plc"


def test_repair_mangled_kv_tool_input_preserves_dotted_hostnames():
    repaired = repair_mangled_kv_tool_input("host=192.168.1.1, port=502")
    assert repaired == {"host": "192.168.1.1", "port": 502}


def test_repair_mangled_kv_tool_input_strips_nested_key_prefix():
    repaired = repair_mangled_kv_tool_input("host=host=slow-plc, port=502")
    assert repaired == {"host": "slow-plc", "port": 502}


def test_parse_simplified_response_repairs_mangled_tool_input():
    planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
    text = (
        "Thought: probe slow host\n"
        "Action:\n"
        "tool_name: ics_port_probe\n"
        "tool_input: host=slow-plc, port=502, timeout_s=0.4"
    )
    result = planner._parse_simplified_response(text)
    action = result.actions[0]
    assert action.tool_name == "ics_port_probe"
    assert action.tool_input == {
        "host": "slow-plc",
        "port": 502,
        "timeout_s": 0.4,
    }


def test_parse_simplified_response_skips_kv_repair_for_final_answer():
    planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
    answer = (
        "Two devices found: host=10.0.0.5, port=502 and host=10.0.0.6, port=503"
    )
    text = (
        "Thought: summarize findings\n"
        "Action:\n"
        "tool_name: final_answer\n"
        f"tool_input: {answer}"
    )
    result = planner._parse_simplified_response(text)
    assert result.text == answer
