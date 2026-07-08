"""SimpleReActPlanner's JSON fallback with non-string values.

The KV regex always yields strings, but the secondary JSON shape may carry a
structured tool_input or a numeric thought. Those must parse (mirroring
ReActPlanner) or fail typed - never escape as an untyped AttributeError past
the agent's PlannerParseError retry path.
"""

import json

from fairlib.core.message import Action, FinalAnswer
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


def _parse(payload):
    planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
    return planner._parse_simplified_response(json.dumps(payload))


def test_json_fallback_dict_tool_input_parses():
    step = _parse(
        {"thought": "use t", "action": {"tool_name": "t", "tool_input": {"a": 1}}}
    )
    thought, action = step
    assert isinstance(action, Action) and action.tool_input == {"a": 1}


def test_json_fallback_numeric_thought_parses():
    step = _parse(
        {"thought": 42, "action": {"tool_name": "t", "tool_input": "x"}}
    )
    thought, action = step
    assert thought.text == "42"


def test_json_fallback_structured_final_answer_coerced_to_text():
    step = _parse(
        {
            "thought": "done",
            "action": {"tool_name": "final_answer", "tool_input": {"answer": 7}},
        }
    )
    assert isinstance(step, FinalAnswer) and "7" in step.text
