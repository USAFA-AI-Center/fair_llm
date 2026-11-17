# tests/modules/mal/test_schema_dialects.py
"""The provider schema dialects: one keyword rule, the structural limits, and OpenAI's null removal."""

import json
from typing import Any, Dict

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.modules.mal.schema_dialects import (
    ANTHROPIC,
    GEMINI,
    GRAMMAR,
    OPENAI_STRICT,
    prepared_schema,
    schema_refusal,
    without_added_nulls,
)
from tests.wall_clock import within

_DIALECTS = (OPENAI_STRICT, ANTHROPIC, GEMINI, GRAMMAR)


def _closed(properties, required=None):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


def _refusal(schema, dialect) -> str:
    """The reason the dialect gives for a schema it cannot express."""
    reason = schema_refusal(schema, dialect)
    assert reason is not None
    return reason


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_a_plain_closed_object_is_expressed_on_every_dialect(dialect):
    schema = _closed({"a": {"type": "string"}, "b": {"type": "integer"}})
    assert schema_refusal(schema, dialect) is None
    assert prepared_schema(schema, dialect).schema == schema


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_value_constraints_and_annotations_are_left_out_never_refused(dialect):
    schema = _closed(
        {
            "a": {
                "type": "integer",
                "minimum": 1,
                "maximum": 9,
                "title": "A",
                "default": 3,
                "examples": [4],
            },
            "b": {"type": "string", "pattern": "^x$", "maxLength": 3, "format": "date"},
            "m": {
                "type": "array",
                "items": {"type": "integer"},
                "uniqueItems": True,
            },
        }
    )
    assert schema_refusal(schema, dialect) is None
    sent = prepared_schema(schema, dialect).schema
    sent_text = json.dumps(sent)
    for keyword in ("minimum", "maximum", "title", "default", "examples", "pattern"):
        assert f'"{keyword}"' not in sent_text
    # The schema the caller passed is never changed.
    assert schema["properties"]["a"]["minimum"] == 1


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_an_unknown_keyword_is_refused_naming_it_and_where(dialect):
    schema = _closed({"a": {"type": "string", "contains": "v"}})
    reason = _refusal(schema, dialect)
    assert reason == (
        f"the {dialect} schema dialect cannot express the keyword 'contains' at "
        "'#/properties/a'"
    )
    assert "v'" not in reason.split("at")[-1]


@pytest.mark.parametrize(
    ("dialect", "refused"),
    [(OPENAI_STRICT, True), (ANTHROPIC, True), (GEMINI, False), (GRAMMAR, False)],
)
def test_an_open_object_is_refused_where_every_object_is_closed(dialect, refused):
    bag = _closed({"bag": {"type": "object", "additionalProperties": True}})
    reason = schema_refusal(bag, dialect)
    assert (reason is not None) is refused
    if refused:
        assert reason is not None
        assert "an open object" in reason and "'#/properties/bag'" in reason


@pytest.mark.parametrize("dialect", [OPENAI_STRICT, ANTHROPIC])
def test_a_map_is_an_open_object_where_every_object_is_closed(dialect):
    schema = _closed(
        {
            "m": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "propertyNames": {"pattern": "^[0-9]+$"},
            }
        }
    )
    assert "an open object" in _refusal(schema, dialect)


@pytest.mark.parametrize("dialect", [GEMINI, GRAMMAR])
def test_a_pattern_keyed_map_keeps_its_values_and_drops_its_key_pattern(dialect):
    schema = _closed(
        {
            "m": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "propertyNames": {"pattern": "^[0-9]+$"},
            }
        }
    )
    sent = prepared_schema(schema, dialect).schema
    assert sent["properties"]["m"] == {
        "type": "object",
        "additionalProperties": {"type": "string"},
    }


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_an_x_key_is_an_annotation_left_out_at_every_level(dialect):
    schema = {
        **_closed({"a": {"$ref": "#/$defs/A", "x-ui": "p"}}),
        "x-ui": "root",
        "$defs": {"A": {"type": "string", "x-ui": "def"}},
    }
    assert schema_refusal(schema, dialect) is None
    assert "x-ui" not in json.dumps(prepared_schema(schema, dialect).schema)


@pytest.mark.parametrize(
    ("dialect", "refused"),
    [(OPENAI_STRICT, False), (ANTHROPIC, True), (GEMINI, False), (GRAMMAR, False)],
)
def test_recursion_is_refused_on_anthropic_only(dialect, refused):
    schema = {
        "type": "object",
        "properties": {"next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}},
        "required": ["next"],
        "additionalProperties": False,
        "$defs": {"Node": _closed({"child": {"$ref": "#/$defs/Node"}})},
    }
    reason = schema_refusal(schema, dialect)
    assert (reason is not None) is refused
    if refused:
        assert reason is not None
        assert "a recursive schema" in reason


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_a_reference_outside_defs_is_refused(dialect):
    schema = _closed({"a": {"$ref": "https://example.com/schema"}})
    assert "a $ref outside #/$defs" in _refusal(schema, dialect)


@pytest.mark.parametrize(
    ("keyword", "dialects"),
    [
        ("oneOf", (OPENAI_STRICT, ANTHROPIC, GEMINI)),
        ("prefixItems", (OPENAI_STRICT, ANTHROPIC, GEMINI)),
        ("const", (GEMINI,)),
    ],
)
def test_structure_a_dialect_does_not_take_is_refused_by_keyword(keyword, dialects):
    nodes = {
        "oneOf": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        "prefixItems": {
            "type": "array",
            "prefixItems": [{"type": "string"}],
            "minItems": 1,
            "maxItems": 1,
        },
        "const": {"const": "x"},
    }
    schema = _closed({"a": nodes[keyword]})
    for dialect in _DIALECTS:
        reason = schema_refusal(schema, dialect)
        assert (reason is not None) is (dialect in dialects), dialect
        if reason is not None:
            assert f"the keyword '{keyword}'" in reason


def test_openai_strict_requires_every_property_and_makes_an_optional_one_nullable():
    schema = _closed(
        {
            "a": {"type": "string"},
            "b": {"type": "integer", "default": 3},
            "c": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        },
        required=["a"],
    )
    prepared = prepared_schema(schema, OPENAI_STRICT)
    sent = prepared.schema
    assert sent["required"] == ["a", "b", "c"]
    assert sent["properties"]["b"] == {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    assert sent["properties"]["c"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert prepared.adds_nulls


def test_openai_strict_removes_only_the_nulls_it_added():
    schema = _closed(
        {
            "a": {"type": "string"},
            "b": {"type": "integer"},
            "c": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        },
        required=["a"],
    )
    prepared = prepared_schema(schema, OPENAI_STRICT)
    text, removed = without_added_nulls('{"a": "x", "b": null, "c": null}', prepared)
    assert json.loads(text) == {"a": "x", "c": None}
    assert removed == ["#/b"]
    unchanged = '{"a": "x", "b": 2, "c": null}'
    assert without_added_nulls(unchanged, prepared) == (unchanged, [])


def test_null_removal_follows_references_and_tagged_members():
    member = {
        "type": "object",
        "properties": {
            "tool_name": {"type": "string", "enum": ["t"]},
            "tool_input": {"$ref": "#/$defs/t"},
        },
        "required": ["tool_name", "tool_input"],
        "additionalProperties": False,
    }
    final = _closed(
        {
            "tool_name": {"type": "string", "enum": ["final_answer"]},
            "tool_input": _closed({"text": {"type": "string"}}),
        }
    )
    schema = {
        **_closed(
            {"thought": {"type": "string"}, "action": {"anyOf": [member, final]}}
        ),
        "$defs": {
            "t": _closed({"q": {"type": "string"}, "n": {"type": "integer"}}, ["q"])
        },
    }
    prepared = prepared_schema(schema, OPENAI_STRICT)
    reply = {
        "thought": "go",
        "action": {"tool_name": "t", "tool_input": {"q": "x", "n": None}},
    }
    text, removed = without_added_nulls(json.dumps(reply), prepared)
    assert json.loads(text)["action"]["tool_input"] == {"q": "x"}
    assert removed == ["#/action/tool_input/n"]


@pytest.mark.parametrize(
    "reply",
    ['{"a": "x", "a": "y", "b": null}', '{"a": NaN, "b": null}', "not json"],
    ids=["repeated-key", "nan", "not-json"],
)
def test_a_reply_validation_must_refuse_is_returned_as_written(reply):
    prepared = prepared_schema(
        _closed({"a": {"type": "string"}, "b": {"type": "integer"}}, ["a"]),
        OPENAI_STRICT,
    )
    assert without_added_nulls(reply, prepared) == (reply, [])


def test_openai_strict_refuses_a_nullable_field_with_another_default():
    schema = _closed(
        {"n": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": 5}},
        required=[],
    )
    reason = _refusal(schema, OPENAI_STRICT)
    assert "admits null and has a default other than null" in reason
    for dialect in (ANTHROPIC, GEMINI, GRAMMAR):
        assert schema_refusal(schema, dialect) is None


@pytest.mark.parametrize("dialect", [OPENAI_STRICT, ANTHROPIC])
def test_a_schema_with_no_type_is_refused_where_every_schema_is_typed(dialect):
    assert "a schema with no type" in _refusal(_closed({"a": {}}), dialect)


def test_an_unknown_dialect_is_a_configuration_error():
    with pytest.raises(ConfigurationError, match="no schema dialect"):
        schema_refusal(_closed({}), "yaml")


def test_a_refused_schema_cannot_be_prepared():
    with pytest.raises(ConfigurationError, match="the keyword 'not'"):
        prepared_schema(_closed({"a": {"not": {"type": "string"}}}), GRAMMAR)


@pytest.mark.parametrize("value", [[], "x", None])
def test_a_schema_that_is_not_a_dict_is_refused(value):
    assert "must be a dict" in _refusal(value, GRAMMAR)


def _diamond_chain(length, *, optional):
    """length unions of two members that name the same next definition."""
    defs = {}
    for index in range(length):
        target = {"$ref": f"#/$defs/D{index + 1}"}
        defs[f"D{index}"] = {"anyOf": [dict(target), dict(target)]}
    defs[f"D{length}"] = {"type": "string"}
    properties = {"chained": {"$ref": "#/$defs/D0"}, "n": {"type": "integer"}}
    return {
        **_closed(properties, required=["n"] if optional else ["chained"]),
        "$defs": defs,
    }


def test_unions_sharing_their_targets_are_read_once_per_node():
    schema = _diamond_chain(40, optional=True)
    assert within(5.0, lambda: schema_refusal(schema, OPENAI_STRICT)) is None
    prepared = within(5.0, lambda: prepared_schema(schema, OPENAI_STRICT))
    assert prepared.schema["properties"]["chained"]["anyOf"][-1] == {"type": "null"}


def test_a_reply_that_fits_no_member_of_shared_unions_is_read_once_per_node():
    prepared = prepared_schema(_diamond_chain(40, optional=False), OPENAI_STRICT)
    reply = json.dumps({"chained": 12345, "n": None})
    text, removed = within(5.0, lambda: without_added_nulls(reply, prepared))
    assert json.loads(text) == {"chained": 12345}
    assert removed == ["#/n"]


def test_a_reference_cycle_adds_no_null_of_its_own():
    schema = {
        **_closed({"loop": {"$ref": "#/$defs/L"}}, required=[]),
        "$defs": {"L": {"anyOf": [{"$ref": "#/$defs/L"}, {"type": "string"}]}},
    }
    prepared = prepared_schema(schema, OPENAI_STRICT)
    assert prepared.schema["properties"]["loop"] == {
        "anyOf": [{"$ref": "#/$defs/L"}, {"type": "null"}]
    }


def _two_node_cycle(order):
    """A takes null directly, B only through A; order is the property order."""
    defs = {
        "A": {"anyOf": [{"$ref": "#/$defs/B"}, {"type": "null"}]},
        "B": {"anyOf": [{"$ref": "#/$defs/A"}, {"type": "string"}]},
    }
    properties = {
        name.lower(): {"$ref": f"#/$defs/{name}", "default": None} for name in order
    }
    return defs, properties


@pytest.mark.parametrize("order", [("A", "B"), ("B", "A")])
def test_every_node_of_a_reference_cycle_takes_null_whichever_is_read_first(order):
    from fairlib.modules.mal.schema_dialects import _Walk

    defs, _ = _two_node_cycle(order)
    walk = _Walk(GEMINI, {"type": "object", "properties": {}, "$defs": defs})
    verdicts = {
        name: walk.admits_null({"$ref": f"#/$defs/{name}"}, "#") for name in order
    }
    assert verdicts == {"A": True, "B": True}


def test_property_order_does_not_change_the_nulls_added_to_a_reference_cycle():
    sent = []
    for order in (("A", "B"), ("B", "A")):
        defs, properties = _two_node_cycle(order)
        prepared = prepared_schema(
            {**_closed(properties, required=[]), "$defs": defs}, OPENAI_STRICT
        )
        sent.append({key: prepared.schema["properties"][key] for key in ("a", "b")})
        assert not prepared.adds_nulls
        reply = '{"a": null, "b": null}'
        assert without_added_nulls(reply, prepared) == (reply, [])
    assert sent[0] == sent[1]
    for order in (("A", "B"), ("B", "A")):
        defs, properties = _two_node_cycle(order)
        properties["b"] = {**properties["b"], "default": "x"}
        reason = _refusal(
            {**_closed(properties, required=[]), "$defs": defs}, OPENAI_STRICT
        )
        assert "admits null and has a default other than null" in reason


def test_the_reading_refuses_past_its_step_cap(monkeypatch):
    from fairlib.modules.mal import schema_dialects

    monkeypatch.setattr(schema_dialects, "_MAX_VISITS", 5)
    reason = _refusal(_diamond_chain(10, optional=True), OPENAI_STRICT)
    assert "a schema whose reading takes more than 5 steps" in reason


def test_a_reply_past_the_visit_cap_is_returned_as_written(monkeypatch):
    from fairlib.modules.mal import schema_dialects

    prepared = prepared_schema(_diamond_chain(10, optional=False), OPENAI_STRICT)
    monkeypatch.setattr(schema_dialects, "_MAX_VISITS", 5)
    reply = json.dumps({"chained": 1, "n": None})
    assert without_added_nulls(reply, prepared) == (reply, [])


# The cost of a reading: every step of the schema walk and the null removal
# is counted, so the work grows with the size of the schema and the reply.


def _module_code() -> list:
    """Every code object of the dialect module: its functions, methods and their nested code."""
    import types

    from fairlib.modules.mal import schema_dialects

    pending = []
    for value in vars(schema_dialects).values():
        if getattr(value, "__module__", None) != schema_dialects.__name__:
            continue
        if isinstance(value, types.FunctionType):
            pending.append(value.__code__)
        elif isinstance(value, type):
            for member in vars(value).values():
                function = getattr(member, "fget", member)
                if isinstance(function, types.FunctionType):
                    pending.append(function.__code__)
    found = []
    while pending:
        code = pending.pop()
        found.append(code)
        pending.extend(c for c in code.co_consts if isinstance(c, types.CodeType))
    return found


def _lines_run(call) -> int:
    """The lines of the dialect module call executes, counted by sys.monitoring."""
    import sys

    monitoring = getattr(sys, "monitoring", None)
    if monitoring is None:
        pytest.skip("sys.monitoring needs Python 3.12")
    tool = next((i for i in (3, 4, 2, 0) if monitoring.get_tool(i) is None), None)
    if tool is None:
        pytest.skip("no free sys.monitoring tool id (3, 4, 2 and 0 are all taken)")
    count = 0

    def line(code, number):
        nonlocal count
        count += 1

    codes = _module_code()
    # The id is taken right before the try, and every step after it runs
    # inside it, so the finally frees the id whatever raises.
    monitoring.use_tool_id(tool, "schema dialect work")
    try:
        monitoring.register_callback(tool, monitoring.events.LINE, line)
        for code in codes:
            monitoring.set_local_events(tool, code, monitoring.events.LINE)
        call()
    finally:
        for code in codes:
            monitoring.set_local_events(tool, code, 0)
        monitoring.register_callback(tool, monitoring.events.LINE, None)
        monitoring.free_tool_id(tool)
    return count


def _json_size(value) -> int:
    if isinstance(value, dict):
        return 1 + sum(_json_size(item) for item in value.values())
    if isinstance(value, list):
        return 1 + sum(_json_size(item) for item in value)
    return 1


def _alias_fan(chain, fan, *, cyclic=False, spread=False):
    """A chain of chain alias definitions, and a union of fan members naming it."""
    defs: Dict[str, Dict[str, Any]] = {
        f"R{i}": {"$ref": f"#/$defs/R{i + 1}"} for i in range(chain)
    }
    defs[f"R{chain}"] = {"$ref": "#/$defs/R0"} if cyclic else {"type": "string"}
    defs["U"] = {
        "anyOf": [
            {"$ref": f"#/$defs/R{member % chain if spread else 0}"}
            for member in range(fan)
        ]
    }
    return {
        **_closed({"opt": {"$ref": "#/$defs/U"}}, required=[]),
        "$defs": defs,
    }


# The most lines a reading runs per JSON value of its input; a reading that
# walks a reference chain once per member runs the chain's length per value.
_LINES_PER_VALUE = 100

_FAMILY = [
    pytest.param(_alias_fan(chain, fan, **shape), id=f"{chain}x{fan}-{label}")
    for chain, fan in ((20, 200), (100, 1000), (200, 2000))
    for label, shape in (
        ("chain", {}),
        ("cyclic", {"cyclic": True}),
        ("spread", {"spread": True}),
    )
] + [
    pytest.param(_diamond_chain(60, optional=True), id="diamond"),
]


def _quietly(call):
    def run():
        try:
            call()
        except ConfigurationError:
            pass

    return run


@pytest.mark.parametrize("schema", _FAMILY)
@pytest.mark.parametrize("dialect", _DIALECTS)
def test_the_schema_walk_runs_in_steps_linear_in_the_schema(schema, dialect):
    lines = _lines_run(lambda: schema_refusal(schema, dialect))
    assert lines <= _LINES_PER_VALUE * _json_size(schema)


@pytest.mark.parametrize("schema", _FAMILY)
def test_the_null_removal_runs_in_steps_linear_in_the_schema_and_reply(schema):
    try:
        prepared = prepared_schema(schema, OPENAI_STRICT)
    except ConfigurationError:
        return
    # A value no member takes, so the reading tries every member.
    reply = json.dumps({"opt": 5, "chained": 5})
    lines = _lines_run(_quietly(lambda: without_added_nulls(reply, prepared)))
    assert lines <= _LINES_PER_VALUE * (_json_size(schema) + 3)


def test_a_cycle_of_references_that_names_no_schema_is_refused():
    reason = _refusal(_alias_fan(3, 2, cyclic=True), GEMINI)
    assert "a $ref cycle that names no schema" in reason


@pytest.mark.parametrize("dialect", (OPENAI_STRICT, GEMINI, ANTHROPIC))
def test_a_long_alias_chain_named_by_many_members_is_read_in_linear_time(dialect):
    schema = _alias_fan(2000, 20000)
    assert within(10.0, lambda: schema_refusal(schema, dialect)) is None


def test_a_long_alias_chain_named_by_many_members_is_stripped_in_linear_time():
    prepared = prepared_schema(_alias_fan(2000, 20000), OPENAI_STRICT)
    reply = json.dumps({"opt": 5})
    assert within(10.0, lambda: without_added_nulls(reply, prepared)) == (reply, [])


def test_a_reply_compared_against_a_large_enum_is_counted_by_the_enum():
    items = {"anyOf": [{"enum": [f"e{i}" for i in range(40000)]}, {"type": "integer"}]}
    schema = _closed({"xs": {"type": "array", "items": items}}, required=[])
    prepared = prepared_schema(schema, OPENAI_STRICT)
    reply = json.dumps({"xs": [f"e39999x{i}" for i in range(40000)]})
    assert within(2.0, lambda: without_added_nulls(reply, prepared)) == (reply, [])


def _deep(levels, name, leaves):
    """levels nested objects under one long property name, the last holding leaves fields."""
    node = {
        "type": "object",
        "properties": {f"f{i}": {"type": "string"} for i in range(leaves)},
    }
    for _ in range(levels):
        node = {"type": "object", "properties": {name: node}}
    return node


def test_a_deep_schema_of_long_names_costs_the_same_per_node():
    schema = _deep(120, "n" * 20000, 40000)
    assert within(2.0, lambda: schema_refusal(schema, GRAMMAR)) is None


def test_a_refusal_quotes_the_same_head_of_a_long_pointer():
    schema = _deep(3, "n" * 500, 1)
    schema_leaf = schema
    for _ in range(3):
        schema_leaf = schema_leaf["properties"]["n" * 500]
    schema_leaf["properties"]["f0"] = {"not": {}}
    reason = _refusal(schema, GRAMMAR)
    quoted = "'#/properties/" + "n" * 104 + "...'"
    assert reason.endswith(f"the keyword 'not' at {quoted}")


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_a_property_name_that_is_not_text_is_refused(dialect):
    schema = {"type": "object", "properties": {1: {"type": "string"}}}
    assert "a name that is not text" in _refusal(schema, dialect)


def test_a_removed_null_names_its_path_cut_past_the_bound():
    from fairlib.modules.mal import schema_dialects

    name = "k" * 600
    inner = _closed({"x": {"type": "string"}}, required=[])
    schema = _closed({name: _closed({name: inner})})
    prepared = prepared_schema(schema, OPENAI_STRICT)
    reply = json.dumps({name: {name: {"x": None}}})
    text, removed = without_added_nulls(reply, prepared)
    assert json.loads(text) == {name: {name: {}}}
    assert len(removed) == 1
    assert len(removed[0]) == schema_dialects._REMOVED_PATH_CHARS
    assert removed[0].startswith("#/" + name + "/")
    assert removed[0].endswith("...")


def test_a_compared_value_that_holds_itself_is_sized_once():
    from fairlib.modules.mal.schema_dialects import _Nulls

    looped: list = ["a"]
    looped.append(looped)
    nulls = _Nulls(prepared_schema(_closed({"x": {"type": "string"}}), GEMINI))
    assert within(2.0, lambda: nulls.size([looped, {"k": looped}])) == 8


def test_a_required_list_as_long_as_the_properties_is_read_once():
    names = [f"p{i}" for i in range(30000)]
    schema = _closed({name: {"type": "string"} for name in names}, required=names[::-1])
    assert within(2.0, lambda: schema_refusal(schema, OPENAI_STRICT)) is None


def _wide_union_list(members):
    defs = {
        "S": {"type": "string"},
        "U": {"anyOf": [{"$ref": "#/$defs/S"} for _ in range(members)]},
    }
    schema = _closed(
        {"xs": {"type": "array", "items": {"$ref": "#/$defs/U"}}}, required=[]
    )
    return {**schema, "$defs": defs}


def test_each_member_a_reply_value_is_asked_against_is_a_step_of_the_cap(
    monkeypatch,
):
    # Every value asked against every member is inherent to a union, so the
    # cap, which counts each member asked, bounds the reading.
    from fairlib.modules.mal import schema_dialects

    schema = _wide_union_list(300)
    prepared = prepared_schema(schema, OPENAI_STRICT)
    values = {"xs": list(range(300))}
    reply = json.dumps(values)
    monkeypatch.setattr(schema_dialects, "_MAX_VISITS", 2000)
    lines = _lines_run(lambda: without_added_nulls(reply, prepared))
    assert lines <= _LINES_PER_VALUE * (2000 + _json_size(schema) + _json_size(values))


def test_many_reply_values_against_a_wide_union_are_read_in_linear_time():
    prepared = prepared_schema(_wide_union_list(5000), OPENAI_STRICT)
    reply = json.dumps({"xs": list(range(5000))})
    assert within(2.0, lambda: without_added_nulls(reply, prepared)) == (reply, [])
