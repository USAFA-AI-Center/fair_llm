"""The provider schema dialects: one keyword rule, the structural limits, and OpenAI's null removal."""

import json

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
    schema = _closed({"a": {"type": "string", "x-note": "v"}})
    reason = schema_refusal(schema, dialect)
    assert reason == (
        f"the {dialect} schema dialect cannot express the keyword 'x-note' at "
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
    assert "an open object" in schema_refusal(schema, dialect)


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
        assert "a recursive schema" in reason


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_a_reference_outside_defs_is_refused(dialect):
    schema = _closed({"a": {"$ref": "https://example.com/schema"}})
    assert "a $ref outside #/$defs" in schema_refusal(schema, dialect)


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
    reason = schema_refusal(schema, OPENAI_STRICT)
    assert "admits null and has a default other than null" in reason
    for dialect in (ANTHROPIC, GEMINI, GRAMMAR):
        assert schema_refusal(schema, dialect) is None


@pytest.mark.parametrize("dialect", [OPENAI_STRICT, ANTHROPIC])
def test_a_schema_with_no_type_is_refused_where_every_schema_is_typed(dialect):
    assert "a schema with no type" in schema_refusal(_closed({"a": {}}), dialect)


def test_an_unknown_dialect_is_a_configuration_error():
    with pytest.raises(ConfigurationError, match="no schema dialect"):
        schema_refusal(_closed({}), "yaml")


def test_a_refused_schema_cannot_be_prepared():
    with pytest.raises(ConfigurationError, match="the keyword 'not'"):
        prepared_schema(_closed({"a": {"not": {"type": "string"}}}), GRAMMAR)


@pytest.mark.parametrize("value", [[], "x", None])
def test_a_schema_that_is_not_a_dict_is_refused(value):
    assert "must be a dict" in schema_refusal(value, GRAMMAR)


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
        reason = schema_refusal(
            {**_closed(properties, required=[]), "$defs": defs}, OPENAI_STRICT
        )
        assert "admits null and has a default other than null" in reason


def test_the_null_reading_refuses_past_its_visit_cap(monkeypatch):
    from fairlib.modules.mal import schema_dialects

    monkeypatch.setattr(schema_dialects, "_MAX_VISITS", 5)
    reason = schema_refusal(_diamond_chain(10, optional=True), OPENAI_STRICT)
    assert "unions reach more than 5 nodes" in reason


def test_a_reply_past_the_visit_cap_is_returned_as_written(monkeypatch):
    from fairlib.modules.mal import schema_dialects

    prepared = prepared_schema(_diamond_chain(10, optional=False), OPENAI_STRICT)
    monkeypatch.setattr(schema_dialects, "_MAX_VISITS", 5)
    reply = json.dumps({"chained": 1, "n": None})
    assert without_added_nulls(reply, prepared) == (reply, [])
