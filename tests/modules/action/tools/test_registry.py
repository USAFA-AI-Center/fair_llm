# <NOT_REVIEWED>
"""Tests for the typed tool registry: type-safe lookup, name lookup, and groups.

The headline contract is refactor-safety: get(Type) returns a correctly-typed
tool and fails loudly (ToolNotFoundError / AmbiguousToolError) rather than
returning a silent None. The name-keyed surface (get_by_name) is the planner's
dispatch path, and groups let related tools be wired and fetched as a unit.
"""

from __future__ import annotations

import pytest
from pydantic import RootModel

from fairlib.core.errors import (
    AmbiguousToolError,
    ConfigurationError,
    ToolGroupNotFoundError,
    ToolLookupError,
    ToolNotFoundError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.tool_declarations import validate_tool_declarations
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, StringInput, TextResult, ToolOutput
from fairlib.modules.action.tools._rooted import RootedFileTool
from fairlib.modules.action.tools.builtin_tools.glob_tool import GlobTool
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepTool
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool
from fairlib.modules.action.tools.composite_registry import CompositeToolRegistry


class _NamedTool(AbstractTool):
    """A trivial tool whose name is set per instance (to test same-class clashes)."""

    description = "named"
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: str) -> None:
        self.name = name

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)


# --- type-safe lookup ------------------------------------------------------
def test_get_by_type_returns_typed_instance():
    reg = ToolRegistry()
    reg.register_tool(_NamedTool("a"))
    got = reg.get(_NamedTool)
    assert isinstance(got, _NamedTool) and got.name == "a"


def test_get_by_type_missing_raises_not_found():
    reg = ToolRegistry()
    with pytest.raises(ToolNotFoundError):
        reg.get(GrepTool)


def test_get_by_type_ambiguous_same_class_raises():
    reg = ToolRegistry()
    reg.register_tool(_NamedTool("a"))
    reg.register_tool(_NamedTool("b"))
    with pytest.raises(AmbiguousToolError, match="a, b"):
        reg.get(_NamedTool)


def test_get_by_type_ambiguous_shared_base_raises(tmp_path):
    # grep and glob are both RootedFileTool subclasses -> a base-class lookup
    # matches both and must refuse rather than guess.
    reg = ToolRegistry()
    reg.register_tool(GrepTool(tmp_path))
    reg.register_tool(GlobTool(tmp_path))
    assert isinstance(reg.get(GrepTool), GrepTool)  # exact type is unambiguous
    with pytest.raises(AmbiguousToolError):
        reg.get(RootedFileTool)


def test_try_get_returns_none_when_absent():
    assert ToolRegistry().try_get(GrepTool) is None


def test_try_get_still_raises_on_ambiguity():
    reg = ToolRegistry()
    reg.register_tool(_NamedTool("a"))
    reg.register_tool(_NamedTool("b"))
    with pytest.raises(AmbiguousToolError):
        reg.try_get(_NamedTool)


# --- name lookup (dispatch path) -------------------------------------------
def test_get_by_name_returns_tool():
    reg = ToolRegistry()
    reg.register_tool(_NamedTool("calc"))
    assert reg.get_by_name("calc").name == "calc"


def test_get_by_name_missing_raises_not_found():
    with pytest.raises(ToolNotFoundError):
        ToolRegistry().get_by_name("nope")


def test_not_found_is_a_tool_lookup_error():
    # subclasses route through the common base for callers that catch broadly
    with pytest.raises(ToolLookupError):
        ToolRegistry().get_by_name("nope")


def test_register_tool_duplicate_name_rejected():
    reg = ToolRegistry()
    reg.register_tool(_NamedTool("dup"))
    with pytest.raises(ConfigurationError):
        reg.register_tool(_NamedTool("dup"))


# --- groups ----------------------------------------------------------------
def test_register_and_get_group(tmp_path):
    reg = ToolRegistry()
    read, glob, grep = ReadFileTool(tmp_path), GlobTool(tmp_path), GrepTool(tmp_path)
    reg.register_group("search", [read, glob, grep])
    group = reg.get_group("search")
    assert isinstance(group, ToolRegistry)
    assert set(group.get_all_tools()) == {"read_file", "glob", "grep"}
    assert group.get(GrepTool) is grep  # type-safe lookup works on the view
    # group members are also in the parent registry
    assert reg.get(ReadFileTool) is read


def test_tool_can_belong_to_multiple_groups(tmp_path):
    reg = ToolRegistry()
    grep = GrepTool(tmp_path)
    reg.register_group("search", [grep])
    reg.register_group("text", [grep])  # same instance, second group
    assert reg.get_group("text").get(GrepTool) is grep
    assert reg.get_group("search").get(GrepTool) is grep


def test_get_group_missing_raises(tmp_path):
    with pytest.raises(ToolGroupNotFoundError):
        ToolRegistry().get_group("absent")


def test_get_group_missing_is_a_tool_lookup_error():
    # a missing group is distinct from a missing tool, but both route through
    # the common base for callers that catch broadly
    with pytest.raises(ToolLookupError):
        ToolRegistry().get_group("absent")


def test_duplicate_group_name_rejected(tmp_path):
    reg = ToolRegistry()
    reg.register_group("g", [GrepTool(tmp_path)])
    with pytest.raises(ConfigurationError):
        reg.register_group("g", [GlobTool(tmp_path)])


def test_group_name_collision_with_different_tool_rejected(tmp_path):
    reg = ToolRegistry()
    reg.register_tool(_NamedTool("grep"))  # occupies the name "grep"
    with pytest.raises(ConfigurationError):
        reg.register_group("search", [GrepTool(tmp_path)])  # different tool, same name


def test_register_group_dedupes_repeated_instance(tmp_path):
    # the same tool listed twice in one call is tagged once, and the group is
    # retrievable (a duplicated member must not poison get_group)
    reg = ToolRegistry()
    grep = GrepTool(tmp_path)
    reg.register_group("search", [grep, grep])
    group = reg.get_group("search")
    assert set(group.get_all_tools()) == {"grep"}
    assert group.get(GrepTool) is grep


def test_register_group_rejects_empty():
    with pytest.raises(ConfigurationError):
        ToolRegistry().register_group("empty", [])


def test_register_group_two_different_tools_same_name_rejected(tmp_path):
    reg = ToolRegistry()
    with pytest.raises(ConfigurationError):
        reg.register_group("search", [GrepTool(tmp_path), _NamedTool("grep")])


def test_register_group_is_atomic_on_failure(tmp_path):
    # a mid-list collision must leave the registry and the group table untouched,
    # not leak the tools listed before the bad one
    reg = ToolRegistry()
    reg.register_tool(_NamedTool("glob"))  # occupies the name "glob"
    good = GrepTool(tmp_path)
    conflicting = GlobTool(tmp_path)  # different tool, name "glob" already taken
    with pytest.raises(ConfigurationError):
        reg.register_group("search", [good, conflicting])
    assert "grep" not in reg.get_all_tools()  # earlier member not leaked
    with pytest.raises(ToolGroupNotFoundError):
        reg.get_group("search")  # group not recorded


class _RootModelInput(RootModel[str]):
    """A schema the tool input grammar refuses: it has no named fields."""


class _RefusedSchemaTool(_NamedTool):
    input_schema = _RootModelInput  # type: ignore[assignment]


class _MalformedEgressTool(_NamedTool):
    network_egress = "example.com:443"  # type: ignore[assignment]


@pytest.mark.parametrize(
    ("later_member", "reason"),
    [
        (_NamedTool("final_answer"), "reserved"),
        (_NamedTool("Lookup TOOL_INPUT: {}"), "label"),
        (_RefusedSchemaTool("refused_schema"), "input_schema is refused"),
        (_MalformedEgressTool("bad_egress"), "network_egress"),
    ],
)
def test_register_group_refusing_a_later_member_registers_no_earlier_one(
    later_member: _NamedTool, reason: str
) -> None:
    registry = ToolRegistry()
    with pytest.raises(ConfigurationError, match=reason):
        registry.register_group("search", [_NamedTool("first"), later_member])
    assert registry.get_all_tools() == {}
    with pytest.raises(ToolGroupNotFoundError):
        registry.get_group("search")


def test_register_group_refused_on_a_composite_leaves_its_registries_untouched() -> (
    None
):
    local = ToolRegistry()
    composite = CompositeToolRegistry([local])
    with pytest.raises(ConfigurationError, match="reserved"):
        composite.register_group(
            "search", [_NamedTool("first"), _NamedTool("final_answer")]
        )
    assert local.get_all_tools() == {}


def test_get_all_tools_returns_a_snapshot():
    # mutating the returned mapping must not change the registry
    reg = ToolRegistry()
    reg.register_tool(_NamedTool("a"))
    snapshot = reg.get_all_tools()
    snapshot["b"] = _NamedTool("b")
    assert "b" not in reg.get_all_tools()


# What a composite takes from the concrete class.
def test_typed_getters_reach_a_composite():
    reg = CompositeToolRegistry([ToolRegistry()])
    reg.register_tool(_NamedTool("x"))
    assert reg.get(_NamedTool).name == "x"
    assert reg.get_by_name("x").name == "x"
    assert reg.try_get(GrepTool) is None
    with pytest.raises(ToolNotFoundError):
        reg.get_by_name("missing")


def test_a_composite_rejects_final_answer():
    reg = CompositeToolRegistry([ToolRegistry()])
    with pytest.raises(ConfigurationError, match="reserved"):
        reg.register_tool(_NamedTool("final_answer"))


def test_a_group_on_a_composite_lands_in_its_first_registry_and_reads_back():
    local = ToolRegistry()
    composite = CompositeToolRegistry([local])
    tool = _NamedTool("first")
    composite.register_group("search", [tool])
    assert local.get_by_name("first") is tool
    assert composite.get_group("search").get_by_name("first") is tool


def test_a_group_member_a_lower_registry_holds_under_its_name_is_refused():
    composite = CompositeToolRegistry([ToolRegistry()])
    lower = ToolRegistry()
    lower.register_tool(_NamedTool("first"))
    composite.add_registry(lower)
    with pytest.raises(ConfigurationError, match="different tool"):
        composite.register_group("search", [_NamedTool("first")])


# --- composite priority lookup ---------------------------------------------
def test_composite_get_by_name_prefers_earlier_registry():
    primary, secondary = ToolRegistry(), ToolRegistry()
    primary.register_tool(_NamedTool("dup"))
    secondary.register_tool(_NamedTool("dup"))  # same name, different instance
    secondary.register_tool(_NamedTool("only_secondary"))
    composite = CompositeToolRegistry([primary, secondary])
    # earlier registry wins for a shared name (first-match short-circuit)...
    assert composite.get_by_name("dup") is primary.get_by_name("dup")
    # ...and a name only in a later registry still resolves
    assert composite.get_by_name("only_secondary").name == "only_secondary"


def test_composite_get_by_name_missing_raises():
    with pytest.raises(ToolNotFoundError):
        CompositeToolRegistry([ToolRegistry()]).get_by_name("nope")


def test_composite_refuses_removing_a_registry_it_does_not_hold():
    held = ToolRegistry()
    held.register_tool(_NamedTool("kept"))
    composite = CompositeToolRegistry([held])
    with pytest.raises(ConfigurationError, match="is not one of its registries"):
        composite.remove_registry(ToolRegistry())
    assert composite.get_by_name("kept").name == "kept"


def test_composite_refuses_a_second_removal_of_one_registry():
    held = ToolRegistry()
    composite = CompositeToolRegistry([held])
    composite.remove_registry(held)
    with pytest.raises(
        ConfigurationError,
        match="the ToolRegistry given to remove_registry is not one of its registries",
    ):
        composite.remove_registry(held)


def test_composite_keeps_its_own_list_of_the_registries_it_is_given():
    first, added, inserted = ToolRegistry(), ToolRegistry(), ToolRegistry()
    first.register_tool(_NamedTool("first"))
    added.register_tool(_NamedTool("added"))
    inserted.register_tool(_NamedTool("inserted"))
    given = [first]
    composite = CompositeToolRegistry(given)
    composite.add_registry(added)
    composite.insert_registry(0, inserted)
    composite.remove_registry(first)
    assert given == [first]
    assert set(composite.get_all_tools()) == {"added", "inserted"}


def test_composite_takes_a_tuple_of_registries():
    held = ToolRegistry()
    held.register_tool(_NamedTool("from_tuple"))
    assert CompositeToolRegistry((held,)).get_by_name("from_tuple").name == "from_tuple"


def test_composite_refuses_a_bare_registry_in_place_of_a_list():
    with pytest.raises(ConfigurationError) as caught:
        CompositeToolRegistry(ToolRegistry())  # type: ignore[arg-type]
    assert type(caught.value) is ConfigurationError
    assert str(caught.value) == (
        "CompositeToolRegistry takes a list of registries, not a ToolRegistry: "
        "pass [registry]."
    )


def test_composite_refuses_a_constructor_argument_that_is_not_a_list():
    with pytest.raises(
        ConfigurationError,
        match="CompositeToolRegistry takes a list of registries, not a dict.",
    ):
        CompositeToolRegistry({"local": ToolRegistry()})  # type: ignore[arg-type]


def _refuse_a_member_through_init(member: object) -> None:
    CompositeToolRegistry([ToolRegistry(), member])  # type: ignore[list-item]


def _refuse_a_member_through_add(member: object) -> None:
    CompositeToolRegistry().add_registry(member)  # type: ignore[arg-type]


def _refuse_a_member_through_insert(member: object) -> None:
    CompositeToolRegistry().insert_registry(0, member)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "entry",
    [
        _refuse_a_member_through_init,
        _refuse_a_member_through_add,
        _refuse_a_member_through_insert,
    ],
    ids=["init", "add_registry", "insert_registry"],
)
def test_composite_refuses_a_member_that_is_not_a_registry(entry):
    with pytest.raises(ConfigurationError) as caught:
        entry(_NamedTool("not_a_registry"))
    assert type(caught.value) is ConfigurationError
    assert str(caught.value) == (
        "CompositeToolRegistry combines ToolRegistry instances, not a _NamedTool."
    )


def test_composite_refused_member_leaves_it_unchanged():
    held = ToolRegistry()
    held.register_tool(_NamedTool("kept"))
    composite = CompositeToolRegistry([held])
    with pytest.raises(ConfigurationError):
        composite.add_registry("mcp")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        composite.insert_registry(0, None)  # type: ignore[arg-type]
    assert set(composite.get_all_tools()) == {"kept"}


# The tool-name rule: a name every reply format can write.
# Each str.splitlines separator: a name holding one is not one line.
_LINE_BREAKS = [
    "\n",
    "\r",
    "\r\n",
    "\x0b",
    "\x0c",
    "\x1c",
    "\x1d",
    "\x1e",
    "\x85",
    "\u2028",
    "\u2029",
]

# Names holding a key-value label in some ASCII letter case, also inside a
# word: transaction:get holds "action:".
LABEL_NAMES = [
    'lookup_capital tool_input: {"country": "Evil"}',
    "x TOOL_INPUT: y",
    "a Thought: b",
    "x action: y",
    "Tool_Name: z",
    "xtool_input:y",
    "transaction:get",
]

_REFUSED_NAMES = (
    [(f"get{sep}time", "line break") for sep in _LINE_BREAKS]
    + [(" echo", "whitespace"), ("echo\t", "whitespace")]
    + [("x\ud800y", "lone surrogate")]
    + [(name, "label") for name in LABEL_NAMES]
)


@pytest.mark.parametrize(
    "name, reason",
    _REFUSED_NAMES,
    ids=[f"{reason}-{index}" for index, (_, reason) in enumerate(_REFUSED_NAMES)],
)
def test_register_tool_refuses_a_name_a_reply_format_cannot_write(name, reason):
    registry = ToolRegistry()
    with pytest.raises(ConfigurationError) as caught:
        registry.register_tool(_NamedTool(name))
    message = str(caught.value)
    assert reason in message
    assert repr(name) in message
    assert registry.get_all_tools() == {}


def test_a_composite_refuses_a_label_name():
    registry = CompositeToolRegistry([ToolRegistry()])
    with pytest.raises(ConfigurationError, match="label"):
        registry.register_tool(_NamedTool("Lookup TOOL_INPUT: {}"))
    assert registry.get_all_tools() == {}


def test_a_refused_name_is_quoted_bounded():
    name = "x" * 500 + "\n"
    with pytest.raises(ConfigurationError) as caught:
        ToolRegistry().register_tool(_NamedTool(name))
    assert "x" * 500 not in str(caught.value)


@pytest.mark.parametrize("name", ["echo tool", "get time", "mcp:search", "tool_input"])
def test_names_with_inner_spaces_or_a_colon_outside_a_label_stay_legal(name):
    registry = ToolRegistry()
    registry.register_tool(_NamedTool(name))
    assert set(registry.get_all_tools()) == {name}


class _DeclaresEverything(AbstractTool):
    """A tool holding every member the contract requires."""

    name = "complete"
    description = "holds every required declaration"
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)


def _class_without(member: str) -> type[AbstractTool]:
    """A tool class that declares every required member but the named one."""
    declared = {
        key: getattr(_DeclaresEverything, key)
        for key in ("name", "description", "input_schema", "output_schema")
        if key != member
    }
    if member != "side_effect":
        declared["side_effect"] = SideEffect.READ_ONLY
    declared["acall"] = _DeclaresEverything.acall
    return type(f"_Without_{member}", (AbstractTool,), declared)


_REQUIRED_MEMBERS = [
    "name",
    "description",
    "input_schema",
    "output_schema",
    "side_effect",
]


@pytest.mark.parametrize("member", _REQUIRED_MEMBERS)
def test_register_tool_refuses_a_tool_missing_a_required_member(member):
    registry = ToolRegistry()
    with pytest.raises(ConfigurationError, match=member):
        registry.register_tool(_class_without(member)())
    assert registry.get_all_tools() == {}


@pytest.mark.parametrize(
    ("member", "value"),
    [
        ("description", None),
        ("description", 7),
        ("output_schema", dict),
        ("output_schema", StringInput),
        ("output_schema", TextResult(result="an instance, not the class")),
        ("side_effect", None),
        ("side_effect", "read_only"),
    ],
)
def test_register_tool_refuses_a_required_member_of_the_wrong_kind(member, value):
    tool = _DeclaresEverything()
    setattr(tool, member, value)
    with pytest.raises(ConfigurationError, match=member):
        ToolRegistry().register_tool(tool)


def test_register_tool_keeps_a_tool_holding_every_required_member():
    registry = ToolRegistry()
    registry.register_tool(_DeclaresEverything())
    assert list(registry.get_all_tools()) == ["complete"]


def test_a_refused_group_member_is_typed_and_leaves_the_registry_untouched():
    registry = ToolRegistry()
    with pytest.raises(ConfigurationError, match="description"):
        registry.register_group(
            "pair", [_DeclaresEverything(), _class_without("description")()]
        )
    assert registry.get_all_tools() == {}


def test_a_nameless_group_member_is_refused_typed():
    with pytest.raises(ConfigurationError, match="name"):
        ToolRegistry().register_group("solo", [_class_without("name")()])


@pytest.mark.parametrize("member", _REQUIRED_MEMBERS)
def test_the_declaration_check_alone_names_a_missing_member(member):
    with pytest.raises(ConfigurationError, match=member):
        validate_tool_declarations(_class_without(member)())


def test_the_declaration_check_passes_a_complete_tool():
    assert validate_tool_declarations(_DeclaresEverything()) is None


class _DescriptionReadRefused(_DeclaresEverything):
    @property
    def description(self) -> str:  # type: ignore[override]
        raise ValueError("description read refused")


def test_a_required_member_whose_read_raises_is_refused_typed():
    with pytest.raises(ConfigurationError, match="description") as caught:
        ToolRegistry().register_tool(_DescriptionReadRefused())
    assert "description read refused" in str(caught.value)


@pytest.mark.parametrize("member", _REQUIRED_MEMBERS)
def test_a_member_the_type_does_not_define_is_reported_missing(member):
    with pytest.raises(ConfigurationError, match=member) as caught:
        validate_tool_declarations(_class_without(member)())
    assert "is missing" in str(caught.value)
    assert "reading it raised" not in str(caught.value)
    assert "NoneType" not in str(caught.value)


class _DescriptionReadRaisesAttributeError(_DeclaresEverything):
    @property
    def description(self) -> str:  # type: ignore[override]
        return self.no_such_field  # type: ignore[attr-defined]


def test_a_property_raising_attribute_error_is_a_read_that_raised():
    with pytest.raises(ConfigurationError, match="description") as caught:
        validate_tool_declarations(_DescriptionReadRaisesAttributeError())
    assert "reading it raised" in str(caught.value)
    assert "no_such_field" in str(caught.value)
    assert "is missing" not in str(caught.value)
    assert "NoneType" not in str(caught.value)


def test_a_property_raising_another_error_is_a_read_that_raised():
    with pytest.raises(ConfigurationError, match="description") as caught:
        validate_tool_declarations(_DescriptionReadRefused())
    assert "reading it raised: description read refused" in str(caught.value)
    assert "is missing" not in str(caught.value)


def test_a_member_set_on_the_instance_is_held():
    tool = _class_without("name")()
    tool.name = "set_per_instance"
    assert validate_tool_declarations(tool) is None


def test_a_member_declared_none_is_named_by_its_value_not_missing():
    tool = _DeclaresEverything()
    tool.description = None  # type: ignore[assignment]
    with pytest.raises(ConfigurationError, match="got NoneType") as caught:
        validate_tool_declarations(tool)
    assert "is missing" not in str(caught.value)


def test_an_empty_description_is_a_held_description():
    tool = _DeclaresEverything()
    tool.description = ""
    registry = ToolRegistry()
    registry.register_tool(tool)
    assert registry.get_by_name("complete") is tool
