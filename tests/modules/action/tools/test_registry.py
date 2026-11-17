# tests/modules/action/tools/test_registry.py
"""Tests for the typed tool registry: type-safe lookup, name lookup, and groups.

The headline contract is refactor-safety: get(Type) returns a correctly-typed
tool and fails loudly (ToolNotFoundError / AmbiguousToolError) rather than
returning a silent None. The name-keyed surface (get_by_name) is the planner's
dispatch path, and groups let related tools be wired and fetched as a unit.
"""

from __future__ import annotations

import asyncio
from typing import Callable, Sequence

import pytest
from pydantic import RootModel

from fairlib.core.errors import (
    AmbiguousToolError,
    ConfigurationError,
    ToolGroupNotFoundError,
    ToolLookupError,
    ToolNotFoundError,
)
from fairlib.core.interfaces.tool_source import ToolSource
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.sandbox import IsolationLevel, PathGrants
from fairlib.core.tool_declarations import (
    output_taint_of,
    validate_tool_declarations,
)
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    Taint,
    TextResult,
    ToolCallContext,
    ToolOutput,
    ToolSourceContext,
)
from fairlib.modules.action.tools._rooted import RootedFileTool
from fairlib.modules.action.tools.builtin_tools.glob_tool import GlobTool
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepTool
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool


class _NamedTool(AbstractTool):
    """A trivial tool whose name is set per instance (to test same-class clashes)."""

    description = "named"
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: str) -> None:
        self.name = name

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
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
    input_schema = _RootModelInput


class _MalformedEgressTool(_NamedTool):
    network_egress = "example.com:443"


@pytest.mark.parametrize(
    ("later_member", "reason"),
    [
        (_NamedTool("final_answer"), "reserved"),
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


def test_register_group_admits_a_member_whose_name_holds_a_label() -> None:
    registry = ToolRegistry()
    registry.register_group(
        "search", [_NamedTool("first"), _NamedTool("Lookup TOOL_INPUT: {}")]
    )
    assert set(registry.get_all_tools()) == {"first", "Lookup TOOL_INPUT: {}"}


def test_get_all_tools_returns_a_snapshot():
    # mutating the returned mapping must not change the registry
    reg = ToolRegistry()
    reg.register_tool(_NamedTool("a"))
    snapshot = reg.get_all_tools()
    snapshot["b"] = _NamedTool("b")
    assert "b" not in reg.get_all_tools()


# What a composite takes from the concrete class.


# --- composite priority lookup ---------------------------------------------


# The tool-name rule: a one-line name with no outer whitespace, which any
# reply format may still refuse to write.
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
# word: transaction:get holds "action:". The registry admits them; a
# key-value ReActPlanner refuses them when it prepares its prompt.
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
)


@pytest.mark.parametrize(
    "name, reason",
    _REFUSED_NAMES,
    ids=[f"{reason}-{index}" for index, (_, reason) in enumerate(_REFUSED_NAMES)],
)
def test_register_tool_refuses_a_name_no_reply_format_can_write(name, reason):
    registry = ToolRegistry()
    with pytest.raises(ConfigurationError) as caught:
        registry.register_tool(_NamedTool(name))
    message = str(caught.value)
    assert reason in message
    assert repr(name) in message
    assert registry.get_all_tools() == {}


def test_a_refused_name_is_quoted_bounded():
    name = "x" * 500 + "\n"
    with pytest.raises(ConfigurationError) as caught:
        ToolRegistry().register_tool(_NamedTool(name))
    assert "x" * 500 not in str(caught.value)


@pytest.mark.parametrize(
    "name", ["echo tool", "get time", "mcp:search", "tool_input", *LABEL_NAMES]
)
def test_names_with_inner_spaces_a_colon_or_a_label_are_legal(name):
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

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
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


class _ClaimsALevel:
    """A value whose __class__ claims IsolationLevel; its real type is its own."""

    __class__ = IsolationLevel  # pyright: ignore[reportAssignmentType, reportIncompatibleMethodOverride]


@pytest.mark.parametrize(
    ("member", "value", "fragment"),
    [
        ("isolation", "isolated", "IsolationLevel member or None, got str"),
        ("isolation", 1, "IsolationLevel member or None, got int"),
        ("isolation", _ClaimsALevel(), "IsolationLevel member or None"),
        ("reaches_network", "yes", "a bool, got str"),
        ("reaches_network", None, "a bool, got NoneType"),
        ("reads_host", 1, "a bool, got int"),
        ("reads_host", None, "a bool, got NoneType"),
        ("executables", ["sh"], "must be a tuple of bare program names"),
        ("executables", "sh", "must be a tuple of bare program names"),
        ("executables", ("",), "must be a tuple of bare program names"),
        ("executables", ("/bin/sh",), "never paths"),
        ("executables", ("sh", 3), "must be a tuple of bare program names"),
        ("path_grants", "/tmp", "a PathGrants or None, got str"),
        ("path_grants", {"read": ()}, "a PathGrants or None, got dict"),
    ],
    ids=lambda value: type(value).__name__ if not isinstance(value, str) else value,
)
def test_register_tool_refuses_a_declared_value_of_the_wrong_shape(
    member, value, fragment
):
    tool = _DeclaresEverything()
    setattr(tool, member, value)
    registry = ToolRegistry()
    with pytest.raises(ConfigurationError, match=member) as caught:
        registry.register_tool(tool)
    assert fragment in str(caught.value)
    assert registry.get_all_tools() == {}


@pytest.mark.parametrize(
    ("member", "value"),
    [
        ("isolation", None),
        ("isolation", IsolationLevel.BOUNDED),
        ("reaches_network", True),
        ("reads_host", True),
        ("executables", ()),
        ("executables", ("sh", "python3")),
        ("path_grants", None),
        ("path_grants", PathGrants()),
    ],
)
def test_register_tool_keeps_a_declared_value_of_its_shape(member, value):
    tool = _DeclaresEverything()
    setattr(tool, member, value)
    ToolRegistry().register_tool(tool)


class _ExecIsolatedClass(_DeclaresEverything):
    exec_isolation = IsolationLevel.ISOLATED


class _StringExecIsolationClass(_DeclaresEverything):
    exec_isolation = "isolated"  # pyright: ignore[reportAssignmentType]


class _PropertyExecIsolation(_DeclaresEverything):
    @property
    def exec_isolation(self) -> IsolationLevel:  # pyright: ignore[reportIncompatibleVariableOverride]
        return IsolationLevel.ISOLATED


def test_register_tool_keeps_an_exec_isolation_its_class_declares():
    ToolRegistry().register_tool(_ExecIsolatedClass())


@pytest.mark.parametrize(
    ("tool", "fragment"),
    [
        (_StringExecIsolationClass(), "IsolationLevel member or None, got str"),
        (_PropertyExecIsolation(), "IsolationLevel member or None, got property"),
    ],
    ids=["str", "property"],
)
def test_register_tool_refuses_an_exec_isolation_its_class_holds_of_another_kind(
    tool, fragment
):
    with pytest.raises(ConfigurationError, match="exec_isolation") as caught:
        ToolRegistry().register_tool(tool)
    assert fragment in str(caught.value)


@pytest.mark.parametrize(
    "value", [IsolationLevel.ISOLATED, None], ids=["a level", "none"]
)
def test_register_tool_refuses_an_exec_isolation_an_instance_holds(value):
    tool = _DeclaresEverything()
    tool.exec_isolation = value
    with pytest.raises(ConfigurationError, match="exec_isolation") as caught:
        ToolRegistry().register_tool(tool)
    assert "this instance holds its own" in str(caught.value)


class _CleanOutputClass(_DeclaresEverything):
    output_taint = Taint.CLEAN


class _StringOutputTaintClass(_DeclaresEverything):
    output_taint = "clean"  # pyright: ignore[reportAssignmentType]


class _ClaimsATaint:
    """A value whose __class__ claims Taint; its real type is its own."""

    __class__ = Taint  # pyright: ignore[reportAssignmentType, reportIncompatibleMethodOverride]


class _ClaimedOutputTaintClass(_DeclaresEverything):
    output_taint = _ClaimsATaint()  # pyright: ignore[reportAssignmentType]


class _PropertyOutputTaint(_DeclaresEverything):
    @property
    def output_taint(self) -> Taint:  # pyright: ignore[reportIncompatibleVariableOverride]
        return Taint.CLEAN


def test_a_tool_that_declares_no_output_taint_reads_untrusted():
    tool = _DeclaresEverything()
    ToolRegistry().register_tool(tool)
    assert output_taint_of(tool) is Taint.UNTRUSTED


def test_register_tool_keeps_an_output_taint_its_class_declares():
    tool = _CleanOutputClass()
    ToolRegistry().register_tool(tool)
    assert output_taint_of(tool) is Taint.CLEAN


@pytest.mark.parametrize(
    ("tool", "fragment"),
    [
        (_StringOutputTaintClass(), "a Taint member, got str"),
        (_ClaimedOutputTaintClass(), "a Taint member, got _ClaimsATaint"),
        (_PropertyOutputTaint(), "a Taint member, got property"),
    ],
    ids=["str", "claimed", "property"],
)
def test_register_tool_refuses_an_output_taint_its_class_holds_of_another_kind(
    tool, fragment
):
    registry = ToolRegistry()
    with pytest.raises(ConfigurationError, match="output_taint") as caught:
        registry.register_tool(tool)
    assert fragment in str(caught.value)
    assert registry.get_all_tools() == {}
    with pytest.raises(ConfigurationError, match="output_taint"):
        output_taint_of(tool)


@pytest.mark.parametrize("value", [Taint.CLEAN, Taint.UNTRUSTED], ids=str)
def test_register_tool_refuses_an_output_taint_an_instance_holds(value):
    tool = _DeclaresEverything()
    tool.output_taint = value
    with pytest.raises(ConfigurationError, match="output_taint") as caught:
        ToolRegistry().register_tool(tool)
    assert "this instance holds its own" in str(caught.value)


def test_output_taint_of_reads_the_class_never_the_instance():
    tool = _DeclaresEverything()
    tool.output_taint = Taint.CLEAN
    assert output_taint_of(tool) is Taint.UNTRUSTED


class _IsolationReadRaises(_DeclaresEverything):
    @property
    def isolation(self):  # pyright: ignore[reportIncompatibleVariableOverride]
        raise OSError("no reading this")


def test_a_declared_value_whose_read_raises_is_refused_at_registration():
    with pytest.raises(ConfigurationError, match="isolation") as caught:
        ToolRegistry().register_tool(_IsolationReadRaises())
    assert "reading it raised: no reading this" in str(caught.value)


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
    def description(self) -> str:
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
    def description(self) -> str:
        return self.no_such_field  # pyright: ignore[reportAttributeAccessIssue]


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
    tool.description = None  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ConfigurationError, match="got NoneType") as caught:
        validate_tool_declarations(tool)
    assert "is missing" not in str(caught.value)


def test_an_empty_description_is_a_held_description():
    tool = _DeclaresEverything()
    tool.description = ""
    registry = ToolRegistry()
    registry.register_tool(tool)
    assert registry.get_by_name("complete") is tool


class _ReservedNameAndWrongSideEffect(_NamedTool):
    side_effect = "read_only"


class _ReservedNameAndRefusedSchema(_RefusedSchemaTool):
    pass


class _RefusedSchemaAndMalformedEgress(_RefusedSchemaTool):
    network_egress = "example.com:443"


class _ListsOneTool(ToolSource):
    id = "one"

    def __init__(self, tool: AbstractTool) -> None:
        self.tool = tool

    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        return (self.tool,)


async def _read_one_source(registry: ToolRegistry, tool: AbstractTool) -> None:
    registry.add_source(_ListsOneTool(tool))
    context = ToolSourceContext(run_id="r", step=0)
    async with registry.hold_sources(context):
        await registry.read_sources(context)


def _refusal(path: str, tool: AbstractTool) -> str:
    registry = ToolRegistry()
    with pytest.raises(ConfigurationError) as refused:
        if path == "register_tool":
            registry.register_tool(tool)
        elif path == "register_group":
            registry.register_group("g", [tool])
        else:
            asyncio.run(_read_one_source(registry, tool))
    return str(refused.value)


@pytest.mark.parametrize("path", ["register_tool", "register_group", "source"])
@pytest.mark.parametrize(
    ("build", "first_reason"),
    [
        (lambda: _ReservedNameAndWrongSideEffect("final_answer"), "side_effect"),
        (lambda: _ReservedNameAndRefusedSchema("final_answer"), "reserved"),
        (lambda: _RefusedSchemaAndMalformedEgress("two"), "input_schema is refused"),
    ],
)
def test_a_tool_with_two_faults_gets_one_refusal_on_every_path(
    path: str, build: Callable[[], AbstractTool], first_reason: str
) -> None:
    assert first_reason in _refusal(path, build())


def test_a_malformed_declaration_is_refused_before_the_held_name_is_looked_at() -> None:
    registry = ToolRegistry()
    registry.register_tool(_NamedTool("taken"))
    with pytest.raises(ConfigurationError, match="network_egress"):
        registry.register_tool(_MalformedEgressTool("taken"))
