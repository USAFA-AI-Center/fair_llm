"""Tests for the typed tool registry: type-safe lookup, name lookup, and groups.

The headline contract is refactor-safety: get(Type) returns a correctly-typed
tool and fails loudly (ToolNotFoundError / AmbiguousToolError) rather than the
silent None a bare string key gave. The name-keyed surface (get_by_name) stays
for the planner's dispatch path, and groups let related tools be wired and
fetched as a unit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pytest

from fairlib.core.errors import (
    AmbiguousToolError,
    ConfigurationError,
    ToolLookupError,
    ToolNotFoundError,
)
from fairlib.core.interfaces.tools import (
    AbstractTool,
    AbstractToolRegistry,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.action.tools.builtin_tools.glob_tool import GlobTool
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepTool
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool
from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import RootedFileTool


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


class _MiniRegistry(AbstractToolRegistry):
    """Minimal registry implementing only the abstract contract, to prove the
    type-safe getters are inherited (this is what MCP / composite registries get)."""

    def __init__(self) -> None:
        self._t: Dict[str, AbstractTool] = {}

    def register_tool(self, tool: AbstractTool) -> None:
        self._t[tool.name] = tool

    def get_all_tools(self) -> Dict[str, AbstractTool]:
        return self._t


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


def test_get_by_type_ambiguous_same_class_raises(tmp_path):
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
    with pytest.raises(ToolNotFoundError):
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


# --- inherited contract on a minimal implementer ---------------------------
def test_typed_getters_inherited_by_any_implementer():
    reg = _MiniRegistry()
    reg.register_tool(_NamedTool("x"))
    assert reg.get(_NamedTool).name == "x"
    assert reg.get_by_name("x").name == "x"
    assert reg.try_get(GrepTool) is None
    with pytest.raises(ToolNotFoundError):
        reg.get_by_name("missing")
