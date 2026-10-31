# <NOT_REVIEWED>
"""SideEffect.parallel_safe is the one predicate batch dispatch schedules by.

The executor reads a tool's side effect through scheduling_side_effect, so a
tool that declares no SideEffect member (missing, None, or any other value)
is scheduled, and reported, as a MUTATING barrier.
"""

import re
from typing import Dict, List

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolBatchScheduledEvent
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry
from fairlib.core.message import Action
from fairlib.core.tool_declarations import scheduling_side_effect
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallResult,
    ToolOutput,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry


class _DeclaringTool(AbstractTool):
    """A tool whose side_effect value is set per instance, whatever it is."""

    input_schema = StringInput
    output_schema = TextResult

    def __init__(self, name: str, side_effect: object) -> None:
        self.name = name
        self.description = f"declares {side_effect!r}"
        self.side_effect = side_effect  # type: ignore[assignment]

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=f"{self.name}:{tool_input.input}")


class _HoldingRegistry(AbstractToolRegistry):
    """A custom registry that stores whatever it is given, unchecked."""

    def __init__(self) -> None:
        self._tools: Dict[str, AbstractTool] = {}

    def _register_tool(self, tool: AbstractTool) -> None:
        self._tools[tool.name] = tool

    def get_all_tools(self) -> Dict[str, AbstractTool]:
        return dict(self._tools)


def _calls(*names: str) -> List[Action]:
    return [Action(tool_name=name, tool_input={"input": "x"}) for name in names]


async def _dispatch(
    registry: AbstractToolRegistry, *, parallel_read_only: bool
) -> tuple[List[ToolCallResult], List[ToolBatchScheduledEvent]]:
    bus = AgentEventBus()
    scheduled: List[ToolBatchScheduledEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)
    executor = ToolExecutor(
        registry,
        events=bus,
        parallel_read_only=parallel_read_only,
        max_parallel_tools=8,
    )
    results = await executor.aexecute_batch(_calls("a", "b"))
    return results, scheduled


def test_parallel_safe_members() -> None:
    assert {m for m in SideEffect if m.parallel_safe} == {
        SideEffect.READ_ONLY,
        SideEffect.EXTERNAL_READ,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel_read_only", [True, False])
@pytest.mark.parametrize("member", list(SideEffect))
async def test_scheduler_groups_follow_parallel_safe(
    member: SideEffect, parallel_read_only: bool
) -> None:
    registry = ToolRegistry()
    registry.register_tool(_DeclaringTool("a", member))
    registry.register_tool(_DeclaringTool("b", member))

    results, scheduled = await _dispatch(
        registry, parallel_read_only=parallel_read_only
    )

    assert len(scheduled) == 1
    groups = scheduled[0].groups
    together = member.parallel_safe and parallel_read_only
    if together:
        assert [(g.parallel, g.tool_names) for g in groups] == [(True, ("a", "b"))]
    else:
        assert [(g.parallel, g.tool_names) for g in groups] == [
            (False, ("a",)),
            (False, ("b",)),
        ]
    assert all(r.succeeded for r in results)
    assert [r.side_effect for r in results] == [member, member]


async def _assert_runs_as_a_barrier(registry: AbstractToolRegistry) -> None:
    results, scheduled = await _dispatch(registry, parallel_read_only=True)

    assert len(scheduled) == 1
    assert [(g.parallel, g.tool_names, g.side_effect) for g in scheduled[0].groups] == [
        (False, ("a",), SideEffect.MUTATING),
        (False, ("b",), SideEffect.MUTATING),
    ]
    assert all(r.succeeded for r in results)
    assert [r.side_effect for r in results] == [
        SideEffect.MUTATING,
        SideEffect.MUTATING,
    ]


@pytest.mark.asyncio
async def test_a_tool_declaring_side_effect_none_runs_as_a_barrier() -> None:
    registry = _HoldingRegistry()
    registry.register_tool(_DeclaringTool("a", None))
    registry.register_tool(_DeclaringTool("b", None))

    await _assert_runs_as_a_barrier(registry)


@pytest.mark.asyncio
async def test_a_non_member_side_effect_from_a_custom_registry_runs_as_a_barrier() -> (
    None
):
    registry = _HoldingRegistry()
    registry.register_tool(_DeclaringTool("a", "read_only"))
    registry.register_tool(_DeclaringTool("b", "read_only"))

    await _assert_runs_as_a_barrier(registry)
    assert scheduling_side_effect(registry.get_by_name("a")) is SideEffect.MUTATING


# The catalog states the same schedule: a batching planner's catalog renders
# each tool's declared effect through scheduling_side_effect and the setting
# tool_dispatch.parallel_read_only, the rule the executor schedules by.


def _catalog(registry: AbstractToolRegistry) -> str:
    from fairlib.core.prompts import PromptBuilder

    builder = PromptBuilder()
    builder.add_tool_registry(registry, show_scheduling=True)
    return builder.render_tool_catalog()


def _entry(catalog: str, name: str) -> str:
    """The lines of one tool's entry in a rendered catalog."""
    lines = catalog.splitlines()
    start = lines.index(next(line for line in lines if line.startswith(f"- {name}:")))
    entry = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.startswith("    "):
            break
        entry.append(line)
    return "\n".join(entry)


_TOGETHER = "may run at the same time as adjacent calls."
_ALONE = "runs alone."


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel_read_only", [True, False])
@pytest.mark.parametrize("member", list(SideEffect))
async def test_effect_line_agrees_with_the_scheduler(
    member: SideEffect, parallel_read_only: bool, restore_settings_singleton
) -> None:
    from fairlib.core.config import settings_overlay

    registry = ToolRegistry()
    registry.register_tool(_DeclaringTool("a", member))
    registry.register_tool(_DeclaringTool("b", member))

    with settings_overlay({"tool_dispatch.parallel_read_only": parallel_read_only}):
        catalog = _catalog(registry)
    _, scheduled = await _dispatch(registry, parallel_read_only=parallel_read_only)

    ran_together = [g.parallel for g in scheduled[0].groups] == [True]
    for name in ("a", "b"):
        entry = _entry(catalog, name)
        effect = entry.splitlines()[-1]
        assert effect.startswith(f"    Effect: {member.value}; ")
        assert effect.endswith(_TOGETHER if ran_together else _ALONE)


def test_scheduling_rule_names_exactly_the_parallel_safe_members() -> None:
    from fairlib.core.prompts import render_scheduling_rule

    rule = render_scheduling_rule(True)
    assert rule.startswith("Calls run in the order you list them; ")
    for member in SideEffect:
        named = re.search(rf"\b{member.value}\b", rule) is not None
        assert named is member.parallel_safe


def test_scheduling_rule_when_parallel_read_only_is_off() -> None:
    from fairlib.core.prompts import render_scheduling_rule

    rule = render_scheduling_rule(False)
    assert rule == "Calls run one at a time, in the order you list them."
    assert not any(re.search(rf"\b{m.value}\b", rule) for m in SideEffect)


class _UndeclaredTool(AbstractTool):
    """A tool that declares no side_effect at all."""

    name = "a"
    description = "declares nothing"
    input_schema = StringInput
    output_schema = TextResult

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)


def test_a_tool_without_side_effect_renders_as_mutating() -> None:
    registry = _HoldingRegistry()
    registry.register_tool(_UndeclaredTool())

    entry = _entry(_catalog(registry), "a")
    assert entry.splitlines()[-1] == f"    Effect: mutating; {_ALONE}"


def test_a_tool_declaring_side_effect_none_renders_as_running_alone() -> None:
    registry = _HoldingRegistry()
    registry.register_tool(_DeclaringTool("a", None))

    entry = _entry(_catalog(registry), "a")
    assert entry.splitlines()[-1] == f"    Effect: mutating; {_ALONE}"


def test_a_catalog_entry_refuses_a_side_effect_that_is_not_a_member() -> None:
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.prompts import ToolCatalogEntry

    with pytest.raises(ConfigurationError, match="SideEffect member"):
        ToolCatalogEntry(
            "a",
            "[summary]",
            StringInput,
            side_effect="read_only",  # type: ignore[arg-type]
        )
