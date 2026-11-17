# tests/modules/action/test_side_effect_rendering.py
"""SideEffect.parallel_safe is the one predicate batch dispatch schedules by."""

import re
from typing import List

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolBatchScheduledEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)
from tests.dispatching import dispatch_batch


class _DeclaringTool(AbstractTool):
    """A tool whose side_effect value is set per instance, whatever it is."""

    input_schema = StringInput
    output_schema = TextResult

    def __init__(self, name: str, side_effect: object) -> None:
        self.name = name
        self.description = f"declares {side_effect!r}"
        self.side_effect = side_effect  # pyright: ignore[reportAttributeAccessIssue]

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"{self.name}:{tool_input.input}")


def _calls(*names: str) -> List[Action]:
    return [Action(tool_name=name, tool_input={"input": "x"}) for name in names]


async def _dispatch(
    registry: ToolRegistry, *, parallel_read_only: bool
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
    results = await dispatch_batch(executor, _calls("a", "b"))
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


# The catalog states the same schedule: a batching planner's catalog renders
# each tool's declared effect and the setting
# tool_dispatch.parallel_read_only, the rule the executor schedules by.


def _catalog(registry: ToolRegistry) -> str:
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
_ALONE = "runs by itself, after the calls before it in the turn, still in that turn."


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


def test_a_catalog_entry_refuses_a_side_effect_that_is_not_a_member() -> None:
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.prompts import ToolCatalogEntry

    with pytest.raises(ConfigurationError, match="takes a SideEffect; got str"):
        ToolCatalogEntry(
            "a",
            "[summary]",
            StringInput,
            side_effect="read_only",  # pyright: ignore[reportArgumentType]
        )
