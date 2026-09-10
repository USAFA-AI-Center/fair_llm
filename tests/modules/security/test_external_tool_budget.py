"""EXTERNAL tool-call budget enforced through BasicSecurityManager."""

import pytest
from pydantic import BaseModel

from fairlib.core.errors import BudgetExceededError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BudgetExceededEvent
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.security.basic_security_manager import BasicSecurityManager


class _EmptyInput(BaseModel):
    pass


class _ExternalTool(AbstractTool):
    name = "ping_external"
    description = "fake EXTERNAL tool"
    input_schema = _EmptyInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL

    async def acall(self, tool_input: _EmptyInput) -> TextResult:
        return TextResult(result="ok")


class _ReadTool(AbstractTool):
    name = "ping_read"
    description = "fake EXTERNAL_READ tool"
    input_schema = _EmptyInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ

    async def acall(self, tool_input: _EmptyInput) -> TextResult:
        return TextResult(result="ok")


@pytest.mark.asyncio
async def test_external_ceiling_blocks_third_call():
    bus = AgentEventBus()
    events = []
    bus.subscribe(BudgetExceededEvent, events.append)
    security = BasicSecurityManager(external_call_ceiling=2, events=bus)
    registry = ToolRegistry()
    registry.register_tool(_ExternalTool())
    executor = ToolExecutor(registry, security_manager=security)

    await executor.aexecute("ping_external", {})
    await executor.aexecute("ping_external", {})
    assert security.get_external_tool_count() == 2
    with pytest.raises(BudgetExceededError) as exc_info:
        await executor.aexecute("ping_external", {})
    assert exc_info.value.scope == "external_tool"
    assert len(events) == 1


@pytest.mark.asyncio
async def test_external_read_does_not_consume_budget():
    security = BasicSecurityManager(external_call_ceiling=1)
    registry = ToolRegistry()
    registry.register_tool(_ReadTool())
    registry.register_tool(_ExternalTool())
    executor = ToolExecutor(registry, security_manager=security)

    await executor.aexecute("ping_read", {})
    await executor.aexecute("ping_read", {})
    assert security.get_external_tool_count() == 0
    await executor.aexecute("ping_external", {})
    assert security.get_external_tool_count() == 1
    with pytest.raises(BudgetExceededError):
        await executor.aexecute("ping_external", {})


@pytest.mark.asyncio
async def test_zero_ceiling_is_unlimited():
    security = BasicSecurityManager(external_call_ceiling=0)
    registry = ToolRegistry()
    registry.register_tool(_ExternalTool())
    executor = ToolExecutor(registry, security_manager=security)
    for _ in range(5):
        await executor.aexecute("ping_external", {})
    assert security.get_external_tool_count() == 5
