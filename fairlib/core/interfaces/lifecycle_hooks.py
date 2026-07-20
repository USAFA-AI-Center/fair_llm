"""Lifecycle hook interface for intercepting, modifying, or blocking agent actions."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, Tuple

from fairlib.core.message import Message

LifecycleHook = Callable[["HookContext"], Awaitable["HookResult"]]


@dataclass(frozen=True)
class PreModelHookContext:
    """Inputs for a pre-model (before planner) lifecycle hook."""

    step: int
    history: Tuple[Message, ...]
    current_request: str


@dataclass(frozen=True)
class PreToolHookContext:
    """Inputs for a pre-tool lifecycle hook."""

    step: int
    tool_name: str
    tool_input: Any
    call_id: Optional[str] = None


@dataclass(frozen=True)
class PostToolHookContext:
    """Inputs for a post-tool lifecycle hook."""

    step: int
    tool_name: str
    tool_input: Any
    observation: str
    succeeded: bool
    call_id: Optional[str] = None


@dataclass(frozen=True)
class HookResult:
    """Outcome of a lifecycle hook invocation.

    proceed=False vetoes the action at the hook point. When proceed=True,
    optional override_* fields replace the framework value for that step.
    """

    proceed: bool = True
    override_request: Optional[str] = None
    override_tool_input: Any = None
    override_observation: Optional[str] = None
    reason: str = ""

    @classmethod
    def proceed_default(cls) -> "HookResult":
        return cls(proceed=True)

    @classmethod
    def veto(cls, reason: str = "") -> "HookResult":
        return cls(proceed=False, reason=reason)

    @classmethod
    def modify_request(cls, request: str, *, reason: str = "") -> "HookResult":
        return cls(proceed=True, override_request=request, reason=reason)

    @classmethod
    def modify_tool_input(cls, tool_input: Any, *, reason: str = "") -> "HookResult":
        return cls(proceed=True, override_tool_input=tool_input, reason=reason)

    @classmethod
    def modify_observation(cls, observation: str, *, reason: str = "") -> "HookResult":
        return cls(proceed=True, override_observation=observation, reason=reason)


HookContext = PreModelHookContext | PreToolHookContext | PostToolHookContext


class AbstractLifecycleHooks(abc.ABC):
    """Intercept, modify, or veto agent lifecycle transitions."""

    async def pre_model(self, context: PreModelHookContext) -> HookResult:
        return HookResult.proceed_default()

    async def pre_tool(self, context: PreToolHookContext) -> HookResult:
        return HookResult.proceed_default()

    async def post_tool(self, context: PostToolHookContext) -> HookResult:
        return HookResult.proceed_default()


class CallableLifecycleHooks(AbstractLifecycleHooks):
    """Adapter wrapping optional async callables for each hook point."""

    def __init__(
        self,
        *,
        pre_model: Optional[
            Callable[[PreModelHookContext], Awaitable[HookResult]]
        ] = None,
        pre_tool: Optional[
            Callable[[PreToolHookContext], Awaitable[HookResult]]
        ] = None,
        post_tool: Optional[
            Callable[[PostToolHookContext], Awaitable[HookResult]]
        ] = None,
    ) -> None:
        self._pre_model = pre_model
        self._pre_tool = pre_tool
        self._post_tool = post_tool

    async def pre_model(self, context: PreModelHookContext) -> HookResult:
        if self._pre_model is None:
            return HookResult.proceed_default()
        return await self._pre_model(context)

    async def pre_tool(self, context: PreToolHookContext) -> HookResult:
        if self._pre_tool is None:
            return HookResult.proceed_default()
        return await self._pre_tool(context)

    async def post_tool(self, context: PostToolHookContext) -> HookResult:
        if self._post_tool is None:
            return HookResult.proceed_default()
        return await self._post_tool(context)
