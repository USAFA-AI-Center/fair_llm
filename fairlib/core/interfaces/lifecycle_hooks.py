"""Lifecycle hook interface for intercepting, modifying, or blocking agent actions.

Lifecycle hooks run before the optional action verifier on each transition.
Use hooks for policy intercept/modify/veto (block a tool, rewrite planner
input, relabel an observation). Use the action verifier for deterministic
post-dispatch checks on real tool output (schema probes, linters, expected
values). Hooks see the observation before verification; a post-tool hook
veto or modify is what the verifier and memory receive.

Trust boundary: override_observation from a post-tool hook is committed
to memory without the executor's input-validation path. Only install hooks
from trusted code; tool inputs rewritten by pre-tool hooks still pass
through the executor's normalize/validate pipeline on dispatch.
"""

from __future__ import annotations

import abc
import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, Tuple

from fairlib.core.message import Message

_HOOK_AUDIT_VALUE_MAX = 500


def serialize_hook_audit_value(value: Any, *, max_len: int = _HOOK_AUDIT_VALUE_MAX) -> str:
    """Serialize a hook before/after value for audit events, truncated."""
    if isinstance(value, str):
        return value[:max_len]
    try:
        serialized = json.dumps(value, default=str)
    except Exception:
        try:
            serialized = repr(value)
        except Exception:
            serialized = f"<unserializable {type(value).__name__}>"
    return serialized[:max_len]

@dataclass(frozen=True)
class PreModelHookContext:
    """Inputs for a pre-model (before planner) lifecycle hook.

    On continuation steps after the first, current_request is None (the
    batch-only contract's continuation signal) so the planner can inject
    its wrap-up prompt. override_request from a hook is honored only when
    current_request carries a real user request.
    """

    step: int
    history: Tuple[Message, ...]
    current_request: Optional[str]


@dataclass(frozen=True)
class PreToolHookContext:
    """Inputs for a pre-tool lifecycle hook."""

    step: int
    tool_name: str
    tool_input: Any
    call_id: Optional[str] = None


@dataclass(frozen=True)
class PostToolHookContext:
    """Inputs for a post-tool lifecycle hook.

    Attributes:
        dispatched: False when the tool never ran (pre-tool veto). In that
            case succeeded is False and observation is synthetic; do not
            treat that as a runtime dispatch failure.
    """

    step: int
    tool_name: str
    tool_input: Any
    observation: str
    succeeded: bool
    call_id: Optional[str] = None
    dispatched: bool = True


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
        """Replace the planner request for this step only.

        Honored only on a step whose current_request carries a real user
        request. Continuation steps use current_request None (the
        batch-only contract's continuation signal) so the planner can
        inject its wrap-up prompt.
        """
        return cls(proceed=True, override_request=request, reason=reason)

    @classmethod
    def modify_tool_input(cls, tool_input: Any, *, reason: str = "") -> "HookResult":
        return cls(proceed=True, override_tool_input=tool_input, reason=reason)

    @classmethod
    def modify_observation(cls, observation: str, *, reason: str = "") -> "HookResult":
        """Replace the observation committed to memory.

        Trust boundary: this value bypasses the executor input-validation
        path. Only use from trusted hook implementations.
        """
        return cls(proceed=True, override_observation=observation, reason=reason)


HookContext = PreModelHookContext | PreToolHookContext | PostToolHookContext


class AbstractLifecycleHooks(abc.ABC):
    """Intercept, modify, or veto agent lifecycle transitions.

    Hooks run before the optional action verifier. Use hooks for policy
    decisions; use SimpleAgent action_verifier for deterministic
    checks on dispatched tool output.
    """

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
