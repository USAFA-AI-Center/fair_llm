# <NOT_REVIEWED>
"""Lifecycle hook interface for intercepting, modifying, or blocking agent actions.

Lifecycle hooks run before the optional action verifier on each transition.
Use hooks for policy intercept/modify/veto (block a tool, rewrite planner
input, relabel an observation). Use the action verifier for deterministic
post-dispatch checks on real tool output (schema probes, linters, expected
values). Hooks see the observation before verification; a post-tool hook
veto or modify is what the verifier and the session log receive.

Trust boundary: override_observation from a post-tool hook is committed
to the session log without the executor's input-validation path. Only install hooks
from trusted code; tool inputs rewritten by pre-tool hooks still pass
through the executor's normalize/validate pipeline on dispatch.
"""

from __future__ import annotations

import abc
import json
from dataclasses import dataclass
from operator import attrgetter
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from fairlib.core.errors import FairlibError, LifecycleHookError
from fairlib.core.events import (
    LifecycleHookAction,
    LifecycleHookEvent,
    LifecycleHookPoint,
)
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import bounded, exception_text, exception_type_name
from fairlib.core.message import Message
from fairlib.core.types import ToolOutput


def serialize_hook_audit_value(value: Any, *, max_len: int = 0) -> str:
    """Serialize a hook before/after value for audit events; max_len 0 is unbounded."""
    if isinstance(value, str):
        return bounded(value, max_len)
    try:
        serialized = json.dumps(plain_data(value, copy_leaves=False), default=str)
    except Exception:
        try:
            serialized = repr(value)
        except Exception:
            serialized = f"<unserializable {type(value).__name__}>"
    return bounded(serialized, max_len)


def _validate_hook_result_fields(
    result: "HookResult", *, step: int, hook_point: LifecycleHookPoint
) -> None:
    """Reject malformed HookResult fields with a typed error. Shared by
    every hook point."""
    if not isinstance(result.reason, str):
        raise LifecycleHookError(
            f"Lifecycle hook returned non-str reason "
            f"({type(result.reason).__name__}) on step {step} at "
            f"{hook_point.value}.",
            step=step,
            hook_point=hook_point.value,
        )
    if result.override_request is not None and not isinstance(
        result.override_request, str
    ):
        raise LifecycleHookError(
            f"Lifecycle hook returned non-str override_request on step "
            f"{step} at {hook_point.value}.",
            step=step,
            hook_point=hook_point.value,
        )
    if result.override_observation is not None and not isinstance(
        result.override_observation, str
    ):
        raise LifecycleHookError(
            f"Lifecycle hook returned non-str override_observation on "
            f"step {step} at {hook_point.value}.",
            step=step,
            hook_point=hook_point.value,
        )


@dataclass(frozen=True)
class PreModelHookContext:
    """Inputs for a pre-model (before planner) lifecycle hook.

    current_request is None on every continuation step: each step after
    the first, and the first step of a resume that continues a recorded
    turn. None is the batch-only contract's continuation signal, so the
    planner can inject its wrap-up prompt. override_request from a hook is
    honored only when current_request carries a real user request.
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
        dispatched: False when the tool never ran: a pre-tool veto, whose
            observation is synthetic, or a call refused before its tool. In
            that case succeeded is False; do not treat it as a runtime
            dispatch failure.
        output: When succeeded is True, a copy of the ToolOutput the tool
            returned, whole even when the observation was cut to the
            executor's cap; None for a call that failed or never ran. A
            hook that rewrites the observation leaves the output as the
            tool returned it.
    """

    step: int
    tool_name: str
    tool_input: Any
    observation: str
    succeeded: bool
    call_id: Optional[str] = None
    dispatched: bool = True
    output: Optional[ToolOutput] = None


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
        """Replace the observation committed to the session log.

        Trust boundary: this value bypasses the executor input-validation
        path. Only use from trusted hook implementations.
        """
        return cls(proceed=True, override_observation=observation, reason=reason)


HookContext = PreModelHookContext | PreToolHookContext | PostToolHookContext


@dataclass(frozen=True)
class LifecycleHookPointSpec:
    """Self-describing definition of one lifecycle hook point.

    A point names its enum value, the AbstractLifecycleHooks coroutine that
    services it, the context type the agent builds for it, and the
    HookResult override field it reads. The MODIFY classification and the
    audit-value extraction both derive from that override accessor, so the
    agent needs no per-point branching. Instances are immutable module
    singletons; adding a point is one new instance plus its context
    dataclass, one ABC coroutine with a proceed default, and one agent call
    site.
    """

    point: LifecycleHookPoint
    method_name: str
    context_type: type
    override_getter: Callable[["HookResult"], Any]

    def invoke(
        self, hooks: "AbstractLifecycleHooks", context: "HookContext"
    ) -> Awaitable["HookResult"]:
        # getattr yields the bound, subclass-overridden coroutine, so
        # dispatch stays polymorphic.
        return getattr(hooks, self.method_name)(context)

    def override(self, result: "HookResult") -> Any:
        return self.override_getter(result)

    def classify(self, result: "HookResult") -> LifecycleHookAction:
        if not result.proceed:
            return LifecycleHookAction.VETO
        if self.override(result) is not None:
            return LifecycleHookAction.MODIFY
        return LifecycleHookAction.PROCEED

    def modified_audit_value(self, result: "HookResult", *, max_len: int) -> str:
        value = self.override(result)
        if value is None:
            return ""
        return serialize_hook_audit_value(value, max_len=max_len)


PRE_MODEL_SPEC = LifecycleHookPointSpec(
    point=LifecycleHookPoint.PRE_MODEL,
    method_name="pre_model",
    context_type=PreModelHookContext,
    override_getter=attrgetter("override_request"),
)
PRE_TOOL_SPEC = LifecycleHookPointSpec(
    point=LifecycleHookPoint.PRE_TOOL,
    method_name="pre_tool",
    context_type=PreToolHookContext,
    override_getter=attrgetter("override_tool_input"),
)
POST_TOOL_SPEC = LifecycleHookPointSpec(
    point=LifecycleHookPoint.POST_TOOL,
    method_name="post_tool",
    context_type=PostToolHookContext,
    override_getter=attrgetter("override_observation"),
)

LIFECYCLE_HOOK_POINT_SPECS: Tuple[LifecycleHookPointSpec, ...] = (
    PRE_MODEL_SPEC,
    PRE_TOOL_SPEC,
    POST_TOOL_SPEC,
)
HOOK_POINT_SPEC_BY_POINT: Dict[LifecycleHookPoint, LifecycleHookPointSpec] = {
    s.point: s for s in LIFECYCLE_HOOK_POINT_SPECS
}


class LifecycleHookRunner:
    """Runs one registered hook point end to end.

    It invokes the hook, wraps a consumer bug as LifecycleHookError,
    classifies the outcome, and emits exactly one LifecycleHookEvent,
    including the veto event on a raise, emitted before the exception
    propagates. It holds the event sink and the audit-truncation budget;
    the agent keeps only the point-specific step of applying a HookResult
    to loop state.
    """

    def __init__(
        self,
        *,
        emit: Callable[["LifecycleHookEvent"], None],
        audit_max_len: int = 0,
    ) -> None:
        self._emit = emit
        self._audit_max_len = audit_max_len

    async def run(
        self,
        hooks: "AbstractLifecycleHooks",
        spec: LifecycleHookPointSpec,
        context: "HookContext",
        *,
        step: int,
        original_source: Any = None,
        tool_name: str = "",
        call_id: Optional[str] = None,
        batch_index: Optional[int] = None,
    ) -> "HookResult":
        original_value = serialize_hook_audit_value(
            original_source, max_len=self._audit_max_len
        )
        try:
            result = await self._invoke(hooks, spec, context, step=step)
        except Exception as exc:
            self._emit_event(
                spec,
                HookResult.veto(exception_text(exc)),
                step=step,
                tool_name=tool_name,
                call_id=call_id,
                original_value=original_value,
                modified_value="",
                batch_index=batch_index,
            )
            raise
        self._emit_event(
            spec,
            result,
            step=step,
            tool_name=tool_name,
            call_id=call_id,
            original_value=original_value,
            modified_value=spec.modified_audit_value(
                result, max_len=self._audit_max_len
            ),
            batch_index=batch_index,
        )
        return result

    async def _invoke(
        self,
        hooks: "AbstractLifecycleHooks",
        spec: LifecycleHookPointSpec,
        context: "HookContext",
        *,
        step: int,
    ) -> "HookResult":
        try:
            if not isinstance(context, spec.context_type):
                # A typed raise rather than an assert, so the check survives
                # python -O.
                raise LifecycleHookError(
                    f"Lifecycle hook context {type(context).__name__} does "
                    f"not match {spec.point.value}.",
                    step=step,
                    hook_point=spec.point.value,
                )
            result = await spec.invoke(hooks, context)
            if not isinstance(result, HookResult):
                raise LifecycleHookError(
                    f"Lifecycle hook returned {type(result).__name__} on "
                    f"step {step} at {spec.point.value}; expected HookResult.",
                    step=step,
                    hook_point=spec.point.value,
                )
            _validate_hook_result_fields(result, step=step, hook_point=spec.point)
            return result
        except FairlibError:
            raise
        except Exception as exc:
            raise LifecycleHookError(
                f"Lifecycle hook raised on step {step} at {spec.point.value}: "
                f"{exception_type_name(exc)}: {exception_text(exc)}.",
                step=step,
                hook_point=spec.point.value,
            ) from exc

    def _emit_event(
        self,
        spec: LifecycleHookPointSpec,
        result: "HookResult",
        *,
        step: int,
        tool_name: str,
        call_id: Optional[str],
        original_value: str,
        modified_value: str,
        batch_index: Optional[int],
    ) -> None:
        self._emit(
            LifecycleHookEvent(
                step=step,
                hook_point=spec.point,
                action=spec.classify(result),
                reason=bounded(result.reason, self._audit_max_len),
                tool_name=tool_name,
                call_id=call_id,
                batch_index=batch_index,
                original_value=original_value,
                modified_value=modified_value,
            )
        )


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
        """Inspect or rewrite one tool outcome after dispatch.

        Runs after the turn's batch has dispatched, so any MUTATING or
        EXTERNAL side effects in the turn have already happened. An
        exception raised here aborts the run before the turn commits to
        the session log: the side effects are real and visible on the event
        bus (ToolCallPost and LifecycleHookEvent both emitted), but the
        agent's session log carries no record of them, so a caller that
        catches the error and reruns may re-issue an already-executed call.
        Raise only for unrecoverable conditions; express policy decisions as
        HookResult.veto or modify_observation instead.
        """
        return HookResult.proceed_default()

    def registered_points(self) -> "frozenset[LifecycleHookPoint]":
        """Points this hooks object services.

        The agent builds a context, invokes, and emits a LifecycleHookEvent
        only for a registered point; an unregistered point is skipped
        entirely. The default is every point whose coroutine this subclass
        overrides away from the AbstractLifecycleHooks no-op. A subclass
        that services points through dynamic dispatch (it defines all
        coroutines and decides at runtime, like CallableLifecycleHooks) must
        override this to declare real coverage, because to the default every
        method looks overridden.
        """
        return frozenset(
            spec.point
            for spec in LIFECYCLE_HOOK_POINT_SPECS
            if getattr(type(self), spec.method_name)
            is not getattr(AbstractLifecycleHooks, spec.method_name)
        )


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

    def registered_points(self) -> "frozenset[LifecycleHookPoint]":
        points: set[LifecycleHookPoint] = set()
        if self._pre_model is not None:
            points.add(LifecycleHookPoint.PRE_MODEL)
        if self._pre_tool is not None:
            points.add(LifecycleHookPoint.PRE_TOOL)
        if self._post_tool is not None:
            points.add(LifecycleHookPoint.POST_TOOL)
        return frozenset(points)
