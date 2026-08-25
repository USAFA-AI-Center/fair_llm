# action/executor.py

import asyncio
import json
from typing import List, Optional, Sequence, Tuple

from pydantic import BaseModel, ValidationError

from fairlib.core.errors import (
    ConfigurationError,
    EgressPolicyDeniedError,
    NetworkEgressDeniedError,
    ToolInputValidationError,
    ToolInvocationError,
    ToolNotFoundError,
)
from fairlib.core.events import (
    NetworkEgressDeniedEvent,
    ScheduledGroup,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    defensive_copy,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.executor import AbstractToolExecutor, ToolCallResult
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import (
    AbstractTool,
    AbstractToolRegistry,
    SideEffect,
    ToolOutput,
    is_verified_no_agent_side_egress,
    validate_network_egress_declaration,
)
from fairlib.core.message import Action
from fairlib.core.prompts.schema_render import render_schema_hint
from fairlib.core.tool_observations import synthetic_tool_observation
from fairlib.core.log import get_logger

logger = get_logger(__name__)

# Appended to an observation cut at max_observation_chars; the cap counts it.
OBSERVATION_TRUNCATION_MARKER = "\n... [observation truncated]"


class ToolExecutor(AbstractToolExecutor):
    """
    A concrete implementation of the AbstractToolExecutor. This class is
    responsible for safely finding and running tools that an agent decides
    to use. It acts as the "hands" of the agent, translating the agent's
    intent into a real action.

    It owns the seam between the planner's raw tool_input and the typed tool
    contract: find the tool, validate the input, normalize it into the tool's
    input schema, await the tool, and render its typed output back to the
    observation string. 
    
    Every failure on this path is raised as a typed ToolInvocationError. The agent
    loop catches that typed error and turns it into the tool-failure observation.

    A turn's batch of tool calls is dispatched through aexecute_batch, which reads
    each tool's declared side-effect class to schedule the batch: contiguous
    READ_ONLY and EXTERNAL_READ calls run concurrently (bounded by
    max_parallel_tools), while MUTATING and EXTERNAL calls run as sequential
    barriers. Results come back in the original call order regardless of how
    they were scheduled, and a failed call is a typed result rather than an
    exception across the batch boundary.
    """
    _PARALLEL_SAFE = frozenset({SideEffect.READ_ONLY, SideEffect.EXTERNAL_READ})

    def __init__(
        self,
        tool_registry: AbstractToolRegistry,
        security_manager: Optional[AbstractSecurityManager] = None,
        *,
        events: Optional[AbstractEventBus] = None,
        parallel_read_only: Optional[bool] = None,
        max_parallel_tools: Optional[int] = None,
        max_observation_chars: Optional[int] = None,
    ):
        """
        Initializes the ToolExecutor.

        Args:
            tool_registry: An object that holds all the tools available to the
                           agent. This is how the executor finds the correct
                           tool to run.
            security_manager: An optional security component that can validate
                              inputs before they are passed to a tool, providing
                              a layer of protection.
            events: An optional event bus. When present, batch dispatch emits a
                    ToolBatchScheduledEvent and a ToolCallPreEvent/ToolCallPostEvent
                    pair per call, so scheduling and per-call outcomes are
                    observable rather than inferred.
            parallel_read_only: Whether contiguous read-only calls in a batch may
                    run concurrently. Defaults to the centralized tool_dispatch
                    config when not given.
            max_parallel_tools: The concurrency ceiling for a parallel group.
                    Defaults to the centralized tool_dispatch config when not given.
            max_observation_chars: Cap on the characters of any observation
                    (a tool result or a rendered failure) handed back to the
                    agent. Defaults to limits.observation.max_result_chars;
                    0 means unlimited.
        """
        self.tool_registry = tool_registry
        self.security_manager = security_manager
        self._events = events
        # Fall back to the centralized config so the scheduling policy lives
        # in the Pydantic schema, not in ad-hoc call sites. Both knobs are
        # int()/bool()'d below, so required=True turns a missing value into a
        # typed ConfigurationError rather than a raw conversion TypeError.
        from fairlib.core.config import resolve_setting

        parallel_read_only = resolve_setting(
            parallel_read_only,
            "tool_dispatch",
            "parallel_read_only",
            required=True,
        )
        max_parallel_tools = resolve_setting(
            max_parallel_tools,
            "tool_dispatch",
            "max_parallel_tools",
            required=True,
        )
        self._parallel_read_only = bool(parallel_read_only)
        self._max_parallel_tools = max(1, int(max_parallel_tools))
        self._max_observation_chars = int(
            resolve_setting(
                max_observation_chars, "limits", "observation", "max_result_chars"
            )
            or 0
        )

    def _cap_observation(self, text: str) -> str:
        """Bound an observation to max_observation_chars, marking the cut.

        This is the one place observation length is bounded: every tool
        result and every rendered failure passes through it, so no tool has
        to cap its own output. A cap of 0 leaves the text untouched.
        """
        cap = self._max_observation_chars
        if cap <= 0 or len(text) <= cap:
            return text
        return text[: max(0, cap - len(OBSERVATION_TRUNCATION_MARKER))] + OBSERVATION_TRUNCATION_MARKER

    @property
    def event_bus(self) -> Optional[AbstractEventBus]:
        """The event bus batch dispatch emits on, or None when unwired.

        Read-only view of the events constructor argument, exposed so an agent
        holding its own bus can verify at construction that tool events from
        the batch path will land where its subscribers listen. After
        bind_event_bus it returns the agent's bus.
        """
        return self._events

    def bind_event_bus(self, bus: AbstractEventBus) -> None:
        """Adopt the agent's event bus so batch dispatch emits on it.

        The agent calls this at construction when this executor was built
        without a bus, so the single wiring path is the agent binding its bus
        into every collaborator it owns. The emission code already gates on
        self._events being None, so this is the one mutation seam.
        """
        self._events = bus

    async def aexecute(self, tool_name: str, tool_input: object) -> str:
        """
        Find the named tool, normalize and validate its input, run it, and
        return the rendered observation.

        Args:
            tool_name: The name of the tool to execute.
            tool_input: The raw input the planner produced for the tool.

        Returns:
            The rendered observation string from the tool's typed output.

        Raises:
            ToolInvocationError: on a missing tool, rejected input, a
                normalization failure, or a failure inside the tool.
        """
        action = Action(tool_name=tool_name, tool_input=tool_input)
        side_effect = self._scheduling_side_effect(action)
        self._emit_tool_pre(action, 0, None)
        try:
            observation = await self._run_to_observation(action)
        except ToolInvocationError as exc:
            self._emit_tool_post(
                action,
                0,
                ToolCallResult(
                    tool_name=tool_name,
                    observation=self._cap_observation(exc.render_observation()),
                    succeeded=False,
                    side_effect=side_effect,
                    error=exc,
                ),
                None,
            )
            raise
        self._emit_tool_post(
            action,
            0,
            ToolCallResult(
                tool_name=tool_name,
                observation=observation,
                succeeded=True,
                side_effect=side_effect,
            ),
            None,
        )
        return observation

    async def _run_to_observation(self, action: Action) -> str:
        """The single-call path: find, normalize, validate, run, render.

        Raises ToolInvocationError on any failure, which is the single-call
        contract aexecute exposes. The batch path runs this inside _arun_one,
        which captures the typed failure into a ToolCallResult instead of
        letting it cross the batch boundary.
        """
        tool_name = action.tool_name
        tool_input = action.tool_input
        try:
            tool = self.tool_registry.get_by_name(tool_name)
        except ToolNotFoundError as exc:
            # A hallucinated tool name is a tool failure from the agent's point
            # of view. Convert the typed lookup miss onto the tool-failure channel.
            raise ToolInvocationError(
                f"Tool '{tool_name}' not found.",
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.TOOL_NOT_FOUND,
            ) from exc

        model = self._normalize_input(tool, tool_input)

        # Prompt-injection check on the validated input's content. The typed contract lets the
        # planner send a dict or a model, and the scanner only inspects strings - so scan the
        # normalized model's serialized form, which always carries every field's text, rather than
        # waving non-str input through. A rejected input is a tool failure.
        if self.security_manager and not self.security_manager.validate_input(model.model_dump_json()):
            raise ToolInvocationError(
                f"Input validation failed for tool '{tool_name}'.",
                tool_name=tool_name,
            )

        self._check_network_egress(tool)

        try:
            result = await tool.acall(model)
        except ToolInvocationError:
            # The tool already typed its own failure; let it propagate verbatim
            # so its tool_name and raw_output survive.
            raise
        except Exception as exc:
            raise ToolInvocationError.wrap(tool_name, exc) from exc

        if not isinstance(result, ToolOutput):
            # A tool that returns something other than its declared output
            # schema has broken the contract. Surface it as a typed failure
            # rather than letting a stray value reach the planner.
            raise ToolInvocationError(
                f"Tool '{tool_name}' returned {type(result).__name__}, "
                f"which is not a ToolOutput.",
                tool_name=tool_name,
            )

        rendered = result.render()
        if rendered is None:
            raise ToolInvocationError(
                synthetic_tool_observation(
                    tool_name, "tool returned no rendered output"
                ),
                tool_name=tool_name,
                raw_output=type(result).__name__,
            )
        return self._cap_observation(rendered)

    async def aexecute_batch(
        self,
        calls: Sequence[Action],
        *,
        step: Optional[int] = None,
        call_indices: Optional[Sequence[int]] = None,
        original_batch_size: Optional[int] = None,
    ) -> List[ToolCallResult]:
        """Schedule a turn's tool calls by side-effect class, preserving order.

        Contiguous READ_ONLY or EXTERNAL_READ calls form a parallel group
        (bounded by max_parallel_tools); each MUTATING or EXTERNAL call is a
        sequential barrier that runs alone. Groups run strictly in input order, so a
        barrier observes everything before it and is observed by everything
        after it. The returned list is aligned 1:1 with calls in original order,
        and a failed call is a ToolCallResult with succeeded False - it never
        aborts a sibling. With parallel_read_only False every call is a barrier,
        which yields identical ordered results, just sequentially.

        The step keyword is the agent loop step the batch belongs to; it is
        stamped on every event this dispatch emits. None means a direct
        drive outside any agent loop, and events carry step None verbatim.

        call_indices, when provided, must match len(calls) and supplies each
        call's original index within the turn's batch for the events'
        call_index field - the caller passes it when a lifecycle-hook veto
        filtered the batch, so surviving calls keep their original turn
        positions. original_batch_size likewise reports the turn's true size
        on the ToolBatchScheduledEvent.
        """
        calls = list(calls)
        if not calls:
            return []
        if call_indices is not None and len(call_indices) != len(calls):
            raise ConfigurationError(
                "call_indices must match the number of calls when provided."
            )
        event_indices = (
            list(call_indices)
            if call_indices is not None
            else list(range(len(calls)))
        )

        side_effects = [self._scheduling_side_effect(call) for call in calls]
        groups = self._group_calls(side_effects)
        self._emit_batch_scheduled(
            calls, side_effects, groups, step,
            original_batch_size=original_batch_size,
        )

        results: List[Optional[ToolCallResult]] = [None] * len(calls)
        semaphore = asyncio.Semaphore(self._max_parallel_tools)
        for parallel, indices in groups:
            if parallel and len(indices) > 1:
                gathered = await asyncio.gather(
                    *(
                        self._dispatch_indexed(
                            calls[i], side_effects[i], event_indices[i],
                            semaphore, step,
                        )
                        for i in indices
                    )
                )
                for i, result in zip(indices, gathered):
                    results[i] = result
            else:
                for i in indices:
                    results[i] = await self._dispatch_indexed(
                        calls[i], side_effects[i], event_indices[i],
                        None, step,
                    )
        # Every index is assigned exactly once above; the filter is a type guard.
        return [result for result in results if result is not None]

    async def _dispatch_indexed(
        self,
        action: Action,
        side_effect: SideEffect,
        call_index: int,
        semaphore: Optional[asyncio.Semaphore],
        step: Optional[int],
    ) -> ToolCallResult:
        """Run one batch member with its events, gated by the group semaphore.

        Events carry the caller's agent loop step and the call's original
        batch index as call_index, so a call is addressable to its step and
        its position in the turn at the same time. When the caller supplied
        call_indices (a veto-filtered batch), call_index is the original
        turn position rather than the position in this dispatch list.
        """
        # The Pre event fires inside the semaphore gate, at actual call
        # time: a call queued behind the parallelism cap has not started,
        # and a subscriber using Pre events for in-flight accounting or
        # timeout watchdogs must not see queued calls as running.
        if semaphore is not None:
            async with semaphore:
                self._emit_tool_pre(action, call_index, step)
                result = await self._arun_one(action, side_effect)
        else:
            self._emit_tool_pre(action, call_index, step)
            result = await self._arun_one(action, side_effect)
        self._emit_tool_post(action, call_index, result, step)
        return result

    async def _arun_one(self, action: Action, side_effect: SideEffect) -> ToolCallResult:
        """Run one call to a typed result, never raising across the batch boundary.

        A typed ToolInvocationError is captured verbatim (its subclass, tool_name,
        and any schema_hint survive); an untyped raise is wrapped, mirroring the
        agent loop's own defensive wrap, so a sibling in the same gather can never
        be cancelled by another call's exception.
        """
        try:
            observation = await self._run_to_observation(action)
            return ToolCallResult(
                tool_name=action.tool_name,
                observation=observation,
                succeeded=True,
                side_effect=side_effect,
                call_id=action.call_id,
            )
        except ToolInvocationError as exc:
            return ToolCallResult(
                tool_name=action.tool_name,
                observation=self._cap_observation(exc.render_observation()),
                succeeded=False,
                side_effect=side_effect,
                error=exc,
                call_id=action.call_id,
            )
        except Exception as exc:
            wrapped = ToolInvocationError.wrap(action.tool_name, exc)
            return ToolCallResult(
                tool_name=action.tool_name,
                observation=self._cap_observation(wrapped.render_observation()),
                succeeded=False,
                side_effect=side_effect,
                error=wrapped,
                call_id=action.call_id,
            )

    def _scheduling_side_effect(self, action: Action) -> SideEffect:
        """The side-effect class used to schedule a call.

        An unknown tool name is scheduled as a MUTATING barrier - the most
        conservative choice - so a hallucinated call never runs concurrently;
        its not-found failure surfaces when _arun_one runs it. A registered tool
        that omits the required side_effect attribute is treated the same way:
        scheduling runs before _arun_one, outside its capture, so a missing
        attribute must not raise across the batch boundary - it falls back to
        the conservative MUTATING class and the tool runs as a barrier.
        """
        try:
            tool = self.tool_registry.get_by_name(action.tool_name)
        except ToolNotFoundError:
            return SideEffect.MUTATING
        return getattr(tool, "side_effect", SideEffect.MUTATING)

    def _is_parallel_safe(self, side_effect: SideEffect) -> bool:
        return side_effect in self._PARALLEL_SAFE

    def _emit_egress_denied(
        self,
        tool: AbstractTool,
        *,
        host: Optional[str] = None,
        port: Optional[int] = None,
        reason: str = "",
    ) -> None:
        if self._events is None:
            return
        self._events.emit(
            NetworkEgressDeniedEvent(
                tool_name=tool.name,
                host=host,
                port=port,
                reason=reason,
            )
        )

    def _check_network_egress(self, tool: AbstractTool) -> None:
        """Validate static network_egress declarations against the security manager.

        This checks the tool's declared (host, port) tuples, not runtime
        destinations derived from tool_input. Tools that connect to hosts named
        in their input must call security_manager.validate_network_egress with
        the actual target inside acall.
        """
        if self.security_manager is None:
            return
        duck_manager = not isinstance(self.security_manager, AbstractSecurityManager)
        if duck_manager:
            logger.warning(
                "security_manager %s does not inherit AbstractSecurityManager; "
                "undeclared-egress policy checks are skipped; declared targets "
                "are still validated.",
                type(self.security_manager).__name__,
            )
        reaches_network = getattr(tool, "reaches_network", False)
        egress = getattr(tool, "network_egress", None)
        if is_verified_no_agent_side_egress(egress):
            logger.info(
                "Network egress: tool '%s' verified no agent-side TCP (stdio MCP).",
                tool.name,
            )
            return
        if egress is None:
            if not duck_manager:
                requires_declared = self.security_manager.requires_declared_egress()
                if requires_declared and reaches_network:
                    logger.warning(
                        "Network egress denied: tool '%s' reaches the network but "
                        "declares no network_egress while egress policy is restrictive.",
                        tool.name,
                    )
                    self._emit_egress_denied(
                        tool,
                        reason="undeclared network_egress under restrictive policy",
                    )
                    raise ToolInvocationError(
                        f"Tool '{tool.name}' reaches the network but declares no "
                        "network_egress targets while egress policy is restrictive.",
                        tool_name=tool.name,
                        kind=ToolInvocationError.Kind.EGRESS_DENIED,
                    )
            return
        if isinstance(egress, (list, tuple)) and len(egress) == 0:
            self._emit_egress_denied(tool, reason="empty network_egress declaration")
            raise ToolInvocationError(
                f"Tool '{tool.name}' declares empty network_egress; use "
                "VERIFIED_NO_AGENT_SIDE_EGRESS for verified no agent-side TCP.",
                tool_name=tool.name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            )
        try:
            validate_network_egress_declaration(egress, tool_name=tool.name)
        except ConfigurationError as exc:
            raise ToolInvocationError(
                str(exc),
                tool_name=tool.name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            ) from exc
        validate_egress = getattr(self.security_manager, "validate_network_egress", None)
        if not callable(validate_egress):
            logger.warning(
                "security_manager %s does not implement validate_network_egress; "
                "cannot validate declared egress for tool '%s'.",
                type(self.security_manager).__name__,
                tool.name,
            )
            self._emit_egress_denied(
                tool,
                reason="security_manager missing validate_network_egress",
            )
            raise ToolInvocationError(
                f"security_manager {type(self.security_manager).__name__} does not "
                f"implement validate_network_egress but tool '{tool.name}' declares "
                "network_egress targets.",
                tool_name=tool.name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            )
        for host, port in egress:
            try:
                validate_egress(host, port)
            except (EgressPolicyDeniedError, NetworkEgressDeniedError) as exc:
                if isinstance(exc, NetworkEgressDeniedError):
                    host = exc.host
                    port = exc.port
                    denied = (
                        exc.with_tool_name(tool.name)
                        if exc.tool_name != tool.name
                        else exc
                    )
                else:
                    denied = NetworkEgressDeniedError(
                        str(exc),
                        host=exc.host,
                        port=exc.port,
                        tool_name=tool.name,
                    )
                logger.warning(
                    "Network egress denied for tool '%s': %s:%d",
                    tool.name,
                    host,
                    port,
                )
                self._emit_egress_denied(tool, host=host, port=port)
                if denied is exc:
                    raise denied
                raise denied from exc

    def _group_calls(
        self, side_effects: List[SideEffect]
    ) -> List[Tuple[bool, List[int]]]:
        """Partition call indices into ordered scheduling groups.

        Each group is (parallel, indices). A maximal contiguous run of
        READ_ONLY or EXTERNAL_READ calls is one parallel group; every other
        call is its own sequential barrier. With parallel_read_only disabled,
        every call is a singleton barrier, so the batch runs fully sequentially.
        """
        n = len(side_effects)
        if not self._parallel_read_only:
            return [(False, [i]) for i in range(n)]
        groups: List[Tuple[bool, List[int]]] = []
        i = 0
        while i < n:
            if self._is_parallel_safe(side_effects[i]):
                j = i
                while j < n and self._is_parallel_safe(side_effects[j]):
                    j += 1
                groups.append((True, list(range(i, j))))
                i = j
            else:
                groups.append((False, [i]))
                i += 1
        return groups

    def _emit_batch_scheduled(
        self,
        calls: List[Action],
        side_effects: List[SideEffect],
        groups: List[Tuple[bool, List[int]]],
        step: Optional[int],
        *,
        original_batch_size: Optional[int] = None,
    ) -> None:
        """Emit one ToolBatchScheduledEvent describing the grouping, if a bus is set."""
        if self._events is None:
            return
        scheduled = tuple(
            ScheduledGroup(
                side_effect=side_effects[indices[0]],
                parallel=parallel and len(indices) > 1,
                tool_names=tuple(calls[i].tool_name for i in indices),
            )
            for parallel, indices in groups
        )
        self._events.emit(
            ToolBatchScheduledEvent(
                batch_size=original_batch_size
                if original_batch_size is not None
                else len(calls),
                max_parallel_tools=self._max_parallel_tools,
                groups=scheduled,
                step=step,
            )
        )

    def _emit_tool_pre(
        self, action: Action, index: int, step: Optional[int]
    ) -> None:
        """Emit a ToolCallPreEvent for one batch member, if a bus is set."""
        if self._events is None:
            return
        # Deep copy the input for the same reason the agent loop does: a frozen
        # event blocks rebinding but not in-place mutation of a mutable input,
        # and a subscriber must not reach back into the value being dispatched.
        # Best effort: an uncopyable input is passed by reference, because an
        # audit-payload copy failure must never raise across the batch
        # boundary or orphan sibling calls in the same gather.
        self._events.emit(
            ToolCallPreEvent(
                step=step,
                tool_name=action.tool_name,
                tool_input=defensive_copy(action.tool_input),
                call_index=index,
            )
        )

    def _emit_tool_post(
        self,
        action: Action,
        index: int,
        result: ToolCallResult,
        step: Optional[int],
    ) -> None:
        """Emit a ToolCallPostEvent for one batch member, if a bus is set."""
        if self._events is None:
            return
        self._events.emit(
            ToolCallPostEvent(
                step=step,
                tool_name=action.tool_name,
                tool_input=defensive_copy(action.tool_input),
                succeeded=result.succeeded,
                observation=result.observation,
                call_index=index,
                error=result.error,
            )
        )

    def _normalize_input(self, tool: AbstractTool, tool_input: object) -> BaseModel:
        """Turn the planner's raw tool_input into an instance of the tool's input schema.

        The planner may hand over an already-built model, a dict, or a string.
        A schema with no required fields accepts None, {}, or a blank string
        as a no-argument call, resolved to an empty dict before any type-specific
        handling runs. A JSON object is validated against the schema directly
        (the structured multi-field call). A string with a single target field - a
        schema with one field, or one required field and the rest defaulted - is
        wrapped as that field, which is the common free-text tool (a calculator
        expression, a search query, a blob the tool parses itself). When a JSON
        object does not fit the schema but the schema has a single text target,
        the original text is wrapped instead, so a tool that parses its own
        input still receives it verbatim. Whatever the input shape, the schema's
        own model_validate is the authority: a value that does not satisfy the
        schema is rejected here, before dispatch, as a ToolInputValidationError.
        """
        schema = tool.input_schema

        # Check for an empty schema
        if self._has_no_required_fields(schema) and (
            tool_input is None
            or tool_input == {}
            or (isinstance(tool_input, str) and not tool_input.strip())
        ):
            return schema.model_validate({})

        try:
            if isinstance(tool_input, schema):
                return tool_input
            if isinstance(tool_input, BaseModel):
                return schema.model_validate(tool_input.model_dump())

            target = self._single_text_target(schema)

            if isinstance(tool_input, dict):
                try:
                    return schema.model_validate(tool_input)
                except ValidationError:
                    if target is not None:
                        return schema.model_validate({target: json.dumps(tool_input)})
                    raise

            if isinstance(tool_input, str):
                obj = self._maybe_json_object(tool_input)
                if obj is not None:
                    try:
                        return schema.model_validate(obj)
                    except ValidationError:
                        # A JSON-looking blob the tool wants to parse itself.
                        # Fall through to wrap it as the single text field.
                        pass
                if target is not None:
                    return schema.model_validate({target: tool_input})
                # No single target and not a JSON object: let pydantic parse the
                # string as JSON so it raises a precise error.
                return schema.model_validate_json(tool_input)

            return schema.model_validate(tool_input)
        except (ValidationError, ValueError, TypeError) as exc:
            # Carry the schema's field spec on the error so the agent loop can
            # coach the model with the same shape the catalog showed up front,
            # rather than leaving it to retry the same malformed call.
            raise ToolInputValidationError(
                f"Input for tool '{tool.name}' did not match its schema "
                f"{schema.__name__}: {exc}",
                tool_name=tool.name,
                raw_output=str(tool_input),
                schema_hint=render_schema_hint(schema),
            ) from exc

    @staticmethod
    def _single_text_target(schema: type) -> Optional[str]:
        """The field name a bare string should be wrapped into, or None.

        A schema with exactly one field, or with exactly one required field and
        all others defaulted, has an unambiguous home for a free-text input.
        Anything else (several required fields) does not, so a bare string can
        only be a structured-input error there.
        """
        fields = schema.model_fields
        if len(fields) == 1:
            return next(iter(fields))
        required = [name for name, field in fields.items() if field.is_required()]
        if len(required) == 1:
            return required[0]
        return None

    @staticmethod
    def _has_no_required_fields(schema: type) -> bool:
        """Whether every field on schema is optional (has a default).

        True for a genuinely empty schema (no fields at all) and for a
        schema where every field is defaulted - both are safe to satisfy
        with an empty dict input.
        """
        return not any(
            field.is_required() for field in schema.model_fields.values()
        )

    @staticmethod
    def _maybe_json_object(text: str) -> Optional[dict]:
        """Parse text as a JSON object, or return None if it is not one.

        Only a JSON object maps onto a multi-field schema. A bare JSON scalar
        (a number, a quoted string) is left alone so it can take the
        single-field wrapping path instead of being mis-normalized.
        """
        stripped = text.strip()
        if not stripped.startswith("{"):
            return None
        try:
            # strict=False tolerates literal control characters (raw newlines,
            # tabs) inside string values. Local models routinely emit those
            # when a delegation payload inlines source code or other
            # multi-line text; everything else about the parse stays strict.
            parsed = json.loads(stripped, strict=False)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
