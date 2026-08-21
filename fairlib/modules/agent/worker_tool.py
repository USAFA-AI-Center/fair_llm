# fairlib.modules.agent/worker_tool.py
"""
Workers as tools: the adapter that makes a worker agent a typed tool.

WorkerAgentTool wraps any BaseAgent as an AbstractTool, so delegating a
subtask to a worker is an ordinary typed tool call. Register worker tools
with a manager built by fairlib.modules.agent.worker_manager.
build_worker_manager and a turn delegating to several independent workers
is an ordinary ToolCallBatch, with the batch loop's scheduling,
observations, events, and guards applying to delegation unchanged.

Two hazards of agents-as-tools are handled here rather than left to the
caller. First, a worker agent instance is not reentrant (its memory is
shared mutable state), so delegations serialize on a per-WORKER lock
shared by every adapter wrapping that agent - the same agent registered
under two tool names cannot run concurrently either; distinct workers
still run concurrently.
Second, a delegation chain that reaches the same worker tool again (a
manager wired as its own worker, directly or through another manager) is a
cycle with a fresh step budget per level and would recurse unboundedly;
the adapter tracks the active delegation chain in a context variable and
fails a cycle with a typed error instead.

Workers-as-tools is the framework's one multi-agent path: delegation
rides the same batch dispatch loop as any other tool call, so
scheduling, events, and error handling apply to delegations unchanged.
"""

import asyncio
import logging
from contextvars import ContextVar
from typing import FrozenSet, Optional, Sequence, Tuple, Type
from weakref import WeakKeyDictionary

from pydantic import BaseModel, Field

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.text_hygiene import log_safe

logger = logging.getLogger(__name__)

# The set of WorkerAgentTool instances (by id) currently on the delegation
# chain of the running task. A context variable rather than an instance
# flag because the batch executor dispatches each call in its own task:
# task creation copies the caller's context, so the chain propagates down
# through nested managers, while sibling delegations in one batch start
# from the same parent chain and do not see each other.
_DELEGATION_CHAIN: ContextVar[FrozenSet[int]] = ContextVar(
    "worker_delegation_chain", default=frozenset()
)

# One delegation lock per WORKER AGENT, shared by every adapter that wraps
# it, so wrapping one agent under two tool names cannot run it
# concurrently. Weak keys: the lock lives exactly as long as the worker.
_WORKER_LOCKS: "WeakKeyDictionary[BaseAgent, asyncio.Lock]" = WeakKeyDictionary()


def _worker_lock(worker: BaseAgent) -> asyncio.Lock:
    """The delegation lock for a worker agent, created on first wrap."""
    lock = _WORKER_LOCKS.get(worker)
    if lock is None:
        lock = asyncio.Lock()
        _WORKER_LOCKS[worker] = lock
    return lock


class WorkerSubtaskInput(BaseModel):
    """The default input schema for a worker delegation.

    One required field: the subtask the manager delegates. A single-field
    schema means the executor's input normalization accepts the planner's
    bare tool_input string and wraps it into this model, so a text planner
    can delegate without emitting structured input. Authors who need extra
    context fields subclass this model, keep subtask required and str, give
    every extra field a default (a second required field would break the
    bare-string path, so construction rejects it), and override
    WorkerAgentTool._compose_task to fold the extras into the task text.
    """

    subtask: str = Field(
        description="The complete, self-contained subtask for this worker."
    )


class WorkerAgentTool(AbstractTool):
    """Adapts any BaseAgent into a typed tool a manager can call.

    The adapter is the whole workers-as-tools trick: once a worker is a
    tool, the SimpleAgent batch loop is the fan-out engine and no second
    dispatch implementation exists to drift. The tool's output is the
    worker's final answer, rendered verbatim via TextResult.

    Each worker declares its own SideEffect. The default is EXTERNAL, the
    conservative classification for an agent that reaches outward (its own
    LLM calls, possibly its own tools): an EXTERNAL delegation runs as a
    sequential barrier. Declaring a worker READ_ONLY is the author's
    assertion that the worker neither mutates shared state nor needs
    barrier ordering, and is what lets several delegations in one turn run
    concurrently. Concurrency is across workers, not within one: a worker
    agent instance is not reentrant (one memory, one loop), so delegations
    to the same worker serialize on a per-worker lock - shared by every
    adapter wrapping that agent - even when the turn's other delegations
    overlap.

    Workers should be stateless: a stateful worker plans every delegation
    against the accumulated history of the previous ones. Construction
    logs a warning when the wrapped agent exposes stateless=False.

    acall deliberately does not catch worker failures: the executor
    boundary converts any raise, typed or not, into a failed
    ToolCallResult, so a failing worker becomes a failure observation for
    the manager and never aborts sibling delegations. The two raises acall
    adds are its own contract checks: a delegation cycle, and a worker
    whose arun violates the str return contract.
    """

    output_schema = TextResult
    # Sub-agent delegation is in-process; the worker's own executor handles
    # its LLM egress when the worker runs tools.
    reaches_network = False

    def __init__(
        self,
        worker: BaseAgent,
        *,
        name: str,
        description: str,
        side_effect: SideEffect = SideEffect.EXTERNAL,
        input_schema: Type[BaseModel] = WorkerSubtaskInput,
        network_egress: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> None:
        """Wrap a worker agent as a tool.

        Args:
            worker: The agent to delegate to. Any BaseAgent works; a
                stateless SimpleAgent is the usual worker, and a manager
                built by build_worker_manager works too (recursion is
                composition; wire it stateless).
            name: The tool name the manager's planner dispatches on. Must
                be unique within the manager's registry.
            description: What this worker is for, presented to the manager
                model in the rendered tool catalog.
            side_effect: The delegation's dispatch classification. Defaults
                to the conservative EXTERNAL (sequential barrier); declare
                READ_ONLY to allow concurrent fan-out.
            input_schema: The Pydantic input model. Defaults to
                WorkerSubtaskInput. A replacement must keep subtask as a
                required str field and give every extra field a default,
                so the executor's bare-string normalization keeps working;
                construction rejects anything else. Extra fields reach the
                worker only through a _compose_task override.
            network_egress: Optional static egress declaration override.
                Delegation is in-process by default (reaches_network=False);
                pass this only when the wrapped worker's network targets must
                be declared at the manager boundary.
        """
        if not isinstance(worker, BaseAgent):
            raise ConfigurationError(
                f"WorkerAgentTool requires a BaseAgent worker; got "
                f"{type(worker).__name__}."
            )
        if not isinstance(side_effect, SideEffect):
            raise ConfigurationError(
                f"WorkerAgentTool side_effect must be a SideEffect member; "
                f"got {side_effect!r}."
            )
        self._validate_input_schema(input_schema)
        # A stateful worker plans delegation N against the history of the
        # previous N-1 delegations. An adapter must not mutate a
        # caller-owned agent, so the guard here is a loud warning, not a
        # forced stateless flip.
        if getattr(worker, "stateless", None) is False:
            logger.warning(
                "Worker tool '%s' wraps an agent with stateless=False: each "
                "delegation will see the history of the previous ones. "
                "Construct the worker with stateless=True unless the "
                "accumulation is deliberate.",
                name,
            )
        self.worker = worker
        self.name = name
        self.description = description
        self.side_effect = side_effect
        self.input_schema = input_schema
        if network_egress is not None:
            self.network_egress = network_egress
            self.reaches_network = True
        # Serializes delegations to this WORKER: one agent instance means
        # one memory and one loop, which two concurrent aruns would
        # corrupt. The lock is keyed on the worker agent, not on this
        # adapter, so two adapters wrapping the same agent (one worker
        # registered under two names or two managers) share one lock and
        # cannot run the agent concurrently. Distinct workers still run
        # concurrently.
        self._delegation_lock = _worker_lock(worker)

    def _validate_input_schema(self, input_schema: Type[BaseModel]) -> None:
        """Reject a schema that breaks the delegation contract, at wrap time.

        The contract acall and the executor's bare-string normalization
        depend on is stronger than subtask merely existing: subtask must be
        a required str, and it must be the only required field, or a text
        planner's bare-string delegation fails on every call at runtime.
        Checking the real invariant here keeps the failure at construction.
        """
        if not (isinstance(input_schema, type) and issubclass(input_schema, BaseModel)):
            raise ConfigurationError(
                f"WorkerAgentTool input_schema must be a pydantic BaseModel "
                f"subclass; got {input_schema!r}."
            )
        field = input_schema.model_fields.get("subtask")
        if field is None:
            raise ConfigurationError(
                f"WorkerAgentTool input_schema {input_schema.__name__} must "
                f"define a 'subtask' field; it is what the delegation "
                f"forwards to the worker."
            )
        if field.annotation is not str:
            raise ConfigurationError(
                f"WorkerAgentTool input_schema {input_schema.__name__} must "
                f"annotate 'subtask' as str; got {field.annotation!r}."
            )
        if not field.is_required():
            raise ConfigurationError(
                f"WorkerAgentTool input_schema {input_schema.__name__} must "
                f"keep 'subtask' required; a defaulted subtask breaks the "
                f"executor's bare-string input normalization."
            )
        extra_required = [
            field_name
            for field_name, extra in input_schema.model_fields.items()
            if field_name != "subtask" and extra.is_required()
        ]
        if extra_required:
            raise ConfigurationError(
                f"WorkerAgentTool input_schema {input_schema.__name__} adds "
                f"required field(s) {', '.join(extra_required)}; extra "
                f"fields must have defaults, or a text planner's bare-string "
                f"delegation fails on every call."
            )
        extra_fields = [f for f in input_schema.model_fields if f != "subtask"]
        if extra_fields and type(self)._compose_task is WorkerAgentTool._compose_task:
            # The rendered tool catalog advertises every schema field to
            # the manager model; without a _compose_task override the model
            # fills fields the delegation then silently drops.
            logger.warning(
                "Worker tool input schema %s declares extra field(s) %s but "
                "_compose_task is not overridden: the model will be shown "
                "and may fill those fields, and the delegation will discard "
                "them. Override _compose_task to fold them into the task.",
                input_schema.__name__,
                ", ".join(extra_fields),
            )

    def _compose_task(self, tool_input: BaseModel) -> str:
        """The task text handed to the worker for this delegation.

        The extension point for custom input schemas: a subclass folds its
        extra context fields into the returned string here, and inherits
        the delegation mechanics (lock, cycle check, contract checks)
        unchanged. The default forwards the subtask field verbatim.
        """
        return tool_input.subtask

    async def acall(self, tool_input: BaseModel) -> ToolOutput:
        """Run the wrapped worker on the delegated subtask.

        The executor hands in a validated instance of input_schema; the
        worker's final answer string becomes the manager's observation. The
        answer must be a non-empty str: a non-str or an empty/whitespace-only
        answer violates the BaseAgent str return contract and raises
        ToolInvocationError so the delegation surfaces as a named failure
        rather than a blank observation the manager would reason against.
        """
        chain = _DELEGATION_CHAIN.get()
        if id(self) in chain:
            raise ToolInvocationError(
                f"Delegation cycle: worker tool '{self.name}' was reached "
                f"again by its own delegation chain. A manager must not be "
                f"wired as its own worker, directly or through another "
                f"manager.",
                tool_name=self.name,
            )
        token = _DELEGATION_CHAIN.set(chain | {id(self)})
        try:
            async with self._delegation_lock:
                subtask = self._compose_task(tool_input)
                # The subtask can carry arbitrary user or retrieved content,
                # which belongs on the audited event channel (ToolCallPreEvent
                # carries the full input), not unbounded in application logs.
                # log_safe both bounds the length and strips the newlines a
                # bare %.200s truncation would leave in, so the subtask cannot
                # forge a spoofed log record.
                logger.info(
                    "Delegating to worker tool '%s': %s",
                    self.name,
                    log_safe(subtask, max_chars=200),
                )
                answer = await self.worker.arun(subtask)
                if not isinstance(answer, str):
                    raise ToolInvocationError(
                        f"Worker '{self.name}' returned "
                        f"{type(answer).__name__} from arun; the BaseAgent "
                        f"contract requires a str final answer.",
                        tool_name=self.name,
                        raw_output=repr(answer)[:200],
                    )
                if not answer.strip():
                    raise ToolInvocationError(
                        f"Worker '{self.name}' returned an empty final answer; "
                        f"a delegation must yield a non-empty result for the "
                        f"manager to observe.",
                        tool_name=self.name,
                        raw_output=repr(answer)[:200],
                    )
                return TextResult(result=answer)
        finally:
            _DELEGATION_CHAIN.reset(token)
