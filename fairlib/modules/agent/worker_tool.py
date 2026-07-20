# fairlib.modules.agent/worker_tool.py
"""
Workers as tools: the adapter that makes a worker agent a typed tool.

WorkerAgentTool wraps any BaseAgent as an AbstractTool, so delegating a
subtask to a worker is an ordinary typed tool call. Register worker tools
with a manager built by fairlib.modules.agent.worker_manager.
build_worker_manager and a turn delegating to several independent workers
is an ordinary ToolCallBatch, with the batch loop's scheduling,
observations, events, and guards applying to delegation unchanged.

HierarchicalAgentRunner remains the sequential single-delegation runner;
this adapter is the composition path for concurrent fan-out. Decisions
(schema shape, side-effect classification, delegation memory format,
recursion) are recorded in ADR-0006.
"""

import logging
from typing import Type

from pydantic import BaseModel, Field

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)

logger = logging.getLogger(__name__)


class WorkerSubtaskInput(BaseModel):
    """The default input schema for a worker delegation.

    One required field: the subtask the manager delegates. A single-field
    schema means the executor's input normalization accepts the planner's
    bare tool_input string and wraps it into this model, so a text planner
    can delegate without emitting structured input. Authors who need extra
    context fields subclass this model, keep the subtask field, and pass
    the subclass as input_schema; a subclass whose extra fields must reach
    the worker also overrides WorkerAgentTool.acall to compose them into
    the task text.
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
    concurrently.

    acall deliberately does not catch worker failures: the executor
    boundary converts any raise, typed or not, into a failed
    ToolCallResult, so a failing worker becomes a failure observation for
    the manager and never aborts sibling delegations.
    """

    output_schema = TextResult

    def __init__(
        self,
        worker: BaseAgent,
        *,
        name: str,
        description: str,
        side_effect: SideEffect = SideEffect.EXTERNAL,
        input_schema: Type[BaseModel] = WorkerSubtaskInput,
    ):
        """Wrap a worker agent as a tool.

        Args:
            worker: The agent to delegate to. Any BaseAgent works; a
                stateless SimpleAgent is the usual worker, and a manager
                built by build_worker_manager works too (recursion is
                composition, see ADR-0006).
            name: The tool name the manager's planner dispatches on. Must
                be unique within the manager's registry.
            description: What this worker is for, presented to the manager
                model in the rendered tool catalog.
            side_effect: The delegation's dispatch classification. Defaults
                to the conservative EXTERNAL (sequential barrier); declare
                READ_ONLY to allow concurrent fan-out.
            input_schema: The Pydantic input model. Defaults to
                WorkerSubtaskInput; a replacement must keep a subtask
                field, which is what the default acall forwards to the
                worker.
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
        if "subtask" not in input_schema.model_fields:
            raise ConfigurationError(
                f"WorkerAgentTool input_schema {input_schema.__name__} must "
                f"define a 'subtask' field; it is what acall forwards to "
                f"the worker."
            )
        self.worker = worker
        self.name = name
        self.description = description
        self.side_effect = side_effect
        self.input_schema = input_schema

    async def acall(self, tool_input: BaseModel) -> ToolOutput:
        """Run the wrapped worker on the delegated subtask.

        The executor hands in a validated instance of input_schema; the
        worker's final answer string becomes the manager's observation.
        """
        subtask = tool_input.subtask
        logger.info("Delegating to worker tool '%s': %s", self.name, subtask)
        answer = await self.worker.arun(subtask)
        return TextResult(result=answer)
