# <NOT_REVIEWED>
"""The agent contract: what an agent runs, and what it declares.

An implementation defines arun and sets the attribute of each collaborator it
has.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Optional, Union

if TYPE_CHECKING:
    from fairlib.core.chat_model import ChatModel
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.message import Message
    from fairlib.core.session_log import SessionLog
    from fairlib.core.session_records import NeedsInput, ResumeInput
    from fairlib.core.tool_executor import ToolExecutor


class AbstractAgent(abc.ABC):
    """An agent: given one user turn, it returns the final answer.

    arun is the one abstract member. The attributes declare what this agent has, and
    each default says it has none. An implementation sets the ones it has as plain
    attributes, on the class or in its constructor. A declared attribute holding a value
    of another type is refused with ConfigurationError where fairlib reads it.

    A loop that dispatches tools through a ToolExecutor opens one run around its
    dispatches, resumed runs included, before the first model call (async with
    self.tool_executor.run():), and calls self.tool_executor.refresh_tools(step) before
    each step's planner call. It reads the first result's security_refusal
    (ToolCallResult) and raises it before it renders any observation of that batch,
    dispatching no retry after it, so a refused call never reaches the model. An agent
    that declares a bus publishes one AgentStepEvent per step.
    """

    events: Optional[AgentEventBus] = None
    """The bus the run publishes on, the same object on every read.

    None declares no events: tracing and evaluation refuse such an agent with
    ConfigurationError before it runs. A declared bus carries one AgentStepEvent
    per step, or an evaluation reads the run as having taken none.
    """

    tool_executor: Optional[ToolExecutor] = None
    """The dispatcher every tool call of this agent goes through.

    None declares no tools dispatched through fairlib: a delegation grants the
    agent no tool and binds its bag only as the ambient manager.
    """

    llm: Optional[ChatModel] = None
    """The model this agent calls.

    Read to grant the agent its own model under a capability bag, and to carry
    the model's events to the agent's bus while a run is traced. None grants no
    model: a worker that calls one under a bag names it in its worker_bag.
    """

    role_description: Optional[str] = None
    """The agent's description of itself; None when it has none."""

    agent_id: Optional[str] = None
    """A stable id for provenance; None lets the delegating tool's name stand in."""

    session_log: Optional[SessionLog] = None
    """The log this agent's session is held in; None runs with no session.

    An implementation holds its session's log here, as a plain attribute that
    can be read and assigned. A session's id is the log's. A delegating tool
    assigns a fresh log for one delegation and the agent's own back after it,
    so an implementation reads session_log when it runs.
    """

    @abc.abstractmethod
    async def arun(
        self, user_input: Union[str, Message, ResumeInput], *, resume: bool = False
    ) -> Union[str, NeedsInput]:
        """Run one user turn and return its final answer, a non-empty str.

        One that pauses returns NeedsInput and takes ResumeInput on a later arun,
        storing that as it chooses; one that never pauses returns the str. One with a
        session_log appends the user turn before its first model call; resume=True
        continues the recorded turn and adds no user turn while the last one has no
        final answer, and otherwise reads user_input as a plain arun does. Non-user
        input is refused with InvalidAgentInputError. A failure crossing this
        boundary is a FairlibError, cancellation propagates, added keywords are its own.
        """
