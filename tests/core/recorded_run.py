# <NOT_REVIEWED>
# tests/core/recorded_run.py
"""The scripted run the trace replay and capture tests record.

An agent over one echo tool and a window of four messages runs twice on the
replies in SCRIPT. Run 1 calls the tool twice and answers, so the window trims
its view at the start of its last step. Run 2 calls the tool,
writes a reply the planner cannot read, answers with a draft the validator
rejects, and rewrites twice more on the validator's feedback before a rewrite
it approves. Each rejection's feedback names the answer it rejects, so each
rewrite request is built from its own draft and feedback. A build given
NumberedContext adds a context provider whose answer differs on every request.
The policy and the Yes to every waiting request serve the tests of a paused run.
"""

import json
from typing import Any, Callable, List, Optional, Sequence

from fairlib.core.authorization import Allow, AuthorizationRequest, Decision
from fairlib.core.events import Verdict
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.context_provider import ContextProvider
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Message
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import TranscriptView
from fairlib.core.session_records import InputResponse, NeedsInput, ResumeInput
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, StringInput, TextResult, ToolCallContext
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.compactors import WindowCompactor
from fairlib.modules.planning.react_planner import ReActPlanner

ROLE = "You answer questions with the echo tool."
ECHO = "Echoes its input back."

# The rejected draft and the two rejected rewrites, then the approved one.
MAX_RETRIES = 3


def plan(tool_name: str, tool_input: object) -> str:
    """A reply the planner reads as one call of tool_name."""
    return json.dumps(
        {"thought": "t", "action": {"tool_name": tool_name, "tool_input": tool_input}}
    )


def final(text: str) -> str:
    """A reply the planner reads as the final answer text."""
    return plan("final_answer", {"text": text})


SCRIPT = (
    plan("echo", {"input": "one"}),
    plan("echo", {"input": "uno"}),
    final("first"),
    plan("echo", {"input": "two"}),
    "this is not a plan",
    final("draft"),
    "rewrite one",
    "rewrite two",
    "rewritten",
)


async def validator(answer: str) -> Verdict:
    """Approve the last rewrite and reject any other answer, naming it."""
    if answer == "rewritten":
        return Verdict.approve()
    return Verdict.reject(f"'{answer}' does not name the word the tool echoed.")


class NumberedContext(ContextProvider):
    """Answers one note numbered by how many requests it has answered."""

    def __init__(self) -> None:
        self.answered = 0

    @property
    def id(self) -> str:
        return "numbered"

    async def provide(
        self, view: TranscriptView, request: Optional[Message]
    ) -> Sequence[Message]:
        self.answered += 1
        return (Message.user(f"Note {self.answered}: the echo tool is loud."),)


def build(
    llm: Any,
    *,
    echo_description: str = ECHO,
    role: str = ROLE,
    context_providers: Sequence[ContextProvider] = (),
    security_manager: Optional[SecurityManager] = None,
    max_actions_per_turn: int = 1,
) -> SimpleAgent:
    """The build the run used: an agent over one echo tool and a small window."""

    class _Echo(AbstractTool):
        name = "echo"
        description = echo_description
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> TextResult:
            return TextResult(result=tool_input.input)

    registry = ToolRegistry()
    registry.register_tool(_Echo())
    planner = ReActPlanner(
        llm=llm,
        tool_registry=registry,
        stream=False,
        constrained_decoding=False,
        max_actions_per_turn=max_actions_per_turn,
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry, security_manager),
        compactor=WindowCompactor(4),
        role_description=role,
        stream=False,
        context_providers=context_providers,
    )


class _Policy(Authorizer):
    """Records each request in a shared log under its name and answers with a function of it."""

    def __init__(
        self,
        name: str,
        log: List[str],
        answer: Callable[[AuthorizationRequest], Decision] = lambda request: Allow(),
    ) -> None:
        self.name = name
        self._log = log
        self._answer = answer
        self.requests: List[AuthorizationRequest] = []

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        self.requests.append(request)
        self._log.append(f"{self.name}:{request.tool_name}")
        return self._answer(request)


def _yes_to(waiting: NeedsInput, **arguments: Any) -> ResumeInput:
    return ResumeInput(
        tuple(
            InputResponse(r.request_id, True, dict(arguments) or None)
            for r in waiting.requests
        )
    )
