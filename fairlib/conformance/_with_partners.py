# <NOT_REVIEWED>
# fairlib/conformance/_with_partners.py
"""The last row of every suite: its subject inside a real SimpleAgent run with minimal partners.

A row passes the subject to the seam the agent or its owners already take,
and every other part of the run is a minimal partner or the suite's own: a
scripted model, MinimalPlanner and the Echo tool unless the row says
otherwise. This is the one suite module that imports fairlib.modules, and it
does so inside the functions that need it, so importing fairlib.conformance
loads no agent.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Awaitable,
    Callable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

from pydantic_core import to_jsonable_python

from fairlib.conformance._runner import (
    ECHO,
    RUNS_WITH_PARTNERS,
    Check,
    ConformanceCase,
    Echo,
    EchoInput,
    Wrong,
    answered,
    body_check,
    bound,
    failure_text,
    quoted,
    touch,
)
from fairlib.conformance.partners import (
    MinimalJobStore,
    MinimalPlanner,
    MinimalSessionStore,
    ScriptedAdapter,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import FairlibError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import FairlibEvent, StreamSource, ToolCallPostEvent
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.communicator import AbstractCommunicator
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.interfaces.orchestration import AbstractJobStore
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.interfaces.tool_source import ToolSource
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.message import FinalAnswer, Message, ToolCallBatch
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import InputResponse, NeedsInput
from fairlib.core.streaming import consume_model_stream
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    CheckContext,
    CheckResult,
    Document,
    JobRecord,
    JobStatus,
    ModelNeeds,
    SideEffect,
    TaskSpec,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.core.work_queue import WorkQueue

GOAL = "Do the suite's task."
ANSWER = "Done."
# The text of the Echo call a run makes unless its row says otherwise.
TEXT = "The suite's text."
# How many pauses in a row a run or a job answered in full may take before it ends.
MOST_PAUSES = 5
_WORKER = "conformance_worker"


def calls(tool: str, tool_input: object) -> str:
    """The MinimalPlanner reply that calls tool once with tool_input, in JSON as a model writes it."""
    call = {"tool": tool, "input": tool_input}
    return f"CALL\n{json.dumps(call, default=to_jsonable_python)}"


ANSWERS = f"ANSWER\n{ANSWER}"
ECHO_CALL = calls(ECHO, {"text": TEXT})


def partners_row(duty: str, body: Callable[[Any, Any], Any]) -> Check:
    """The row named runs_with_partners, whose body returns what the run showed."""
    return body_check(RUNS_WITH_PARTNERS, duty, body)


@dataclass(frozen=True)
class Ran:
    """What one run gave: the answer, the NeedsInput, or the FairlibError it raised, and every event its bus carried."""

    outcome: object
    events: Tuple[FairlibEvent, ...]

    def of(self, kind: type) -> List[Any]:
        """The events of exactly kind, in the order the bus carried them."""
        return [event for event in self.events if exact_isinstance(event, kind)]


class ReplyIsTheAnswer(AbstractPlanner):
    """Takes each reply's whole text as the final answer; streams it through stream_filter when one is given."""

    model_needs = ModelNeeds()

    def __init__(
        self, llm: ChatModel, stream_filter: Optional[AbstractStreamFilter] = None
    ) -> None:
        self._llm = llm
        self._filter = stream_filter
        self._events: Optional[AgentEventBus] = None

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        self._events = events

    async def aplan(
        self,
        messages: Sequence[Message],
        request: Optional[Message],
        *,
        step: int,
        generation_options: Mapping[str, Any],
    ) -> Union[ToolCallBatch, FinalAnswer]:
        if self._filter is None:
            return FinalAnswer((await self._llm.ainvoke(list(messages))).text)
        streamed = await consume_model_stream(
            self._llm,
            list(messages),
            events=self._events,
            source=StreamSource.PLANNER,
            step=step,
            stream_filter=self._filter,
        )
        return FinalAnswer(streamed.text)

    def render_step(self, step: Union[ToolCallBatch, FinalAnswer]) -> Message:
        return Message.assistant(step.text if isinstance(step, FinalAnswer) else "")

    def render_observation(
        self, tool_name: str, observation: str, call_id: str
    ) -> Message:
        return Message.user(observation)


async def runs_with_partners(
    case: ConformanceCase,
    *,
    replies: Sequence[Union[str, Message]] = (ECHO_CALL, ANSWERS),
    llm: Optional[ChatModel] = None,
    planner: Callable[[ChatModel, ToolRegistry], object] = MinimalPlanner,
    tools: Sequence[AbstractTool] = (),
    sources: Sequence[ToolSource] = (),
    manager: Optional[SecurityManager] = None,
    agent: Optional[Mapping[str, Any]] = None,
    arun: Optional[Mapping[str, Any]] = None,
    goal: object = GOAL,
) -> Ran:
    """One run of a SimpleAgent on goal, under the case's bound.

    The model is llm, or one scripted with replies; planner is called with it
    and a registry holding tools, or the Echo tool when none is given, and
    sources. The executor holds manager, and agent and arun are the keywords
    of SimpleAgent and of its arun.
    """
    from fairlib.modules.agent.simple_agent import SimpleAgent

    model = llm or ChatModel(ScriptedAdapter(list(replies)))

    def registry() -> ToolRegistry:
        held = ToolRegistry()
        for tool in tools or (Echo(),):
            held.register_tool(tool)
        for source in sources:
            held.add_source(source)
        return held

    tool_registry = await touch(case, registry)
    made = await answered(case, lambda: planner(model, tool_registry))
    built = await touch(
        case,
        lambda: SimpleAgent(
            model,
            made,  # type: ignore[arg-type]
            tool_executor=ToolExecutor(tool_registry, manager),
            **(agent or {}),
        ),
    )
    return await _ran_on(case, built, goal, arun)


async def _ran_on(
    case: ConformanceCase,
    built: AbstractAgent,
    goal: object = GOAL,
    arun: Optional[Mapping[str, Any]] = None,
) -> Ran:
    """One run of built on goal under the case's bound, with every event its bus carried."""
    events: List[FairlibEvent] = []
    cast(AgentEventBus, built.events).subscribe_all(events.append)
    try:
        outcome: object = await bound(case, built.arun(goal, **(arun or {})))
    except FairlibError as exc:
        outcome = exc
    return Ran(outcome, tuple(events))


_CALLS = "conformance_calls"


class Calls(AbstractTool):
    """A suite's own tool whose call gives back what body answers on its text."""

    name = _CALLS
    description = "Run the suite's subject on the text."
    input_schema = EchoInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, body: Callable[[str], Awaitable[str]]) -> None:
        self._body = body

    async def acall(
        self, tool_input: EchoInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=await self._body(tool_input.text))


async def called(case: ConformanceCase, body: Callable[[str], Awaitable[str]]) -> Ran:
    """A run whose one call is of a Calls tool over body, on TEXT."""
    replies = (calls(_CALLS, {"text": TEXT}), ANSWERS)
    return await runs_with_partners(case, replies=replies, tools=(Calls(body),))


async def gives_back(
    case: ConformanceCase, body: Callable[[str], Awaitable[str]], wanted: str = TEXT
) -> str:
    """How a run whose one call is of a Calls tool over body answered, its call giving back wanted."""
    ran = await called(case, body)
    seen = [post.observation for post in ran.of(ToolCallPostEvent)]
    observed = await missed(case, ran)
    if not any(wanted in observation for observation in seen):
        given = quoted(" ".join(seen))
        raise Wrong(f"the run's call gave back {given}, not {quoted(wanted)}")
    return f"{observed}, its call giving back {quoted(wanted)}"


async def kept_and_found(case: ConformanceCase, store: AbstractVectorStore) -> str:
    """A run whose one call adds its text to store and searches it back first."""

    async def found(text: str) -> str:
        await answered(case, lambda: store.aadd_documents([Document(text)]))
        hits = await answered(case, lambda: store.asimilarity_search(text, k=1))
        texts = (hit.page_content for hit in cast(List[Document], hits))
        return await touch(case, lambda: " ".join(texts))

    return await gives_back(case, found)


async def in_a_cell(
    case: ConformanceCase,
    builder: Callable[[TaskSpec, Path], Awaitable[Any]],
    check: Callable[[CheckContext], Awaitable[CheckResult]],
    prompt: str = GOAL,
    passes: Callable[[], bool] = lambda: True,
) -> str:
    """How a cell of one task of prompt, built by builder, ran and settled as passes says.

    check judges the task, and passes answers, once the cell is done, whether
    its verdict should be a success.
    """
    from fairlib.evaluation.runner import arun_cell

    task = TaskSpec(task_id="conformance", prompt=prompt, check=check)
    with tempfile.TemporaryDirectory() as out:
        cell = await bound(
            case, arun_cell(builder, [task], out_dir=Path(out), label="conformance")
        )
    (row,) = cell.tasks
    if row.error_text is not None:
        raise Wrong(f"the cell's run failed: {row.error_text}")
    if row.success is not passes():
        raise Wrong(
            f"the cell's success is {row.success}, not what its checker answered"
        )
    return f"the cell ran and its success is {row.success}, as its checker answered"


def answering(answer: str = ANSWER) -> AbstractAgent:
    """A SimpleAgent of minimal partners whose one reply is the final answer answer."""
    from fairlib.modules.agent.simple_agent import SimpleAgent

    model = ChatModel(ScriptedAdapter([f"ANSWER\n{answer}"]))
    return SimpleAgent(model, MinimalPlanner(model, ToolRegistry()))


async def gave(case: ConformanceCase, ran: Ran) -> str:
    """What the run gave, in words, with the first failed call it settled."""
    outcome = ran.outcome
    if exact_isinstance(outcome, BaseException):
        words = f"raised {await failure_text(case, outcome)}"
    elif exact_isinstance(outcome, str):
        words = f"answered {quoted(outcome)}"
    else:
        words = f"gave a {type_name(outcome)}"
    failures = [
        post.observation for post in ran.of(ToolCallPostEvent) if not post.succeeded
    ]
    return words + (f", a call failing with {quoted(failures[0])}" if failures else "")


async def missed(
    case: ConformanceCase, ran: Ran, settled: str = "ran", answer: str = ANSWER
) -> str:
    """How the run settled, in words; Wrong unless it settled as stated.

    ran answers answer with every call succeeded, denied answers it with every
    call failed, paused returns NeedsInput, and ended raises a FairlibError.
    """
    outcome = ran.outcome
    if settled == "paused":
        held = exact_isinstance(outcome, NeedsInput)
    elif settled == "ended":
        held = exact_isinstance(outcome, FairlibError)
    else:
        held = outcome == answer and all(
            post.succeeded is (settled == "ran") for post in ran.of(ToolCallPostEvent)
        )
    words = await gave(case, ran)
    if not held:
        raise Wrong(f"a run that {settled} as the partners say {words}")
    return f"the run {words}"


# How a run settles a call under each effect of the one answer it was given.
_SETTLED = {
    "allow": "ran",
    "rewrite": "ran",
    "deny": "denied",
    "ask": "paused",
    "wait": "paused",
}


async def settled_as_answered(
    case: ConformanceCase,
    ran: Ran,
    heard: Sequence[Any],
    effect: Callable[[Any], Awaitable[Tuple[str, Any]]],
    who: str,
) -> str:
    """How the run's one call, answered once by who, settled as effect reads that answer."""
    if len(heard) != 1:
        await missed(case, ran)
        raise Wrong(f"the run asked the {who} {len(heard)} times about one call")
    kind, _ = await effect(heard[0])
    settled = await missed(case, ran, _SETTLED.get(kind, "ended"))
    return f"the {who} answered {kind} once and {settled}"


async def delegated(
    case: ConformanceCase,
    worker: AbstractAgent,
    subtask: Any,
    communicator: Optional[AbstractCommunicator] = None,
) -> ToolCallPostEvent:
    """The settled call of a run of a build_worker_manager manager that delegates subtask to worker once.

    The manager runs on MinimalPlanner and, when one is given, posts each
    worker summary on communicator.
    """
    from fairlib.modules.agent.worker_manager import build_worker_manager
    from fairlib.modules.agent.worker_tool import WorkerAgentTool

    model = ChatModel(ScriptedAdapter([calls(_WORKER, {"subtask": subtask}), ANSWERS]))
    built = await touch(
        case,
        lambda: build_worker_manager(
            model,
            [WorkerAgentTool(worker, name=_WORKER, description="Does a subtask.")],
            planner=MinimalPlanner(model, ToolRegistry()),
            communicator=communicator,
        ),
    )
    ran = await _ran_on(case, built)
    if exact_isinstance(ran.outcome, BaseException):
        raise Wrong(f"the manager's run {await gave(case, ran)}")
    posts = [post for post in ran.of(ToolCallPostEvent) if post.tool_name == _WORKER]
    if not posts:
        raise Wrong("the manager's run settled no delegation")
    return posts[0]


async def as_a_job(
    case: ConformanceCase,
    agent: Optional[AbstractAgent] = None,
    *,
    goal: str = GOAL,
    store: Optional[AbstractJobStore] = None,
) -> Optional[JobRecord]:
    """The record of a job of goal that JobRunner runs agent on to its end.

    The queue is over store, a MinimalJobStore when None, the sessions are a
    MinimalSessionStore, and each pause is answered allowed and resumed. With
    agent None the job runs a SimpleAgent that answers ANSWER.
    """
    from fairlib.modules.orchestration.job_runner import JobRunner

    agent = agent or answering()
    queue = WorkQueue(store or MinimalJobStore())
    runner = JobRunner(queue, worker_id="conformance", sessions=MinimalSessionStore())
    await bound(case, queue.enqueue({"goal": goal}))
    record = None
    for _ in range(MOST_PAUSES):
        record = await bound(case, runner.run_one(agent))
        if record is None or record.status is not JobStatus.WAITING:
            break
        answers = [InputResponse(r.request_id, allowed=True) for r in record.requests]
        await bound(case, queue.resume(record.job_id, answers))
    return record
