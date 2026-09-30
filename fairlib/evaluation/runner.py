"""Run the task set as one grid cell and record every call's evidence as JSONL.

A cell is one route (a chat model), one planner and one condition over a set
of tasks. The runner is typed against fairlib's contracts only: it takes an
AbstractChatModel, a planner name, and an EvaluationComposition that builds
each task's agent over a fresh fixture directory; every concrete class lives
in the composition. Every count in a task row is read from a typed event on
the agent's bus (AgentEventBus.subscribe), never inferred from memory; the
verdict is the task's deterministic checker over the answer and the fixture
root. ModelRequestEvent opens a call record and carries the role sequence
and, when the adapter captures it, the rendered prompt; ModelInvocationEvent
joins it by request_digest with the usage and outcome; the AgentStepEvent
that starts a step opens the next call's events, and the planner and tool
events after a reply belong to the call that produced it.

Output per cell, under the cell directory:
    calls.jsonl  one line per model call, with the events that followed it
    tasks.jsonl  one line per task: the verdict and its counts
    cell.json    the cell's identity and totals
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    cast,
)

from pydantic import BaseModel

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    ToolInputValidationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AgentStepEvent,
    DegradedResponseEvent,
    FairlibEvent,
    LeadingJsonRecoveredEvent,
    LoopGuardTrippedEvent,
    MarkdownFenceStrippedEvent,
    ModelInvocationEvent,
    ModelRequestEvent,
    PlannerKvFallbackEvent,
    PlannerParseErrorEvent,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallRetryEvent,
    ToolInputRepairedEvent,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.limits import exception_text, exception_type_name
from fairlib.core.log import get_logger
from fairlib.core.message import Usage
from fairlib.evaluation.conditions import Condition, applied
from fairlib.evaluation.tasks import TaskSpec, copy_fixtures

__all__ = [
    "MAX_RERUN_WAIT_SECONDS",
    "OPERATIONAL_FAILURE_KINDS",
    "CellResult",
    "EvaluationComposition",
    "TaskResult",
    "cell_directory",
    "run_cell",
]

logger = get_logger(__name__)

MAX_RERUN_WAIT_SECONDS = 300.0
"""The longest a gap task waits for a provider's retry_after before its re-run."""

OPERATIONAL_FAILURE_KINDS: FrozenSet[DegradedResponse.Kind] = frozenset(
    {
        DegradedResponse.Kind.RATE_LIMIT,
        DegradedResponse.Kind.TIMEOUT,
        DegradedResponse.Kind.CONNECTION,
        DegradedResponse.Kind.SERVER_ERROR,
        DegradedResponse.Kind.QUOTA,
        DegradedResponse.Kind.AUTH,
        DegradedResponse.Kind.CIRCUIT_OPEN,
    }
)
"""The degraded kinds that make a task a gap: the provider or the account failed.

Every other kind (a request the provider refused as malformed, a prompt over
the context window, an unusable reply, local capacity, an unclassified
failure) is a miss, because the request the agent built or the reply it got
is at fault, and that is what the grid measures.
"""

_OPERATIONAL_KIND_VALUES = frozenset(kind.value for kind in OPERATIONAL_FAILURE_KINDS)

_PLAIN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

RECORDED_EVENTS: Tuple[type, ...] = (
    ModelRequestEvent,
    ModelInvocationEvent,
    AgentStepEvent,
    PlannerParseErrorEvent,
    ToolCallPostEvent,
    ToolCallRetryEvent,
    ToolBatchScheduledEvent,
    ToolInputRepairedEvent,
    PlannerKvFallbackEvent,
    LeadingJsonRecoveredEvent,
    MarkdownFenceStrippedEvent,
    DegradedResponseEvent,
    LoopGuardTrippedEvent,
)
"""The event types a cell records; every metric reads one of these."""


class EvaluationComposition(Protocol):
    """What builds each task's agent; implemented by fairlib.evaluation.composition."""

    def build_agent(
        self,
        *,
        llm: AbstractChatModel,
        planner_name: str,
        task: TaskSpec,
        root: Path,
        bus: AgentEventBus,
    ) -> BaseAgent:
        """An agent for task over llm with the named planner, its tools rooted at root.

        The agent publishes its events, and binds llm, on bus.
        """
        ...


@dataclass(frozen=True)
class TaskResult:
    """One task's verdict and counts in one cell."""

    task_id: str
    success: bool
    answer: Optional[str]
    error_type: Optional[str]
    error_text: Optional[str]
    steps: int
    model_calls: int
    parse_failures: int
    first_attempt_parse_failures: int
    parse_retries: int
    truncated_turns: int
    repaired_inputs: int
    refused_inputs: int
    tool_errors: int
    tool_calls: int
    batch_sizes: Tuple[int, ...]
    degraded: int
    provider_failures: int
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float
    provider_failed: bool = False
    attempts: int = 1
    first_attempt_error_type: Optional[str] = None

    @property
    def gap(self) -> bool:
        """An operational provider failure makes the task a gap, not a miss.

        The failure is a DegradedResponseEvent whose kind is in
        OPERATIONAL_FAILURE_KINDS, or a DegradedResponse of such a kind that
        ended the run.
        """
        return self.provider_failures > 0 or self.provider_failed


@dataclass(frozen=True)
class CellResult:
    """One cell's identity, its task results, and where its evidence is."""

    route: str
    planner: str
    condition: str
    repetition: int
    directory: Path
    tasks: Tuple[TaskResult, ...] = field(default_factory=tuple)

    @property
    def successes(self) -> int:
        return sum(task.success for task in self.tasks)


def cell_directory(
    out_dir: Path, condition: str, route: str, planner: str, repetition: int
) -> Path:
    """The directory one cell writes: out_dir/condition/route/planner/rep<k>.

    Raises:
        ConfigurationError: When a name is not a plain path component
            (letters, digits, dot, dash, underscore; not starting with a dot),
            so a route alias from a routes document cannot write outside
            out_dir.
    """
    for label, name in (
        ("condition", condition),
        ("route", route),
        ("planner", planner),
    ):
        if not _PLAIN_NAME.match(name):
            raise ConfigurationError(
                f"The {label} name {name!r} is not a plain name (letters, digits, "
                "'.', '-', '_', not starting with '.'); it names an evidence directory."
            )
    return out_dir / condition / route / planner / f"rep{repetition}"


def _jsonable(value: object) -> object:
    """A JSON-ready copy of an event field; unknown objects render as their type name."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Usage):
        return value.to_dict()
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, BaseException):
        return {"type": exception_type_name(value), "text": exception_text(value)}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    return f"<{type(value).__name__}>"


def _event_record(event: FairlibEvent) -> Dict[str, object]:
    record: Dict[str, object] = {"event": type(event).__name__}
    fields = _jsonable(event)
    if isinstance(fields, dict):
        record.update(fields)
    return record


class _CallRecorder:
    """Groups the events of one task run into per-call records.

    A ModelRequestEvent opens a call; the ModelInvocationEvent with the same
    request_digest completes it; every other event lands on the open call.
    An AgentStepEvent, and any event before the first call, waits and opens
    the next call's event list. An adapter that publishes no request event
    still gets one record per invocation.
    """

    def __init__(self) -> None:
        self.events: List[FairlibEvent] = []
        self.calls: List[Dict[str, Any]] = []
        self._open: Optional[Dict[str, Any]] = None
        self._pending: List[Dict[str, object]] = []

    def _new_call(self, digest: Optional[str]) -> Dict[str, Any]:
        call: Dict[str, Any] = {
            "call_index": len(self.calls),
            "request_digest": digest,
            "roles": None,
            "rendered": None,
            "invocation": None,
            "events": self._pending,
        }
        self._pending = []
        self.calls.append(call)
        self._open = call
        return call

    def __call__(self, event: FairlibEvent) -> None:
        self.events.append(event)
        if isinstance(event, ModelRequestEvent):
            call = self._new_call(event.request_digest)
            call["roles"] = list(event.roles)
            call["rendered"] = event.rendered
            return
        if isinstance(event, ModelInvocationEvent):
            call = self._open
            if (
                call is None
                or call["invocation"] is not None
                or call["request_digest"] != event.request_digest
            ):
                call = self._new_call(event.request_digest)
            call["invocation"] = _event_record(event)
            return
        record = _event_record(event)
        # A step's AgentStepEvent precedes that step's model call, so it
        # waits and opens the next call's events.
        if self._open is None or isinstance(event, AgentStepEvent):
            self._pending.append(record)
        else:
            self._open["events"].append(record)

    def finish(self) -> List[Dict[str, Any]]:
        """The call records; events after no call at all form one record of their own."""
        if self._pending:
            self._new_call(None)
        return self.calls


def _count(events: Sequence[FairlibEvent], kind: type) -> int:
    return sum(1 for event in events if isinstance(event, kind))


def _task_result(
    task: TaskSpec,
    recorder: _CallRecorder,
    answer: Optional[str],
    error: Optional[BaseException],
    success: bool,
    wall_seconds: float,
) -> TaskResult:
    events = recorder.events
    parse_errors = [e for e in events if isinstance(e, PlannerParseErrorEvent)]
    posts = [e for e in events if isinstance(e, ToolCallPostEvent)]
    refused = sum(
        1
        for e in posts
        if not e.succeeded and isinstance(e.error, ToolInputValidationError)
    )
    failed = sum(1 for e in posts if not e.succeeded)
    invocations = [e for e in events if isinstance(e, ModelInvocationEvent)]
    steps = [e.step for e in events if isinstance(e, AgentStepEvent)]
    return TaskResult(
        task_id=task.task_id,
        success=success,
        answer=answer,
        error_type=None if error is None else exception_type_name(error),
        error_text=None if error is None else exception_text(error),
        steps=(max(steps) + 1) if steps else 0,
        model_calls=len(invocations),
        parse_failures=len(parse_errors),
        first_attempt_parse_failures=sum(1 for e in parse_errors if e.attempt == 1),
        parse_retries=sum(1 for e in parse_errors if e.will_retry),
        truncated_turns=sum(1 for e in parse_errors if e.truncated),
        repaired_inputs=_count(events, ToolInputRepairedEvent),
        refused_inputs=refused,
        tool_errors=failed - refused,
        tool_calls=len(posts),
        batch_sizes=tuple(
            e.batch_size for e in events if isinstance(e, ToolBatchScheduledEvent)
        ),
        degraded=_count(events, DegradedResponseEvent),
        provider_failures=sum(
            1
            for e in events
            if isinstance(e, DegradedResponseEvent)
            and e.kind in _OPERATIONAL_KIND_VALUES
        ),
        prompt_tokens=sum(
            (e.usage.prompt_tokens or 0) for e in invocations if e.usage is not None
        ),
        completion_tokens=sum(
            (e.usage.completion_tokens or 0) for e in invocations if e.usage is not None
        ),
        wall_seconds=wall_seconds,
        provider_failed=isinstance(error, DegradedResponse)
        and error.kind in OPERATIONAL_FAILURE_KINDS,
    )


async def _run_task(
    composition: EvaluationComposition,
    llm: AbstractChatModel,
    planner_name: str,
    task: TaskSpec,
    task_timeout_seconds: float,
) -> Tuple[TaskResult, List[Dict[str, Any]]]:
    """Run one task on a fresh fixture copy and return its result and call records.

    A failure of the run, or of the checker, is a recorded result (its type
    and text on the row, and a warning); a failure to build the agent is the
    harness's own and propagates.
    """
    recorder = _CallRecorder()
    bus = AgentEventBus()
    for kind in RECORDED_EVENTS:
        bus.subscribe(kind, recorder)
    with tempfile.TemporaryDirectory(prefix="fairlib-eval-") as tmp:
        root = copy_fixtures(Path(tmp).resolve() / "workspace")
        agent = composition.build_agent(
            llm=llm, planner_name=planner_name, task=task, root=root, bus=bus
        )
        answer: Optional[str] = None
        error: Optional[BaseException] = None
        started = time.monotonic()
        try:
            run = agent.arun(task.prompt)
            if task_timeout_seconds > 0:
                answer = await asyncio.wait_for(run, timeout=task_timeout_seconds)
            else:
                answer = await run
        except Exception as exc:  # noqa: BLE001 - a failed task is a recorded result
            error = exc
            logger.warning(
                "task %s ended with %s: %s",
                task.task_id,
                exception_type_name(exc),
                exception_text(exc),
            )
        wall = time.monotonic() - started
        success = False
        if answer is not None:
            try:
                success = bool(task.check(answer, root))
            except Exception as exc:  # noqa: BLE001 - a checker failure is a miss
                error = exc
                logger.warning(
                    "task %s checker raised %s: %s",
                    task.task_id,
                    exception_type_name(exc),
                    exception_text(exc),
                )
    calls = recorder.finish()
    return _task_result(task, recorder, answer, error, success, wall), calls


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


async def run_cell(
    composition: EvaluationComposition,
    llm: AbstractChatModel,
    *,
    route: str,
    planner_name: str,
    condition: Condition,
    tasks: Sequence[TaskSpec],
    out_dir: Path,
    repetition: int = 1,
    task_delay_seconds: float = 0.0,
    task_timeout_seconds: float = 0.0,
) -> CellResult:
    """Run tasks as one cell under condition and write its evidence under out_dir.

    A task that fails and whose run met an operational provider failure
    (OPERATIONAL_FAILURE_KINDS) is a gap: it is
    re-run once after the longer of the provider's retry_after (at most
    MAX_RERUN_WAIT_SECONDS) and task_delay_seconds, and its verdict is the
    second run's; both attempts' calls are written, each tagged with its
    attempt, and the row records the attempts and the first attempt's error.
    task_delay_seconds also paces consecutive tasks, for a route whose quota
    counts requests. task_timeout_seconds bounds one run (0 = unbounded); a
    run past it is a miss whose error is the timeout.

    Raises:
        ConfigurationError: When a name is not a plain path component, the
            condition's overlay is refused, or the composition cannot build
            a task's agent.
    """
    directory = cell_directory(out_dir, condition.name, route, planner_name, repetition)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("calls.jsonl", "tasks.jsonl"):
        (directory / name).write_text("", encoding="utf-8")
    results: List[TaskResult] = []
    with applied(condition):
        for index, task in enumerate(tasks):
            if index and task_delay_seconds > 0:
                await asyncio.sleep(task_delay_seconds)
            identity = {
                "route": route,
                "planner": planner_name,
                "condition": condition.name,
                "repetition": repetition,
                "task_id": task.task_id,
            }
            result, calls = await _run_task(
                composition, llm, planner_name, task, task_timeout_seconds
            )
            _write_jsonl(
                directory / "calls.jsonl",
                [{**identity, "attempt": 1, **call} for call in calls],
            )
            if result.gap and not result.success:
                first_error = result.error_type
                delay = max(
                    task_delay_seconds,
                    min(_retry_after(calls), MAX_RERUN_WAIT_SECONDS),
                )
                logger.warning(
                    "task %s on %s/%s met a provider failure; re-running once "
                    "after %.1fs",
                    task.task_id,
                    route,
                    planner_name,
                    delay,
                )
                if delay > 0:
                    await asyncio.sleep(delay)
                result, calls = await _run_task(
                    composition, llm, planner_name, task, task_timeout_seconds
                )
                result = dataclasses.replace(
                    result, attempts=2, first_attempt_error_type=first_error
                )
                _write_jsonl(
                    directory / "calls.jsonl",
                    [{**identity, "attempt": 2, **call} for call in calls],
                )
            row = cast(Dict[str, object], _jsonable(result))
            _write_jsonl(
                directory / "tasks.jsonl", [{**identity, **row, "gap": result.gap}]
            )
            logger.info(
                "%s %s/%s/%s: %s in %d step(s), %d call(s), %d parse failure(s)",
                task.task_id,
                condition.name,
                route,
                planner_name,
                "ok" if result.success else "MISS",
                result.steps,
                result.model_calls,
                result.parse_failures,
            )
            results.append(result)
    cell = CellResult(
        route, planner_name, condition.name, repetition, directory, tuple(results)
    )
    (directory / "cell.json").write_text(
        json.dumps(
            {
                "route": route,
                "planner": planner_name,
                "condition": condition.name,
                "repetition": repetition,
                "tasks": len(results),
                "successes": cell.successes,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return cell


def _retry_after(calls: Sequence[Mapping[str, Any]]) -> float:
    """The longest retry_after a provider suggested during a task, or 0."""
    longest = 0.0
    for call in calls:
        for event in call.get("events", ()):
            if event.get("event") == "DegradedResponseEvent":
                value = event.get("retry_after")
                if isinstance(value, (int, float)) and value > longest:
                    longest = float(value)
    return longest
