# <NOT_REVIEWED>
"""Run the task set as one grid cell and record every call's evidence as JSONL.

A cell is one route (a chat model), one planner and one condition over a set
of tasks. The runner is typed against fairlib's contracts only: it takes an
AbstractChatModel, a planner name, and an EvaluationComposition that builds
each task's agent over a fresh workspace (a copy of the task's fixtures, or
empty when it has none); every concrete class lives in the composition.
Each task runs through BaseAgent.arun_with_trace, and the run trace is the
one record of what happened: calls.jsonl groups the trace's event records
by model call. A ModelRequestEvent record opens a
call and carries the role sequence and, when the adapter captures it, the
rendered prompt; the ModelInvocationEvent record with the same
request_digest completes it; the AgentStepEvent that starts a step opens
the next call's events, and the planner and tool events after a reply
belong to the call that produced it. Every count in a task row is read from
a typed event on the agent's bus (AgentEventBus.subscribe), never inferred
from memory; the verdict is the task's deterministic checker over the
answer and the workspace. A row also records how many calls carried a
schema (ModelRequestEvent.response_schema_digest), the calls a declaring
route declined to constrain (ConstrainedDecodingDeclinedEvent), the final
answers returned although cut off (TruncatedFinalAnswerEvent), and the tool
calls whose input copies the catalog's Example-call placeholder.

Output per cell, under the cell directory:
    calls.jsonl  one line per model call, with the events that followed it
    tasks.jsonl  one line per task: the verdict and its counts
    cell.json    the cell's identity and totals
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass, field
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
    Set,
    Tuple,
    cast,
)

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    FairlibError,
    ToolInputValidationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AgentStepEvent,
    ConstrainedDecodingDeclinedEvent,
    DegradedResponseEvent,
    FairlibEvent,
    ModelInvocationEvent,
    ModelRequestEvent,
    PlannerParseErrorEvent,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    TruncatedFinalAnswerEvent,
)
from fairlib.core.interfaces.evaluation import TaskSpec, _plain_name
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.trace import AbstractAgentRunTrace
from fairlib.core.json_utils import plain_data, read_json_strict
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.prompts.schema_render import example_placeholder
from fairlib.core.tool_input_schema import input_json_schema
from fairlib.evaluation.conditions import Condition, applied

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

COUNTED_EVENTS: Tuple[type, ...] = (
    AgentStepEvent,
    ModelInvocationEvent,
    ModelRequestEvent,
    PlannerParseErrorEvent,
    ToolCallPreEvent,
    ToolCallPostEvent,
    ToolBatchScheduledEvent,
    DegradedResponseEvent,
    ConstrainedDecodingDeclinedEvent,
    TruncatedFinalAnswerEvent,
)
"""The typed events a task row's counts are read from; the trace records the rest."""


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

        The agent publishes its events, and binds llm, on bus, and exposes
        bus as its events attribute, the bus arun_with_trace records.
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
    schema_calls: int = 0
    declined_calls: int = 0
    truncated_final_answers: int = 0
    placeholder_inputs: Optional[int] = 0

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
        ConfigurationError: When a name is not a plain name, so a route alias
            from a routes document cannot write outside out_dir.
    """
    return (
        out_dir
        / _plain_name(condition, "The condition name")
        / _plain_name(route, "The route name")
        / _plain_name(planner, "The planner name")
        / f"rep{repetition}"
    )


def _group_calls(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Group a run trace's event records into one record per model call.

    records are the trace's events in sequence order, as its to_dict writes
    them. A ModelRequestEvent record opens a call; the ModelInvocationEvent
    record with the same request_digest completes it; every other record
    lands on the open call. An AgentStepEvent record, and any record before
    the first call, waits and opens the next call's events. An adapter that
    publishes no request event still gets one record per invocation, and
    records after no call at all form one record of their own.
    """
    request_type = ModelRequestEvent.__name__
    invocation_type = ModelInvocationEvent.__name__
    step_type = AgentStepEvent.__name__
    calls: List[Dict[str, Any]] = []
    pending: List[Mapping[str, Any]] = []
    open_call: Optional[Dict[str, Any]] = None

    def new_call(digest: object) -> Dict[str, Any]:
        nonlocal pending, open_call
        call: Dict[str, Any] = {
            "call_index": len(calls),
            "request_digest": digest,
            "request": None,
            "invocation": None,
            "events": pending,
        }
        pending = []
        calls.append(call)
        open_call = call
        return call

    for record in records:
        kind = record.get("event_type")
        payload = record.get("payload")
        digest = payload.get("request_digest") if isinstance(payload, dict) else None
        if kind == request_type:
            new_call(digest)["request"] = record
        elif kind == invocation_type:
            call = open_call
            if (
                call is None
                or call["invocation"] is not None
                or call["request_digest"] != digest
            ):
                call = new_call(digest)
            call["invocation"] = record
        elif open_call is None or kind == step_type:
            # A step's AgentStepEvent precedes that step's model call, so it
            # waits and opens the next call's events.
            pending.append(record)
        else:
            open_call["events"].append(record)
    if pending:
        new_call(None)
    return calls


def _trace_records(trace: Optional[AbstractAgentRunTrace]) -> List[Mapping[str, Any]]:
    """The event records of trace in sequence order, or none without a trace."""
    if trace is None:
        return []
    checked = AbstractAgentRunTrace.checked_read_members(trace)
    return [
        {
            "sequence": record.sequence,
            "event_type": record.event_type,
            "timestamp": record.timestamp,
            "payload": plain_data(record.payload),
        }
        for record in checked.events
    ]


def _count(events: Sequence[FairlibEvent], kind: type) -> int:
    return sum(1 for event in events if isinstance(event, kind))


def _tool_fields(agent: BaseAgent) -> Optional[Dict[str, FrozenSet[str]]]:
    """Each tool's top-level input keys, read from the agent's executor registry.

    None when the placeholder copies cannot be judged: the agent has no
    AbstractToolExecutor, or a tool's input schema has no JSON Schema. The
    row then records placeholder_inputs as None (shown as "-"), never as a
    measured 0.
    """
    executor = getattr(agent, "tool_executor", None)
    if not isinstance(executor, AbstractToolExecutor):
        return None
    fields: Dict[str, FrozenSet[str]] = {}
    for name, tool in executor.tool_registry.get_all_tools().items():
        try:
            properties = input_json_schema(tool.input_schema).get("properties")
        except ConfigurationError:
            return None
        if isinstance(properties, dict):
            fields[name] = frozenset(key for key in properties if isinstance(key, str))
    return fields


def _copies_placeholder(tool_input: object, fields: FrozenSet[str]) -> bool:
    """Whether tool_input holds the Example-call placeholder of one of its own fields.

    The catalog's Example call writes a string slot as "[<key>]", the key
    being the field the slot belongs to (an array's items carry their
    field's key). A string value equal to that text, at that key, is the
    placeholder copied; bare text equal to "[<field>]" for one of the tool's
    top-level fields is the same copy before the executor reads it. Text
    that is one JSON value (the executor reads JSON text holding one object
    as that object) is read as that value.
    """
    if exact_isinstance(tool_input, str):
        if any(tool_input == example_placeholder(name) for name in fields):
            return True
        try:
            tool_input = read_json_strict(tool_input)
        except FairlibError:
            return False
    pending: List[Tuple[object, Optional[str]]] = [(tool_input, None)]
    while pending:
        value, slot = pending.pop()
        if exact_isinstance(value, dict):
            pending.extend(
                (item, key)
                for key, item in cast(Dict[object, object], value).items()
                if exact_isinstance(key, str)
            )
        elif exact_isinstance(value, (list, tuple)):
            pending.extend((item, slot) for item in cast(Sequence[object], value))
        elif (
            slot is not None
            and exact_isinstance(value, str)
            and value == example_placeholder(slot)
        ):
            return True
    return False


def _provider_failed(error: Optional[BaseException]) -> bool:
    """Whether a run's error is a DegradedResponse of an operational kind."""
    if exact_isinstance(error, DegradedResponse):
        return error.kind in OPERATIONAL_FAILURE_KINDS
    return False


def _task_result(
    task: TaskSpec,
    events: Sequence[FairlibEvent],
    answer: Optional[str],
    error: Optional[BaseException],
    success: bool,
    wall_seconds: float,
    *,
    tool_fields: Optional[Mapping[str, FrozenSet[str]]],
) -> TaskResult:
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
        provider_failed=_provider_failed(error),
        schema_calls=sum(
            1
            for e in events
            if isinstance(e, ModelRequestEvent) and e.response_schema_digest is not None
        ),
        declined_calls=_count(events, ConstrainedDecodingDeclinedEvent),
        truncated_final_answers=_count(events, TruncatedFinalAnswerEvent),
        placeholder_inputs=None
        if tool_fields is None
        else sum(
            1
            for e in events
            if isinstance(e, ToolCallPreEvent)
            and _copies_placeholder(
                e.tool_input, tool_fields.get(e.tool_name, frozenset())
            )
        ),
    )


def _fixture_root(task: TaskSpec) -> Optional[Path]:
    """The resolved root of task's fixture tree, or None when it has none.

    fixtures itself, and any directory above it, may be a link: it is
    resolved here, and only the tree under it is walked (_check_fixture_tree).

    Raises:
        ConfigurationError: When the fixtures path does not resolve to a
            directory.
    """
    if task.fixtures is None:
        return None
    try:
        root = task.fixtures.resolve(strict=True)
        is_directory = stat.S_ISDIR(os.lstat(root).st_mode)
    except (OSError, RuntimeError) as exc:
        raise ConfigurationError(
            f"Task {task.task_id}'s fixtures {str(task.fixtures)!r} do not resolve: "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    if not is_directory:
        raise ConfigurationError(
            f"Task {task.task_id}'s fixtures {str(root)!r} are not a directory."
        )
    return root


def _check_fixture_tree(task: TaskSpec, root: Path) -> None:
    """Refuse task's fixture tree under root unless it is safe to copy.

    The fixture tree is the adopter's declaration, not something an agent
    writes, and every run's workspace is copied from it. A copy would follow
    a link, bringing content from outside the tree into a tree the agent
    reads, fails with an untyped error on a pipe or a socket, and reads a
    device without end, so the tree is walked without following any link
    and must hold only regular files the runner can read and directories.

    Raises:
        ConfigurationError: When the tree holds a link, a pipe, a socket, a
            device, or a file or directory that cannot be read.
    """
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    mode = entry.stat(follow_symlinks=False).st_mode
                    relative = Path(entry.path).relative_to(root).as_posix()
                    if stat.S_ISDIR(mode):
                        pending.append(Path(entry.path))
                    elif not stat.S_ISREG(mode):
                        kind = "a link" if stat.S_ISLNK(mode) else "a special file"
                        raise ConfigurationError(
                            f"Task {task.task_id}'s fixtures hold {kind} at "
                            f"{relative!r}; a fixture tree holds only regular "
                            "files and directories."
                        )
                    elif not os.access(entry.path, os.R_OK, follow_symlinks=False):
                        raise ConfigurationError(
                            f"Task {task.task_id}'s fixtures cannot be read at "
                            f"{relative!r}."
                        )
        except OSError as exc:
            raise ConfigurationError(
                f"Task {task.task_id}'s fixtures cannot be read at "
                f"{str(directory)!r}: {exception_type_name(exc)}: "
                f"{exception_text(exc)}"
            ) from exc


def _fresh_workspace(task: TaskSpec, destination: Path) -> Path:
    """Create destination as task's workspace: a copy of its fixtures, or empty.

    The tree is checked again just before the copy, and the copy keeps any
    link as a link rather than following it. A writer racing the copy is
    outside this check: whoever can write the fixture tree declares the
    task; a link raced in is copied as a link, never followed.

    Raises:
        ConfigurationError: When the fixture tree is refused (_fixture_root,
            _check_fixture_tree) or cannot be copied.
    """
    root = _fixture_root(task)
    if root is None:
        destination.mkdir()
        return destination
    _check_fixture_tree(task, root)
    try:
        shutil.copytree(root, destination, symlinks=True)
    except OSError as exc:
        raise ConfigurationError(
            f"Task {task.task_id}'s fixtures cannot be copied: "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    return destination


async def _run_task(
    composition: EvaluationComposition,
    llm: AbstractChatModel,
    planner_name: str,
    task: TaskSpec,
    task_timeout_seconds: float,
) -> Tuple[TaskResult, List[Dict[str, Any]], float]:
    """Run one task in a fresh workspace.

    Returns its result, its call records grouped from the run trace, and the
    longest retry_after a provider suggested during it (0 when none). A
    failure of the run, or of the checker, is a recorded result (its type
    and text on the row, and a warning); a failure to build the workspace or
    the agent is the harness's own and propagates.
    """
    counted: List[FairlibEvent] = []
    bus = AgentEventBus()
    for kind in COUNTED_EVENTS:
        bus.subscribe(kind, counted.append)
    with tempfile.TemporaryDirectory(prefix="fairlib-eval-") as tmp:
        root = _fresh_workspace(task, Path(tmp).resolve() / "workspace")
        agent = composition.build_agent(
            llm=llm, planner_name=planner_name, task=task, root=root, bus=bus
        )
        tool_fields = _tool_fields(agent)
        answer: Optional[str] = None
        error: Optional[BaseException] = None
        trace: Optional[AbstractAgentRunTrace] = None
        started = time.monotonic()
        try:
            run = agent.arun_with_trace(task.prompt)
            if task_timeout_seconds > 0:
                trace = await asyncio.wait_for(run, timeout=task_timeout_seconds)
            else:
                trace = await run
            answer = AbstractAgentRunTrace.checked_read_members(trace).output
        except Exception as exc:  # noqa: BLE001 - a failed task is a recorded result
            error = exc
            # The run stores its trace on last_trace before the failure, or
            # the deadline's cancellation, propagates.
            trace = agent.last_trace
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
    calls = _group_calls(_trace_records(trace))
    retry_after = max(
        (
            float(event.retry_after)
            for event in counted
            if isinstance(event, DegradedResponseEvent)
            and event.retry_after is not None
        ),
        default=0.0,
    )
    result = _task_result(
        task,
        counted,
        answer,
        error,
        success,
        wall,
        tool_fields=tool_fields,
    )
    return result, calls, retry_after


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

    Every task's fixture tree is checked before the cell's evidence is
    touched, so a refused tree leaves an earlier run's evidence as it was;
    each run's workspace checks its tree again.

    Raises:
        ConfigurationError: When a name is not a plain path component, a
            task's fixture tree is refused or holds the cell's evidence
            directory, the condition's overlay is refused or another
            settings overlay is already active (cells in one process run one
            at a time), or the composition cannot build a task's agent.
    """
    directory = cell_directory(out_dir, condition.name, route, planner_name, repetition)
    evidence = directory.resolve()
    roots: Set[Path] = set()
    for task in tasks:
        root = _fixture_root(task)
        if root is None or root in roots:
            continue
        _check_fixture_tree(task, root)
        if evidence.is_relative_to(root):
            # Every later workspace is copied from the tree, evidence and all.
            raise ConfigurationError(
                f"Task {task.task_id}'s fixtures {str(root)!r} hold the cell's "
                f"evidence directory {str(evidence)!r}; write the evidence outside "
                "every fixture tree."
            )
        roots.add(root)
    results: List[TaskResult] = []
    # The overlay is entered before the cell's evidence is touched, so a call
    # it refuses leaves an earlier run's evidence as it was.
    with applied(condition):
        directory.mkdir(parents=True, exist_ok=True)
        # cell.json is written last and marks a finished cell, so an earlier
        # run's copy goes first: a run cut short here must read as incomplete.
        (directory / "cell.json").unlink(missing_ok=True)
        for name in ("calls.jsonl", "tasks.jsonl"):
            (directory / name).write_text("", encoding="utf-8")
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
            result, calls, retry_after = await _run_task(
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
                    min(retry_after, MAX_RERUN_WAIT_SECONDS),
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
                result, calls, _ = await _run_task(
                    composition, llm, planner_name, task, task_timeout_seconds
                )
                result = dataclasses.replace(
                    result, attempts=2, first_attempt_error_type=first_error
                )
                _write_jsonl(
                    directory / "calls.jsonl",
                    [{**identity, "attempt": 2, **call} for call in calls],
                )
            row = dataclasses.asdict(result)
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
