# <NOT_REVIEWED>
# fairlib/evaluation/runner.py
"""Run a set of tasks as one evaluation cell and record every call's evidence as JSONL.

A cell is one builder run over a set of tasks, named by a label, an
optional condition name and a repetition. The runner is typed against
fairlib's contracts only: an AgentBuilder builds each run's agent over a
fresh workspace (a copy of the task's fixtures, or empty when it has none),
and every concrete class lives behind the builder. The
condition is a name recorded in the evidence; the runner never applies a
settings overlay, so a caller that runs a variant enters settings_overlay
(or fairlib.evaluation.conditions.applied) around the call. The overlay is process-global, so
variants run one after another, never as concurrent cells. Each task runs through
a TraceRecorder of its own, and the run trace is the one record of what
happened: calls.jsonl groups the trace's event records by model call. A
ModelRequestEvent record opens a call and carries the role sequence and,
when its ChatModel captures it, the rendered prompt; the ModelInvocationEvent
record with the same request_digest completes it; the AgentStepEvent that
starts a step opens the next call's events, and the planner and tool events
after a reply belong to the call that produced it. Every count in a task row
is read from a typed event on the agent's own bus (agent.events), never
inferred from memory; the verdict is the task's checker over the answer, the
workspace and the run's trace, with its score and reason kept as evidence. A row also records how many calls carried a
schema (ModelRequestEvent.response_schema_digest), the calls a declaring
route declined to constrain (ConstrainedDecodingDeclinedEvent), the final
answers returned although cut off (TruncatedFinalAnswerEvent), and the tool
calls whose input copies the catalog's Example-call placeholder.

Output per cell, under out_dir/[condition/]label/rep<k> (cell_directory):
    calls.jsonl  one line per model call, with the events that followed it
    tasks.jsonl  one line per task: the verdict and its counts
    cell.json    the cell's identity and totals

Evidence is written only to regular files in a cell directory reached
through no link under out_dir: a link, a pipe or a directory in place of
an evidence file, or a link on the way to the cell, is refused before any
evidence is touched, and the files are opened without following a link.

Evidence files are read by people as well as by the report, so they keep
the identity and outcome fields a reader needs to follow a run (the label,
condition and repetition on every line, the answer, the error, the call
and attempt counts, the wall time) even where no code reads them.
"""

from __future__ import annotations

import asyncio
import dataclasses
import errno
import inspect
import json
import os
import re
import shutil
import stat
import tempfile
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Awaitable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    cast,
)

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
    SubscriptionHandle,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    TruncatedFinalAnswerEvent,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.evaluation import AgentBuilder
from fairlib.core.json_utils import plain_data, read_json_strict
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    optional_float,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.persistence import write_text_atomic
from fairlib.core.prompts.schema_render import example_placeholder
from fairlib.core.safe_files import resolved_unless_looped
from fairlib.core.tool_executor import checked_tool_executor
from fairlib.core.tool_input_schema import input_json_schema
from fairlib.core.trace import AgentRunTrace, TraceRecorder
from fairlib.core.types import CheckContext, CheckResult, TaskSpec, plain_name

__all__ = [
    "MAX_RERUN_WAIT_SECONDS",
    "OPERATIONAL_FAILURE_KINDS",
    "CellResult",
    "TaskResult",
    "arun_cell",
    "cell_directory",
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
is at fault, and that is what the evaluation measures.
"""

_T = TypeVar("_T")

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


@dataclass(frozen=True)
class TaskResult:
    """One task's verdict and counts in one cell, as its tasks.jsonl row records them.

    The report (fairlib.evaluation.report) reads success, gap, model_calls,
    first_attempt_parse_failures, parse_retries, truncated_turns,
    refused_inputs, tool_errors, steps, batch_sizes, schema_calls,
    declined_calls, truncated_final_answers and placeholder_inputs, and
    checks prompt_tokens and completion_tokens as evidence. gap reads
    provider_failures and provider_failed. The runner's log line reads
    steps, model_calls and parse_failures. The runner reads error_type for
    a re-run's first_attempt_error_type, and CellResult.successes reads
    success. task_id keys the row. answer, error_type, error_text,
    tool_calls, degraded, wall_seconds, attempts, first_attempt_error_type,
    score and reason are evidence for the person reading the row: what the
    agent answered, how it failed, how long it took, and what the checker said.
    placeholder_inputs is None when the copies could not be judged.
    """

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
    score: Optional[float] = None
    reason: str = ""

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
    """Where one cell's evidence is, and its task results in task order."""

    directory: Path
    tasks: Tuple[TaskResult, ...]

    @property
    def successes(self) -> int:
        """The tasks the checker passed."""
        return sum(task.success for task in self.tasks)


# The files the report and the command line write beside the cells; a label
# or a condition with one of these names would collide with them. Names that
# differ only in case share a path on a case-insensitive file system.
_REPORT_FILE_NAME = re.compile(r"SUMMARY\.md|DIFF\.md|plan_.*\.json", re.IGNORECASE)


def _cell_name(value: object, what: str) -> str:
    """value as a plain name that does not collide with a report file name.

    The comparison ignores case: names that differ only in case share a
    path on a case-insensitive file system.

    Raises:
        ConfigurationError: When value is not a plain name, or is named like
            SUMMARY.md, DIFF.md or a plan_*.json file.
    """
    name = plain_name(value, what)
    if _REPORT_FILE_NAME.fullmatch(name):
        raise ConfigurationError(
            f"{what} {name!r} is the name of a report file (SUMMARY.md, DIFF.md, "
            "plan_*.json) written beside the cells; choose another name."
        )
    return name


def _repetition(value: object) -> int:
    """value as a repetition number: an int of at least 1, never a bool.

    Raises:
        ConfigurationError: When value is anything else.
    """
    if not exact_isinstance(value, int) or exact_isinstance(value, bool):
        raise ConfigurationError(
            f"A cell's repetition must be an int of at least 1; got {type_name(value)}."
        )
    number = int(value)
    if number < 1:
        raise ConfigurationError(
            f"A cell's repetition must be an int of at least 1; got {number}."
        )
    return number


def _seconds(value: object, what: str) -> float:
    """value as a finite number of seconds of at least 0, never a bool.

    Raises:
        ConfigurationError: When value is anything else.
    """
    number = optional_float(value)
    if number is None or number < 0:
        shown = type_name(value) if number is None else str(number)
        raise ConfigurationError(
            f"A cell's {what} must be a finite number of at least 0 (not a "
            f"bool); got {shown}."
        )
    return number


def cell_directory(
    out_dir: Path,
    label: str,
    *,
    condition: Optional[str] = None,
    repetition: int = 1,
) -> Path:
    """The directory one cell writes: out_dir/[condition/]label/rep<k>.

    Raises:
        ConfigurationError: When label or condition is not a plain name or
            is named like a report file, so no name can write outside
            out_dir or over the report, or repetition is not an int of at
            least 1.
    """
    directory = Path(out_dir)
    if condition is not None:
        directory = directory / _cell_name(condition, "A cell's condition")
    directory = directory / _cell_name(label, "A cell's label")
    return directory / f"rep{_repetition(repetition)}"


def _group_calls(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Group a run trace's event records into one record per model call.

    records are the trace's events in sequence order, as its to_dict writes
    them. A ModelRequestEvent record opens a call; the ModelInvocationEvent
    record with the same request_digest completes it; every other record
    lands on the open call. An AgentStepEvent record, and any record before
    the first call, waits and opens the next call's events. A call that fails
    before its request event (its adapter failed to settle or to prepare it) still
    gets one record per invocation, and records after no call at all form one
    record of their own.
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


def _trace_records(trace: Optional[AgentRunTrace]) -> List[Mapping[str, Any]]:
    """The event records of trace in sequence order, or none without a trace."""
    if trace is None:
        return []
    return [
        {
            "sequence": record.sequence,
            "event_type": record.event_type,
            "timestamp": record.timestamp,
            "payload": plain_data(record.payload),
        }
        for record in trace.events
    ]


def _count(events: Sequence[FairlibEvent], kind: type) -> int:
    return sum(1 for event in events if isinstance(event, kind))


def _tool_fields(agent: AbstractAgent) -> Optional[Dict[str, FrozenSet[str]]]:
    """Each tool's top-level input keys, read from the agent's executor registry.

    Read outside a run, so it holds the registered tools only: a tool source's
    tools have no entry, and a call to one is not judged a placeholder copy.
    None when the placeholder copies cannot be judged: the agent has no
    ToolExecutor, or a tool's input schema has no JSON Schema. The
    row then records placeholder_inputs as None (shown as "-"), never as a
    measured 0.

    Raises:
        ConfigurationError: When the agent's tool_executor is neither None nor
            a ToolExecutor.
    """
    declared = agent.tool_executor
    if declared is None:
        return None
    executor = checked_tool_executor(declared, f"{type_name(agent)}.tool_executor")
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
    verdict: Optional[CheckResult],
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
    steps = [
        e.step for e in events if isinstance(e, AgentStepEvent) and type(e.step) is int
    ]
    return TaskResult(
        task_id=task.task_id,
        success=verdict is not None and verdict.passed,
        score=None if verdict is None else verdict.score,
        reason="" if verdict is None else verdict.reason,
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


async def _within(started: Awaitable[_T], seconds: float) -> _T:
    """What started answers, bounded by seconds when they are above 0.

    Raises:
        TimeoutError: When started is past the bound.
    """
    if seconds > 0:
        return await asyncio.wait_for(started, timeout=seconds)
    return await started


async def _built_agent(
    builder: AgentBuilder,
    task: TaskSpec,
    workspace: Path,
    built: weakref.WeakValueDictionary[int, AbstractAgent],
    task_timeout_seconds: float,
) -> AbstractAgent:
    """The new agent builder builds for one run of task, checked.

    built holds every agent this cell's builder returned, weakly and by
    identity: an agent's own equality never decides, and an agent the
    builder no longer holds cannot come back. The builder's own failures are
    classified inside the bound, so a TimeoutError it raises is not read as
    the bound's.

    Raises:
        ConfigurationError: When the builder raises an exception that is
            not a FairlibError or an ImportError (it is wrapped, naming its
            type and text), is not async, is past task_timeout_seconds, the
            result is not an AbstractAgent, or it is an agent the builder
            returned before in this cell (a reused agent carries one run's
            session into the next).
        FairlibError: The builder's own, as it raised it.
        ImportError: A missing optional dependency, as it was raised.
    """

    async def building() -> AbstractAgent:
        try:
            return await builder(task, workspace)
        except Exception as exc:  # noqa: BLE001 - a plugin's raw error is wrapped, typed
            if exact_isinstance(exc, (FairlibError, ImportError)):
                raise
            raise ConfigurationError(
                f"The agent builder raised {exception_type_name(exc)}: "
                f"{exception_text(exc)}"
            ) from exc

    try:
        agent = await _within(building(), task_timeout_seconds)
    except TimeoutError as exc:
        raise ConfigurationError(
            f"The agent builder did not finish task {task.task_id}'s build within "
            f"task_timeout_seconds ({task_timeout_seconds})."
        ) from exc
    if not exact_isinstance(agent, AbstractAgent):
        raise ConfigurationError(
            f"The agent builder must return an AbstractAgent; got {type_name(agent)}."
        )
    if built.get(id(agent)) is agent:
        raise ConfigurationError(
            "The agent builder returned an agent it returned before in this cell "
            f"(task {task.task_id}); build a new agent for every run, so no run "
            "sees another run's session."
        )
    built[id(agent)] = agent
    return agent


async def _verdict(
    task: TaskSpec, context: CheckContext, task_timeout_seconds: float
) -> CheckResult:
    """The task's checker's verdict on one run, as a CheckResult of fairlib's own.

    It is built again from what the checker answered, so a subclass cannot hold
    a field CheckResult refuses in the evidence.

    Raises:
        ConfigurationError: When the checker is not async, or answers anything
            but a CheckResult. The caller catches it and records a miss.
        TimeoutError: When the checker is past task_timeout_seconds. The caller
            catches it and records a miss.
    """
    started = task.check(context)
    if not inspect.isawaitable(started):
        raise ConfigurationError(
            f"Task {task.task_id}'s check must be async; calling it gave "
            f"{type_name(started)}."
        )
    answer = await _within(started, task_timeout_seconds)
    if not exact_isinstance(answer, CheckResult):
        raise ConfigurationError(
            f"Task {task.task_id}'s check must answer a CheckResult; got "
            f"{type_name(answer)}."
        )
    return CheckResult(passed=answer.passed, score=answer.score, reason=answer.reason)


def _agent_bus(agent: AbstractAgent) -> AgentEventBus:
    """The bus agent's run publishes on (AbstractAgent.events), checked.

    Raises:
        ConfigurationError: When the agent has no bus, or its events is not
            an AgentEventBus.
    """
    bus = agent.events
    if not exact_isinstance(bus, AgentEventBus):
        raise ConfigurationError(
            f"{type_name(agent)}.events is {type_name(bus)}, not an "
            "AgentEventBus; the evaluation counts the events on it."
        )
    return bus


def _unsubscribe(bus: AgentEventBus, handles: Sequence[SubscriptionHandle]) -> None:
    """Remove every subscription in handles from bus, logging any that fails.

    The bus is the builder's agent's, and a failure to unsubscribe is logged by
    its real type and text rather than raised, so it never replaces the
    run's own error or result.
    """
    for handle in handles:
        try:
            bus.unsubscribe(handle)
        except Exception as exc:  # noqa: BLE001 - a plugin bus must not mask the run
            logger.warning(
                "%s did not unsubscribe the evaluation's counter: %s: %s",
                type_name(bus),
                exception_type_name(exc),
                exception_text(exc),
            )


async def _run_task(
    builder: AgentBuilder,
    task: TaskSpec,
    task_timeout_seconds: float,
    built: weakref.WeakValueDictionary[int, AbstractAgent],
) -> Tuple[TaskResult, List[Dict[str, Any]], float]:
    """Run one task in a fresh workspace.

    Returns its result, its call records grouped from the run trace, and the
    longest retry_after a provider suggested during it (0 when none). The
    counts come from the agent's own bus, subscribed after the agent is
    built and unsubscribed when the run and its checker are done. A failure
    of the run, or of the checker, is a recorded result (its type and text
    on the row, and a warning); a failure to build the workspace or the
    agent, or a refused agent (_built_agent, _agent_bus, _tool_fields), is
    the harness's own and propagates. task_timeout_seconds bounds the build,
    the run and the check, each on its own, and wall_seconds on the result is
    the run alone.
    """
    counted: List[FairlibEvent] = []
    with tempfile.TemporaryDirectory(prefix="fairlib-eval-") as tmp:
        workspace = _fresh_workspace(task, Path(tmp).resolve() / "workspace")
        agent = await _built_agent(
            builder, task, workspace, built, task_timeout_seconds
        )
        bus = _agent_bus(agent)
        recorder = TraceRecorder(bus)
        tool_fields = _tool_fields(agent)
        answer: Optional[str] = None
        error: Optional[BaseException] = None
        handles: List[SubscriptionHandle] = []
        wall = 0.0
        verdict: Optional[CheckResult] = None
        try:
            for kind in COUNTED_EVENTS:
                handles.append(bus.subscribe(kind, counted.append))
            started = time.monotonic()
            try:
                outcome = await _within(
                    recorder.arun(agent, task.prompt), task_timeout_seconds
                )
                if not exact_isinstance(outcome, str):
                    raise ConfigurationError(
                        f"{type_name(agent)}.arun returned NeedsInput: an "
                        "evaluation run has no person to answer it."
                    )
                answer = outcome
            except Exception as exc:  # noqa: BLE001 - a failed task is a recorded result
                error = exc
                logger.warning(
                    "task %s ended with %s: %s",
                    task.task_id,
                    exception_type_name(error),
                    exception_text(error),
                )
            wall = time.monotonic() - started
            if answer is not None:
                # The recorder sets its trace on every path once the run started.
                trace = cast(AgentRunTrace, recorder.trace)
                try:
                    verdict = await _verdict(
                        task,
                        CheckContext(answer, workspace, trace),
                        task_timeout_seconds,
                    )
                except Exception as exc:  # noqa: BLE001 - a checker failure is a miss
                    error = exc
                    logger.warning(
                        "task %s checker raised %s: %s",
                        task.task_id,
                        exception_type_name(exc),
                        exception_text(exc),
                    )
        finally:
            _unsubscribe(bus, handles)
    calls = _group_calls(_trace_records(recorder.trace))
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
        verdict,
        wall,
        tool_fields=tool_fields,
    )
    return result, calls, retry_after


_EVIDENCE_FILES = ("calls.jsonl", "tasks.jsonl", "cell.json")

# A link at an evidence path is never written through, and a pipe raced in
# after the up-front check fails the open instead of blocking it.
_WRITE_FLAGS = (
    os.O_WRONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
)


def _check_evidence_paths(out_dir: Path, directory: Path) -> None:
    """Refuse a cell directory reached through a link, or evidence not a regular file.

    directory is cell_directory's path under out_dir. out_dir itself may be
    a link; every part below it must not be. An evidence file that exists
    must be a regular file, never a link, a pipe or a directory.

    Raises:
        ConfigurationError: When a part of directory below out_dir is a
            link, an evidence file is anything but a regular file, or a path
            cannot be read.
    """
    try:
        expected = out_dir.resolve().joinpath(*directory.relative_to(out_dir).parts)
        if directory.resolve() != expected:
            raise ConfigurationError(
                f"The cell directory {str(directory)!r} is reached through a link "
                f"under {str(out_dir)!r}; evidence is written only where no link "
                "leads."
            )
        for name in _EVIDENCE_FILES:
            try:
                mode = os.lstat(directory / name).st_mode
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(mode):
                raise ConfigurationError(
                    f"{str(directory / name)!r} is not a regular file; evidence "
                    "is written only to regular files."
                )
    except (OSError, RuntimeError) as exc:
        # A link loop raises RuntimeError on some Python versions, OSError on
        # others.
        raise ConfigurationError(
            f"The cell directory {str(directory)!r} cannot be checked: "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc


def _open_evidence(path: Path, flags: int) -> int:
    """Open an evidence file for writing without following a link or blocking on a pipe.

    Raises:
        ConfigurationError: When a link or a special file took the evidence
            file's place after the up-front check (the open refuses it).
    """
    try:
        return os.open(path, _WRITE_FLAGS | flags, 0o666)
    except OSError as exc:
        if exc.errno not in (errno.ELOOP, errno.ENXIO):
            raise
        raise ConfigurationError(
            f"{path} became a link or a special file after the cell's evidence "
            "was checked; evidence is written only to regular files."
        ) from exc


def _start_jsonl(path: Path) -> None:
    """Create path as an empty evidence file, or empty the regular file there."""
    os.close(_open_evidence(path, os.O_CREAT | os.O_TRUNC))


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    text = "".join(
        json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n" for row in rows
    )
    with os.fdopen(_open_evidence(path, os.O_APPEND), "wb") as handle:
        handle.write(text.encode("ascii"))


def _checked_tasks(tasks: object) -> Tuple[TaskSpec, ...]:
    """tasks read once as a tuple of TaskSpecs with distinct plain-name ids.

    Raises:
        ConfigurationError: When tasks is not a sequence, is empty, holds an
            entry that is not a TaskSpec, a task_id that is not a plain name,
            or one task_id twice (evidence and the DIFF are keyed by it).
    """
    if exact_isinstance(tasks, str) or not exact_isinstance(tasks, Sequence):
        raise ConfigurationError(
            f"A cell's tasks must be a sequence of TaskSpec; got {type_name(tasks)}."
        )
    checked = tuple(cast(Sequence[object], tasks))
    if not checked:
        raise ConfigurationError(
            "A cell needs at least one task; it was given no tasks."
        )
    seen: Set[str] = set()
    for index, task in enumerate(checked):
        if not exact_isinstance(task, TaskSpec):
            raise ConfigurationError(
                f"A cell's tasks must be a sequence of TaskSpec; item {index} is "
                f"{type_name(task)}."
            )
        task_id = plain_name(task.task_id, "An evaluation task_id")
        if task_id in seen:
            raise ConfigurationError(
                f"A cell's tasks name {task_id} twice; every task_id in a cell is "
                "distinct, because its evidence is keyed by it."
            )
        seen.add(task_id)
    return cast(Tuple[TaskSpec, ...], checked)


def _check_fixtures(tasks: Sequence[TaskSpec], directory: Path) -> None:
    """Refuse a task's fixture tree, or one that holds the cell's evidence.

    Raises:
        ConfigurationError: When the cell directory does not resolve, a
            task's fixture tree is refused (_fixture_root,
            _check_fixture_tree), or a tree holds the evidence directory.
    """
    try:
        evidence = resolved_unless_looped(directory)
    except OSError as exc:
        raise ConfigurationError(
            f"The cell directory {str(directory)!r} does not resolve: "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    if evidence is None:
        raise ConfigurationError(
            f"The cell directory {str(directory)!r} does not resolve: it leads into "
            "a link loop."
        )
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


async def arun_cell(
    builder: AgentBuilder,
    tasks: Sequence[TaskSpec],
    *,
    out_dir: Path,
    label: str,
    condition: Optional[str] = None,
    repetition: int = 1,
    task_delay_seconds: float = 0.0,
    task_timeout_seconds: float = 0.0,
) -> CellResult:
    """Run tasks as one cell and write its evidence under out_dir.

    builder builds a new agent for every run of a task, each over a fresh
    workspace: a copy of the task's fixtures, or an empty directory when it
    has none. The cell is named by label, the optional condition name and
    repetition; its evidence goes to cell_directory(out_dir, label,
    condition=condition, repetition=repetition), and a rerun of the same cell
    replaces it. condition is recorded, never applied: a caller that runs a
    variant passes a second builder, or enters settings_overlay around this
    call.

    A task that fails and whose run met an operational provider failure
    (OPERATIONAL_FAILURE_KINDS) is a gap: it is
    re-run once, with a new agent over a fresh workspace, after the longer of
    the provider's retry_after (at most MAX_RERUN_WAIT_SECONDS) and
    task_delay_seconds, and its verdict is the second run's; both attempts'
    calls are written, each tagged with its attempt, and the row records the
    attempts and the first attempt's error. task_delay_seconds also paces
    consecutive tasks, for a route whose quota counts requests.

    A checker that raises, or answers anything but a CheckResult, gives its
    run a recorded miss naming the failure, and the cell goes on.

    task_timeout_seconds bounds the builder, the run and the checker, each on
    its own, not one budget across the three (0 = unbounded). A builder past it
    stops the cell with a ConfigurationError naming the bound. A run or a
    checker past it is a miss whose error is the timeout, and wall_seconds
    counts the run alone. A checker's blocking work handed to asyncio.to_thread
    cannot be cancelled, so the cell moves on and that thread outlives it.

    The settings overlay a variant runs under is process-global, so run
    variants one after another, never as concurrent cells.

    The builder, the tasks, the names, the seconds, the cell's path and
    every task's fixture tree are checked before the cell's evidence is
    touched, so a refused cell leaves an earlier run's evidence as it was;
    each run's workspace checks its tree again.

    Raises:
        ConfigurationError: When builder is not callable; tasks is not a
            sequence (a str included), is empty, holds an entry that is not a TaskSpec, or
            repeats a task_id; out_dir is not a str or an os.PathLike; a
            task_id, label or condition is not a plain name, or a label or
            condition is named like a report file; repetition is not an int
            of at least 1; task_delay_seconds or task_timeout_seconds is not
            a finite number of at least 0, or is a bool; the cell directory
            does not resolve, is reached through a link under out_dir, or
            holds an evidence file that is not a regular file; a task's
            fixture tree is refused or holds the cell's evidence directory;
            or the builder raises an exception that is not a FairlibError or
            an ImportError, is past task_timeout_seconds, returns something
            that is not an AbstractAgent, returns an agent it returned before
            in this cell, or returns an agent with no event bus.
        FairlibError: An error the builder raised, as it raised it.
        ImportError: A missing optional dependency the builder hit.
    """
    if not callable(builder):
        raise ConfigurationError(
            "A cell's builder must be an async callable (an AgentBuilder); got "
            f"{type_name(builder)}."
        )
    checked = _checked_tasks(tasks)
    if not exact_isinstance(out_dir, (str, os.PathLike)):
        raise ConfigurationError(
            f"A cell's out_dir must be a str or an os.PathLike; got "
            f"{type_name(out_dir)}."
        )
    out = Path(out_dir)
    directory = cell_directory(out, label, condition=condition, repetition=repetition)
    # Held as exact values, now that cell_directory accepted them.
    label = exact_str(label)
    condition = None if condition is None else exact_str(condition)
    repetition = int(repetition)
    task_delay_seconds = _seconds(task_delay_seconds, "task_delay_seconds")
    task_timeout_seconds = _seconds(task_timeout_seconds, "task_timeout_seconds")
    _check_fixtures(checked, directory)
    _check_evidence_paths(out, directory)
    identity: Dict[str, object] = {
        "label": label,
        "condition": condition,
        "repetition": repetition,
    }
    where = label if condition is None else f"{condition}/{label}"
    built: weakref.WeakValueDictionary[int, AbstractAgent] = (
        weakref.WeakValueDictionary()
    )
    results: List[TaskResult] = []
    directory.mkdir(parents=True, exist_ok=True)
    # cell.json is written last and marks a finished cell, so an earlier
    # run's copy goes first: a run cut short here must read as incomplete.
    (directory / "cell.json").unlink(missing_ok=True)
    for name in ("calls.jsonl", "tasks.jsonl"):
        _start_jsonl(directory / name)
    for index, task in enumerate(checked):
        if index and task_delay_seconds > 0:
            await asyncio.sleep(task_delay_seconds)
        row_identity = {**identity, "task_id": task.task_id}
        result, calls, retry_after = await _run_task(
            builder, task, task_timeout_seconds, built
        )
        _write_jsonl(
            directory / "calls.jsonl",
            [{**row_identity, "attempt": 1, **call} for call in calls],
        )
        if result.gap and not result.success:
            first_error = result.error_type
            delay = max(
                task_delay_seconds,
                min(retry_after, MAX_RERUN_WAIT_SECONDS),
            )
            logger.warning(
                "task %s in %s met a provider failure; re-running once after %.1fs",
                task.task_id,
                where,
                delay,
            )
            if delay > 0:
                await asyncio.sleep(delay)
            result, calls, _ = await _run_task(
                builder, task, task_timeout_seconds, built
            )
            result = dataclasses.replace(
                result, attempts=2, first_attempt_error_type=first_error
            )
            _write_jsonl(
                directory / "calls.jsonl",
                [{**row_identity, "attempt": 2, **call} for call in calls],
            )
        row = dataclasses.asdict(result)
        _write_jsonl(
            directory / "tasks.jsonl", [{**row_identity, **row, "gap": result.gap}]
        )
        logger.info(
            "%s %s rep%d: %s in %d step(s), %d call(s), %d parse failure(s)",
            task.task_id,
            where,
            repetition,
            "ok" if result.success else "MISS",
            result.steps,
            result.model_calls,
            result.parse_failures,
        )
        results.append(result)
    cell = CellResult(directory, tuple(results))
    totals = {**identity, "tasks": len(results), "successes": cell.successes}
    write_text_atomic(
        directory / "cell.json",
        json.dumps(totals, indent=2, sort_keys=True) + "\n",
        mode=0o666,
    )
    return cell
