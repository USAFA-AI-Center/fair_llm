# <NOT_REVIEWED>
"""The tool (effector) conformance suite.

Every check is written against the AbstractTool contract in
fairlib.core.interfaces.tools and the executor that dispatches it, never
against a particular tool. A check never raises: its verdict is a
ConformanceFinding, and the findings for one tool form a ConformanceReport,
so a failing tool is described rather than thrown. The suite is pytest-free
so it can be imported from any test runner, a notebook, or a demo.

Static checks read the declared contract attributes and the catalog entry
the prompt builder renders from the input schema. Behavioral checks run the
tool on the sample input a ToolConformanceCase supplies and are reported as
skipped when the case supplies none, so a tool that needs a live service
still gets its declaration checked. A check that could not observe the
property it names reports skipped, never passed, so a green line is always
evidence.

The tool under test is untrusted: every attribute is read under a guard,
every rendered text is measured as an exact str, and a case may set
timeout_seconds so an acall that never returns is a finding instead of a
hang. Every static check, and every declared attribute a behavioral check
reads, runs on a worker thread under the same bound, so a property that
blocks (time.sleep, a synchronous socket, a spin) is a timed-out finding,
never a hung loop. A tool body that blocks the thread without ever yielding
cannot be preempted from inside the loop; that hang is a property of
running the tool at all, and the loop check reports the shape when it can
see it.

The executor the backstop check builds carries the case's security
manager, or the one bound where the suite runs (security_manager_scope)
when the case has none, and none when neither is set, so network egress is
checked as a declaration only; enforcement is the executor's job under a
configured manager. A tool that runs work through its dispatch's manager
is checked with one bound around the suite, so its direct calls and its
executor calls meet the same manager.

A tool that runs in a child (one that declares an isolation level, or one
the manager's compute_bounds_for sends to a child) is never called
in-process: every behavioral check dispatches it through a ToolExecutor
built with the case's security manager, the way an agent does, and reads
the rendered observation. Where that manager does not reach the level the
dispatch requires on this host, or the case has no manager, those checks
are skipped with the reason, since the tool cannot run here at all. The
suite applies the executor's class rule first: an instance whose isolation
does not satisfy its class's declared level fails the isolation check with
the executor's reason, and its behavioral checks meet the executor's
refusal, never an in-process acall. A dispatch policy that raises is
likewise left to the executor, whose refusal is reported.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import (
    Awaitable,
    Callable,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
    Type,
    TypeVar,
    get_args,
)

from pydantic import BaseModel, ValidationError
from pydantic_core.core_schema import ErrorType

from fairlib.conformance._bounded import CallDeadlineError, bounded_await, off_loop
from fairlib.core.errors import (
    ConfigurationError,
    SandboxUnavailableError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.security import (
    AbstractSecurityManager,
    _program_names_refusal,
    bounded_tool_request,
)
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    ToolOutput,
    ToolRunContext,
    declares_network_reach,
    is_verified_no_agent_side_egress,
    tool_name_refusal,
    validate_network_egress_declaration,
)
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.message import FINAL_ANSWER_TOOL
from fairlib.core.prompts.builders import PromptBuilder
from fairlib.core.prompts.schema_render import (
    render_schema_example,
    render_schema_fields,
)
from fairlib.core.sandbox import IsolationLevel, PathGrants, is_json_value
from fairlib.core.security_context import (
    current_security_manager,
    security_manager_scope,
)
from fairlib.core.text_hygiene import log_safe
from fairlib.core.tool_input_schema import (
    input_json_schema,
    input_schema_keys,
    input_schema_required,
    input_wire_dump,
    validate_tool_input,
)
from fairlib.modules.action.executor import (
    OBSERVATION_TRUNCATION_MARKER,
    ToolExecutor,
    _hold_to_class,
)
from fairlib.modules.action.tools.composite_registry import CompositeToolRegistry
from fairlib.modules.action.tools.registry import ToolRegistry

# Wall-clock budget past which a call that never yields to the event loop is
# a blocking body; shorter calls cannot be told apart from a cooperative one.
_BLOCKING_BUDGET_SECONDS = 0.05
_TICK_SECONDS = 0.005
_SNIPPET_CHARS = 80

_R = TypeVar("_R")


class CheckStatus(Enum):
    """The verdict of one check on one tool."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class ConformanceFinding:
    """One check's verdict and the detail that explains it."""

    check: str
    status: CheckStatus
    detail: str = ""

    def render(self) -> str:
        # The detail can carry tool-authored text (a name, a capability, an
        # exception message); log_safe keeps it one visible line so a control
        # byte or newline cannot forge a report line on the reader's terminal.
        line = f"{self.status.value:7} {self.check}"
        return f"{line}: {log_safe(self.detail, 0)}" if self.detail else line


@dataclass(frozen=True)
class ConformanceReport:
    """Every finding for one subject, in check order.

    The subject is the name of what was checked: a tool for the tool
    suite, a chat model for the adapter suite.
    """

    subject: str
    findings: Tuple[ConformanceFinding, ...]

    @property
    def ok(self) -> bool:
        """True when no check failed; skipped checks do not count against a tool."""
        return not self.failures

    @property
    def failures(self) -> Tuple[ConformanceFinding, ...]:
        return tuple(f for f in self.findings if f.status is CheckStatus.FAILED)

    @property
    def skipped(self) -> Tuple[ConformanceFinding, ...]:
        return tuple(f for f in self.findings if f.status is CheckStatus.SKIPPED)

    def render(self) -> str:
        """One header line and one line per finding."""
        verdict = "conforms" if self.ok else f"{len(self.failures)} failure(s)"
        lines = [f"{log_safe(self.subject, 0)}: {verdict}"]
        lines.extend("  " + f.render() for f in self.findings)
        return "\n".join(lines)


@dataclass(frozen=True)
class ToolConformanceCase:
    """What the suite needs to know about one tool.

    The behavioral checks call the tool up to nine times per report (the
    sample five to eight times, the failing input once), so both inputs
    must be safe to repeat; a tool that spends money, sends mail, or
    actuates a device needs inputs that do none of that.

    Attributes:
        tool: The tool under test, fully constructed.
        sample_input: A valid instance of the tool's input schema whose call
            succeeds. None runs the static checks only.
        expected_fragment: Text the rendered observation for sample_input must
            contain; None skips that assertion.
        failing_input: A valid instance of the input schema the tool must
            refuse with a ToolInvocationError. None skips the typed-failure
            check.
        watched_root: A directory a READ_ONLY or EXTERNAL_READ call must leave
            unchanged. None skips the filesystem part of the side-effect check.
            The walk is linear in the tree and runs twice per check.
        reset: Called before every behavioral call of the tool, after the
            tool's own on_run_start, so a MUTATING tool whose sample can only
            be applied once (an edit that consumes its target) is put back
            into the state the sample expects. None for a tool whose sample
            can be repeated; a tool whose state is run-scoped needs none,
            since every behavioral call starts a run first. The hook is the
            case's own code: it runs outside the timed window and outside
            timeout_seconds, and a hook that raises is reported as the
            case's fault, not the tool's.
        timeout_seconds: Wall-clock bound on each call of the tool, whether
            made directly or through the executor; a call that overruns it is
            a failed finding. 0 means unbounded.
        label: A name for the report; the tool's name when None.
        security_manager: The manager the tool's dispatch meets. A tool that
            runs in a child is dispatched through a ToolExecutor built with
            it, and its behavioral checks are skipped when it is None or
            does not reach the level the dispatch requires on this host. An
            in-process tool's acall runs with it bound, and the backstop
            check's executors carry it. None leaves an in-process tool as
            it is and builds those executors with the manager bound where
            the suite runs.
    """

    tool: AbstractTool
    sample_input: Optional[BaseModel] = None
    expected_fragment: Optional[str] = None
    failing_input: Optional[BaseModel] = None
    watched_root: Optional[Path] = None
    reset: Optional[Callable[[], None]] = None
    timeout_seconds: float = 0
    label: Optional[str] = None
    security_manager: Optional[AbstractSecurityManager] = field(
        default=None, kw_only=True
    )

    @property
    def report_name(self) -> str:
        """The report's header: the label, the tool's name, or its class name."""
        if self.label:
            return self.label
        try:
            name = self.tool.name
        except Exception:
            return type_name(self.tool, "tool")
        if exact_isinstance(name, str) and name:
            return exact_str(name)
        return type_name(self.tool, "tool")

    def prepare(self) -> None:
        """Start a run on the tool, as an agent does at each run's start, then run the reset hook.

        The tool's on_run_start is the tool's own code, so what it raises is
        the tool's failure; a reset hook that raises is a ResetHookError.
        """
        started = self.tool.on_run_start(ToolRunContext(run_id=uuid.uuid4().hex))
        if inspect.iscoroutine(started):
            # An async override never runs here; the on_run_start check
            # reports it, and the coroutine is closed unawaited.
            started.close()
        if self.reset is None:
            return
        try:
            self.reset()
        except Exception as exc:
            raise ResetHookError(
                f"reset hook raised {exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc

    async def bounded(self, awaitable: Awaitable[_R]) -> _R:
        """Await a call of the tool within timeout_seconds (0 = unbounded)."""
        return await bounded_await(awaitable, self.timeout_seconds)

    async def call(self, tool_input: BaseModel) -> ToolOutput:
        """Run the reset hook, then the tool's acall on tool_input within the timeout.

        The case's security manager, when it has one, is bound around the
        call, as the executor binds its own around a dispatch; the binding
        is held to the manager already bound where the suite runs, so a
        case manager wider than it is refused with
        CapabilityAttenuationError.
        """
        self.prepare()
        if self.security_manager is None:
            return await self.bounded(self.tool.acall(tool_input))
        with security_manager_scope(self.security_manager):
            return await self.bounded(self.tool.acall(tool_input))

    def _executor_manager(self) -> Optional[AbstractSecurityManager]:
        """The manager an executor the suite builds carries.

        The case's own, or the one bound where the suite runs when the case
        has none.
        """
        if self.security_manager is not None:
            return self.security_manager
        return current_security_manager()

    async def _dispatch(
        self,
        tool_input: BaseModel,
        max_observation_chars: int = 0,
        *,
        reset: bool = True,
    ) -> str:
        """Run the reset hook, then dispatch tool_input through a ToolExecutor.

        The executor is built over a registry holding only the tool, with
        _executor_manager(), and returns the rendered observation within the
        timeout; max_observation_chars 0 leaves it uncapped. reset False
        skips the hook for a caller that ran it already.
        """
        registry = ToolRegistry()
        registry.register_tool(self.tool)
        executor = ToolExecutor(
            registry,
            self._executor_manager(),
            max_observation_chars=max_observation_chars,
        )
        if reset:
            self.prepare()
        return exact_str(
            await self.bounded(executor.aexecute(self.tool.name, tool_input))
        )


class ResetHookError(ConfigurationError):
    """A case's reset hook raised: the case is at fault, not the tool."""


@dataclass(frozen=True)
class _Route:
    """How the behavioral checks reach the tool.

    through_executor is True for a tool that runs in a child, which is
    dispatched through a ToolExecutor rather than called in-process;
    in_child is True when the dispatch policy answered a child dispatch,
    and in_process is True only when it answered an in-process run;
    unreachable is the skip reason when the dispatch cannot run here;
    undecided says why the policy gave no answer (the executor could not
    be built, or the class rule or the policy raised), so whether the tool
    runs in a child is unknown.
    """

    through_executor: bool
    in_child: bool = False
    in_process: bool = False
    unreachable: str = ""
    undecided: str = ""


def _declared_level(tool: AbstractTool) -> Optional[IsolationLevel]:
    """The isolation level the tool or its class declares, or None."""
    for source in (tool, type(tool)):
        level = getattr(source, "isolation", None)
        if exact_isinstance(level, IsolationLevel):
            return level
    return None


def _route(case: ToolConformanceCase) -> _Route:
    """Decide how the behavioral checks reach the tool, by asking the executor.

    The executor the checks dispatch through (a registry holding only the
    tool, with the case's executor manager) answers its own routing
    decision, under the name the tool is registered by, as every check
    dispatches it; the case's label only names the report. A
    BoundedDispatch is a child run, skipped with the reason when the
    manager does not reach its level; None is an in-process run, checked
    through the executor when the tool declares a level. When no manager is
    bound, a SandboxUnavailableError is the executor saying the dispatch
    needs one, so the checks are skipped with its reason. The class rule
    the executor applies first, a refusal with a manager bound, and any
    other raise are left to the executor's dispatch, which reports them;
    each, and an executor that could not be built, is also recorded as
    undecided with its reason, since the policy never said whether the
    tool runs in a child.
    """
    tool = case.tool
    name = case.report_name
    manager = case._executor_manager()
    try:
        _hold_to_class(tool, name, manager)
    except Exception as exc:
        return _Route(
            through_executor=True,
            undecided=f"the executor's class rule raised {_failure_text(exc)}",
        )
    try:
        registry = ToolRegistry()
        registry.register_tool(tool)
        (registered,) = registry.get_all_tools()
        executor = ToolExecutor(registry, manager)
    except Exception as exc:
        return _Route(
            through_executor=True,
            undecided=(
                "the executor that dispatches it could not be built: "
                f"{_failure_text(exc)}"
            ),
        )
    try:
        decided = executor._dispatch_for(tool, registered, manager)
    except SandboxUnavailableError as exc:
        if manager is not None:
            return _Route(
                through_executor=True,
                undecided=f"the dispatch policy refused it: {_failure_text(exc)}",
            )
        return _Route(
            through_executor=True,
            in_child=True,
            unreachable=(
                f"{exception_text(exc)} Pass the case security_manager= a "
                "manager that reaches that level."
            ),
        )
    except Exception as exc:
        return _Route(
            through_executor=True,
            undecided=f"the dispatch policy raised {_failure_text(exc)}",
        )
    if decided is None:
        return _Route(
            through_executor=_declared_level(tool) is not None, in_process=True
        )
    if manager is None:
        return _Route(through_executor=True, in_child=True)
    return _Route(
        through_executor=True,
        in_child=True,
        unreachable=_unreached(manager, decided.required, name),
    )


def _unreached(
    manager: AbstractSecurityManager, required: IsolationLevel, name: str
) -> str:
    """The skip reason when manager does not reach required on this host, else empty.

    An answer that is not a frozenset of levels is not a reason to skip:
    the dispatch then meets the manager's own refusal, which is reported.
    """
    try:
        levels = manager.available_levels()
    except Exception:
        return ""
    if type(levels) is not frozenset or not all(
        exact_isinstance(level, IsolationLevel) for level in levels
    ):
        return ""
    if required in levels:
        return ""
    reached = ", ".join(sorted(level.value for level in levels)) or "no level"
    return (
        f"the dispatch of {name} runs in a child at the {required.value} level, "
        f"which {type_name(manager)} does not reach on this host "
        f"(it reaches {reached})"
    )


def _typed_error_names() -> FrozenSet[str]:
    """The names of ToolInvocationError and every subclass loaded here.

    A failure raised in a child crosses back as its type's name, so the
    typed-failure check reads the name against these.
    """
    names: Set[str] = set()
    pending: List[Type[BaseException]] = [ToolInvocationError]
    while pending:
        cls = pending.pop()
        if cls.__name__ in names:
            continue
        names.add(cls.__name__)
        pending.extend(cls.__subclasses__())
    return frozenset(names)


async def _observe(
    case: ToolConformanceCase, route: _Route
) -> Tuple[Optional[str], str]:
    """The rendered observation of the sample, by the route, or None with the reason."""
    sample = case.sample_input
    if sample is None:
        return None, "no sample_input"
    if route.through_executor:
        return await case._dispatch(sample), ""
    return _rendered(await case.call(sample))


def _caller(route: _Route) -> str:
    """How a check names the call that failed."""
    return "the dispatch" if route.through_executor else "acall"


class _NoInput(BaseModel):
    """The empty input the construction check hands bounded_tool_request.

    The request only carries the input across; the check is about the
    tool's class and construction, so no sample is needed.
    """


_Check = Callable[[ToolConformanceCase], Awaitable[ConformanceFinding]]


def _passed(check: str, detail: str = "") -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.PASSED, detail)


def _failed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.FAILED, detail)


def _skipped(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.SKIPPED, detail)


def _failure_text(exc: BaseException) -> str:
    if exact_isinstance(exc, asyncio.TimeoutError) or exact_isinstance(
        exc, CallDeadlineError
    ):
        return "the call exceeded timeout_seconds"
    if exact_isinstance(exc, ResetHookError):
        return exception_text(exc)
    return f"{exception_type_name(exc)}: {exception_text(exc)}"


def _rendered(result: ToolOutput) -> Tuple[Optional[str], str]:
    """The observation as an exact str, or None with the reason.

    A render that returns anything but a str breaks the ToolOutput contract
    the executor enforces, so it is reported rather than coerced; a str
    subclass is normalized so one that lies about itself cannot pass.
    """
    raw = result.render()
    if not exact_isinstance(raw, str):
        return None, f"render() returned {type_name(raw)}, not a str"
    return exact_str(raw), ""


def _case_input_error(
    case: ToolConformanceCase, tool_input: BaseModel, field: str
) -> str:
    """Detail text when a case hands the tool the wrong model; empty when the input fits."""
    schema = getattr(case.tool, "input_schema", None)
    if inspect.isclass(schema) and issubclass(schema, BaseModel):
        if not exact_isinstance(tool_input, schema):
            return (
                f"case error: {field} is {type_name(tool_input)}, "
                f"not the tool's input_schema {schema.__name__}"
            )
    return ""


# The declared contract.


def _check_name(case: ToolConformanceCase) -> ConformanceFinding:
    name = getattr(case.tool, "name", None)
    if not exact_isinstance(name, str):
        return _failed("name", "name must be a non-empty str")
    name = exact_str(name)
    if not name.strip():
        return _failed("name", "name must be a non-empty str")
    # The registry reserves final_answer in any letter case.
    if name.strip().lower() == FINAL_ANSWER_TOOL:
        return _failed("name", f"{name!r} is the planner's reserved sentinel")
    # The registry's name rule: one line, no surrounding whitespace, no lone
    # surrogate and no key-value reply label. Whitespace inside a name passes,
    # as the registry allows it.
    reason = tool_name_refusal(name)
    if reason is not None:
        return _failed("name", f"name {name!r} is refused: {reason}")
    return _passed("name", name)


def _check_description(case: ToolConformanceCase) -> ConformanceFinding:
    description = getattr(case.tool, "description", None)
    if not exact_isinstance(description, str) or not exact_str(description).strip():
        return _failed("description", "description must be a non-empty str")
    return _passed("description", f"{len(exact_str(description))} chars")


def _check_input_schema(case: ToolConformanceCase) -> ConformanceFinding:
    schema = getattr(case.tool, "input_schema", None)
    if not (inspect.isclass(schema) and issubclass(schema, BaseModel)):
        return _failed(
            "input_schema", "input_schema must be a pydantic BaseModel subclass"
        )
    # The registry refuses a schema with no input JSON Schema; the check
    # asks the same question, in the same words.
    try:
        input_json_schema(schema)
    except ConfigurationError as exc:
        return _failed("input_schema", exception_text(exc))
    # Pydantic's required set, named by the key validation reads each field
    # under (input_schema_required): one validation of an empty payload
    # observes every required field at once, keeping the probe linear in a
    # schema the tool under test declared. The grammar makes each field one
    # key and refuses validators that run before fields are read, so a
    # required field's missing error is at that key exactly when nothing
    # filled it.
    required = input_schema_required(schema)
    if required:
        try:
            schema.model_validate({}, extra="forbid")
        except ValidationError as exc:
            missing: Set[object] = {
                error["loc"][0]
                for error in exc.errors(include_input=False, include_url=False)
                if error.get("type") == "missing" and len(error.get("loc", ())) == 1
            }
            unenforced = [key for key in required if key not in missing]
            if unenforced:
                return _failed(
                    "input_schema",
                    f"required field {unenforced[0]!r} is not enforced: "
                    "a payload without it raises no missing error for it",
                )
        else:
            return _failed(
                "input_schema",
                f"required field {required[0]!r} is not enforced: "
                "a payload without it validated",
            )
    detail = f"{schema.__name__}, {len(required)} required field(s)"
    return _passed("input_schema", detail)


# The key the undeclared-key check adds; no schema declares it, since a
# field's key is an identifier or its alias, and the check skips a schema
# that does.
_UNDECLARED_PROBE_KEY = "conformance probe: undeclared key"


def _check_undeclared_key(case: ToolConformanceCase) -> ConformanceFinding:
    """An input holding a key the schema does not declare is refused before the tool runs, naming the key."""
    check = "undeclared_key_refused"
    schema = getattr(case.tool, "input_schema", None)
    if not (inspect.isclass(schema) and issubclass(schema, BaseModel)):
        return _failed(check, "input_schema must be a pydantic BaseModel subclass")
    try:
        declared = input_json_schema(schema)
    except ConfigurationError as exc:
        return _failed(check, exception_text(exc))
    if declared.get("additionalProperties") is not False:
        return _skipped(
            check, "the input declares extra='allow'; the tool decides on other keys"
        )
    if _UNDECLARED_PROBE_KEY in input_schema_keys(schema):
        return _skipped(check, "the input declares the probe's key")
    base: object = {}
    if case.sample_input is not None:
        try:
            base = input_wire_dump(case.sample_input)
        except ConfigurationError as exc:
            return _failed(
                check, f"sample_input cannot be dumped: {exception_text(exc)}"
            )
    payload = (
        {**base, _UNDECLARED_PROBE_KEY: 1}
        if exact_isinstance(base, dict)
        else {_UNDECLARED_PROBE_KEY: 1}
    )
    name = getattr(case.tool, "name", "tool")
    tool_name = exact_str(name) if exact_isinstance(name, str) else "tool"
    try:
        validate_tool_input(schema, payload, tool_name=tool_name)
    except ToolInputValidationError as exc:
        if repr(_UNDECLARED_PROBE_KEY) in exception_text(exc):
            return _passed(check, "refused before dispatch, naming the key")
        return _failed(
            check,
            "refused, but not for the undeclared key: "
            f"{bounded(exception_text(exc), _SNIPPET_CHARS)}",
        )
    return _failed(check, "an input holding an undeclared key validated")


def _check_output_schema(case: ToolConformanceCase) -> ConformanceFinding:
    schema = getattr(case.tool, "output_schema", None)
    if not (inspect.isclass(schema) and issubclass(schema, ToolOutput)):
        return _failed("output_schema", "output_schema must be a ToolOutput subclass")
    return _passed("output_schema", schema.__name__)


def _check_side_effect(case: ToolConformanceCase) -> ConformanceFinding:
    side_effect = getattr(case.tool, "side_effect", None)
    if not exact_isinstance(side_effect, SideEffect):
        return _failed(
            "side_effect",
            f"side_effect must be a SideEffect member, got {side_effect!r}",
        )
    return _passed("side_effect", side_effect.value)


def _check_capability(case: ToolConformanceCase) -> ConformanceFinding:
    capability = getattr(case.tool, "required_capability", None)
    if capability is None:
        return _passed("required_capability", "none declared")
    if not exact_isinstance(capability, str) or not exact_str(capability).strip():
        return _failed(
            "required_capability",
            "required_capability must be None or a non-empty str",
        )
    return _passed("required_capability", exact_str(capability))


def _check_network_declaration(case: ToolConformanceCase) -> ConformanceFinding:
    check = "network_declaration"
    reaches = getattr(case.tool, "reaches_network", False)
    if not exact_isinstance(reaches, bool):
        return _failed(check, "reaches_network must be a bool")
    egress = getattr(case.tool, "network_egress", None)
    try:
        validate_network_egress_declaration(egress, tool_name=case.report_name)
    except ConfigurationError as exc:
        return _failed(check, exception_text(exc))
    verified_none = is_verified_no_agent_side_egress(egress)
    if reaches and verified_none:
        return _failed(
            check,
            "reaches_network is True but network_egress says verified no agent-side egress",
        )
    if verified_none:
        return _passed(check, "verified no agent-side egress")
    if reaches:
        detail = "reaches the network; " + (
            "targets come from input"
            if egress is None
            else f"{len(egress)} declared target(s)"
        )
        return _passed(check, detail)
    return _passed(check, "no network")


def _check_isolation_declaration(case: ToolConformanceCase) -> ConformanceFinding:
    check = "isolation_declaration"
    isolation = getattr(case.tool, "isolation", None)
    if isolation is not None and not exact_isinstance(isolation, IsolationLevel):
        return _failed(check, "isolation must be an IsolationLevel member or None")
    try:
        _hold_to_class(case.tool, case.report_name, None)
    except SandboxUnavailableError as exc:
        return _failed(check, exception_text(exc))
    except Exception as exc:
        return _failed(check, f"the class rule raised {_failure_text(exc)}")
    construct = getattr(case.tool, "bounded_construction", None)
    if not callable(construct):
        return _failed(check, "bounded_construction must be a method")
    try:
        construction = construct()
    except Exception as exc:
        return _failed(check, f"bounded_construction raised {_failure_text(exc)}")
    if not isinstance(construction, Mapping) or not all(
        exact_isinstance(key, str) and is_json_value(value)
        for key, value in construction.items()
    ):
        return _failed(
            check, "bounded_construction must return a mapping of str to JSON"
        )
    if isolation is None:
        return _passed(check, "in-process")
    if declares_network_reach(case.tool):
        return _failed(
            check,
            "a tool that reaches the network cannot declare an isolation level: the "
            "bounded child holds no egress allowlist to validate it against",
        )
    return _passed(
        check, f"{isolation.value}; {len(construction)} construction argument(s)"
    )


def _check_executables(case: ToolConformanceCase) -> ConformanceFinding:
    """The host programs a tool declares resolve here, and only an isolated tool declares any.

    A program this host lacks is a skip naming it, since another host may
    have it; one that is found and refused is a failure. The resolution is
    fairlib's own backend's, on this host.
    """
    check = "executables"
    declared = getattr(case.tool, "executables", ())
    refusal = _program_names_refusal(declared)
    if refusal is not None:
        return _failed(check, f"executables {refusal}")
    if not declared:
        return _passed(check, "none declared")
    if getattr(case.tool, "isolation", None) is not IsolationLevel.ISOLATED:
        return _failed(
            check,
            "executables are honored at the isolated level only; declare isolation "
            "= IsolationLevel.ISOLATED or remove them",
        )
    if not sys.platform.startswith("linux"):
        return _skipped(check, "declared programs resolve on Linux only")
    from fairlib.modules.security import bounded_runner

    missing = bounded_runner.missing_executables(tuple(declared))
    if missing:
        return _skipped(check, f"not installed on this host: {', '.join(missing)}")
    try:
        bounded_runner.resolve_executables(list(declared), f"tool {case.tool.name!r}")
    except ConfigurationError as exc:
        return _failed(check, exception_text(exc))
    return _passed(check, f"{len(declared)} program(s) resolve on this host")


def _check_path_grants(case: ToolConformanceCase) -> ConformanceFinding:
    """The host paths a tool declares are a PathGrants an isolated child may be given.

    Each declared path exists here, is not one an isolated child is never
    granted (the filesystem root, the interpreter, the fairlib package),
    and only a MUTATING tool declares a write path. The declaration is
    honored at the isolated level only; a tool that runs in-process by
    default may still declare its paths for an instance raised to it.
    """
    check = "path_grants_well_formed"
    declared = getattr(case.tool, "path_grants", PathGrants())
    if type(declared) is not PathGrants:
        return _failed(
            check, f"path_grants must be a PathGrants, not a {type_name(declared)}"
        )
    paths = (*declared.read, *declared.write)
    if not paths:
        return _passed(check, "none declared")
    if declared.write and getattr(case.tool, "side_effect", None) is not (
        SideEffect.MUTATING
    ):
        return _failed(
            check,
            "a tool that declares a write path is SideEffect.MUTATING; declare "
            "the path read, or the tool MUTATING",
        )
    for path in paths:
        if not os.path.exists(path):
            return _failed(check, f"the declared path {path} does not exist")
    if sys.platform.startswith("linux"):
        from fairlib.modules.security import confinement

        layout = confinement.InterpreterLayout.current()
        for path in paths:
            refusal = confinement.reached_grant_refusal(
                path,
                layout,
                directory=os.path.isdir(path),
                writes=path in declared.write,
            )
            if refusal is not None:
                return _failed(
                    check,
                    f"the declared path {path} is one an isolated child is never "
                    f"granted: {refusal}",
                )
    return _passed(check, f"{len(paths)} path(s) declared, honored when isolated")


def _check_child_construction(case: ToolConformanceCase) -> ConformanceFinding:
    """A tool that runs in a child can be rebuilt there before any child starts.

    The check is the dispatch's own pre-spawn refusal, bounded_tool_request:
    an importable module-level class, and bounded_construction() supplying
    every constructor parameter that has no default. It runs for a tool
    that declares an isolation level, on itself or its class, and for one
    the dispatch policy sends to a child (a tool named under
    limits.compute.tools, or one the case manager's compute_bounds_for
    bounds). A tool the dispatch policy answered an in-process run is never
    rebuilt and passes as in-process; any other answer, a raise or a
    refusal included, fails with its reason, since whether the tool runs in
    a child is unknown.
    """
    check = "child_construction"
    if _declared_level(case.tool) is None:
        route = _route(case)
        if route.in_process:
            return _passed(check, "in-process: not rebuilt in a child")
        if not route.in_child:
            return _failed(
                check,
                f"{route.undecided or 'the dispatch policy gave no answer'}; "
                "whether the tool runs in a child is unknown",
            )
    try:
        request = bounded_tool_request(case.tool, _NoInput())
    except ConfigurationError as exc:
        return _failed(check, exception_text(exc))
    except Exception as exc:
        return _failed(check, f"bounded_tool_request raised {_failure_text(exc)}")
    construction = request.get("construction")
    count = len(construction) if isinstance(construction, Mapping) else 0
    return _passed(check, f"rebuilt in its child from {count} construction argument(s)")


def _check_catalog_from_schema(case: ToolConformanceCase) -> ConformanceFinding:
    check = "catalog_from_schema"
    registry = ToolRegistry()
    try:
        registry.register_tool(case.tool)
    except ConfigurationError as exc:
        return _failed(check, f"registration refused: {exception_text(exc)}")
    builder = PromptBuilder()
    try:
        builder.add_tool_registry(registry)
        catalog = builder.render_tool_catalog()
        entries = [
            item.render()
            for item in builder.tool_instructions
            if getattr(item, "name", None) == case.tool.name
        ]
    except Exception as exc:
        return _failed(check, f"catalog render raised {_failure_text(exc)}")
    if not entries:
        return _failed(check, f"catalog entry for {case.tool.name!r} missing")
    entry = entries[0]
    if entry not in catalog:
        return _failed(check, "the tool's catalog entry is not in the rendered catalog")
    # The renderer owns the field-line format: the entry must hold its lines
    # for this schema whole, in order, each naming the field's wire key.
    field_lines = render_schema_fields(case.tool.input_schema).splitlines()
    entry_lines = entry.splitlines()
    width = len(field_lines)
    if not any(
        entry_lines[start : start + width] == field_lines
        for start in range(len(entry_lines) - width + 1)
    ):
        return _failed(
            check, "the schema's field lines are absent from the catalog entry"
        )
    # The entry's example input is what a model copies: sent as text, it
    # must convert and validate with no refusal, except at a placeholder,
    # the bracketed slot the model fills in, which a typed or constrained
    # leaf (a date, a UUID, a pattern, a length) refuses as written. A
    # refusal by the tool's own validator is a real one.
    keys = list(input_schema_keys(case.tool.input_schema))
    if keys:
        example = render_schema_example(case.tool.input_schema)
        try:
            ToolExecutor(registry)._normalize_input(case.tool, example)
        except ToolInvocationError as exc:
            if _placeholder_refusals(case.tool.input_schema, example) is None:
                return _failed(
                    check,
                    f"the catalog's example input {example} is refused: "
                    f"{_failure_text(exc)}",
                )
    return _passed(check, f"{len(keys)} field(s) rendered from the schema: {keys}")


# The error types pydantic's own type and constraint checks raise; a
# validator's own refusal is value_error, assertion_error or a custom type.
_LEAF_CHECK_ERRORS = frozenset(get_args(ErrorType)) - {"value_error", "assertion_error"}


def _is_placeholder(value: object) -> bool:
    """Whether value is the bracketed slot text an example input writes for a value to fill in."""
    if not exact_isinstance(value, str):
        return False
    text = exact_str(value)
    return len(text) > 2 and text.startswith("[") and text.endswith("]")


def _placeholder_refusals(schema: type[BaseModel], example: str) -> Optional[list[str]]:
    """The paths of an example input's refused placeholders, or None when anything else is refused.

    Each validation error is followed from the example's top level along
    its location; it is a placeholder refusal when pydantic's own type or
    constraint check raised it and the value it reaches is the bracketed
    slot text. An error a validator raised (value_error, assertion_error or
    a custom error type), any other error, or an example that validates
    here, is a real refusal.
    """
    data = json.loads(example)
    try:
        schema.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors(include_input=False, include_url=False)
    else:
        return None
    found: list[str] = []
    for error in errors:
        if error.get("type") not in _LEAF_CHECK_ERRORS:
            return None
        value: object = data
        path: list[str] = []
        for step in error.get("loc", ()):
            if exact_isinstance(value, dict) and step in value:
                value = value[step]
            elif exact_isinstance(value, list) and exact_isinstance(step, int):
                if not 0 <= step < len(value):
                    return None
                value = value[step]
            else:
                break
            path.append(str(step))
        if not _is_placeholder(value):
            return None
        found.append(".".join(path))
    return found or None


# The tool on its sample input.


def _check_on_run_start(case: ToolConformanceCase) -> ConformanceFinding:
    """on_run_start is the tool's run boundary: a synchronous call that returns None.

    An agent calls it at the start of every run and does not await it, so
    an async override would never run.
    """
    started = case.tool.on_run_start(ToolRunContext(run_id=uuid.uuid4().hex))
    if started is None:
        return _passed("on_run_start")
    if inspect.iscoroutine(started):
        started.close()
    return _failed(
        "on_run_start",
        f"on_run_start returned {type_name(started)}; it is a synchronous "
        "method that returns None, called once at the start of every run",
    )


async def _check_returns_output_schema(case: ToolConformanceCase) -> ConformanceFinding:
    check = "returns_output_schema"
    given = case.sample_input
    if given is None:
        return _skipped(check, "no sample_input")
    case_error = await off_loop(
        lambda: _case_input_error(case, given, "sample_input"), case.bounded
    )
    if case_error:
        return _failed(check, case_error)
    route = await off_loop(lambda: _route(case), case.bounded)
    if route.unreachable:
        return _skipped(check, route.unreachable)
    if route.through_executor:
        return await _dispatched_output(case, given, check)
    try:
        result = await case.call(given)
    except ResetHookError as exc:
        return _failed(check, _failure_text(exc))
    except Exception as exc:
        return _failed(check, f"acall raised {_failure_text(exc)}")
    schema = await off_loop(
        lambda: getattr(case.tool, "output_schema", ToolOutput), case.bounded
    )
    if not exact_isinstance(result, ToolOutput):
        return _failed(check, f"acall returned {type_name(result)}, not a ToolOutput")
    # The tuple form classifies result without retyping it as the schema.
    if inspect.isclass(schema) and not exact_isinstance(result, (schema,)):
        return _failed(
            check, f"acall returned {type_name(result)}, not {schema.__name__}"
        )
    try:
        rendered, render_error = _rendered(result)
    except Exception as exc:
        return _failed(check, f"render raised {_failure_text(exc)}")
    if rendered is None:
        return _failed(check, render_error)
    if case.expected_fragment is not None and case.expected_fragment not in rendered:
        return _failed(check, f"observation lacks {case.expected_fragment!r}")
    return _passed(check, f"{type_name(result)}, {len(rendered)} chars rendered")


async def _dispatched_output(
    case: ToolConformanceCase, sample: BaseModel, check: str
) -> ConformanceFinding:
    """The returns_output_schema verdict for a tool dispatched through the executor.

    The executor refuses a result that is not a ToolOutput, and a child's
    result is validated through the tool's own output_schema before it is
    rendered, so a rendered observation is the evidence; the typed value
    itself stays behind the dispatch.
    """
    try:
        rendered = await case._dispatch(sample)
    except ResetHookError as exc:
        return _failed(check, _failure_text(exc))
    except Exception as exc:
        return _failed(check, f"the dispatch raised {_failure_text(exc)}")
    if case.expected_fragment is not None and case.expected_fragment not in rendered:
        return _failed(check, f"observation lacks {case.expected_fragment!r}")
    return _passed(
        check, f"{len(rendered)} chars rendered through the executor's dispatch"
    )


async def _check_typed_failure(case: ToolConformanceCase) -> ConformanceFinding:
    check = "typed_failure"
    given = case.failing_input
    if given is None:
        return _skipped(check, "no failing_input")
    case_error = await off_loop(
        lambda: _case_input_error(case, given, "failing_input"), case.bounded
    )
    if case_error:
        return _failed(check, case_error)
    route = await off_loop(lambda: _route(case), case.bounded)
    if route.unreachable:
        return _skipped(check, route.unreachable)
    # acall, not invoke, for a tool the dispatch policy runs in-process,
    # whether or not it declares a level: the executor would wrap a raw
    # exception at the boundary, and the tool's own typed error may chain
    # any cause, so only the tool's own raise tells which it was. The
    # contract asks the tool itself to raise the typed error so the failure
    # carries its kind and retry policy. A tool that runs in a child, or
    # whose route the policy left undecided, is reached through the
    # executor, and what it raised in a child crosses back under its type's
    # name.
    dispatched = route.through_executor and not route.in_process
    observed: Optional[str] = None
    result: Optional[ToolOutput] = None
    try:
        if dispatched:
            observed = await case._dispatch(given)
        else:
            result = await case.call(given)
    except ResetHookError as exc:
        return _failed(check, _failure_text(exc))
    except ToolInvocationError as exc:
        tool_name = await off_loop(lambda: exact_str(case.tool.name), case.bounded)
        if exact_str(exc.tool_name) != tool_name:
            return _failed(
                check, f"ToolInvocationError names {exc.tool_name!r}, not the tool"
            )
        if dispatched:
            return _dispatched_failure(check, exc, route)
        return _passed(check, f"ToolInvocationError kind={exc.kind.value}")
    except Exception as exc:
        return _failed(
            check,
            f"raised {_failure_text(exc)} instead of ToolInvocationError; "
            "raise the typed error so the failure carries its kind and retry policy",
        )
    try:
        text = observed if result is None else _rendered(result)[0]
        snippet = (
            bounded(text, _SNIPPET_CHARS) if text is not None else type_name(result)
        )
    except Exception:
        snippet = type_name(result)
    return _failed(
        check,
        "the failing input produced an observation instead of a "
        f"ToolInvocationError: {snippet!r}",
    )


def _dispatched_failure(
    check: str, exc: ToolInvocationError, route: _Route
) -> ConformanceFinding:
    """The typed-failure verdict for a failure that came back through the executor.

    A failure the executor wrapped carries its cause: something other than
    the tool's own typed error ended the dispatch. A failure raised in a
    child crosses back with the name of the type the tool raised, which
    must name ToolInvocationError or a subclass.
    """
    cause = exc.__cause__
    if cause is not None and not exact_isinstance(cause, ToolInvocationError):
        return _failed(
            check,
            f"the dispatch raised {_failure_text(cause)} instead of the tool's "
            "ToolInvocationError",
        )
    if route.in_child:
        raised = exc.raw_output
        if not exact_isinstance(raised, str) or exact_str(raised) not in (
            _typed_error_names()
        ):
            shown = exact_str(raised) if exact_isinstance(raised, str) else "unknown"
            return _failed(
                check,
                f"the tool raised {bounded(shown, _SNIPPET_CHARS)} in its child "
                "instead of ToolInvocationError; raise the typed error so the "
                "failure carries its kind and retry policy",
            )
        return _passed(
            check,
            f"{exact_str(raised)} kind={exc.kind.value}, raised in the tool's child",
        )
    return _passed(check, f"ToolInvocationError kind={exc.kind.value}, dispatched")


def _fingerprint(root: Path) -> FrozenSet[Tuple[str, int, int]]:
    """Every entry under root as (path, size, mtime). An entry that cannot be
    read, or a directory that cannot be listed, is recorded as such, so a
    permission change is itself a change."""
    entries = []
    for path in root.rglob("*"):
        relative = str(path.relative_to(root))
        try:
            stat = path.stat()
        except OSError:
            entries.append((relative, -1, -1))
            continue
        if path.is_dir() and not os.access(path, os.R_OK | os.X_OK):
            entries.append((relative, -1, -1))
            continue
        entries.append((relative, stat.st_size, stat.st_mtime_ns))
    return frozenset(entries)


async def _check_side_effect_behaviour(case: ToolConformanceCase) -> ConformanceFinding:
    check = "side_effect_matches_behaviour"
    side_effect = await off_loop(
        lambda: getattr(case.tool, "side_effect", None), case.bounded
    )
    if not exact_isinstance(side_effect, SideEffect):
        return _skipped(check, "side_effect not declared")
    reaches = await off_loop(
        lambda: getattr(case.tool, "reaches_network", False), case.bounded
    )
    if side_effect is SideEffect.READ_ONLY and reaches is True:
        return _failed(
            check, "READ_ONLY but reaches_network is True; EXTERNAL_READ names that"
        )
    if case.sample_input is None:
        return _skipped(check, "no sample_input")
    if side_effect in (SideEffect.MUTATING, SideEffect.EXTERNAL):
        return _skipped(check, f"{side_effect.value}: idempotence is not required")
    route = await off_loop(lambda: _route(case), case.bounded)
    if route.unreachable:
        return _skipped(check, route.unreachable)
    watched_root = case.watched_root
    before = _fingerprint(watched_root) if watched_root is not None else None
    try:
        first, first_error = await _observe(case, route)
        second, second_error = await _observe(case, route)
    except ResetHookError as exc:
        return _failed(check, _failure_text(exc))
    except Exception as exc:
        return _failed(check, f"{_caller(route)} raised {_failure_text(exc)}")
    if first is None or second is None:
        return _failed(check, first_error or second_error)
    if first != second:
        return _failed(
            check,
            f"{side_effect.value} tool gave different observations for the same input",
        )
    if watched_root is not None and _fingerprint(watched_root) != before:
        return _failed(
            check, f"{side_effect.value} tool changed files under {watched_root}"
        )
    detail = "idempotent"
    if before is not None:
        detail += ", watched root unchanged"
    return _passed(check, detail)


async def _check_cooperates_with_loop(case: ToolConformanceCase) -> ConformanceFinding:
    check = "acall_cooperates_with_the_loop"
    if case.sample_input is None:
        return _skipped(check, "no sample_input")
    route = await off_loop(lambda: _route(case), case.bounded)
    if route.unreachable:
        return _skipped(check, route.unreachable)
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(_TICK_SECONDS)
            ticks += 1

    try:
        case.prepare()
    except ResetHookError as exc:
        return _failed(check, _failure_text(exc))
    task = asyncio.create_task(ticker())
    started = time.perf_counter()
    try:
        if route.through_executor:
            await case._dispatch(case.sample_input, reset=False)
        elif case.security_manager is None:
            await case.bounded(case.tool.acall(case.sample_input))
        else:
            with security_manager_scope(case.security_manager):
                await case.bounded(case.tool.acall(case.sample_input))
    except Exception as exc:
        return _failed(check, f"{_caller(route)} raised {_failure_text(exc)}")
    finally:
        elapsed = time.perf_counter() - started
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    if ticks == 0 and elapsed >= _BLOCKING_BUDGET_SECONDS:
        return _failed(
            check,
            f"acall held the event loop for {elapsed * 1000:.0f} ms; "
            "hand blocking work to a thread",
        )
    if ticks == 0:
        return _skipped(
            check,
            f"{elapsed * 1000:.0f} ms is too fast to tell a blocking body from a cooperative one",
        )
    return _passed(
        check, f"{elapsed * 1000:.0f} ms, {ticks} loop tick(s) during the call"
    )


async def _check_observation_backstop(case: ToolConformanceCase) -> ConformanceFinding:
    check = "observation_backstop"
    if case.sample_input is None:
        return _skipped(check, "no sample_input")
    route = await off_loop(lambda: _route(case), case.bounded)
    if route.unreachable:
        return _skipped(check, route.unreachable)
    try:
        full, render_error = await _observe(case, route)
    except ResetHookError as exc:
        return _failed(check, _failure_text(exc))
    except Exception as exc:
        return _failed(check, f"{_caller(route)} raised {_failure_text(exc)}")
    if full is None:
        return _failed(check, render_error)
    # The executor writes the marker only when the cap leaves room for it, so
    # the cap sits above the marker's length and below the full observation.
    floor = len(OBSERVATION_TRUNCATION_MARKER) + 1
    if len(full) <= floor:
        return _skipped(
            check, f"observation of {len(full)} chars is too short to cut with a marker"
        )
    cap = max(floor, len(full) // 2)
    local = ToolRegistry()
    try:
        local.register_tool(case.tool)
    except ConfigurationError as exc:
        return _failed(check, f"registration refused: {exception_text(exc)}")
    composite = CompositeToolRegistry([local])
    # The dict shape is what a planner hands the executor, keyed by the wire
    # keys the catalog shows (input_wire_dump), so this arm also proves the
    # declared input schema round-trips through normalization.
    try:
        payload = input_wire_dump(case.sample_input)
    except ConfigurationError as exc:
        return _failed(check, f"sample_input cannot be dumped: {exception_text(exc)}")
    try:
        case.prepare()
        direct = exact_str(
            await case.bounded(
                ToolExecutor(
                    local, case._executor_manager(), max_observation_chars=cap
                ).aexecute(case.tool.name, payload)
            )
        )
        case.prepare()
        through_composite = exact_str(
            await case.bounded(
                ToolExecutor(
                    composite, case._executor_manager(), max_observation_chars=cap
                ).aexecute(case.tool.name, payload)
            )
        )
    except ResetHookError as exc:
        return _failed(check, _failure_text(exc))
    except Exception as exc:
        return _failed(check, f"executor raised {_failure_text(exc)}")
    for label, observation in (("direct", direct), ("composite", through_composite)):
        if len(observation) > cap:
            return _failed(
                check,
                f"{label} observation of {len(observation)} chars exceeds the cap of {cap}",
            )
        if not observation.endswith(OBSERVATION_TRUNCATION_MARKER):
            return _failed(
                check, f"{label} cut observation lacks the truncation marker"
            )
    side_effect = await off_loop(
        lambda: getattr(case.tool, "side_effect", None), case.bounded
    )
    idempotent = side_effect in (SideEffect.READ_ONLY, SideEffect.EXTERNAL_READ)
    if idempotent:
        # The whole observation, uncapped, must be the same whichever
        # registry the tool is reached through.
        try:
            case.prepare()
            composite_full = exact_str(
                await case.bounded(
                    ToolExecutor(
                        composite, case._executor_manager(), max_observation_chars=0
                    ).aexecute(case.tool.name, payload)
                )
            )
        except Exception as exc:
            return _failed(check, f"executor raised {_failure_text(exc)}")
        if composite_full != full:
            return _failed(
                check,
                "observation differs when the tool is reached through CompositeToolRegistry",
            )
    where = "identical" if idempotent else "bounded the same way"
    return _passed(
        check,
        f"{len(full)} chars cut to {len(direct)} at cap {cap} from a dict input; "
        f"{where} through the composite registry",
    )


def _bounded_static(
    check: Callable[[ToolConformanceCase], ConformanceFinding],
) -> _Check:
    """Run a static check wholly off the loop thread under the case's bound.

    A static check only reads the tool's declared contract, but every read
    is the tool's own code (a property can block), so the whole check runs
    on a worker thread and a read that never returns is a timed-out finding
    once the case sets timeout_seconds, instead of a hung loop.
    """

    async def run(case: ToolConformanceCase) -> ConformanceFinding:
        return await off_loop(lambda: check(case), case.bounded)

    return run


_CHECKS: Tuple[Tuple[str, _Check], ...] = (
    ("name", _bounded_static(_check_name)),
    ("description", _bounded_static(_check_description)),
    ("input_schema", _bounded_static(_check_input_schema)),
    ("undeclared_key_refused", _bounded_static(_check_undeclared_key)),
    ("output_schema", _bounded_static(_check_output_schema)),
    ("side_effect", _bounded_static(_check_side_effect)),
    ("required_capability", _bounded_static(_check_capability)),
    ("network_declaration", _bounded_static(_check_network_declaration)),
    ("isolation_declaration", _bounded_static(_check_isolation_declaration)),
    ("executables", _bounded_static(_check_executables)),
    ("path_grants_well_formed", _bounded_static(_check_path_grants)),
    ("child_construction", _bounded_static(_check_child_construction)),
    ("catalog_from_schema", _bounded_static(_check_catalog_from_schema)),
    ("on_run_start", _bounded_static(_check_on_run_start)),
    ("returns_output_schema", _check_returns_output_schema),
    ("typed_failure", _check_typed_failure),
    ("side_effect_matches_behaviour", _check_side_effect_behaviour),
    ("acall_cooperates_with_the_loop", _check_cooperates_with_loop),
    ("observation_backstop", _check_observation_backstop),
)

TOOL_CHECKS: Tuple[str, ...] = tuple(name for name, _ in _CHECKS)
"""The check names, in the order a report lists them."""


async def acheck_tool_conformance(case: ToolConformanceCase) -> ConformanceReport:
    """Run every check over the case and return the report.

    Nothing the tool throws escapes, whatever its base class; only the
    caller's own interrupts (KeyboardInterrupt, SystemExit, a cancellation
    of the suite's task) propagate.
    """
    findings: List[ConformanceFinding] = []
    for name, check in _CHECKS:
        try:
            findings.append(await check(case))
        except (KeyboardInterrupt, SystemExit):
            raise
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                # The suite's own task is being cancelled; that is the caller's.
                raise
            findings.append(
                _failed(
                    name, "the tool let a cancellation escape that was not the suite's"
                )
            )
        except BaseException as exc:
            findings.append(_failed(name, f"check raised {_failure_text(exc)}"))
    try:
        # The name read is the tool's own code, so it runs off the loop
        # thread under the same bound as every other read.
        subject = await off_loop(lambda: case.report_name, case.bounded)
    except (KeyboardInterrupt, SystemExit):
        raise
    except asyncio.CancelledError:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise
        subject = type_name(case.tool, "tool")
    except BaseException:
        subject = type_name(case.tool, "tool")
    return ConformanceReport(subject, tuple(findings))


def check_tool_conformance(case: ToolConformanceCase) -> ConformanceReport:
    """Synchronous form of acheck_tool_conformance for a caller with no event loop.

    Raises:
        ConfigurationError: when called from inside a running event loop;
            await acheck_tool_conformance there instead.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(acheck_tool_conformance(case))
    raise ConfigurationError(
        "check_tool_conformance was called inside a running event loop; "
        "await acheck_tool_conformance instead."
    )


__all__ = [
    "TOOL_CHECKS",
    "CheckStatus",
    "ConformanceFinding",
    "ConformanceReport",
    "ResetHookError",
    "ToolConformanceCase",
    "acheck_tool_conformance",
    "check_tool_conformance",
]
