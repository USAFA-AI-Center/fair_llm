# <NOT_REVIEWED>
# fairlib/conformance/tool_sources.py
"""The tool source conformance suite.

Each check gets a fresh source and holds it to what ToolSource states. A check
that needs a run drives the source through the concrete owners, ToolRegistry
and ToolExecutor. The source is watched through a wrapper, so what the suite
reads of it is what the owners called, and nothing beyond the contract.
"""

from __future__ import annotations

from collections.abc import Sequence as AbstractSequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import (
    AsyncGenerator,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    cast,
)

from fairlib.conformance._bounded import largest_loop_gap, loop_cooperation
from fairlib.conformance._report import ConformanceFinding, failed, passed
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    Wrong,
    bound,
    failure_text,
    started_call,
    touch,
)
from fairlib.conformance._with_partners import missed, partners_row, runs_with_partners
from fairlib.core.errors import ConfigurationError
from fairlib.core.events import AgentStepEvent
from fairlib.core.interfaces.tool_source import ToolSource
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import exact_isinstance, exact_str, type_name
from fairlib.core.tool_declarations import validate_tool_declarations
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ToolSourceContext

_RUN_ID = "conformance-run"
# The steps a per-step check reads. Three show a change at the second and a
# change back or onward at the third.
_STEPS = (0, 1, 2)


@dataclass(frozen=True, kw_only=True)
class ToolSourceCase(ConformanceCase[ToolSource]):
    """A tool source to check.

    make returns a source that has not been opened.
    """


class _BodyFailed(Exception):
    """What the error row raises inside a run."""


class _Watched(ToolSource):
    """Passes every call on to the source, and keeps what it saw of them."""

    def __init__(self, subject: ToolSource, source_id: str) -> None:
        self.id = source_id
        self._subject = subject
        self.calls: List[str] = []
        self.close_failure: Optional[BaseException] = None

    async def open(self, context: ToolSourceContext) -> None:
        self.calls.append("open")
        await self._subject.open(context)

    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        self.calls.append("tools")
        return await self._subject.tools(context)

    async def close(self) -> None:
        self.calls.append("close")
        try:
            await self._subject.close()
        except Exception as exc:
            self.close_failure = exc
            raise


def _context(step: int = 0) -> ToolSourceContext:
    return ToolSourceContext(run_id=_RUN_ID, step=step)


async def _awaited(case: ToolSourceCase, member: str, begin) -> object:
    """Call an async member off the loop and await it under the bound.

    Raises:
        ConfigurationError: When the call gives nothing to await.
    """
    started = await started_call(case, begin)
    if started is None:
        raise ConfigurationError(f"{member} did not give an awaitable")
    return await bound(case, started)


async def _read(
    case: ToolSourceCase, subject: ToolSource, step: int = 0
) -> Sequence[AbstractTool]:
    """What tools answers for step, refused when it is no sequence of tools."""
    context = _context(step)
    listed = await _awaited(case, "tools", lambda: subject.tools(context))
    if not exact_isinstance(listed, AbstractSequence) or exact_isinstance(
        listed, (str, bytes)
    ):
        shown = await touch(case, lambda: type_name(listed))
        raise ConfigurationError(f"tools returned a {shown}, not a sequence of tools")
    return cast(Sequence[AbstractTool], listed)


@asynccontextmanager
async def _opened(
    case: ToolSourceCase, subject: ToolSource
) -> AsyncGenerator[None, None]:
    """Open the source for a check that reads it directly, and close it after."""
    context = _context()
    await _awaited(case, "open", lambda: subject.open(context))
    try:
        yield
    finally:
        await _awaited(case, "close", subject.close)


def _names(listed: Sequence[AbstractTool]) -> List[str]:
    return [exact_str(tool.name) for tool in listed]


async def _source_id(case: ToolSourceCase, subject: ToolSource) -> str:
    identity = await touch(case, lambda: subject.id)
    return exact_str(identity) if exact_isinstance(identity, str) else "subject"


def _harness(source: ToolSource) -> Tuple[ToolRegistry, ToolExecutor]:
    """The concrete owners over one source."""
    registry = ToolRegistry()
    registry.add_source(source)
    return registry, ToolExecutor(registry)


async def _declares_an_id(
    case: ToolSourceCase, subject: ToolSource
) -> ConformanceFinding:
    check = "declares_an_id"
    identity = await touch(case, lambda: subject.id)
    if not exact_isinstance(identity, str) or not exact_str(identity).strip():
        shown = await touch(case, lambda: type_name(identity))
        return failed(check, f"id is a {shown} that holds no name")
    return passed(check, exact_str(identity))


async def _tools_returns_tools(
    case: ToolSourceCase, subject: ToolSource
) -> ConformanceFinding:
    check = "tools_returns_tools"
    async with _opened(case, subject):
        listed = await _read(case, subject)

    def checked() -> int:
        for tool in listed:
            validate_tool_declarations(tool)
        return len(listed)

    return passed(check, f"it listed {await touch(case, checked)} tools")


async def _names_are_unique(
    case: ToolSourceCase, subject: ToolSource
) -> ConformanceFinding:
    check = "names_are_unique"
    async with _opened(case, subject):
        listed = await _read(case, subject)
    names = await touch(case, lambda: _names(listed))
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        return failed(check, f"it lists {repeated[0]!r} more than once")
    return passed(check, "its names are each listed once")


async def _a_listed_tool_resolves(
    case: ToolSourceCase, subject: ToolSource
) -> ConformanceFinding:
    check = "a_listed_tool_resolves"
    registry, executor = _harness(subject)

    async def in_a_run() -> ConformanceFinding:
        async with executor.run(run_id=_RUN_ID):
            listed = await _read(case, subject)
            for tool in listed:
                name = await touch(case, lambda: exact_str(tool.name))
                if registry.get_by_name(name) is not tool:
                    return failed(check, f"{name!r} resolves to another object")
        return passed(check, "each listed tool resolves to itself")

    return await bound(case, in_a_run())


async def _same_object_within_a_step(
    case: ToolSourceCase, subject: ToolSource
) -> ConformanceFinding:
    check = "same_object_within_a_step"
    async with _opened(case, subject):
        first = await _read(case, subject)
        second = await _read(case, subject)

    def by_name(listed: Sequence[AbstractTool]) -> Dict[str, AbstractTool]:
        return {exact_str(tool.name): tool for tool in listed}

    earlier = await touch(case, lambda: by_name(first))
    later = await touch(case, lambda: by_name(second))
    for name, tool in earlier.items():
        if later.get(name) is not tool:
            return failed(check, f"a second read of the step changes {name!r}")
    return passed(check, "a second read of the step gave the same objects")


async def _open_and_close_bracket_a_run(
    case: ToolSourceCase, subject: ToolSource
) -> ConformanceFinding:
    check = "open_and_close_bracket_a_run"
    watched = _Watched(subject, await _source_id(case, subject))
    _, executor = _harness(watched)

    async def two_runs() -> None:
        for _ in range(2):
            async with executor.run(run_id=_RUN_ID):
                pass

    await bound(case, two_runs())
    if watched.close_failure is not None:
        shown = await failure_text(case, watched.close_failure)
        return failed(check, f"close raised {shown}")
    return passed(check, "two runs each opened and closed the source")


async def _close_runs_after_an_error(
    case: ToolSourceCase, subject: ToolSource
) -> ConformanceFinding:
    check = "close_runs_after_an_error"
    watched = _Watched(subject, await _source_id(case, subject))
    _, executor = _harness(watched)

    async def failing_run() -> None:
        try:
            async with executor.run(run_id=_RUN_ID):
                raise _BodyFailed()
        except _BodyFailed:
            pass

    async def later_run() -> None:
        async with executor.run(run_id=_RUN_ID):
            pass

    await bound(case, failing_run())
    if watched.close_failure is not None:
        shown = await failure_text(case, watched.close_failure)
        return failed(check, f"close raised {shown}")
    await bound(case, later_run())
    return passed(check, "close ran after a run that failed, and a later run went on")


async def _a_per_step_change_is_honored(
    case: ToolSourceCase, subject: ToolSource
) -> ConformanceFinding:
    check = "a_per_step_change_is_honored"
    registry, executor = _harness(subject)

    async def in_a_run() -> ConformanceFinding:
        views = set()
        async with executor.run(run_id=_RUN_ID):
            for step in _STEPS:
                await executor.refresh_tools(step)
                viewed = sorted(registry.get_all_tools())
                listed = await _read(case, subject, step)
                names = sorted(await touch(case, lambda: _names(listed)))
                if viewed != names:
                    return failed(
                        check,
                        f"step {step} lists {names} and the registry holds {viewed}",
                    )
                views.add(tuple(names))
        return passed(check, f"{len(views)} different lists over {len(_STEPS)} steps")

    return await bound(case, in_a_run())


async def _tools_cooperates_with_the_loop(
    case: ToolSourceCase, subject: ToolSource
) -> ConformanceFinding:
    check = "tools_cooperates_with_the_loop"
    context = _context()
    async with _opened(case, subject):
        started = await started_call(case, lambda: subject.tools(context))
        if started is None:
            return failed(check, "tools did not give an awaitable")
        gap = await largest_loop_gap(bound(case, started))
    return loop_cooperation(check, "tools", gap)


def _row(name: str, duty: str, run) -> Check[ToolSourceCase, ToolSource]:
    return Check(name=name, duty=f"ToolSource.{duty}", run=run)


async def _runs_with_partners(case: ToolSourceCase, subject: ToolSource) -> str:
    """The source in an agent's registry: opened, read every step, closed."""
    watched = _Watched(subject, await _source_id(case, subject))
    ran = await runs_with_partners(case, sources=(watched,))
    calls = watched.calls
    steps = len(ran.of(AgentStepEvent))
    held = calls[:1] == ["open"] and calls[-1:] == ["close"]
    observed = await missed(case, ran)
    if not held or calls.count("tools") < steps:
        raise Wrong(
            f"a run of {steps} steps called the source {calls}, not open, tools "
            "each step and close"
        )
    return f"{observed}, calling the source {calls} over {steps} steps"


SUITE: Suite[ToolSourceCase, ToolSource] = Suite(
    interface="ToolSource",
    checks=(
        _row("declares_an_id", "id", _declares_an_id),
        _row("tools_returns_tools", "tools", _tools_returns_tools),
        _row("names_are_unique", "tools", _names_are_unique),
        _row("a_listed_tool_resolves", "tools", _a_listed_tool_resolves),
        _row("same_object_within_a_step", "tools", _same_object_within_a_step),
        _row("open_and_close_bracket_a_run", "open", _open_and_close_bracket_a_run),
        _row("close_runs_after_an_error", "close", _close_runs_after_an_error),
        _row("a_per_step_change_is_honored", "tools", _a_per_step_change_is_honored),
        _row(
            "tools_cooperates_with_the_loop", "tools", _tools_cooperates_with_the_loop
        ),
        partners_row("ToolSource.tools", _runs_with_partners),
    ),
    subject_type=ToolSource,
)


__all__ = ["ToolSourceCase"]
