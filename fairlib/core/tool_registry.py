# <NOT_REVIEWED>
"""
The tool registry: the one class that holds the tools an agent may call.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import (
    AsyncIterator,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
    Type,
    TypeVar,
)

from fairlib.core.errors import (
    AmbiguousToolError,
    ConfigurationError,
    FairlibError,
    ToolGroupNotFoundError,
    ToolNotFoundError,
)
from fairlib.core.interfaces.tools import AbstractTool, ToolSource
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.tool_declarations import (
    validate_network_egress_declaration,
    validate_tool_declarations,
    validate_tool_input_schema,
    validate_tool_name,
)
from fairlib.core.types import ToolSourceContext

logger = get_logger(__name__)

_T = TypeVar("_T", bound=AbstractTool)
_R = TypeVar("_R")


def _check_admission(tool: AbstractTool) -> None:
    """Refuse a tool the registry would not hold, in one order on every path.

    The declarations come first, because the other checks read what they declare.

    Raises:
        ConfigurationError: From the first check the tool fails.
    """
    validate_tool_declarations(tool)
    validate_tool_name(tool)
    validate_tool_input_schema(tool)
    validate_network_egress_declaration(tool.network_egress, tool_name=tool.name)


@dataclass
class _SourceHold:
    """The runs holding one source open, whichever registries they came through."""

    source: ToolSource
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    runs: int = 0
    opened: bool = False


# Every source a run holds, by the id of the object. An entry lives only while a
# run holds the source, so its lock never outlives the event loop it served.
_HOLDS: Dict[int, _SourceHold] = {}


@dataclass
class _RunView:
    """The tools one run read from a registry's sources, shared with the tasks it starts.

    closed is True once the run has ended, and a closed view is never filled again.
    """

    registry: "ToolRegistry"
    tools: Dict[str, AbstractTool] = field(default_factory=dict)
    closed: bool = False


# The views of the runs that enclose this context, innermost last. A task a run
# starts inherits them, and a task started elsewhere does not, so overlapping runs
# never meet. Each names its registry, so a worker's registry and its manager's
# stay apart along one chain of runs.
_RUN_VIEWS: ContextVar[Tuple[_RunView, ...]] = ContextVar(
    "fairlib_tool_run_views", default=()
)


async def _asked(source_id: str, member: str, call: Callable[[], Awaitable[_R]]) -> _R:
    """Await one call of a source, refusing with a typed error what it raises raw."""
    try:
        return await call()
    except Exception as exc:
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(
            f"Tool source '{source_id}' {member} raised "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc


async def _hold_source(
    source_id: str, source: ToolSource, context: ToolSourceContext
) -> _SourceHold:
    """Count one more run on the source, opening it when no run has it open."""
    hold = _HOLDS.setdefault(id(source), _SourceHold(source))
    hold.runs += 1
    try:
        async with hold.lock:
            if not hold.opened:
                await _asked(source_id, "open", lambda: source.open(context))
                hold.opened = True
    except BaseException:
        await _release_source(source_id, hold)
        raise
    return hold


async def _release_source(source_id: str, hold: _SourceHold) -> None:
    """Count one run off the source, closing it when that was the last.

    A run that arrives during the close counts itself first and waits on the
    lock, so it opens the source again only once the close has finished. The last
    run out waits for the lock through a cancellation and raises it after the
    close, for no other run would close the source.
    """
    hold.runs -= 1
    if hold.runs > 0:
        return
    interrupted: Optional[asyncio.CancelledError] = None
    while True:
        try:
            await hold.lock.acquire()
            break
        except asyncio.CancelledError as exc:
            interrupted = exc
    try:
        if hold.runs == 0:
            await _close_source(source_id, hold)
    finally:
        hold.lock.release()
    if interrupted is not None:
        raise interrupted


async def _close_source(source_id: str, hold: _SourceHold) -> None:
    """Close the source if it is open, logging a failure, and forget the hold."""
    try:
        if hold.opened:
            hold.opened = False
            await hold.source.close()
    except Exception as exc:
        logger.warning(
            "Tool source '%s' close raised %s: %s",
            source_id,
            exception_type_name(exc),
            exception_text(exc),
        )
    finally:
        if hold.runs == 0 and _HOLDS.get(id(hold.source)) is hold:
            del _HOLDS[id(hold.source)]


class ToolRegistry:
    """A tool registry keyed by tool name, with named groups.

    Names must be unique because the planner dispatches on them. get_all_tools
    and get_by_name are the name-keyed surface; get and try_get resolve a tool
    by its class and return a correctly-typed result, so a rename surfaces at
    the type checker rather than as a runtime miss. A group is a named tag over
    registered tools; a tool may belong to several, and get_group returns a
    registry view of one group's tools.

    add_source feeds the registry from a ToolSource. A source's tools belong to
    the run that read them: ToolExecutor.run enters hold_sources and
    ToolExecutor.refresh_tools awaits read_sources, so an adopter names neither.
    Every read here is synchronous and reads the current run's source tools,
    the latest source ahead, then the registered tools. Outside a run it reads
    the registered tools only.

    Tool names: a name is one line with no surrounding whitespace, no lone
    surrogate and no key-value reply label (KEY_VALUE_LABELS, in any ASCII
    letter case), so every reply format can write it, as AbstractTool states;
    final_answer (FINAL_ANSWER_TOOL) is the planner final-answer sentinel and
    must not be registered as a tool.
    """

    def __init__(self) -> None:
        """Start with no tools and no groups."""
        self._tools: Dict[str, AbstractTool] = {}
        self._groups: Dict[str, Tuple[str, ...]] = {}
        self._sources: Dict[str, ToolSource] = {}
        self._runs_holding = 0

    def register_tool(self, tool: AbstractTool) -> None:
        """Add a tool to the registry, keyed by its name.

        Args:
            tool: The tool to register.

        Raises:
            ConfigurationError: if the name or the input schema is refused, the
                tool does not hold a member AbstractTool requires, a tool is
                already registered under that name, or a declaration is
                malformed.
        """
        _check_admission(tool)
        if tool.name in self._tools or tool.name in self._source_tools():
            raise ConfigurationError(
                f"A tool named '{tool.name}' is already registered; tool names must be "
                f"unique so the planner can dispatch by name without ambiguity."
            )
        logger.debug(f"Registering tool: {tool.name}")
        self._tools[tool.name] = tool

    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """A snapshot of the tools by name; mutating it does not change the registry.

        Inside a run it holds that run's source tools first, then the registered
        tools. Outside a run it holds the registered tools only.
        """
        return {**self._source_tools(), **self._tools}

    def _run_view(self) -> Optional[_RunView]:
        """The view of the innermost run around this context that holds this registry."""
        for view in reversed(_RUN_VIEWS.get()):
            if view.registry is self:
                return view
        return None

    def _source_tools(self) -> Dict[str, AbstractTool]:
        """The source tools of the current run; none outside a run."""
        view = self._run_view()
        return {} if view is None else view.tools

    @property
    def sources(self) -> Tuple[ToolSource, ...]:
        """The sources feeding this registry, in the order they were added."""
        return tuple(self._sources.values())

    def add_source(self, source: ToolSource) -> None:
        """Feed this registry from a tool source, read from the next run on.

        Args:
            source: The source, held under its id.

        Raises:
            ConfigurationError: if source is not a ToolSource, its id is not
                a non-empty str or is taken, or a run holds this registry, for
                that run would read the source unopened.
        """
        if not exact_isinstance(source, ToolSource):
            raise ConfigurationError(
                f"add_source takes a ToolSource, not a {type_name(source)}."
            )
        try:
            source_id = source.id
        except Exception as exc:
            raise ConfigurationError(
                f"Reading the id of a {type_name(source)} raised "
                f"{exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc
        if not exact_isinstance(source_id, str) or not source_id.strip():
            raise ConfigurationError(
                f"A {type_name(source)} id must be a non-empty str, not "
                f"a {type_name(source_id)} that holds no name."
            )
        if source_id in self._sources:
            raise ConfigurationError(
                f"A tool source under the id '{source_id}' is already added."
            )
        if self._runs_holding:
            raise ConfigurationError(
                f"Tool source '{source_id}' cannot be added while a run holds "
                "this registry; add it before the run starts."
            )
        self._sources[source_id] = source

    @asynccontextmanager
    async def hold_sources(self, context: ToolSourceContext) -> AsyncIterator[None]:
        """Hold every source open around one run; ToolExecutor.run enters this.

        It gives the run its own view for read_sources to fill. The view empties
        and closes when the run ends, so a task that outlives the run reads the
        registered tools only and cannot read the sources again. Each hold is
        released on every exit, the latest first. A
        failed close is logged, and a cancellation during one still lets the
        rest close.
        """
        view = _RunView(self)
        views_token = _RUN_VIEWS.set((*_RUN_VIEWS.get(), view))
        self._runs_holding += 1
        held: List[Tuple[str, _SourceHold]] = []
        try:
            for source_id, source in self._sources.items():
                held.append((source_id, await _hold_source(source_id, source, context)))
            yield
        finally:
            self._runs_holding -= 1
            view.closed = True
            view.tools = {}
            interrupted: Optional[BaseException] = None
            for source_id, hold in reversed(held):
                try:
                    await _release_source(source_id, hold)
                except BaseException as exc:
                    if interrupted is None:
                        interrupted = exc
            _RUN_VIEWS.reset(views_token)
            if interrupted is not None:
                raise interrupted

    async def read_sources(self, context: ToolSourceContext) -> None:
        """Read every source for context.step into the current run's view.

        The tools are built off to the side, so a refused read leaves the run
        with the tools it had. ToolExecutor awaits this.

        Raises:
            ConfigurationError: Outside hold_sources, or in a task that outlives
                the run around it; for a tool that registration would refuse, a
                name held twice, or a raw failure of a source.
        """
        run_view = self._run_view()
        if run_view is None:
            raise ConfigurationError(
                "Tool sources were read outside hold_sources; a run reads them "
                "inside: async with executor.run(): ..."
            )
        if run_view.closed:
            raise ConfigurationError(
                "Tool sources were read after the run that held them ended; a task "
                "that outlives its run reads the registered tools only."
            )
        view: Dict[str, AbstractTool] = {}
        owners: Dict[str, str] = {}
        for source_id, source in reversed(self._sources.items()):
            listed = await _asked(source_id, "tools", lambda: source.tools(context))
            if not exact_isinstance(listed, Sequence) or exact_isinstance(
                listed, (str, bytes)
            ):
                raise ConfigurationError(
                    f"Tool source '{source_id}' tools must return a sequence of "
                    f"tools, not a {type_name(listed)}."
                )
            for tool in listed:
                self._check_source_tool(tool, source_id, owners)
                view[tool.name] = tool
                owners[tool.name] = source_id
        run_view.tools = view

    def _check_source_tool(
        self, tool: AbstractTool, source_id: str, owners: Dict[str, str]
    ) -> None:
        """Hold a tool a source listed to what register_tool asks, and refuse a name held twice."""
        _check_admission(tool)
        if tool.name in self._tools:
            raise ConfigurationError(
                f"Tool source '{source_id}' lists '{tool.name}', the name of a "
                "registered tool; a name is held once, so dispatch is never "
                "ambiguous."
            )
        owner = owners.get(tool.name)
        if owner == source_id:
            raise ConfigurationError(
                f"Tool source '{source_id}' lists '{tool.name}' twice; names are "
                "unique within a source."
            )
        if owner is not None:
            raise ConfigurationError(
                f"Tool sources '{owner}' and '{source_id}' both list '{tool.name}'; "
                "a name is held once, so dispatch is never ambiguous."
            )

    def register_group(self, name: str, tools: Iterable[AbstractTool]) -> None:
        """Register a named group of related tools.

        A tool not yet present is registered; an already-registered instance is
        only tagged into the group, so a tool may belong to several groups. The
        whole group is validated before anything is mutated, so a failed call
        leaves the registry untouched.

        Args:
            name: The group's name.
            tools: The tools that make up the group.

        Raises:
            ConfigurationError: if the group name is already taken, the group is
                empty, a member would be refused by register_tool or collides by
                name with a different already-registered tool, or the call lists
                two different tools under one name.
        """
        if name in self._groups:
            raise ConfigurationError(
                f"A tool group named '{name}' is already registered."
            )
        registered = self._tools
        members: List[str] = []
        to_register: List[AbstractTool] = []
        seen: Dict[str, AbstractTool] = {}
        for tool in tools:
            _check_admission(tool)
            existing = registered.get(tool.name)
            if existing is not None and existing is not tool:
                raise ConfigurationError(
                    f"Group '{name}' includes a tool named '{tool.name}', but a "
                    f"different tool is already registered under that name."
                )
            batch = seen.get(tool.name)
            if batch is not None and batch is not tool:
                raise ConfigurationError(
                    f"Group '{name}' lists two different tools under the name "
                    f"'{tool.name}'."
                )
            if batch is not None:
                continue
            seen[tool.name] = tool
            members.append(tool.name)
            if existing is None:
                to_register.append(tool)
        if not members:
            raise ConfigurationError(
                f"Tool group '{name}' must contain at least one tool."
            )
        for tool in to_register:
            self.register_tool(tool)
        self._groups[name] = tuple(members)

    def get_group(self, name: str) -> "ToolRegistry":
        """Return a new ToolRegistry holding the same instances as the named group.

        Args:
            name: The group's name.

        Returns:
            A new ToolRegistry containing only the group's tools.

        Raises:
            ToolGroupNotFoundError: no group is registered under name.
        """
        if name not in self._groups:
            raise ToolGroupNotFoundError(
                f"No tool group is registered under the name '{name}'."
            )
        view = ToolRegistry()
        for tool_name in self._groups[name]:
            view.register_tool(self.get_by_name(tool_name))
        return view

    def _match_by_type(self, tool_type: Type[_T]) -> List[_T]:
        """Return every registered tool that is an instance of tool_type.

        Shared resolver for get and try_get: it raises on ambiguity so both
        getters reject a non-unique type identically, and they differ only in
        how they treat zero matches.
        """
        matches = [t for t in self.get_all_tools().values() if isinstance(t, tool_type)]
        if len(matches) > 1:
            names = ", ".join(sorted(t.name for t in matches))
            raise AmbiguousToolError(
                f"{len(matches)} registered tools are instances of "
                f"{tool_type.__name__} ({names}); look up by name instead."
            )
        return matches

    def get(self, tool_type: Type[_T]) -> _T:
        """Return the single registered tool that is an instance of tool_type,
        typed as tool_type.

        Raises:
            ToolNotFoundError: no registered tool is an instance of tool_type.
            AmbiguousToolError: more than one is; tool_type is not a unique key,
                so look the tool up by name instead.
        """
        matches = self._match_by_type(tool_type)
        if not matches:
            raise ToolNotFoundError(
                f"No registered tool is an instance of {tool_type.__name__}."
            )
        return matches[0]

    def try_get(self, tool_type: Type[_T]) -> Optional[_T]:
        """Like get, but return None when no tool matches tool_type.

        Still raises AmbiguousToolError when more than one matches: an ambiguous
        type is a wiring error regardless of whether the caller treated absence
        as optional.
        """
        matches = self._match_by_type(tool_type)
        return matches[0] if matches else None

    def get_by_name(self, name: str) -> AbstractTool:
        """Return the registered tool with this name, the lookup the planner
        dispatches on. Raises rather than returning None so a missing tool is
        a typed failure on the same channel as the type-safe getters.

        Raises:
            ToolNotFoundError: no tool is registered under name.
        """
        tool = self._tools.get(name, self._source_tools().get(name))
        if tool is None:
            raise ToolNotFoundError(f"No tool is registered under the name '{name}'.")
        return tool
