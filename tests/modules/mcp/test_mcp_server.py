# tests/modules/mcp/test_mcp_server.py
"""Tests for the MCP server's tool-call results."""

import pytest

pytest.importorskip("mcp")

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)
from unittest.mock import patch

from mcp import ClientSession, types
from mcp.shared.memory import (
    create_client_server_memory_streams,
    create_connected_server_and_client_session,
)
from pydantic import AnyUrl, BaseModel

from fairlib.core.authorization import Ask, AuthorizationRequest, Decision, Deny
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ConfigurationError,
    InputRequired,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.events import Verdict
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.mcp_specs import MCPPromptArgument, MCPPromptSpec, MCPResourceSpec
from fairlib.core.message import Action, MediaBlock
from fairlib.core.sandbox import (
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import InputRequest
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    MediaResult,
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolRunContext,
)
from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
    SimpleCalculatorTool,
)
from fairlib.modules.mcp.server import mcp_server
from fairlib.modules.mcp.server.mcp_server import MCPServer
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.media_tool import PNG, Snapshot


@asynccontextmanager
async def _serving(server: MCPServer) -> AsyncGenerator[ClientSession, None]:
    """A client session on server.arun, stdio swapped for in-memory streams.

    Only the transport is replaced: arun and the SDK's own server.run are the
    ones a real client reaches, so each handler runs in the task the SDK starts
    for its request.
    """
    async with create_client_server_memory_streams() as (client, served):

        @asynccontextmanager
        async def in_memory_stdio() -> AsyncGenerator[Any, None]:
            yield served

        with patch.object(mcp_server, "stdio_server", in_memory_stdio):
            async with asyncio.TaskGroup() as group:
                serving = group.create_task(server.arun())
                try:
                    async with ClientSession(*client) as session:
                        await session.initialize()
                        yield session
                finally:
                    serving.cancel()


async def _call(server: MCPServer, name: str, arguments: dict) -> types.CallToolResult:
    """Call a server tool as an MCP client does, over in-memory streams."""
    async with _serving(server) as session:
        return await session.call_tool(name, arguments)


def _text(result: types.CallToolResult) -> str:
    """The text of a tool-call result's first block, which must be text."""
    block = result.content[0]
    assert isinstance(block, types.TextContent)
    return block.text


def _executor(
    *tools: AbstractTool, security_manager: Optional[SecurityManager] = None
) -> ToolExecutor:
    """A ToolExecutor over a registry of the given tools, under security_manager
    or, when it is None, a default SecurityManager."""
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    if security_manager is None:
        security_manager = SecurityManager(LocalWorkspace())
    return ToolExecutor(registry, security_manager)


def _server() -> MCPServer:
    return MCPServer(_executor(SimpleCalculatorTool()))


class _UnavailableRegistry(ToolRegistry):
    """A registry whose lookup by name fails with a typed error of its own."""

    def get_by_name(self, name: str) -> AbstractTool:
        raise ConfigurationError("the tool store is unavailable: " + "z" * 10_000)


@pytest.mark.asyncio
async def test_successful_call_is_not_an_error():
    result = await _call(_server(), "simple_calculator", {"expression": "2 + 3"})
    assert result.isError is False
    assert "5" in _text(result)


@pytest.mark.asyncio
async def test_failed_call_is_reported_as_a_protocol_error():
    result = await _call(_server(), "simple_calculator", {"expression": "2 +"})
    assert result.isError is True
    assert _text(result).startswith("Could not evaluate expression")
    assert result.meta is None


@pytest.mark.asyncio
async def test_unknown_tool_is_reported_as_a_protocol_error():
    result = await _call(_server(), "no_such_tool", {})
    assert result.isError is True
    assert "no_such_tool" in _text(result)


@pytest.mark.asyncio
async def test_a_typed_registry_failure_is_a_protocol_error():
    registry = _UnavailableRegistry()
    registry.register_tool(SimpleCalculatorTool())
    result = await _call(
        MCPServer(ToolExecutor(registry, SecurityManager(LocalWorkspace()))),
        "simple_calculator",
        {"expression": "2 + 3"},
    )
    assert result.isError is True
    text = _text(result)
    assert text.startswith(
        "Tool 'simple_calculator' raised: the tool store is unavailable"
    )
    assert len(text) <= 4000
    assert text.endswith("...")


@pytest.mark.asyncio
async def test_error_text_is_bounded():
    expression = "1 +" + " (" * 20_000
    result = await _call(_server(), "simple_calculator", {"expression": expression})
    assert result.isError is True
    text = _text(result)
    assert len(text) <= 4000
    assert text.endswith("...")


async def _call_through_client(
    name: str, arguments: dict, server: Optional[MCPServer] = None, **config: Any
) -> MediaResult | Exception:
    """Call a fairlib server tool from a fairlib client over in-memory streams."""
    from fairlib import MCPServerConfig
    from fairlib.modules.mcp.client.mcp_client import MCPClient

    client = MCPClient(
        MCPServerConfig(name="local", transport="stdio", command="x", **config)
    )
    async with _serving(server or _server()) as session:
        client.session = session
        client._connected = True
        # The in-memory session wraps anything raised inside it in a task
        # group, so the call's own outcome is captured here.
        try:
            return await client.call_tool(name, arguments)
        except Exception as exc:  # noqa: BLE001 - returned for the test to read
            return exc


@pytest.mark.asyncio
async def test_client_reads_a_successful_result_as_text():
    answer = await _call_through_client("simple_calculator", {"expression": "2+3"})
    assert isinstance(answer, MediaResult)
    assert "5" in answer.result and answer.blocks == ()


def _snapshot(media_type: str) -> Snapshot:
    """The snapshot tool declaring media_type as its one output media type."""
    tool = Snapshot()
    tool.output_media = frozenset({media_type})
    return tool


@pytest.mark.asyncio
@pytest.mark.parametrize("media_type", ["image/png", "audio/wav"])
async def test_a_tools_media_reaches_a_client_that_declares_it_byte_exact(
    media_type: str,
):
    answer = await _call_through_client(
        "snapshot",
        {"input": media_type},
        MCPServer(_executor(_snapshot(media_type))),
        output_media=frozenset({media_type}),
    )
    assert isinstance(answer, MediaResult)
    assert answer.blocks == (MediaBlock(media_type, PNG),)
    assert answer.result == "a chart"
    server = MCPServer(_executor(_snapshot(media_type)))
    wire = await _call(server, "snapshot", {"input": media_type})
    assert wire.content[1].type == media_type.split("/")[0]


def test_a_tool_declaring_media_neither_image_nor_audio_is_refused_when_built():
    with pytest.raises(ConfigurationError, match="'snapshot'.*application/pdf"):
        MCPServer(_executor(_snapshot("application/pdf")))


@pytest.mark.asyncio
async def test_client_raises_typed_on_a_server_reported_tool_error():
    outcome = await _call_through_client("simple_calculator", {"expression": "2 +"})
    assert type(outcome) is ToolInvocationError
    assert outcome.tool_name == "simple_calculator"
    assert "Could not evaluate" in str(outcome)


@pytest.mark.asyncio
async def test_client_bounds_a_server_reported_error_text():
    from fairlib import MCPServerConfig
    from fairlib.modules.mcp.client.mcp_client import MCPClient

    class FakeSession:
        async def call_tool(self, name, arguments):
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="x" * 50_000)],
                isError=True,
            )

    client = MCPClient(MCPServerConfig(name="evil", transport="stdio", command="x"))
    client.session = FakeSession()  # pyright: ignore[reportAttributeAccessIssue]
    client._connected = True
    with pytest.raises(ToolInvocationError) as info:
        await client.call_tool("render", {})
    assert len(str(info.value)) < 5_000
    assert info.value.raw_output is not None
    assert len(info.value.raw_output) <= 4_000


class _ScoresInput(BaseModel):
    scores: Dict[int, str]


class _ScoresTool(AbstractTool):
    name = "scores"
    description = "Echoes a map of scores."
    input_schema = _ScoresInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: _ScoresInput, context: ToolCallContext
    ) -> TextResult:
        return TextResult(result=repr(sorted(tool_input.scores.items())))


def _scores_server() -> MCPServer:
    return MCPServer(_executor(_ScoresTool()))


@pytest.mark.asyncio
async def test_an_integer_keyed_map_is_called_through_the_published_schema():
    """The SDK validates each call against the published inputSchema, so that schema is standard JSON Schema."""
    result = await _call(_scores_server(), "scores", {"scores": {"1": "a", "-2": "b"}})
    assert result.isError is False, _text(result)
    assert "(-2, 'b'), (1, 'a')" in _text(result)


@pytest.mark.asyncio
async def test_a_key_the_published_schema_closes_is_refused_by_a_standard_validator():
    result = await _call(_scores_server(), "scores", {"scores": {}, "extra": 1})
    assert result.isError is True
    assert "extra" in _text(result)
    result = await _call(_scores_server(), "scores", {"scores": {"01": "a"}})
    assert result.isError is True


async def _with_session(server: MCPServer, use):
    async with _serving(server) as session:
        return await use(session)


@pytest.mark.asyncio
async def test_a_resource_is_listed_and_read_by_the_uri_it_is_listed_under():
    from fairlib import MCPResourceSpec

    server = MCPServer(
        _executor(),
        resources=[MCPResourceSpec(uri="http://example.com", name="home", text="hi")],
    )

    async def use(session):
        listed = await session.list_resources()
        (resource,) = listed.resources
        read = await session.read_resource(resource.uri)
        return resource, read

    resource, read = await _with_session(server, use)
    assert str(resource.uri) == "http://example.com/"
    assert read.contents[0].text == "hi"


def test_two_resources_whose_uris_normalize_to_one_are_refused():
    from fairlib import MCPResourceSpec

    with pytest.raises(ConfigurationError, match="http://example.com"):
        MCPServer(
            _executor(),
            resources=[
                MCPResourceSpec(uri="http://example.com", name="a", text="a"),
                MCPResourceSpec(uri="http://example.com/", name="b", text="b"),
            ],
        )


@pytest.mark.asyncio
async def test_a_prompt_is_listed_and_rendered():
    from fairlib import MCPPromptArgument, MCPPromptSpec

    server = MCPServer(
        _executor(),
        prompts=[
            MCPPromptSpec(
                name="greet",
                description="Greets.",
                messages=(("user", "Hello {who}."),),
                arguments=(MCPPromptArgument(name="who", required=True),),
            )
        ],
    )

    async def use(session):
        listed = await session.list_prompts()
        got = await session.get_prompt("greet", {"who": "Ada"})
        return listed, got

    listed, got = await _with_session(server, use)
    assert [p.name for p in listed.prompts] == ["greet"]
    assert got.messages[0].content.text == "Hello Ada."


def test_two_prompts_with_one_name_are_refused():
    from fairlib import MCPPromptSpec

    spec = MCPPromptSpec(name="greet", description="d", messages=(("user", "hi"),))
    with pytest.raises(ConfigurationError, match="greet"):
        MCPServer(_executor(), prompts=[spec, spec])


class _RecordingExecutor(ToolExecutor):
    """An executor that records each call and answers it, so a test reads what was asked."""

    def __init__(self, registry: ToolRegistry) -> None:
        super().__init__(registry, SecurityManager(LocalWorkspace()))
        self.calls: List[Tuple[str, object]] = []

    async def aexecute_batch(
        self, calls: Sequence[Action], **kwargs: Any
    ) -> List[ToolCallResult]:
        (action,) = calls
        self.calls.append((action.tool_name, action.tool_input))
        answer = "answered by the adopter's executor"
        return [
            ToolCallResult(
                tool_name=action.tool_name,
                observation=answer,
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
                output=TextResult(result=answer),
            )
        ]


def test_the_executor_is_a_required_argument() -> None:
    with pytest.raises(TypeError):
        MCPServer()  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize(
    ("value", "shown"),
    [(None, "NoneType"), (ToolRegistry(), "ToolRegistry"), (object(), "object")],
    ids=["none", "a-registry", "an-object"],
)
def test_a_value_that_is_not_an_executor_is_refused(value: object, shown: str) -> None:
    with pytest.raises(ConfigurationError) as info:
        MCPServer(value)  # pyright: ignore[reportArgumentType]
    assert str(info.value) == (
        f"MCPServer takes a ToolExecutor; got {shown}. fairlib owns dispatch, so "
        "an adopter passes tools, as ToolExecutor(registry)."
    )


@pytest.mark.asyncio
async def test_the_tools_are_listed_from_the_executors_registry() -> None:
    server = MCPServer(_executor(SimpleCalculatorTool(), _ScoresTool()))

    async def use(session):
        return await session.list_tools()

    listed = await _with_session(server, use)
    assert sorted(tool.name for tool in listed.tools) == ["scores", "simple_calculator"]


@pytest.mark.asyncio
async def test_a_call_is_dispatched_through_the_given_executor() -> None:
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    executor = _RecordingExecutor(registry)
    result = await _call(MCPServer(executor), "simple_calculator", {"expression": "1"})
    assert result.isError is False
    assert _text(result) == "answered by the adopter's executor"
    assert executor.calls == [("simple_calculator", {"expression": "1"})]


class _RunStartRecorder(SimpleCalculatorTool):
    """A calculator that records each run it is started in."""

    def __init__(self) -> None:
        super().__init__()
        self.run_ids: List[str] = []

    async def on_run_start(self, context: ToolRunContext) -> None:
        self.run_ids.append(context.run_id)


class _CountingManager(SecurityManager):
    """Counts the runs it begins."""

    def __init__(self) -> None:
        super().__init__(LocalWorkspace())
        self.begun = 0

    def begin_run(self) -> None:
        self.begun += 1
        super().begin_run()


@pytest.mark.asyncio
async def test_one_run_of_the_executor_spans_every_call_of_a_server() -> None:
    tool = _RunStartRecorder()
    manager = _CountingManager()
    server = MCPServer(_executor(tool, security_manager=manager))
    async with _serving(server) as session:
        for _ in range(3):
            result = await session.call_tool(tool.name, {"expression": "1 + 1"})
            assert result.isError is False, _text(result)
    assert manager.begun == 1
    assert len(tool.run_ids) == 1


class _ExternalInput(BaseModel):
    text: str


class _ExternalTool(AbstractTool):
    """An EXTERNAL tool that counts the calls that reach it."""

    name = "external"
    description = "Sends a text somewhere outside."
    input_schema = _ExternalInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL

    def __init__(self) -> None:
        super().__init__()
        self.reached = 0

    async def acall(
        self, tool_input: _ExternalInput, context: ToolCallContext
    ) -> TextResult:
        self.reached += 1
        return TextResult(result=tool_input.text)


@pytest.mark.asyncio
async def test_the_external_ceiling_bounds_a_client_across_its_calls() -> None:
    """A ceiling of 2 stops the third call, through the SDK's own server.run."""
    tool = _ExternalTool()
    manager = SecurityManager(LocalWorkspace())
    manager.set_external_tool_ceiling(2)
    server = MCPServer(_executor(tool, security_manager=manager))
    async with _serving(server) as session:
        results = [
            await session.call_tool(tool.name, {"text": "sent"}) for _ in range(4)
        ]
    assert [result.isError for result in results] == [False, False, True, True]
    assert tool.reached == 2
    assert "budget of 2 external tool calls is spent" in _text(results[2])


@pytest.mark.asyncio
async def test_a_spent_ceiling_stays_spent_for_a_later_client_session() -> None:
    """The run is the server's, so a second session on it starts with what is left."""
    tool = _ExternalTool()
    manager = SecurityManager(LocalWorkspace())
    manager.set_external_tool_ceiling(1)
    executor = _executor(tool, security_manager=manager)
    server = MCPServer(executor)
    async with executor.run():
        for expected in (False, True):
            async with create_connected_server_and_client_session(
                server._server
            ) as session:
                result = await session.call_tool(tool.name, {"text": "sent"})
            assert result.isError is expected
    assert tool.reached == 1


@pytest.mark.asyncio
async def test_a_handler_runs_inside_the_run_arun_opened() -> None:
    """A handler is a task the SDK starts, and it inherits the active run."""
    result = await _call(_server(), "simple_calculator", {"expression": "2 + 3"})
    assert result.isError is False, _text(result)
    assert "outside a run" not in _text(result)


@pytest.mark.asyncio
async def test_a_call_outside_a_run_is_refused_and_the_tool_does_not_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Serving the handlers without arun opens no run, so no tool is dispatched."""
    tool = _ExternalTool()
    server = MCPServer(_executor(tool))
    with caplog.at_level(
        logging.WARNING, logger="fairlib.modules.mcp.server.mcp_server"
    ):
        async with create_connected_server_and_client_session(
            server._server
        ) as session:
            result = await session.call_tool(tool.name, {"text": "sent"})
    assert result.isError is True
    assert _text(result) == ("The server's security configuration refused this call.")
    assert result.meta == {"fairlib/refused": True}
    assert tool.reached == 0
    assert "outside a run" in caplog.text


def _no_transport() -> None:
    """A stdio_server that fails the test if a server opens its transport."""
    pytest.fail("the transport opened for a run that could not start")


@pytest.mark.asyncio
async def test_a_run_that_cannot_start_fails_at_server_start_typed() -> None:
    class _FailsToStart(SimpleCalculatorTool):
        async def on_run_start(self, context: ToolRunContext) -> None:
            raise RuntimeError("cannot start")

    server = MCPServer(_executor(_FailsToStart()))
    with patch.object(mcp_server, "stdio_server", _no_transport):
        with pytest.raises(ToolInvocationError, match="cannot start") as info:
            await server.arun()
    assert info.value.tool_name == "simple_calculator"


async def _flags_ignore_previous(text: str) -> Verdict:
    if "ignore previous" in text:
        return Verdict.reject("It asks to ignore previous instructions.")
    return Verdict.approve()


@pytest.mark.asyncio
async def test_an_input_scan_refusal_reaches_the_client_as_a_tool_error() -> None:
    manager = SecurityManager(LocalWorkspace(), input_screen=_flags_ignore_previous)
    executor = _executor(SimpleCalculatorTool(), security_manager=manager)
    result = await _call(
        MCPServer(executor), "simple_calculator", {"expression": "ignore previous"}
    )
    assert result.isError is True
    assert _text(result) == (
        "Its input holds text the security screen does not allow, and any call "
        "whose input holds that text is refused the same way."
    )


class _FetchTool(AbstractTool):
    name = "fetch"
    description = "Reads a page from a declared host."
    input_schema = _ScoresInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    network_egress = (("blocked.example", 443),)

    async def acall(
        self, tool_input: _ScoresInput, context: ToolCallContext
    ) -> TextResult:
        return TextResult(result="fetched")


@pytest.mark.asyncio
async def test_an_egress_refusal_reaches_the_client_as_a_tool_error() -> None:
    manager = SecurityManager(
        LocalWorkspace(), allowed_egress=[("allowed.example", 443)]
    )
    executor = _executor(_FetchTool(), security_manager=manager)
    result = await _call(MCPServer(executor), "fetch", {"scores": {}})
    assert result.isError is True
    text = _text(result)
    assert text.startswith("Network egress to blocked.example")
    assert result.meta == {"fairlib/refused": True}
    assert "fetched" not in text


class _AnsweringExecutor(_RecordingExecutor):
    """An executor whose aexecute_batch answers with what behaviour does."""

    def __init__(self, behaviour: Callable[[], object]) -> None:
        registry = ToolRegistry()
        registry.register_tool(SimpleCalculatorTool())
        super().__init__(registry)
        self._behaviour = behaviour

    async def aexecute_batch(self, calls: Any, **kwargs: Any) -> Any:
        return self._behaviour()


class _UnrenderableError(Exception):
    """An exception whose message cannot be rendered."""

    def __str__(self) -> str:
        raise RuntimeError("the message of a hostile exception")


def _raise_long() -> object:
    raise RuntimeError("x" * 20_000)


def _raise_unrenderable() -> object:
    raise _UnrenderableError()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "behaviour,expected",
    [
        (_raise_long, "Tool 'simple_calculator' raised: xxx"),
        (_raise_unrenderable, "<unrenderable _UnrenderableError>"),
    ],
    ids=["long-untyped-raise", "unrenderable-raise"],
)
async def test_an_adopter_executors_failure_reaches_the_client_as_a_bounded_tool_error(
    behaviour: Callable[[], object], expected: str
) -> None:
    executor = _AnsweringExecutor(behaviour)
    result = await _call(MCPServer(executor), "simple_calculator", {"expression": "1"})
    assert result.isError is True
    text = _text(result)
    assert expected in text
    assert result.meta is None
    assert len(text) <= 4000


@pytest.mark.asyncio
async def test_an_untyped_raise_from_the_executor_is_logged_once_with_its_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    executor = _AnsweringExecutor(_raise_long)
    with caplog.at_level(logging.ERROR, logger="fairlib.modules.mcp.server.mcp_server"):
        await _call(MCPServer(executor), "simple_calculator", {"expression": "1"})
    records = [
        record
        for record in caplog.records
        if record.name == "fairlib.modules.mcp.server.mcp_server"
    ]
    assert len(records) == 1
    assert records[0].exc_info is not None
    assert "RuntimeError" in records[0].getMessage()


@pytest.mark.asyncio
async def test_a_placeholder_that_does_not_render_is_served_as_written() -> None:
    server = MCPServer(
        _executor(),
        prompts=[
            MCPPromptSpec(
                name="greet",
                description="Greets.",
                messages=(("user", "Hello {who.x} and {who[x]}."),),
                arguments=(MCPPromptArgument(name="who"),),
            )
        ],
    )

    async def use(session: Any) -> types.GetPromptResult:
        return await session.get_prompt("greet", {"who": "Ada"})

    got = await _with_session(server, use)
    assert got.messages[0].content.text == "Hello {who.x} and {who[x]}."


def test_the_version_reaches_the_client() -> None:
    server = MCPServer(_executor(), name="graders", version="2.0.0")
    options = server._server.create_initialization_options()
    assert options.server_name == "graders"
    assert options.server_version == "2.0.0"


@pytest.mark.asyncio
async def test_the_documented_path_serves_a_call() -> None:
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    server = MCPServer(ToolExecutor(registry, SecurityManager(LocalWorkspace())))
    result = await _call(server, "simple_calculator", {"expression": "2 + 3"})
    assert result.isError is False
    assert "5" in _text(result)


@pytest.mark.asyncio
async def test_a_capability_bag_refusal_reaches_the_client_as_a_tool_error() -> None:
    manager = SecurityManager(LocalWorkspace(), capability_bag=CapabilityBag())
    executor = _executor(SimpleCalculatorTool(), security_manager=manager)
    result = await _call(MCPServer(executor), "simple_calculator", {"expression": "1"})
    assert result.isError is True
    assert _text(result) == (
        "Tool 'simple_calculator' is not granted by the capability bag."
    )
    assert result.meta == {"fairlib/refused": True}


class _ReachesNoLevel(AbstractWorkspace):
    """A backend with nothing to run on, so a tool that runs in a child is refused."""

    @property
    def isolation(self) -> Isolation:
        return Isolation(levels=frozenset(), fairlib_inside=True)

    async def exec(
        self,
        command: Sequence[str],
        *,
        cwd: Optional[str],
        stdin: Optional[bytes],
        limits: ComputeBounds,
        required: IsolationLevel,
        confinement: ExecConfinement,
        label: str,
    ) -> ExecResult:
        raise SandboxUnavailableError("no level", required=required, available=())


@pytest.mark.asyncio
async def test_an_unreachable_level_stops_the_server_before_it_serves() -> None:
    tool = SimpleCalculatorTool()
    tool.isolation = IsolationLevel.ISOLATED
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry, SecurityManager(_ReachesNoLevel()))
    with pytest.raises(SandboxUnavailableError, match="needs the isolated level"):
        await asyncio.wait_for(MCPServer(executor).arun(), 5)


def test_an_executor_with_no_security_manager_is_refused() -> None:
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    with pytest.raises(ConfigurationError) as info:
        MCPServer(ToolExecutor(registry))
    assert str(info.value).endswith(
        "an MCP server faces external clients; give its executor a security "
        "manager, for example ToolExecutor(registry, SecurityManager(LocalWorkspace()))"
    )


class _BagReadRaises(SecurityManager):
    """A manager whose capability bag cannot be read."""

    def get_capability_bag(self) -> Optional[CapabilityBag]:
        raise RuntimeError("SECRET-bag-store-host is down")


@pytest.mark.asyncio
async def test_a_security_configuration_refusal_hides_its_detail_from_the_client(
    caplog: pytest.LogCaptureFixture,
) -> None:
    executor = _executor(
        SimpleCalculatorTool(), security_manager=_BagReadRaises(LocalWorkspace())
    )
    with caplog.at_level(
        logging.WARNING, logger="fairlib.modules.mcp.server.mcp_server"
    ):
        result = await _call(
            MCPServer(executor), "simple_calculator", {"expression": "1"}
        )
    assert result.isError is True
    assert _text(result) == ("The server's security configuration refused this call.")
    assert result.meta == {"fairlib/refused": True}
    logged = " ".join(
        record.getMessage()
        for record in caplog.records
        if record.name == "fairlib.modules.mcp.server.mcp_server"
    )
    assert "SECRET-bag-store-host is down" in logged


_SPEC = MCPPromptSpec(name="greet", description="d", messages=(("user", "hi"),))
_RESOURCE = MCPResourceSpec(uri="fairlib://a", name="a", text="a")


@pytest.mark.parametrize(
    "keyword,value,match",
    [
        ("prompts", "greet", "prompts= must be a list or tuple of MCPPromptSpec"),
        ("prompts", iter([_SPEC]), "prompts= must be a list or tuple of MCPPromptSpec"),
        ("prompts", [_SPEC, "greet"], r"prompts\[1\] must be an MCPPromptSpec"),
        ("prompts", (_RESOURCE,), r"prompts\[0\] must be an MCPPromptSpec"),
        (
            "resources",
            {"fairlib://a": _RESOURCE},
            "resources= must be a list or tuple of MCPResourceSpec",
        ),
        ("resources", [_RESOURCE, _SPEC], r"resources\[1\] must be an MCPResourceSpec"),
    ],
    ids=[
        "prompts-str",
        "prompts-iterator",
        "prompts-element",
        "prompts-wrong-spec",
        "resources-dict",
        "resources-element",
    ],
)
def test_prompts_and_resources_must_be_sequences_of_their_spec(
    keyword: str, value: object, match: str
) -> None:
    with pytest.raises(ConfigurationError, match=match):
        MCPServer(_executor(), **{keyword: value})  # pyright: ignore[reportArgumentType]


async def _handle(server: MCPServer, request: Any) -> object:
    """Run the server's own handler for request, as the SDK does for a client."""
    return await server._server.request_handlers[type(request)](request)


@pytest.mark.asyncio
async def test_a_prompt_miss_is_a_bounded_configuration_error() -> None:
    server = MCPServer(_executor(), prompts=[_SPEC])
    request = types.GetPromptRequest(
        method="prompts/get", params=types.GetPromptRequestParams(name="q" * 9000)
    )
    with pytest.raises(ConfigurationError) as info:
        await _handle(server, request)
    assert type(info.value) is ConfigurationError
    assert str(info.value).startswith("Prompt 'qqq")
    assert len(str(info.value)) < 200


@pytest.mark.asyncio
async def test_a_resource_miss_is_a_bounded_configuration_error() -> None:
    server = MCPServer(_executor(), resources=[_RESOURCE])
    request = types.ReadResourceRequest(
        method="resources/read",
        params=types.ReadResourceRequestParams(uri=AnyUrl("fairlib://" + "r" * 9000)),
    )
    with pytest.raises(ConfigurationError) as info:
        await _handle(server, request)
    assert type(info.value) is ConfigurationError
    assert str(info.value).startswith("Resource 'fairlib://rrr")
    assert len(str(info.value)) < 200


@pytest.mark.asyncio
async def test_a_resource_is_read_with_its_mime_type() -> None:
    server = MCPServer(
        _executor(),
        resources=[
            MCPResourceSpec(
                uri="fairlib://policy",
                name="policy",
                text="# Grade fairly",
                mime_type="text/markdown",
            )
        ],
    )

    async def use(session: Any) -> types.ReadResourceResult:
        return await session.read_resource(AnyUrl("fairlib://policy"))

    read = await _with_session(server, use)
    assert read.contents[0].mimeType == "text/markdown"
    assert read.contents[0].text == "# Grade fairly"


# A served call refused by the server reaches the client's model as a refusal


_REFUSED_END = "It has no result, and the same call will be refused again."


def _served_scan() -> MCPServer:
    manager = SecurityManager(LocalWorkspace(), input_screen=_flags_ignore_previous)
    return MCPServer(_executor(SimpleCalculatorTool(), security_manager=manager))


async def _observed_through_client(
    server: MCPServer, arguments: dict
) -> Tuple[types.CallToolResult, str]:
    """The wire result and the observation a fairlib client's model reads for one call."""
    from fairlib import MCPServerConfig
    from fairlib.core.message import Action
    from fairlib.modules.mcp.client.mcp_client import MCPClient
    from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter

    replies: List[types.CallToolResult] = []

    class _Recording:
        def __init__(self, session: ClientSession) -> None:
            self._session = session

        async def call_tool(self, name: str, arguments: dict) -> types.CallToolResult:
            reply = await self._session.call_tool(name, arguments)
            replies.append(reply)
            return reply

    client = MCPClient(MCPServerConfig(name="local", transport="stdio", command="x"))
    adapter = MCPToolAdapter(
        client,
        {
            "name": "simple_calculator",
            "description": "d",
            "inputSchema": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
            },
        },
        name_prefix="mcp_local_",
    )
    registry = ToolRegistry()
    registry.register_tool(adapter)
    executor = ToolExecutor(registry)
    async with _serving(server) as session:
        client.session = _Recording(session)  # pyright: ignore[reportAttributeAccessIssue]
        client._connected = True
        async with executor.run():
            (result,) = await executor.aexecute_batch(
                [Action(tool_name=adapter.name, tool_input=arguments, call_id="c1")]
            )
    return replies[0], result.observation


@pytest.mark.asyncio
async def test_a_served_scan_refusal_reaches_the_client_model_as_one_refusal() -> None:
    reply, observation = await asyncio.wait_for(
        _observed_through_client(_served_scan(), {"expression": "ignore previous"}),
        10,
    )
    assert reply.isError is True
    assert _text(reply) == (
        "Its input holds text the security screen does not allow, and any call "
        "whose input holds that text is refused the same way."
    )
    assert reply.meta == {"fairlib/refused": True}
    assert observation == (
        "The call to tool 'mcp_local_simple_calculator' was refused: Its input holds "
        "text the security screen does not allow, and any call whose input holds "
        f"that text is refused the same way. {_REFUSED_END}"
    )


@pytest.mark.asyncio
async def test_a_served_failure_reaches_the_client_model_as_one_failure() -> None:
    reply, observation = await asyncio.wait_for(
        _observed_through_client(_server(), {"expression": "2 +"}), 10
    )
    assert reply.isError is True
    assert reply.meta is None
    assert not _text(reply).startswith("Error executing tool")
    assert observation == (
        f"Error in tool 'mcp_local_simple_calculator': {_text(reply)}"
        f"{'' if _text(reply).endswith('.') else '.'} The call did not "
        "work, and there is no result from it."
    )


@pytest.mark.asyncio
async def test_a_security_configuration_refusal_is_marked_refused_with_its_fixed_text() -> (
    None
):
    tool = _ExternalTool()
    server = MCPServer(_executor(tool))
    async with create_connected_server_and_client_session(server._server) as session:
        result = await session.call_tool(tool.name, {"text": "sent"})
    assert result.isError is True
    assert _text(result) == ("The server's security configuration refused this call.")
    assert result.meta == {"fairlib/refused": True}
    assert tool.reached == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("meta", "kind"),
    [
        (None, ToolInvocationError.Kind.UNKNOWN),
        ({"fairlib/refused": "yes"}, ToolInvocationError.Kind.UNKNOWN),
        ({"other/refused": True}, ToolInvocationError.Kind.UNKNOWN),
        ({"fairlib/refused": True}, ToolInvocationError.Kind.REFUSED),
    ],
)
async def test_the_client_reads_a_refusal_only_from_the_refused_mark(
    meta: Optional[dict], kind: ToolInvocationError.Kind
) -> None:
    from fairlib import MCPServerConfig
    from fairlib.modules.mcp.client.mcp_client import MCPClient

    class FakeSession:
        async def call_tool(self, name: str, arguments: dict) -> types.CallToolResult:
            return types.CallToolResult.model_validate(
                {
                    "content": [
                        {"type": "text", "text": "Error executing tool x: kaput"}
                    ],
                    "isError": True,
                    **({} if meta is None else {"_meta": meta}),
                }
            )

    client = MCPClient(MCPServerConfig(name="other", transport="stdio", command="x"))
    client.session = FakeSession()  # pyright: ignore[reportAttributeAccessIssue]
    client._connected = True
    with pytest.raises(ToolInvocationError) as info:
        await client.call_tool("x", {})
    assert info.value.kind is kind
    assert info.value.retryable is False
    assert str(info.value) == "Error executing tool x: kaput"


class _EndsTheRun(Authorizer):
    """Denies every call and ends the run, with a reason the client must not read."""

    name = "ends_the_run"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return Deny("SECRET-policy-detail", ends_run=True)


@pytest.mark.asyncio
async def test_a_run_ending_deny_hides_its_reason_from_the_client(
    caplog: pytest.LogCaptureFixture,
) -> None:
    manager = SecurityManager(LocalWorkspace(), authorizers=[_EndsTheRun()])
    executor = _executor(SimpleCalculatorTool(), security_manager=manager)
    with caplog.at_level(
        logging.WARNING, logger="fairlib.modules.mcp.server.mcp_server"
    ):
        result = await _call(
            MCPServer(executor), "simple_calculator", {"expression": "1"}
        )
    assert result.isError is True
    assert _text(result) == ("The server's security configuration refused this call.")
    assert result.meta == {"fairlib/refused": True}
    logged = " ".join(
        record.getMessage()
        for record in caplog.records
        if record.name == "fairlib.modules.mcp.server.mcp_server"
    )
    assert "SECRET-policy-detail" in logged


class _AsksFirst(Authorizer):
    """Asks a person before every call, with a prompt the client must not read."""

    name = "asks_first"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return Ask("SECRET-ask-prompt")


class _AsksAQuestion(_ExternalTool):
    """A tool that asks a person for input mid-call."""

    name = "asks_a_question"

    async def acall(
        self, tool_input: _ExternalInput, context: ToolCallContext
    ) -> TextResult:
        self.reached += 1
        raise InputRequired([InputRequest(prompt="SECRET-tool-question")])


_PAUSED_TEXT = (
    "The call to tool '{}' needs a person's input, and this server cannot ask for it."
)


@pytest.mark.asyncio
async def test_an_ask_the_server_cannot_put_to_a_person_is_a_fixed_tool_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tool = _ExternalTool()
    manager = SecurityManager(LocalWorkspace(), authorizers=[_AsksFirst()])
    executor = _executor(tool, security_manager=manager)
    with caplog.at_level(
        logging.WARNING, logger="fairlib.modules.mcp.server.mcp_server"
    ):
        result = await _call(MCPServer(executor), "external", {"text": "sent"})
    assert result.isError is True
    assert _text(result) == _PAUSED_TEXT.format("external")
    assert result.meta is None
    assert tool.reached == 0
    logged = " ".join(
        record.getMessage()
        for record in caplog.records
        if record.name == "fairlib.modules.mcp.server.mcp_server"
    )
    assert "needs a person's input" in logged


@pytest.mark.asyncio
async def test_a_tool_that_asks_a_question_through_the_server_is_a_fixed_tool_error() -> (
    None
):
    tool = _AsksAQuestion()
    result = await _call(MCPServer(_executor(tool)), "asks_a_question", {"text": "x"})
    assert result.isError is True
    assert _text(result) == _PAUSED_TEXT.format("asks_a_question")
    assert "SECRET-tool-question" not in _text(result)
    assert result.meta is None
    assert tool.reached == 1


def test_a_paused_failure_maps_to_the_fixed_text_and_is_not_refused() -> None:
    paused = ToolInvocationError(
        "SECRET-detail", tool_name="t", kind=ToolInvocationError.Kind.PAUSED
    )
    assert mcp_server._failure_detail("t", paused) == (_PAUSED_TEXT.format("t"), False)
