# <NOT_REVIEWED>
# test_mcp_server.py
"""Tests for the MCP server's tool-call results."""

import pytest

pytest.importorskip("mcp")

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from mcp import types
from pydantic import AnyUrl, BaseModel

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry
from fairlib.core.mcp_specs import MCPPromptArgument, MCPPromptSpec, MCPResourceSpec
from fairlib.core.message import Action
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.types import SideEffect, TextResult, ToolCallResult
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.mcp.server.mcp_server import MCPServer
from fairlib.modules.security.basic_security_manager import BasicSecurityManager


async def _call(server: MCPServer, name: str, arguments: dict) -> types.CallToolResult:
    """Call a server tool as an MCP client does, over in-memory streams."""
    from mcp.shared.memory import create_connected_server_and_client_session

    async with create_connected_server_and_client_session(server._server) as session:
        return await session.call_tool(name, arguments)


def _executor(
    *tools: AbstractTool, security_manager: Optional[AbstractSecurityManager] = None
) -> ToolExecutor:
    """A ToolExecutor over a registry of the given tools, under security_manager
    or, when it is None, a default BasicSecurityManager."""
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    if security_manager is None:
        security_manager = BasicSecurityManager()
    return ToolExecutor(registry, security_manager)


def _server() -> MCPServer:
    return MCPServer(_executor(SafeCalculatorTool()))


class _UnavailableRegistry(ToolRegistry):
    """A registry whose lookup by name fails with a typed error of its own."""

    def get_by_name(self, name: str) -> AbstractTool:
        raise ConfigurationError("the tool store is unavailable: " + "z" * 10_000)


@pytest.mark.asyncio
async def test_successful_call_is_not_an_error():
    result = await _call(_server(), "safe_calculator", {"expression": "2 + 3"})
    assert result.isError is False
    assert "5" in result.content[0].text


@pytest.mark.asyncio
async def test_failed_call_is_reported_as_a_protocol_error():
    result = await _call(_server(), "safe_calculator", {"expression": "2 +"})
    assert result.isError is True
    assert result.content[0].text.startswith("Error executing tool 'safe_calculator'")


@pytest.mark.asyncio
async def test_unknown_tool_is_reported_as_a_protocol_error():
    result = await _call(_server(), "no_such_tool", {})
    assert result.isError is True
    assert "no_such_tool" in result.content[0].text


@pytest.mark.asyncio
async def test_a_typed_registry_failure_is_a_protocol_error():
    registry = _UnavailableRegistry()
    registry.register_tool(SafeCalculatorTool())
    result = await _call(
        MCPServer(ToolExecutor(registry, BasicSecurityManager())),
        "safe_calculator",
        {"expression": "2 + 3"},
    )
    assert result.isError is True
    text = result.content[0].text
    assert text.startswith(
        "Error executing tool 'safe_calculator': Tool 'safe_calculator' raised: "
        "the tool store is unavailable"
    )
    assert len(text) <= 4000
    assert text.endswith("...")


@pytest.mark.asyncio
async def test_error_text_is_bounded():
    expression = "1 +" + " (" * 20_000
    result = await _call(_server(), "safe_calculator", {"expression": expression})
    assert result.isError is True
    text = result.content[0].text
    assert len(text) <= 4000
    assert text.endswith("...")


async def _call_through_client(name: str, arguments: dict):
    """Call a fairlib server tool from a fairlib client over in-memory streams."""
    from mcp.shared.memory import create_connected_server_and_client_session

    from fairlib import MCPServerConfig
    from fairlib.modules.mcp.client.mcp_client import MCPClient

    client = MCPClient(MCPServerConfig(name="local", transport="stdio", command="x"))
    async with create_connected_server_and_client_session(_server()._server) as session:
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
    assert "5" in await _call_through_client("safe_calculator", {"expression": "2+3"})


@pytest.mark.asyncio
async def test_client_raises_typed_on_a_server_reported_tool_error():
    from fairlib.core.errors import ToolInvocationError

    outcome = await _call_through_client("safe_calculator", {"expression": "2 +"})
    assert type(outcome) is ToolInvocationError
    assert outcome.tool_name == "safe_calculator"
    assert "Could not evaluate" in str(outcome)


@pytest.mark.asyncio
async def test_client_bounds_a_server_reported_error_text():
    from fairlib import MCPServerConfig
    from fairlib.core.errors import ToolInvocationError
    from fairlib.modules.mcp.client.mcp_client import MCPClient

    class FakeSession:
        async def call_tool(self, name, arguments):
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="x" * 50_000)],
                isError=True,
            )

    client = MCPClient(MCPServerConfig(name="evil", transport="stdio", command="x"))
    client.session = FakeSession()
    client._connected = True
    with pytest.raises(ToolInvocationError) as info:
        await client.call_tool("render", {})
    assert len(str(info.value)) < 5_000
    assert len(info.value.raw_output) <= 4_000


class _ScoresInput(BaseModel):
    scores: Dict[int, str]


class _ScoresTool(AbstractTool):
    name = "scores"
    description = "Echoes a map of scores."
    input_schema = _ScoresInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _ScoresInput) -> TextResult:
        return TextResult(result=repr(sorted(tool_input.scores.items())))


def _scores_server() -> MCPServer:
    return MCPServer(_executor(_ScoresTool()))


@pytest.mark.asyncio
async def test_an_integer_keyed_map_is_called_through_the_published_schema():
    """The SDK validates each call against the published inputSchema, so that schema is standard JSON Schema."""
    result = await _call(_scores_server(), "scores", {"scores": {"1": "a", "-2": "b"}})
    assert result.isError is False, result.content[0].text
    assert "(-2, 'b'), (1, 'a')" in result.content[0].text


@pytest.mark.asyncio
async def test_a_key_the_published_schema_closes_is_refused_by_a_standard_validator():
    result = await _call(_scores_server(), "scores", {"scores": {}, "extra": 1})
    assert result.isError is True
    assert "extra" in result.content[0].text
    result = await _call(_scores_server(), "scores", {"scores": {"01": "a"}})
    assert result.isError is True


async def _with_session(server: MCPServer, use):
    from mcp.shared.memory import create_connected_server_and_client_session

    async with create_connected_server_and_client_session(server._server) as session:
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


class _RecordingExecutor(AbstractToolExecutor):
    """An executor of the adopter's own: it records each call and answers it."""

    def __init__(self, registry: AbstractToolRegistry) -> None:
        self._registry = registry
        self.security_manager = BasicSecurityManager()
        self.calls: List[Tuple[str, object]] = []

    @property
    def tool_registry(self) -> AbstractToolRegistry:
        return self._registry

    async def aexecute(self, tool_name: str, tool_input: object) -> str:
        self.calls.append((tool_name, tool_input))
        return "answered by the adopter's executor"

    async def aexecute_batch(
        self,
        calls: Sequence[Action],
        *,
        step: Optional[int] = None,
        call_indices: Optional[Sequence[int]] = None,
        original_batch_size: Optional[int] = None,
    ) -> List[ToolCallResult]:
        raise NotImplementedError


class _RegistryReadsAs(_RecordingExecutor):
    """An executor whose tool_registry answers with a value it is given."""

    def __init__(self, answer: Any) -> None:
        super().__init__(ToolRegistry())
        self._answer = answer

    @property
    def tool_registry(self) -> AbstractToolRegistry:
        return self._answer


class _RegistryRaises(_RecordingExecutor):
    """An executor whose tool_registry raises an untyped exception."""

    def __init__(self) -> None:
        super().__init__(ToolRegistry())

    @property
    def tool_registry(self) -> AbstractToolRegistry:
        raise RuntimeError("the registry is gone")


class _RegistryRaisesTyped(_RecordingExecutor):
    """An executor whose tool_registry raises a fairlib error of its own."""

    def __init__(self) -> None:
        super().__init__(ToolRegistry())

    @property
    def tool_registry(self) -> AbstractToolRegistry:
        raise ToolInvocationError("the registry is locked", tool_name="registry")


def test_a_fairlib_error_from_the_registry_read_passes_on() -> None:
    with pytest.raises(ToolInvocationError, match="the registry is locked"):
        MCPServer(_RegistryRaisesTyped())


def test_the_executor_is_a_required_argument() -> None:
    with pytest.raises(TypeError):
        MCPServer()  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "value",
    [None, ToolRegistry(), object()],
    ids=["none", "a-registry", "an-object"],
)
def test_a_value_that_is_not_an_executor_is_refused(value: object) -> None:
    with pytest.raises(ConfigurationError, match="AbstractToolExecutor") as info:
        MCPServer(value)
    assert str(info.value).endswith(
        "; wrap a registry in one, for example "
        "MCPServer(ToolExecutor(registry, BasicSecurityManager()))"
    )


@pytest.mark.parametrize(
    "executor",
    [_RegistryReadsAs(None), _RegistryReadsAs(object()), _RegistryRaises()],
    ids=["none", "an-object", "raises"],
)
def test_an_executor_whose_registry_is_not_a_registry_is_refused(
    executor: AbstractToolExecutor,
) -> None:
    with pytest.raises(ConfigurationError, match="tool_registry"):
        MCPServer(executor)


@pytest.mark.asyncio
async def test_the_tools_are_listed_from_the_executors_registry() -> None:
    server = MCPServer(_executor(SafeCalculatorTool(), _ScoresTool()))

    async def use(session):
        return await session.list_tools()

    listed = await _with_session(server, use)
    assert sorted(tool.name for tool in listed.tools) == ["safe_calculator", "scores"]


@pytest.mark.asyncio
async def test_a_call_is_dispatched_through_the_given_executor() -> None:
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    executor = _RecordingExecutor(registry)
    result = await _call(MCPServer(executor), "safe_calculator", {"expression": "1"})
    assert result.isError is False
    assert result.content[0].text == "answered by the adopter's executor"
    assert executor.calls == [("safe_calculator", {"expression": "1"})]


@pytest.mark.asyncio
async def test_an_input_scan_refusal_reaches_the_client_as_a_tool_error() -> None:
    manager = BasicSecurityManager(patterns=[re.compile("ignore previous")])
    executor = _executor(SafeCalculatorTool(), security_manager=manager)
    result = await _call(
        MCPServer(executor), "safe_calculator", {"expression": "ignore previous"}
    )
    assert result.isError is True
    assert result.content[0].text == (
        "Error executing tool 'safe_calculator': "
        "Input validation failed for tool 'safe_calculator'."
    )


class _FetchTool(AbstractTool):
    name = "fetch"
    description = "Reads a page from a declared host."
    input_schema = _ScoresInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    network_egress = (("blocked.example", 443),)

    async def acall(self, tool_input: _ScoresInput) -> TextResult:
        return TextResult(result="fetched")


@pytest.mark.asyncio
async def test_an_egress_refusal_reaches_the_client_as_a_tool_error() -> None:
    manager = BasicSecurityManager(allowed_egress=[("allowed.example", 443)])
    executor = _executor(_FetchTool(), security_manager=manager)
    result = await _call(MCPServer(executor), "fetch", {"scores": {}})
    assert result.isError is True
    text = result.content[0].text
    assert text.startswith("Error executing tool 'fetch'")
    assert "blocked.example" in text
    assert "fetched" not in text


class _AnsweringExecutor(_RecordingExecutor):
    """An adopter's executor whose aexecute answers with what behaviour does."""

    def __init__(self, behaviour: Callable[[], object]) -> None:
        registry = ToolRegistry()
        registry.register_tool(SafeCalculatorTool())
        super().__init__(registry)
        self._behaviour = behaviour

    async def aexecute(self, tool_name: str, tool_input: object) -> str:
        return self._behaviour()  # type: ignore[return-value]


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
        (_raise_long, "Tool 'safe_calculator' raised: xxx"),
        (_raise_unrenderable, "<unrenderable _UnrenderableError>"),
        (lambda: None, "the executor returned a NoneType, not a str."),
    ],
    ids=["long-untyped-raise", "unrenderable-raise", "returns-none"],
)
async def test_an_adopter_executors_failure_reaches_the_client_as_a_bounded_tool_error(
    behaviour: Callable[[], object], expected: str
) -> None:
    executor = _AnsweringExecutor(behaviour)
    result = await _call(MCPServer(executor), "safe_calculator", {"expression": "1"})
    assert result.isError is True
    text = result.content[0].text
    assert text.startswith("Error executing tool 'safe_calculator': ")
    assert expected in text
    assert len(text) <= 4000


@pytest.mark.asyncio
async def test_an_untyped_raise_from_the_executor_is_logged_once_with_its_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    executor = _AnsweringExecutor(_raise_long)
    with caplog.at_level(logging.ERROR, logger="fairlib.modules.mcp.server.mcp_server"):
        await _call(MCPServer(executor), "safe_calculator", {"expression": "1"})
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
    registry.register_tool(SafeCalculatorTool())
    server = MCPServer(ToolExecutor(registry, BasicSecurityManager()))
    result = await _call(server, "safe_calculator", {"expression": "2 + 3"})
    assert result.isError is False
    assert "5" in result.content[0].text


@pytest.mark.asyncio
async def test_a_capability_bag_refusal_reaches_the_client_as_a_tool_error() -> None:
    manager = BasicSecurityManager(capability_bag=CapabilityBag())
    executor = _executor(SafeCalculatorTool(), security_manager=manager)
    result = await _call(MCPServer(executor), "safe_calculator", {"expression": "1"})
    assert result.isError is True
    assert result.content[0].text == (
        "Error executing tool 'safe_calculator': Tool 'safe_calculator' is not "
        "granted by the capability bag."
    )


class _ScanOnlyManager:
    """A duck-typed security manager: an input scan and nothing else, so it
    runs no tool in a child."""

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return True


@pytest.mark.asyncio
async def test_an_isolated_tool_the_manager_cannot_run_in_a_child_is_refused() -> None:
    tool = SafeCalculatorTool()
    tool.isolation = IsolationLevel.ISOLATED
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry, _ScanOnlyManager())  # type: ignore[arg-type]
    result = await _call(MCPServer(executor), "safe_calculator", {"expression": "1"})
    assert result.isError is True
    assert "runs in a child" in result.content[0].text
    assert "The result of" not in result.content[0].text


def test_an_executor_with_no_security_manager_is_refused() -> None:
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    with pytest.raises(ConfigurationError) as info:
        MCPServer(ToolExecutor(registry))
    assert str(info.value).endswith(
        "an MCP server faces external clients; give its executor a security "
        "manager, for example ToolExecutor(registry, BasicSecurityManager())"
    )


class _ManagerReadRaises(_RecordingExecutor):
    """An executor whose security_manager read raises what it is given."""

    def __init__(self, error: Exception) -> None:
        super().__init__(ToolRegistry())
        self._error = error

    @property
    def security_manager(self) -> Optional[AbstractSecurityManager]:  # type: ignore[override]
        raise self._error

    @security_manager.setter
    def security_manager(self, value: Optional[AbstractSecurityManager]) -> None:
        pass


def test_an_untyped_raise_reading_the_security_manager_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="security_manager") as info:
        MCPServer(_ManagerReadRaises(RuntimeError("the manager is gone")))
    assert "RuntimeError: the manager is gone" in str(info.value)


def test_a_fairlib_error_reading_the_security_manager_passes_on() -> None:
    error = ToolInvocationError("the manager is locked", tool_name="manager")
    with pytest.raises(ToolInvocationError, match="the manager is locked"):
        MCPServer(_ManagerReadRaises(error))


class _BagReadRaises(BasicSecurityManager):
    """A manager whose capability bag cannot be read."""

    def get_capability_bag(self) -> Optional[CapabilityBag]:
        raise RuntimeError("SECRET-bag-store-host is down")


@pytest.mark.asyncio
async def test_a_security_configuration_refusal_hides_its_detail_from_the_client(
    caplog: pytest.LogCaptureFixture,
) -> None:
    executor = _executor(SafeCalculatorTool(), security_manager=_BagReadRaises())
    with caplog.at_level(
        logging.WARNING, logger="fairlib.modules.mcp.server.mcp_server"
    ):
        result = await _call(
            MCPServer(executor), "safe_calculator", {"expression": "1"}
        )
    assert result.isError is True
    assert result.content[0].text == (
        "Error executing tool 'safe_calculator': refused by the server's "
        "security configuration"
    )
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
        MCPServer(_executor(), **{keyword: value})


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
        params=types.ReadResourceRequestParams(uri="fairlib://" + "r" * 9000),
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
