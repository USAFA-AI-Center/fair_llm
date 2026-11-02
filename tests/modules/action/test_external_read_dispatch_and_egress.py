# <NOT_REVIEWED>
"""EXTERNAL_READ grouping and network egress enforcement."""

import asyncio
import logging
import time
from typing import List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import pytest
from pydantic import BaseModel

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    EgressPolicyDeniedError,
    NetworkEgressDeniedError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    CapabilityDeniedEvent,
    NetworkEgressDeniedEvent,
    ToolBatchScheduledEvent,
)
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action
from fairlib.core.security_context import current_security_manager
from fairlib.core.tool_declarations import VERIFIED_NO_AGENT_SIDE_EGRESS
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, TextResult, ToolCallContext, ToolOutput
from fairlib.modules.action.tools.grading_tool import (
    GradeCodeFromRubricTool,
    GradeEssayFromRubricTool,
)
from fairlib.modules.security.basic_security_manager import BasicSecurityManager
from tests.dispatching import dispatch_batch, dispatch_one
from tests.fake_adapter import FakeAdapter


class _HostInput(BaseModel):
    host: str


class _ExternalReadTool(AbstractTool):
    description = "external read probe"
    input_schema = _HostInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    reaches_network = True
    network_egress = (("plc.local", 502),)

    async def acall(
        self, tool_input: _HostInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=tool_input.host)


class _ExternalReadA(_ExternalReadTool):
    name = "read_a"


class _ExternalReadB(_ExternalReadTool):
    name = "read_b"


def test_external_read_calls_group_in_parallel() -> None:
    registry = ToolRegistry()
    registry.register_tool(_ExternalReadA())
    registry.register_tool(_ExternalReadB())
    bus = AgentEventBus()
    scheduled: List[ToolBatchScheduledEvent] = []
    bus.subscribe(ToolBatchScheduledEvent, scheduled.append)
    ex = ToolExecutor(
        registry, parallel_read_only=True, max_parallel_tools=4, events=bus
    )
    calls = [
        Action(tool_name="read_a", tool_input={"host": "ok"}),
        Action(tool_name="read_b", tool_input={"host": "ok"}),
    ]
    results = asyncio.run(dispatch_batch(ex, calls))
    assert len(results) == 2
    assert all(r.succeeded for r in results)
    assert all(r.side_effect is SideEffect.EXTERNAL_READ for r in results)
    assert len(scheduled) == 1
    groups = scheduled[0].groups
    assert len(groups) == 1
    assert groups[0].parallel is True
    assert groups[0].side_effect == SideEffect.EXTERNAL_READ
    assert set(groups[0].tool_names) == {"read_a", "read_b"}


class _SlowReadA(_ExternalReadTool):
    name = "slow_a"

    async def acall(
        self, tool_input: _HostInput, context: ToolCallContext
    ) -> ToolOutput:
        await asyncio.sleep(0.2)
        return TextResult(result="a")


class _SlowReadB(_ExternalReadTool):
    name = "slow_b"

    async def acall(
        self, tool_input: _HostInput, context: ToolCallContext
    ) -> ToolOutput:
        await asyncio.sleep(0.2)
        return TextResult(result="b")


def test_external_read_parallel_calls_overlap_in_time() -> None:
    registry = ToolRegistry()
    registry.register_tool(_SlowReadA())
    registry.register_tool(_SlowReadB())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(
        registry, security_manager=mgr, parallel_read_only=True, max_parallel_tools=4
    )
    calls = [
        Action(tool_name="slow_a", tool_input={"host": "ok"}),
        Action(tool_name="slow_b", tool_input={"host": "ok"}),
    ]
    started = time.monotonic()
    results = asyncio.run(dispatch_batch(ex, calls))
    elapsed = time.monotonic() - started
    assert len(results) == 2
    assert all(r.succeeded for r in results)
    assert elapsed < 0.6


def test_egress_denied_when_not_allowlisted() -> None:
    registry = ToolRegistry()
    registry.register_tool(_ExternalReadA())
    mgr = BasicSecurityManager(allowed_egress=[("other.host", 80)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(dispatch_one(ex, "read_a", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED
    assert ei.value.retryable is False


def test_egress_allowed_when_on_allowlist() -> None:
    registry = ToolRegistry()
    registry.register_tool(_ExternalReadA())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    assert asyncio.run(dispatch_one(ex, "read_a", {"host": "ok"})) == "ok"


class _NoEgressManager(AbstractSecurityManager):
    def validate_input(self, input_data, schema: Optional[dict] = None) -> bool:
        return True

    def validate_network_egress(self, host: str, port: int) -> None:
        raise AssertionError("should not be called without declared egress")


def test_egress_skipped_when_manager_does_not_require_declarations() -> None:
    registry = ToolRegistry()

    class _PlainExternal(AbstractTool):
        name = "plain"
        description = "external"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL
        reaches_network = True

        async def acall(
            self, tool_input: _HostInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result="ok")

    registry.register_tool(_PlainExternal())
    ex = ToolExecutor(registry, security_manager=_NoEgressManager())
    assert asyncio.run(dispatch_one(ex, "plain", {"host": "x"})) == "ok"


def test_undeclared_external_denied_when_allowlist_configured() -> None:
    registry = ToolRegistry()

    class _PlainExternal(AbstractTool):
        name = "plain"
        description = "external without egress declaration"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL
        reaches_network = True

        async def acall(
            self, tool_input: _HostInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result="ok")

    registry.register_tool(_PlainExternal())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(dispatch_one(ex, "plain", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


class _MutatingNetworkTool(AbstractTool):
    description = "mutating network write probe"
    input_schema = _HostInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    reaches_network = True
    network_egress = (("plc.local", 502),)

    async def acall(
        self, tool_input: _HostInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result="written")


class _MutatingWrite(_MutatingNetworkTool):
    name = "mut_write"


def test_mutating_declared_egress_denied_when_not_allowlisted() -> None:
    registry = ToolRegistry()
    registry.register_tool(_MutatingWrite())
    mgr = BasicSecurityManager(allowed_egress=[("other.host", 80)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(dispatch_one(ex, "mut_write", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


def test_mutating_declared_egress_allowed_when_on_allowlist() -> None:
    registry = ToolRegistry()
    registry.register_tool(_MutatingWrite())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    assert asyncio.run(dispatch_one(ex, "mut_write", {"host": "x"})) == "written"


def test_egress_denied_via_batch_path() -> None:
    registry = ToolRegistry()
    registry.register_tool(_ExternalReadA())
    mgr = BasicSecurityManager(allowed_egress=[("other.host", 80)])
    ex = ToolExecutor(registry, security_manager=mgr)
    calls = [Action(tool_name="read_a", tool_input={"host": "x"})]
    results = asyncio.run(dispatch_batch(ex, calls))
    assert len(results) == 1
    assert not results[0].succeeded
    assert results[0].error is not None
    assert results[0].error.kind is ToolInvocationError.Kind.EGRESS_DENIED


class _MutatingNoDecl(AbstractTool):
    name = "mut_no_decl"
    description = "local mutating without egress declaration"
    input_schema = _HostInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    reaches_network = False

    async def acall(
        self, tool_input: _HostInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result="ok")


class _NetworkMutatingNoDecl(AbstractTool):
    name = "net_mut_no_decl"
    description = "network mutating without egress declaration"
    input_schema = _HostInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    reaches_network = True

    async def acall(
        self, tool_input: _HostInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result="ok")


def test_local_mutating_allowed_when_allowlist_configured() -> None:
    registry = ToolRegistry()
    registry.register_tool(_MutatingNoDecl())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    assert asyncio.run(dispatch_one(ex, "mut_no_decl", {"host": "x"})) == "ok"


def test_undeclared_network_mutating_denied_when_allowlist_configured() -> None:
    registry = ToolRegistry()
    registry.register_tool(_NetworkMutatingNoDecl())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(dispatch_one(ex, "net_mut_no_decl", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


class _MalformedEgressTool(AbstractTool):
    name = "bad_egress"
    description = "malformed egress declaration"
    input_schema = _HostInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL
    network_egress = ("plc.local", 502)  # type: ignore[assignment]

    async def acall(
        self, tool_input: _HostInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result="ok")


def test_malformed_network_egress_raises_at_registration() -> None:
    registry = ToolRegistry()
    with pytest.raises(ConfigurationError, match="network_egress"):
        registry.register_tool(_MalformedEgressTool())


def test_malformed_declared_egress_host_is_egress_denied_with_event() -> None:
    """ConfigurationError from allows_host must not surface as kind UNKNOWN."""
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import NetworkEgressDeniedEvent

    class _OkEgressTool(AbstractTool):
        name = "ok_then_malformed_host"
        description = "valid at registration"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL
        network_egress = (("plc.local", 502),)

        async def acall(
            self, tool_input: _HostInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result="ok")

    registry = ToolRegistry()
    tool = _OkEgressTool()
    registry.register_tool(tool)
    object.__setattr__(tool, "network_egress", (("[unclosed", 80),))
    bus = AgentEventBus()
    seen: list = []
    bus.subscribe(NetworkEgressDeniedEvent, lambda e: seen.append(e))
    mgr = BasicSecurityManager(
        allowed_egress=[("plc.local", 502)],
        capability_bag=CapabilityBag.from_grants(
            tools=["ok_then_malformed_host"],
            hosts=["plc.local:502"],
        ),
    )
    ex = ToolExecutor(registry, security_manager=mgr, events=bus)
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(dispatch_one(ex, "ok_then_malformed_host", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED
    assert seen, "expected NetworkEgressDeniedEvent"
    assert seen[0].tool_name == "ok_then_malformed_host"


def test_malformed_network_egress_raises_typed_error_on_dispatch() -> None:
    class _OkEgressTool(AbstractTool):
        name = "ok_egress"
        description = "valid at registration"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL
        network_egress = (("plc.local", 502),)

        async def acall(
            self, tool_input: _HostInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result="ok")

    registry = ToolRegistry()
    tool = _OkEgressTool()
    registry.register_tool(tool)
    object.__setattr__(tool, "network_egress", ("plc.local", 502))
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(dispatch_one(ex, "ok_egress", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


def test_malformed_network_egress_batch_path() -> None:
    class _OkEgressTool(AbstractTool):
        name = "ok_egress_batch"
        description = "valid at registration"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL
        network_egress = (("plc.local", 502),)

        async def acall(
            self, tool_input: _HostInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result="ok")

    registry = ToolRegistry()
    tool = _OkEgressTool()
    registry.register_tool(tool)
    object.__setattr__(tool, "network_egress", ("plc.local", 502))
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    calls = [Action(tool_name="ok_egress_batch", tool_input={"host": "x"})]
    results = asyncio.run(dispatch_batch(ex, calls))
    assert len(results) == 1
    assert not results[0].succeeded
    assert results[0].error is not None
    assert results[0].error.kind is ToolInvocationError.Kind.EGRESS_DENIED


class _HttpsReadTool(AbstractTool):
    name = "https_read"
    description = "idempotent read against one HTTPS endpoint"
    input_schema = _HostInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    reaches_network = True
    network_egress = (("api.example.com", 443),)

    async def acall(
        self, tool_input: _HostInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=tool_input.host)


def test_declared_https_egress_passes_a_matching_allowlist_only() -> None:
    """An EXTERNAL_READ tool's declared host and port pass an allowlist naming that exact pair."""
    tool = _HttpsReadTool()
    registry = ToolRegistry()
    registry.register_tool(tool)
    assert tool.side_effect is SideEffect.EXTERNAL_READ
    allowed = ToolExecutor(
        registry,
        security_manager=BasicSecurityManager(
            allowed_egress=[("api.example.com", 443)]
        ),
    )
    allowed._check_network_egress(tool, allowed.security_manager)  # does not raise
    other_port = ToolExecutor(
        registry,
        security_manager=BasicSecurityManager(allowed_egress=[("api.example.com", 80)]),
    )
    with pytest.raises(NetworkEgressDeniedError):
        other_port._check_network_egress(tool, other_port.security_manager)


def test_empty_network_egress_rejected_at_registration() -> None:
    registry = ToolRegistry()

    class _EmptyEgressTool(AbstractTool):
        name = "empty_egress"
        description = "empty egress declaration"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL
        reaches_network = True
        network_egress = ()

        async def acall(
            self, tool_input: _HostInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result="ok")

    with pytest.raises(ConfigurationError, match="must not be empty"):
        registry.register_tool(_EmptyEgressTool())


def test_verified_no_agent_side_egress_allowed_under_allowlist() -> None:
    registry = ToolRegistry()

    class _NoTcpExternal(AbstractTool):
        name = "stdio_like"
        description = "external with verified no agent-side TCP"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL
        reaches_network = False
        network_egress = VERIFIED_NO_AGENT_SIDE_EGRESS

        async def acall(
            self, tool_input: _HostInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result="ok")

    registry.register_tool(_NoTcpExternal())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    assert asyncio.run(dispatch_one(ex, "stdio_like", {"host": "x"})) == "ok"


def test_the_verified_no_egress_log_names_no_transport(caplog) -> None:
    """The sentinel's log holds for any tool declaring it, whatever it runs over."""
    registry = ToolRegistry()

    class _NoTcpTool(AbstractTool):
        name = "no_tcp"
        description = "verified no agent-side TCP"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY
        network_egress = VERIFIED_NO_AGENT_SIDE_EGRESS

        async def acall(
            self, tool_input: _HostInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result="ok")

    registry.register_tool(_NoTcpTool())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with caplog.at_level(logging.INFO, logger="fairlib.core.tool_executor"):
        asyncio.run(dispatch_one(ex, "no_tcp", {"host": "x"}))
    assert "tool 'no_tcp' verified no agent-side TCP." in caplog.text


def test_string_side_effect_rejected_at_registration() -> None:
    registry = ToolRegistry()

    class _BadSideEffectTool(AbstractTool):
        name = "bad_se"
        description = "invalid side_effect type"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = "external"  # type: ignore[assignment]

        async def acall(
            self, tool_input: _HostInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result="ok")

    with pytest.raises(ConfigurationError, match="side_effect must be a SideEffect"):
        registry.register_tool(_BadSideEffectTool())


def test_validate_network_egress_rejects_bool_port() -> None:
    with pytest.raises(ConfigurationError, match="port"):
        from fairlib.core.tool_declarations import validate_network_egress_declaration

        validate_network_egress_declaration([("host.example", True)], tool_name="probe")


def test_validate_network_egress_rejects_out_of_range_port() -> None:
    with pytest.raises(ConfigurationError, match="0..65535"):
        from fairlib.core.tool_declarations import validate_network_egress_declaration

        validate_network_egress_declaration(
            [("host.example", 70000)], tool_name="probe"
        )


class _DuckRestrictiveManager:
    """Implements egress policy without inheriting AbstractSecurityManager."""

    def validate_input(self, input_data, schema=None) -> bool:
        return True

    def requires_declared_egress(self) -> bool:
        return True

    def validate_network_egress(self, host: str, port: int) -> None:
        raise AssertionError("should not be called without declared egress")


def test_duck_typed_restrictive_manager_warns_and_allows_undeclared(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = ToolRegistry()

    class _PlainExternal(AbstractTool):
        name = "plain"
        description = "external without egress declaration"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL
        reaches_network = True

        async def acall(
            self, tool_input: _HostInput, context: ToolCallContext
        ) -> ToolOutput:
            return TextResult(result="ok")

    registry.register_tool(_PlainExternal())
    mgr = _DuckRestrictiveManager()
    ex = ToolExecutor(registry, security_manager=mgr)
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(dispatch_one(ex, "plain", {"host": "x"})) == "ok"
    assert any(
        "does not inherit AbstractSecurityManager" in record.message
        for record in caplog.records
    )


class _DuckDenyingManager:
    """Duck manager that denies declared egress targets off its allowlist."""

    def validate_input(self, input_data, schema=None) -> bool:
        return True

    def requires_declared_egress(self) -> bool:
        return True

    def validate_network_egress(self, host: str, port: int) -> None:
        if (host.lower(), port) != ("allowed.host", 443):
            raise EgressPolicyDeniedError(
                f"Network egress to {host}:{port} is not allowed.",
                host=host,
                port=port,
            )


def test_duck_manager_still_denies_declared_off_allowlist_egress() -> None:
    registry = ToolRegistry()
    registry.register_tool(_ExternalReadA())
    mgr = _DuckDenyingManager()
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(NetworkEgressDeniedError) as ei:
        asyncio.run(dispatch_one(ex, "read_a", {"host": "x"}))
    assert ei.value.tool_name == "read_a"


class _DuckNoValidateManager:
    """Duck manager with policy hooks but no validate_network_egress."""

    def validate_input(self, input_data, schema=None) -> bool:
        return True

    def requires_declared_egress(self) -> bool:
        return True


def test_duck_manager_missing_validate_network_egress_denies_declared() -> None:
    registry = ToolRegistry()
    registry.register_tool(_ExternalReadA())
    ex = ToolExecutor(registry, security_manager=_DuckNoValidateManager())
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(dispatch_one(ex, "read_a", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


_GRADING_TOOLS = pytest.mark.parametrize(
    "grading_tool", [GradeEssayFromRubricTool, GradeCodeFromRubricTool]
)


def _checked_under_allowlist(tool: AbstractTool) -> None:
    """Run the egress check of an executor whose manager allows one remote host."""
    registry = ToolRegistry()
    registry.register_tool(tool)
    mgr = BasicSecurityManager(allowed_egress=[("api.openai.com", 443)])
    ToolExecutor(registry, security_manager=mgr)._check_network_egress(tool, mgr)


@_GRADING_TOOLS
def test_grading_tool_unrecognized_remote_adapter_denied_under_allowlist(
    grading_tool, tmp_path
) -> None:
    class _UnknownRemote(FakeAdapter):
        """A model whose one host is on no allowlist the manager holds."""

        def network_egress(self) -> Sequence[Tuple[str, int]]:
            return (("api.unknown.example", 443),)

    tool = grading_tool(ChatModel(_UnknownRemote()), tmp_path)
    assert tool.reaches_network is True
    assert tool.network_egress == (("api.unknown.example", 443),)
    with pytest.raises(ToolInvocationError) as ei:
        _checked_under_allowlist(tool)
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


@_GRADING_TOOLS
def test_grading_tool_listed_remote_adapter_allowed_under_allowlist(
    grading_tool, tmp_path
) -> None:
    class _Listed(FakeAdapter):
        def network_egress(self) -> Sequence[Tuple[str, int]]:
            return (("api.openai.com", 443),)

    _checked_under_allowlist(grading_tool(ChatModel(_Listed()), tmp_path))


@_GRADING_TOOLS
def test_grading_tool_local_adapter_allowed_under_allowlist(
    grading_tool, tmp_path
) -> None:
    tool = grading_tool(ChatModel(FakeAdapter("x")), tmp_path)
    assert tool.reaches_network is False
    assert tool.network_egress is VERIFIED_NO_AGENT_SIDE_EGRESS
    _checked_under_allowlist(tool)


def test_grading_tool_over_a_served_model_declares_the_server(tmp_path) -> None:
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    tool = GradeEssayFromRubricTool(ChatModel(OllamaAdapter()), tmp_path)
    assert tool.reaches_network is True
    assert tool.network_egress == (("localhost", 11434),)
    with pytest.raises(ToolInvocationError) as ei:
        _checked_under_allowlist(tool)
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


class _UrlInput(BaseModel):
    url: str


class _RuntimeHostCheckingTool(AbstractTool):
    """Declares one host and checks each host it reaches from its input at run time."""

    name = "runtime_host_reader"
    description = "reads a URL after checking its host with the bound manager"
    input_schema = _UrlInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    reaches_network = True
    network_egress = (("allowed.host", 443),)

    async def acall(
        self, tool_input: _UrlInput, context: ToolCallContext
    ) -> ToolOutput:
        host = urlparse(tool_input.url).hostname or ""
        manager = current_security_manager()
        assert manager is not None
        try:
            manager.validate_network_egress(host, 443)
        except CapabilityDeniedError as exc:
            raise NetworkEgressDeniedError(
                str(exc), host=host, port=443, tool_name=self.name
            ) from exc
        except EgressPolicyDeniedError as exc:
            raise NetworkEgressDeniedError(
                str(exc), host=exc.host, port=exc.port, tool_name=self.name
            ) from exc
        return TextResult(result=f"read {host}")


def _runtime_host_executor(
    mgr: BasicSecurityManager,
) -> tuple[ToolExecutor, list[NetworkEgressDeniedEvent], list[CapabilityDeniedEvent]]:
    registry = ToolRegistry()
    registry.register_tool(_RuntimeHostCheckingTool())
    events = AgentEventBus()
    egress: list[NetworkEgressDeniedEvent] = []
    capability: list[CapabilityDeniedEvent] = []
    events.subscribe(NetworkEgressDeniedEvent, egress.append)
    events.subscribe(CapabilityDeniedEvent, capability.append)
    return (
        ToolExecutor(registry, security_manager=mgr, events=events),
        egress,
        capability,
    )


def test_runtime_host_denial_from_acall_propagates_with_an_egress_event() -> None:
    mgr = BasicSecurityManager(allowed_egress=[("allowed.host", 443)])
    ex, egress, capability = _runtime_host_executor(mgr)
    assert (
        asyncio.run(
            dispatch_one(ex, "runtime_host_reader", {"url": "https://allowed.host/"})
        )
        == "read allowed.host"
    )
    with pytest.raises(NetworkEgressDeniedError) as ei:
        asyncio.run(
            dispatch_one(
                ex, "runtime_host_reader", {"url": "https://blocked.host/data.csv"}
            )
        )
    assert ei.value.tool_name == "runtime_host_reader"
    assert ei.value.host == "blocked.host"
    assert [(e.host, e.port) for e in egress] == [("blocked.host", 443)]
    assert capability == []


def test_runtime_host_bag_denial_from_acall_is_a_capability_denied_event() -> None:
    bag = CapabilityBag.from_grants(
        hosts=["allowed.host:443"], tools=["runtime_host_reader"]
    )
    ex, egress, capability = _runtime_host_executor(
        BasicSecurityManager(capability_bag=bag)
    )
    with pytest.raises(NetworkEgressDeniedError) as ei:
        asyncio.run(
            dispatch_one(
                ex, "runtime_host_reader", {"url": "https://blocked.host/data.csv"}
            )
        )
    assert ei.value.tool_name == "runtime_host_reader"
    assert type(ei.value.__cause__) is CapabilityDeniedError
    assert [(e.grant_kind, e.tool_name) for e in capability] == [
        ("host", "runtime_host_reader")
    ]
    assert egress == []


class _LegacyNetworkEgressManager(AbstractSecurityManager):
    def validate_input(self, input_data, schema: Optional[dict] = None) -> bool:
        return True

    def validate_network_egress(self, host: str, port: int) -> None:
        raise NetworkEgressDeniedError(
            f"Network egress to {host}:{port} is not allowed.",
            host=host,
            port=port,
        )


def test_legacy_network_egress_denied_error_relabels_tool_name() -> None:
    registry = ToolRegistry()
    registry.register_tool(_ExternalReadA())
    events = AgentEventBus()
    denied_events: list[NetworkEgressDeniedEvent] = []
    events.subscribe(NetworkEgressDeniedEvent, denied_events.append)
    ex = ToolExecutor(
        registry, security_manager=_LegacyNetworkEgressManager(), events=events
    )
    with pytest.raises(NetworkEgressDeniedError) as ei:
        asyncio.run(dispatch_one(ex, "read_a", {"host": "x"}))
    assert ei.value.tool_name == "read_a"
    assert ei.value.host == "plc.local"
    assert ei.value.port == 502
    assert len(denied_events) == 1
    assert denied_events[0].tool_name == "read_a"


def test_doc_contract_network_egress_denied_relabels_tool_name() -> None:
    registry = ToolRegistry()
    registry.register_tool(_ExternalReadA())
    mgr = BasicSecurityManager(allowed_egress=[("other.host", 80)])
    events = AgentEventBus()
    denied_events: list[NetworkEgressDeniedEvent] = []
    events.subscribe(NetworkEgressDeniedEvent, denied_events.append)
    ex = ToolExecutor(registry, security_manager=mgr, events=events)
    with pytest.raises(NetworkEgressDeniedError) as ei:
        asyncio.run(dispatch_one(ex, "read_a", {"host": "x"}))
    assert ei.value.tool_name == "read_a"
    assert len(denied_events) == 1
    assert denied_events[0].tool_name == "read_a"
