"""EXTERNAL_READ grouping and network egress enforcement."""

import asyncio
import logging
import time
from typing import List, Optional

import pytest
from pydantic import BaseModel

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ConfigurationError,
    EgressPolicyDeniedError,
    NetworkEgressDeniedError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import NetworkEgressDeniedEvent, ToolBatchScheduledEvent
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import (
    VERIFIED_NO_AGENT_SIDE_EGRESS,
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Action
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.data_extractor import ContentFetcher
from fairlib.modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.security.basic_security_manager import BasicSecurityManager


class _HostInput(BaseModel):
    host: str


class _ExternalReadTool(AbstractTool):
    description = "external read probe"
    input_schema = _HostInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    reaches_network = True
    network_egress = (("plc.local", 502),)

    async def acall(self, tool_input: _HostInput) -> ToolOutput:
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
    results = asyncio.run(ex.aexecute_batch(calls))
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

    async def acall(self, tool_input: _HostInput) -> ToolOutput:
        await asyncio.sleep(0.2)
        return TextResult(result="a")


class _SlowReadB(_ExternalReadTool):
    name = "slow_b"

    async def acall(self, tool_input: _HostInput) -> ToolOutput:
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
    results = asyncio.run(ex.aexecute_batch(calls))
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
        asyncio.run(ex.aexecute("read_a", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED
    assert ei.value.retryable is False


def test_egress_allowed_when_on_allowlist() -> None:
    registry = ToolRegistry()
    registry.register_tool(_ExternalReadA())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    assert asyncio.run(ex.aexecute("read_a", {"host": "ok"})) == "ok"


class _NoEgressManager(AbstractSecurityManager):
    def validate_input(self, input_data, schema: Optional[dict] = None) -> bool:
        return True

    def sandbox_code_execution(self, code: str, language: str = "python"):
        raise NotImplementedError

    async def asandbox_code_execution(self, code: str, language: str = "python"):
        raise NotImplementedError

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

        async def acall(self, tool_input: _HostInput) -> ToolOutput:
            return TextResult(result="ok")

    registry.register_tool(_PlainExternal())
    ex = ToolExecutor(registry, security_manager=_NoEgressManager())
    assert asyncio.run(ex.aexecute("plain", {"host": "x"})) == "ok"


def test_undeclared_external_denied_when_allowlist_configured() -> None:
    registry = ToolRegistry()

    class _PlainExternal(AbstractTool):
        name = "plain"
        description = "external without egress declaration"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL
        reaches_network = True

        async def acall(self, tool_input: _HostInput) -> ToolOutput:
            return TextResult(result="ok")

    registry.register_tool(_PlainExternal())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(ex.aexecute("plain", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


class _MutatingNetworkTool(AbstractTool):
    description = "mutating network write probe"
    input_schema = _HostInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    reaches_network = True
    network_egress = (("plc.local", 502),)

    async def acall(self, tool_input: _HostInput) -> ToolOutput:
        return TextResult(result="written")


class _MutatingWrite(_MutatingNetworkTool):
    name = "mut_write"


def test_mutating_declared_egress_denied_when_not_allowlisted() -> None:
    registry = ToolRegistry()
    registry.register_tool(_MutatingWrite())
    mgr = BasicSecurityManager(allowed_egress=[("other.host", 80)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(ex.aexecute("mut_write", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


def test_mutating_declared_egress_allowed_when_on_allowlist() -> None:
    registry = ToolRegistry()
    registry.register_tool(_MutatingWrite())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    assert asyncio.run(ex.aexecute("mut_write", {"host": "x"})) == "written"


def test_egress_denied_via_batch_path() -> None:
    registry = ToolRegistry()
    registry.register_tool(_ExternalReadA())
    mgr = BasicSecurityManager(allowed_egress=[("other.host", 80)])
    ex = ToolExecutor(registry, security_manager=mgr)
    calls = [Action(tool_name="read_a", tool_input={"host": "x"})]
    results = asyncio.run(ex.aexecute_batch(calls))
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

    async def acall(self, tool_input: _HostInput) -> ToolOutput:
        return TextResult(result="ok")


class _NetworkMutatingNoDecl(AbstractTool):
    name = "net_mut_no_decl"
    description = "network mutating without egress declaration"
    input_schema = _HostInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    reaches_network = True

    async def acall(self, tool_input: _HostInput) -> ToolOutput:
        return TextResult(result="ok")


def test_local_mutating_allowed_when_allowlist_configured() -> None:
    registry = ToolRegistry()
    registry.register_tool(_MutatingNoDecl())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    assert asyncio.run(ex.aexecute("mut_no_decl", {"host": "x"})) == "ok"


def test_undeclared_network_mutating_denied_when_allowlist_configured() -> None:
    registry = ToolRegistry()
    registry.register_tool(_NetworkMutatingNoDecl())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(ex.aexecute("net_mut_no_decl", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


class _MalformedEgressTool(AbstractTool):
    name = "bad_egress"
    description = "malformed egress declaration"
    input_schema = _HostInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL
    network_egress = ("plc.local", 502)  # type: ignore[assignment]

    async def acall(self, tool_input: _HostInput) -> ToolOutput:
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

        async def acall(self, tool_input: _HostInput) -> ToolOutput:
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
        asyncio.run(ex.aexecute("ok_then_malformed_host", {"host": "x"}))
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

        async def acall(self, tool_input: _HostInput) -> ToolOutput:
            return TextResult(result="ok")

    registry = ToolRegistry()
    tool = _OkEgressTool()
    registry.register_tool(tool)
    object.__setattr__(tool, "network_egress", ("plc.local", 502))
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(ex.aexecute("ok_egress", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


def test_malformed_network_egress_batch_path() -> None:
    class _OkEgressTool(AbstractTool):
        name = "ok_egress_batch"
        description = "valid at registration"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL
        network_egress = (("plc.local", 502),)

        async def acall(self, tool_input: _HostInput) -> ToolOutput:
            return TextResult(result="ok")

    registry = ToolRegistry()
    tool = _OkEgressTool()
    registry.register_tool(tool)
    object.__setattr__(tool, "network_egress", ("plc.local", 502))
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    calls = [Action(tool_name="ok_egress_batch", tool_input={"host": "x"})]
    results = asyncio.run(ex.aexecute_batch(calls))
    assert len(results) == 1
    assert not results[0].succeeded
    assert results[0].error is not None
    assert results[0].error.kind is ToolInvocationError.Kind.EGRESS_DENIED


def test_web_searcher_declared_egress_passes_allowlist() -> None:
    tool = WebSearcherTool(
        {
            "google_api_key": "test",
            "google_search_engine_id": "test",
        }
    )
    registry = ToolRegistry()
    registry.register_tool(tool)
    mgr = BasicSecurityManager(allowed_egress=[("www.googleapis.com", 443)])
    ex = ToolExecutor(registry, security_manager=mgr)
    assert tool.network_egress == (("www.googleapis.com", 443),)
    ex._check_network_egress(tool)  # does not raise


def test_tavily_declared_egress_passes_allowlist(monkeypatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tool = WebSearcherTool({"tavily_api_key": "test"})
    registry = ToolRegistry()
    registry.register_tool(tool)
    mgr = BasicSecurityManager(allowed_egress=[("api.tavily.com", 443)])
    ex = ToolExecutor(registry, security_manager=mgr)
    assert tool.network_egress == (("api.tavily.com", 443),)
    ex._check_network_egress(tool)


def test_tavily_declared_egress_denied_off_allowlist(monkeypatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tool = WebSearcherTool({"tavily_api_key": "test"})
    registry = ToolRegistry()
    registry.register_tool(tool)
    mgr = BasicSecurityManager(allowed_egress=[("www.googleapis.com", 443)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError):
        ex._check_network_egress(tool)


def test_multi_provider_web_searcher_egress(monkeypatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tool = WebSearcherTool(
        {
            "google_api_key": "test",
            "google_search_engine_id": "test",
            "tavily_api_key": "test",
        }
    )
    assert tool.network_egress == (
        ("api.tavily.com", 443),
        ("www.googleapis.com", 443),
    )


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

        async def acall(self, tool_input: _HostInput) -> ToolOutput:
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

        async def acall(self, tool_input: _HostInput) -> ToolOutput:
            return TextResult(result="ok")

    registry.register_tool(_NoTcpExternal())
    mgr = BasicSecurityManager(allowed_egress=[("plc.local", 502)])
    ex = ToolExecutor(registry, security_manager=mgr)
    assert asyncio.run(ex.aexecute("stdio_like", {"host": "x"})) == "ok"


def test_content_fetcher_denies_off_allowlist_host() -> None:
    mgr = BasicSecurityManager(allowed_egress=[("allowed.host", 443)])
    fetcher = ContentFetcher(security_manager=mgr, tool_name="content_fetcher")
    with pytest.raises(NetworkEgressDeniedError):
        fetcher.fetch("https://blocked.host/path")


def test_content_fetcher_redirect_raises_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    fetcher = ContentFetcher(tool_name="content_fetcher")
    resp = MagicMock()
    resp.status_code = 302
    monkeypatch.setattr(fetcher.session, "get", lambda *a, **k: resp)
    with pytest.raises(ToolInvocationError) as ei:
        fetcher.fetch("https://example.com/redirect")
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED
    assert ei.value.retryable is False


def test_string_side_effect_rejected_at_registration() -> None:
    registry = ToolRegistry()

    class _BadSideEffectTool(AbstractTool):
        name = "bad_se"
        description = "invalid side_effect type"
        input_schema = _HostInput
        output_schema = TextResult
        side_effect = "external"  # type: ignore[assignment]

        async def acall(self, tool_input: _HostInput) -> ToolOutput:
            return TextResult(result="ok")

    with pytest.raises(ConfigurationError, match="side_effect must be a SideEffect"):
        registry.register_tool(_BadSideEffectTool())


def test_validate_network_egress_rejects_bool_port() -> None:
    with pytest.raises(ConfigurationError, match="port"):
        from fairlib.core.interfaces.tools import validate_network_egress_declaration

        validate_network_egress_declaration([("host.example", True)], tool_name="probe")


def test_validate_network_egress_rejects_out_of_range_port() -> None:
    with pytest.raises(ConfigurationError, match="0..65535"):
        from fairlib.core.interfaces.tools import validate_network_egress_declaration

        validate_network_egress_declaration(
            [("host.example", 70000)], tool_name="probe"
        )


def test_web_searcher_is_external_read() -> None:
    tool = WebSearcherTool(
        {
            "google_api_key": "test",
            "google_search_engine_id": "test",
        }
    )
    assert tool.side_effect is SideEffect.EXTERNAL_READ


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

        async def acall(self, tool_input: _HostInput) -> ToolOutput:
            return TextResult(result="ok")

    registry.register_tool(_PlainExternal())
    mgr = _DuckRestrictiveManager()
    ex = ToolExecutor(registry, security_manager=mgr)
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(ex.aexecute("plain", {"host": "x"})) == "ok"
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
        asyncio.run(ex.aexecute("read_a", {"host": "x"}))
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
        asyncio.run(ex.aexecute("read_a", {"host": "x"}))
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


def test_grading_tool_unrecognized_remote_adapter_denied_under_allowlist() -> None:
    from fairlib.modules.action.tools.grading_tool import GradeEssayFromRubricTool

    class _UnknownRemoteLLM:
        def chat(self, messages):
            return "{}"

    registry = ToolRegistry()
    tool = GradeEssayFromRubricTool(_UnknownRemoteLLM())
    registry.register_tool(tool)
    mgr = BasicSecurityManager(allowed_egress=[("api.openai.com", 443)])
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        ex._check_network_egress(tool)
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


def test_grading_tool_huggingface_adapter_allowed_under_allowlist() -> None:
    from fairlib.core.interfaces.tools import VERIFIED_NO_AGENT_SIDE_EGRESS
    from fairlib.modules.action.tools.grading_tool import GradeEssayFromRubricTool
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

    llm = object.__new__(HuggingFaceAdapter)
    registry = ToolRegistry()
    tool = GradeEssayFromRubricTool(llm)
    assert tool.network_egress == VERIFIED_NO_AGENT_SIDE_EGRESS
    registry.register_tool(tool)
    mgr = BasicSecurityManager(allowed_egress=[("api.openai.com", 443)])
    ex = ToolExecutor(registry, security_manager=mgr)
    ex._check_network_egress(tool)


def test_web_data_extractor_denied_without_static_declaration() -> None:
    from unittest.mock import MagicMock

    from fairlib.modules.action.tools.builtin_tools.data_extractor import (
        WebDataExtractor,
    )

    llm = MagicMock()
    mgr = BasicSecurityManager(allowed_egress=[("example.com", 443)])
    tool = WebDataExtractor(llm=llm, security_manager=mgr)
    registry = ToolRegistry()
    registry.register_tool(tool)
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(ToolInvocationError) as ei:
        ex._check_network_egress(tool)
    assert ei.value.kind is ToolInvocationError.Kind.EGRESS_DENIED


def test_web_data_extractor_acall_propagates_runtime_egress_denial() -> None:
    from unittest.mock import MagicMock

    from fairlib.modules.action.tools.builtin_tools.data_extractor import (
        WebDataExtractor,
    )

    llm = MagicMock()
    mgr = BasicSecurityManager(allowed_egress=[("allowed.host", 443)])
    tool = WebDataExtractor(
        llm=llm,
        security_manager=mgr,
        network_egress=[("allowed.host", 443)],
    )
    registry = ToolRegistry()
    registry.register_tool(tool)
    ex = ToolExecutor(registry, security_manager=mgr)
    with pytest.raises(NetworkEgressDeniedError) as ei:
        asyncio.run(
            ex.aexecute(
                "web_data_extractor",
                {"input": '{"urls": [{"url": "https://blocked.host/data.csv"}]}'},
            )
        )
    assert ei.value.tool_name == "web_data_extractor"


class _LegacyNetworkEgressManager(AbstractSecurityManager):
    def validate_input(self, input_data, schema: Optional[dict] = None) -> bool:
        return True

    def sandbox_code_execution(self, code: str, language: str = "python"):
        raise NotImplementedError

    async def asandbox_code_execution(self, code: str, language: str = "python"):
        raise NotImplementedError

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
        asyncio.run(ex.aexecute("read_a", {"host": "x"}))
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
        asyncio.run(ex.aexecute("read_a", {"host": "x"}))
    assert ei.value.tool_name == "read_a"
    assert len(denied_events) == 1
    assert denied_events[0].tool_name == "read_a"
