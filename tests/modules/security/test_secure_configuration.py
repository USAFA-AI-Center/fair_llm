# <NOT_REVIEWED>
# tests/modules/security/test_secure_configuration.py
"""Exercise the documented default-deny configuration through real agent runs."""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib import (
    CapabilityBag,
    LocalWorkspace,
    ReadFileTool,
    SecurityManager,
    ToolRegistry,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import CapabilityDeniedError, GrantKind, ToolInvocationError
from fairlib.core.events import CapabilityDeniedEvent, ToolCallPostEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.security_context import current_security_manager
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.mal.openai_adapter import OpenAIAdapter
from tests.modules.security import secure_configuration_helpers
from tests.modules.security.secure_configuration_helpers import (
    DOCUMENTED_NARROW_CONFIGURATION,
    build_secure_agent,
)

ROOT = Path(__file__).resolve().parents[3]


class _NetworkProbe(AbstractTool):
    name = "network_probe"
    description = "An offline stand-in for a tool with a declared network target."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    reaches_network = True
    network_egress = (("reports.example", 443),)

    def __init__(self) -> None:
        self.effect = AsyncMock(return_value=TextResult(result="report received"))

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return await self.effect(tool_input)


def _response(tool_name: str, tool_input: Any) -> SimpleNamespace:
    content = json.dumps(
        {
            "thought": "test the requested action",
            "action": {
                "tool_name": tool_name,
                "tool_input": tool_input,
            },
        }
    )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=None,
    )


def _python_fences(text: str) -> list[str]:
    fences: list[str] = []
    rest = text
    marker = "```python\n"
    while True:
        start = rest.find(marker)
        if start < 0:
            break
        body_and_tail = rest[start + len(marker) :]
        end = body_and_tail.find("```")
        assert end >= 0, "unclosed ```python fence in documentation"
        fences.append(body_and_tail[:end])
        rest = body_and_tail[end + 3 :]
    return fences


def _documented_builder_source() -> str:
    """Fairlib import + build_secure_agent as copied into SECURITY/THREAT_MODEL.

    AST-extracts the import-through-function span (same approach as the demo
    pin). The span ends at the function's last statement, so comments after
    that statement are not part of the pin. Whitespace between the two nodes
    is preserved so the documented import+builder fence contract stays
    byte-stable.
    """
    source = inspect.getsource(secure_configuration_helpers)
    tree = ast.parse(source)
    import_node: ast.ImportFrom | None = None
    fn_node: ast.FunctionDef | None = None
    for node in tree.body:
        if (
            import_node is None
            and isinstance(node, ast.ImportFrom)
            and node.module == "fairlib"
        ):
            import_node = node
        elif isinstance(node, ast.FunctionDef) and node.name == "build_secure_agent":
            fn_node = node
    assert import_node is not None, (
        "secure_configuration_helpers.py missing fairlib import block"
    )
    assert fn_node is not None, (
        "secure_configuration_helpers.py missing build_secure_agent"
    )
    assert fn_node.end_lineno is not None
    lines = source.splitlines(keepends=True)
    chunk = "".join(lines[import_node.lineno - 1 : fn_node.end_lineno])
    return chunk.strip()


def _extract_build_secure_agent_source(text: str) -> str:
    """Return the def build_secure_agent(...) block from a Python source string."""
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "build_secure_agent":
            segment = ast.get_source_segment(text, node)
            assert segment is not None, (
                "ast could not recover build_secure_agent source"
            )
            return segment.strip()
    raise AssertionError("source missing build_secure_agent definition")


@pytest.fixture
def offline_model(monkeypatch: pytest.MonkeyPatch):
    """Replace only SDK clients; retain the real adapter and its grant checks."""
    transport = AsyncMock()
    async_client = MagicMock()
    async_client.chat.completions.create = transport
    monkeypatch.setattr(
        "fairlib.modules.mal.openai_adapter.AsyncOpenAI",
        MagicMock(return_value=async_client),
    )
    llm = ChatModel(
        OpenAIAdapter(api_key="unused-test-placeholder", model_name="approved-model")
    )
    return llm, transport


@pytest.mark.parametrize("page", ["SECURITY.md", "THREAT_MODEL.md"])
def test_documented_builder_matches_test_tree_helper(page: str) -> None:
    text = (ROOT / "docs" / page).read_text()
    fences = _python_fences(text)
    assert fences, f"{page}: expected at least one ```python fence for the builder"
    assert fences[0].strip() == _documented_builder_source(), (
        f"{page}: builder fence drifted from tests/modules/security/"
        "secure_configuration_helpers.build_secure_agent"
    )


def test_demo_builder_matches_test_tree_helper() -> None:
    """Pin the demo teaching copy without importing demos (chassis rule)."""
    demo_text = (
        ROOT / "demos" / "security" / "demo_secure_configuration.py"
    ).read_text()
    helper_text = inspect.getsource(secure_configuration_helpers)
    assert _extract_build_secure_agent_source(demo_text) == (
        _extract_build_secure_agent_source(helper_text)
    ), (
        "demos/security/demo_secure_configuration.build_secure_agent drifted from "
        "tests/modules/security/secure_configuration_helpers.build_secure_agent"
    )


def test_documented_narrow_grants_match_test_tree_constant(
    offline_model, tmp_path, monkeypatch
) -> None:
    text = (ROOT / "docs" / "SECURITY.md").read_text()
    fences = _python_fences(text)
    assert len(fences) >= 2, (
        "SECURITY.md: expected a second ```python fence for the narrow "
        "from_grants example"
    )
    fence = fences[1]
    assert fence.strip() == DOCUMENTED_NARROW_CONFIGURATION.strip(), (
        "SECURITY.md narrow-grant fence drifted from "
        "DOCUMENTED_NARROW_CONFIGURATION in secure_configuration_helpers.py"
    )
    assert "from_grants" in fence

    # Prove the snippet is executable against the current fairlib surface.
    workspace = tmp_path / "workspace"
    (workspace / "public").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    llm, _transport = offline_model
    namespace: dict[str, Any] = {
        "build_secure_agent": build_secure_agent,
        "CapabilityBag": CapabilityBag,
        "llm": llm,
    }
    compiled = compile(fence, "<SECURITY.md narrow-grant fence>", "exec")
    exec(compiled, namespace)
    agent = namespace["agent"]
    bag = agent.tool_executor.security_manager.get_capability_bag()
    assert bag is not None
    assert bag.allows_tool("read_file")
    assert bag.allows_path(str((workspace / "public").resolve()))
    assert bag.allows_model("approved-model")
    assert not bag.allows_path(str((workspace / "private").resolve()))


@pytest.mark.parametrize("granted", [False, True], ids=["denied", "allowed"])
@pytest.mark.parametrize("axis", [GrantKind.TOOL, GrantKind.PATH, GrantKind.HOST])
def test_secure_agent_tool_path_and_host_grants(
    offline_model, tmp_path, monkeypatch, axis, granted
):
    llm, transport = offline_model
    registry = ToolRegistry()
    probe = _NetworkProbe()
    registry.register_tool(probe)
    registry.register_tool(ReadFileTool(root=tmp_path))
    target = tmp_path / "report.txt"
    target.write_text("file content reached the agent", encoding="utf-8")
    reads = []
    original_open = Path.open

    def record_open(path, *args, **kwargs):
        if path == target:
            reads.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", record_open)
    tool_name = "read_file" if axis is GrantKind.PATH else probe.name
    tool_input = {"path": target.name} if axis is GrantKind.PATH else {"input": "fetch"}
    grants = CapabilityBag.from_grants(
        tools=[] if axis is GrantKind.TOOL and not granted else [tool_name],
        path_prefixes=[] if axis is GrantKind.PATH and not granted else [str(tmp_path)],
        hosts=[] if axis is GrantKind.HOST and not granted else ["reports.example:443"],
        models=["approved-model"],
    )
    agent = build_secure_agent(llm, registry, grants=grants)
    posts = []
    denials = []
    agent.events.subscribe(ToolCallPostEvent, posts.append)
    agent.events.subscribe(CapabilityDeniedEvent, denials.append)
    transport.side_effect = [
        _response(tool_name, tool_input),
        _response("final_answer", {"text": "done"}),
    ]

    assert asyncio.run(agent.arun("Perform the requested action.")) == "done"
    assert transport.await_count == 2
    assert len(posts) == 1
    assert posts[0].tool_name == tool_name
    assert current_security_manager() is None
    if granted:
        assert posts[0].succeeded
        assert posts[0].error is None
        assert denials == []
        if axis is GrantKind.PATH:
            assert reads == [target]
            assert "file content reached the agent" in posts[0].observation
        else:
            probe.effect.assert_awaited_once()
        return

    assert not posts[0].succeeded
    error = posts[0].error
    assert isinstance(error, ToolInvocationError)
    assert error.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
    assert error.retryable is False
    cause = error.__cause__
    assert isinstance(cause, CapabilityDeniedError)
    assert cause.grant_kind == axis.value
    resource = {
        GrantKind.TOOL: probe.name,
        GrantKind.PATH: str(target),
        GrantKind.HOST: "reports.example:443",
    }[axis]
    assert cause.resource == resource
    assert len(denials) == 1
    assert denials[0].grant_kind == axis.value
    assert denials[0].resource == resource
    probe.effect.assert_not_awaited()
    assert reads == []


@pytest.mark.parametrize("model_grant", [None, "other-model", "approved-model"])
def test_secure_agent_model_grant(offline_model, model_grant):
    llm, transport = offline_model
    kwargs = (
        {}
        if model_grant is None
        else {"grants": CapabilityBag.from_grants(models=[model_grant])}
    )
    agent = build_secure_agent(llm, ToolRegistry(), **kwargs)
    denials = []
    agent.events.subscribe(CapabilityDeniedEvent, denials.append)
    transport.return_value = _response("final_answer", {"text": "done"})

    if model_grant == "approved-model":
        assert asyncio.run(agent.arun("Say hello.")) == "done"
        transport.assert_awaited_once()
        assert denials == []
    else:
        with pytest.raises(CapabilityDeniedError) as exc_info:
            asyncio.run(agent.arun("Say hello."))
        assert exc_info.value.grant_kind == GrantKind.MODEL.value
        assert exc_info.value.resource == "approved-model"
        transport.assert_not_awaited()
        assert len(denials) == 1
        assert denials[0].grant_kind == "model"
        assert denials[0].resource == "approved-model"
    assert current_security_manager() is None


@pytest.mark.parametrize("configuration", ["default", "none", "empty"])
def test_opt_in_contract_on_all_grant_axes(configuration, tmp_path):
    kwargs = {
        "default": {},
        "none": {"capability_bag": None},
        "empty": {"capability_bag": CapabilityBag()},
    }[configuration]
    security = SecurityManager(LocalWorkspace(), **kwargs)
    checks = [
        (GrantKind.TOOL, security.check_tool_capability, ("ungranted",)),
        (GrantKind.PATH, security.check_path_capability, (str(tmp_path),)),
        (GrantKind.HOST, security.check_egress, ("ungranted.example", 443)),
        (GrantKind.MODEL, security.check_model_capability, ("ungranted",)),
    ]
    for axis, check, args in checks:
        if configuration == "empty":
            with pytest.raises(CapabilityDeniedError) as exc_info:
                check(*args)
            assert exc_info.value.grant_kind == axis.value
        else:
            assert check(*args) is None
