"""Tests for CapabilityBag, attenuation, and executor enforcement (#47)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from fairlib.core.capability_bag import (
    CapabilityBag,
    attenuate,
    intersect,
    normalize_path_grant,
)
from fairlib.core.errors import (
    CapabilityAttenuationError,
    CapabilityDeniedError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.security.basic_security_manager import BasicSecurityManager


class _EchoTool(AbstractTool):
    name = "echo"
    description = "echo"
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    required_capability = "echo.cap"

    async def acall(self, tool_input):
        return TextResult(result=tool_input.input)


class _ShellishTool(AbstractTool):
    name = "shell"
    description = "shell"
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL
    required_capability = "shell.exec"
    reaches_network = False

    async def acall(self, tool_input):
        return TextResult(result="ran")


def test_normalize_path_grant_resolves_dotdot(tmp_path: Path):
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    grant = normalize_path_grant(str(nested / ".." / ".." / "a"))
    assert grant == os.path.realpath(tmp_path / "a")


def test_allows_path_under_prefix(tmp_path: Path):
    root = tmp_path / "sandbox"
    root.mkdir()
    bag = CapabilityBag.from_grants(path_prefixes=[str(root)])
    assert bag.allows_path(str(root / "file.txt"))
    assert not bag.allows_path(str(tmp_path / "outside.txt"))


def test_attenuate_rejects_widen():
    parent = CapabilityBag.from_grants(tools=["echo"], hosts=["api.example.com:443"])
    requested = CapabilityBag.from_grants(
        tools=["echo", "shell"], hosts=["api.example.com:443"]
    )
    with pytest.raises(CapabilityAttenuationError):
        attenuate(parent, requested)


def test_attenuate_accepts_subset():
    parent = CapabilityBag.from_grants(tools=["echo", "shell"], models=["m1", "m2"])
    requested = CapabilityBag.from_grants(tools=["echo"], models=["m1"])
    child = attenuate(parent, requested)
    assert child.tools == frozenset({"echo"})
    assert child.models == frozenset({"m1"})


def test_intersect_soft():
    parent = CapabilityBag.from_grants(tools=["a", "b"], hosts=["h1", "h2"])
    requested = CapabilityBag.from_grants(tools=["b", "c"], hosts=["h2"])
    got = intersect(parent, requested)
    assert got.tools == frozenset({"b"})
    assert got.hosts == frozenset({"h2"})


def test_empty_bag_denies_all_tools():
    bag = CapabilityBag()
    assert not bag.allows_tool("echo")
    assert not bag.allows_tool("echo", "echo.cap")


def test_tool_grant_by_required_capability_tag():
    bag = CapabilityBag.from_grants(tools=["echo.cap"])
    assert bag.allows_tool("echo", "echo.cap")
    assert not bag.allows_tool("shell", "shell.exec")


def test_executor_denies_ungranted_tool():
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    registry.register_tool(_ShellishTool())
    bag = CapabilityBag.from_grants(tools=["echo"])
    security = BasicSecurityManager(capability_bag=bag)
    executor = ToolExecutor(registry, security)

    ok = asyncio.run(executor.aexecute("echo", "hi"))
    assert ok == "hi"

    with pytest.raises(ToolInvocationError) as exc_info:
        asyncio.run(executor.aexecute("shell", "ls"))
    assert exc_info.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED


def test_executor_allows_by_capability_tag():
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    bag = CapabilityBag.from_grants(tools=["echo.cap"])
    security = BasicSecurityManager(capability_bag=bag)
    executor = ToolExecutor(registry, security)
    assert asyncio.run(executor.aexecute("echo", "x")) == "x"


def test_no_bag_permits_all_tools():
    registry = ToolRegistry()
    registry.register_tool(_ShellishTool())
    executor = ToolExecutor(registry, BasicSecurityManager())
    assert asyncio.run(executor.aexecute("shell", "x")) == "ran"


def test_check_path_and_model_denied():
    bag = CapabilityBag.from_grants(path_prefixes=["/allowed"], models=["m1"])
    security = BasicSecurityManager(capability_bag=bag)
    with pytest.raises(CapabilityDeniedError):
        security.check_path_capability("/etc/passwd")
    with pytest.raises(CapabilityDeniedError):
        security.check_model_capability("m2")
    security.check_model_capability("m1")


def test_host_capability_via_validate_network_egress():
    bag = CapabilityBag.from_grants(hosts=["api.example.com:443"])
    security = BasicSecurityManager(capability_bag=bag)
    security.validate_network_egress("api.example.com", 443)
    with pytest.raises(CapabilityDeniedError):
        security.validate_network_egress("evil.example.com", 443)


def test_path_capability_enforced_via_rooted_file_resolve(tmp_path):
    from pathlib import Path

    from fairlib.modules.action.executor import _CURRENT_SECURITY
    from fairlib.modules.action.tools.builtin_tools._rooted_file_tool import (
        resolve_within_root,
    )

    root = tmp_path / "sandbox"
    root.mkdir()
    (root / "ok.txt").write_text("x")
    bag = CapabilityBag.from_grants(
        path_prefixes=[str(root / "never")],  # root itself not granted
    )
    # Grant only a sibling prefix that does not cover sandbox files.
    other = tmp_path / "other"
    other.mkdir()
    bag = CapabilityBag.from_grants(path_prefixes=[str(other)])
    security = BasicSecurityManager(capability_bag=bag)
    token = _CURRENT_SECURITY.set(security)
    try:
        with pytest.raises(ToolInvocationError) as exc_info:
            resolve_within_root(Path(root), "ok.txt", "read_file")
        assert exc_info.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
    finally:
        _CURRENT_SECURITY.reset(token)

    # Without a bag, root confinement alone still allows sandbox paths.
    token = _CURRENT_SECURITY.set(BasicSecurityManager())
    try:
        got = resolve_within_root(Path(root), "ok.txt", "read_file")
        assert got.name == "ok.txt"
    finally:
        _CURRENT_SECURITY.reset(token)
