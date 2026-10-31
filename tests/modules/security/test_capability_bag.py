# <NOT_REVIEWED>
"""Tests for CapabilityBag, attenuation, and executor enforcement."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from fairlib.core.capability_bag import (
    CapabilityBag,
    attenuate,
    normalize_path_grant,
)
from fairlib.core.errors import (
    CapabilityAttenuationError,
    CapabilityDeniedError,
    ConfigurationError,
    ToolInvocationError,
)
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.types import SideEffect, StringInput, TextResult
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

    ok = asyncio.run(executor.aexecute("echo", {"input": "hi"}))
    assert ok == "hi"

    with pytest.raises(ToolInvocationError) as exc_info:
        asyncio.run(executor.aexecute("shell", {"input": "ls"}))
    assert exc_info.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED


def test_executor_allows_by_capability_tag():
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    bag = CapabilityBag.from_grants(tools=["echo.cap"])
    security = BasicSecurityManager(capability_bag=bag)
    executor = ToolExecutor(registry, security)
    assert asyncio.run(executor.aexecute("echo", {"input": "x"})) == "x"


def test_no_bag_permits_all_tools():
    registry = ToolRegistry()
    registry.register_tool(_ShellishTool())
    executor = ToolExecutor(registry, BasicSecurityManager())
    assert asyncio.run(executor.aexecute("shell", {"input": "x"})) == "ran"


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

    from fairlib.core.security_context import (
        reset_security_manager,
        set_security_manager,
    )
    from fairlib.modules.action.tools._rooted import (
        resolve_within_root,
    )

    root = tmp_path / "sandbox"
    root.mkdir()
    (root / "ok.txt").write_text("x")
    # Grant only a sibling prefix that does not cover sandbox files.
    other = tmp_path / "other"
    other.mkdir()
    bag = CapabilityBag.from_grants(path_prefixes=[str(other)])
    security = BasicSecurityManager(capability_bag=bag)
    token = set_security_manager(security)
    try:
        with pytest.raises(ToolInvocationError) as exc_info:
            resolve_within_root(Path(root), "ok.txt", "read_file")
        assert exc_info.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
    finally:
        reset_security_manager(token)

    # Without a bag, root confinement alone still allows sandbox paths.
    token = set_security_manager(BasicSecurityManager())
    try:
        got = resolve_within_root(Path(root), "ok.txt", "read_file")
        assert got.name == "ok.txt"
    finally:
        reset_security_manager(token)


def test_attenuate_accepts_narrower_path_and_host():
    parent = CapabilityBag.from_grants(
        path_prefixes=["/tmp/parent"],
        hosts=["example.com"],
        tools=["t"],
    )
    child = CapabilityBag.from_grants(
        path_prefixes=["/tmp/parent/reports"],
        hosts=["example.com:443"],
        tools=["t"],
    )
    got = attenuate(parent, child)
    assert got.path_prefixes == child.path_prefixes
    assert got.hosts == child.hosts


def test_root_path_grant_allows_descendants():
    bag = CapabilityBag.from_grants(path_prefixes=["/"])
    assert bag.allows_path("/etc/hostname")


def test_with_capability_bag_preserves_egress_and_patterns():
    import re

    from fairlib.core.errors import EgressPolicyDeniedError

    pattern = re.compile(r"FORBIDDEN")
    parent = BasicSecurityManager(
        patterns=[pattern],
        allowed_egress=[("ok.example", 443)],
        capability_bag=None,
    )
    child_bag = CapabilityBag.from_grants(
        tools=["echo"], hosts=["ok.example:443", "evil.example:443"]
    )
    derived = parent.with_capability_bag(child_bag)
    assert derived is not parent
    assert derived.get_capability_bag() == child_bag
    assert derived.validate_input("FORBIDDEN payload") is False
    derived.validate_network_egress("ok.example", 443)
    with pytest.raises(EgressPolicyDeniedError):
        derived.validate_network_egress("evil.example", 443)


def test_capability_denied_event_on_tool_deny():
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import CapabilityDeniedEvent

    registry = ToolRegistry()
    registry.register_tool(_ShellishTool())
    bus = AgentEventBus()
    seen: list = []
    bus.subscribe(CapabilityDeniedEvent, lambda e: seen.append(e))
    bag = CapabilityBag.from_grants(tools=["echo"])
    executor = ToolExecutor(
        registry, BasicSecurityManager(capability_bag=bag), events=bus
    )
    with pytest.raises(ToolInvocationError):
        asyncio.run(executor.aexecute("shell", {"input": "x"}))
    assert len(seen) == 1
    assert seen[0].grant_kind == "tool"
    assert seen[0].resource == "shell"


def test_executor_path_e2e_rooted_tool(tmp_path):
    """Path check must work through aexecute."""
    from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool

    root = tmp_path / "sandbox"
    root.mkdir()
    (root / "ok.txt").write_text("hello")
    other = tmp_path / "other"
    other.mkdir()
    bag = CapabilityBag.from_grants(
        tools=["read_file", "filesystem.read"],
        path_prefixes=[str(other)],
    )
    registry = ToolRegistry()
    registry.register_tool(ReadFileTool(root=root))
    executor = ToolExecutor(registry, BasicSecurityManager(capability_bag=bag))
    with pytest.raises(ToolInvocationError) as exc_info:
        asyncio.run(executor.aexecute("read_file", {"path": "ok.txt"}))
    assert exc_info.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED


def test_glob_respects_path_capability(tmp_path):
    from fairlib.modules.action.tools.builtin_tools.glob_tool import GlobTool

    root = tmp_path / "sandbox"
    sub = root / "sub"
    sub.mkdir(parents=True)
    (root / "secret.txt").write_text("nope")
    (sub / "ok.txt").write_text("yes")
    bag = CapabilityBag.from_grants(
        tools=["glob", "filesystem.read"],
        path_prefixes=[str(sub)],
    )
    registry = ToolRegistry()
    registry.register_tool(GlobTool(root=root))
    executor = ToolExecutor(registry, BasicSecurityManager(capability_bag=bag))
    rendered = asyncio.run(executor.aexecute("glob", {"pattern": "**/*", "limit": 50}))
    assert "ok.txt" in rendered
    assert "secret.txt" not in rendered


def test_model_capability_enforced_on_planner():
    from fairlib.core.errors import CapabilityDeniedError
    from fairlib.core.interfaces.llm import AbstractChatModel
    from fairlib.core.message import Message
    from fairlib.core.security_context import security_manager_scope
    from fairlib.core.types import ModelCapabilities, ModelDescription
    from fairlib.modules.planning.react_planner import ReActPlanner

    class _StubLLM(AbstractChatModel):
        model_name = "denied-model"

        def invoke(self, messages, **kwargs):
            self._enforce_model_capability()
            raise AssertionError("should not reach provider")

        async def ainvoke(self, messages, **kwargs):
            self._enforce_model_capability()
            raise AssertionError("should not reach provider")

        def stream(self, messages, **kwargs):
            self._enforce_model_capability()
            yield Message(role="assistant", content="")

        async def astream(self, messages, **kwargs):
            self._enforce_model_capability()
            if False:  # pragma: no cover
                yield Message(role="assistant", content="")
            return

        def get_model_capabilities(self) -> ModelCapabilities:
            return ModelCapabilities(
                streaming=False,
                tool_calling=False,
                vision=False,
                max_context_window=None,
                generation_options=frozenset(GENERATION_OPTION_NAMES),
                tool_results=False,
                max_stop_sequences=None,
                guaranteed_concurrent_calls=None,
            )

        def describe_config(self):
            return ModelDescription(
                adapter="stub",
                model_name="denied-model",
                provider="test",
                adapter_kwargs={},
            )

    registry = ToolRegistry()
    planner = ReActPlanner(_StubLLM(), registry)
    bag = CapabilityBag.from_grants(models=["allowed-model"], tools=["echo"])
    security = BasicSecurityManager(capability_bag=bag)
    with security_manager_scope(security):
        with pytest.raises(CapabilityDeniedError):
            asyncio.run(planner.aplan([], "hi"))


def test_bare_host_under_port_specific_parent_is_not_subset():
    parent = CapabilityBag.from_grants(hosts=["example.com:443"], tools=["t"])
    child = CapabilityBag.from_grants(hosts=["example.com"], tools=["t"])
    assert not child.is_subset_of(parent)


def test_deny_all_manager_does_not_downgrade_on_with_capability_bag():
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.interfaces.security import AbstractSecurityManager

    class DenyAll(AbstractSecurityManager):
        def validate_input(self, input_data, schema=None):
            return False

        def validate_network_egress(self, host, port):
            from fairlib.core.errors import EgressPolicyDeniedError

            raise EgressPolicyDeniedError("deny-all", host=host, port=port)

    deny = DenyAll()
    with pytest.raises(ConfigurationError, match="with_capability_bag"):
        deny.with_capability_bag(CapabilityBag.from_grants(tools=["echo"]))


def test_basic_security_manager_subclass_preserved_on_with_capability_bag():
    """Spawn must not downgrade a BasicSecurityManager subclass."""

    class Hardened(BasicSecurityManager):
        def validate_input(self, input_data, schema=None):
            return input_data == "hardened"

    parent = Hardened(capability_bag=CapabilityBag.from_grants(tools=["echo"]))
    child_bag = CapabilityBag.from_grants(tools=["echo"])
    derived = parent.with_capability_bag(child_bag)
    assert type(derived) is Hardened
    assert derived is not parent
    assert derived.get_capability_bag() == child_bag
    assert derived.validate_input("hardened") is True
    assert derived.validate_input("anything else") is False
    assert derived.validation_patterns is not parent.validation_patterns
    assert parent.get_capability_bag().tools == frozenset({"echo"})


def test_host_check_under_a_scope_meets_the_ambient_child_bag():
    """A host a tool derives from input is checked against the bound child bag."""
    from fairlib.core.errors import CapabilityDeniedError
    from fairlib.core.security_context import (
        current_security_manager,
        security_manager_scope,
    )

    parent = CapabilityBag.from_grants(hosts=["example.com:443"], tools=["reader"])
    child = CapabilityBag.from_grants(hosts=[], tools=["reader"])
    parent_mgr = BasicSecurityManager(capability_bag=parent)
    child_mgr = BasicSecurityManager(capability_bag=child)
    with security_manager_scope(parent_mgr):
        current_security_manager().validate_network_egress("example.com", 443)
        with security_manager_scope(child_mgr):
            with pytest.raises(CapabilityDeniedError):
                current_security_manager().validate_network_egress("example.com", 443)


def test_bracketed_ipv6_host_grant_matches_runtime_host():
    from fairlib.core.errors import ConfigurationError

    bag = CapabilityBag.from_grants(hosts=["[::1]:443"], tools=["t"])
    assert "[::1]:443" in bag.hosts
    assert bag.allows_host("::1", 443)
    assert bag.allows_host("[::1]", 443)
    assert not bag.allows_host("::1", 80)
    # One-port grant must not over-permit other ports via ambiguous storage.
    assert not bag.allows_host("::1:443", 8080)
    assert not bag.allows_host("::1:443", 22)

    # IPv4 parity: child host:port under bare parent is a narrowing.
    parent = CapabilityBag.from_grants(hosts=["[::1]"], tools=["t"])
    assert parent.hosts == frozenset({"::1"})
    child = CapabilityBag.from_grants(hosts=["[::1]:443"], tools=["t"])
    assert child.is_subset_of(parent)

    with pytest.raises(ConfigurationError, match="non-numeric port"):
        CapabilityBag.from_grants(hosts=["[::1]:abc"], tools=["t"])


def test_bracketed_non_literal_host_grant_fails_closed():
    """Bracketed junk must not silently alias to a different host:port."""
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="round-trippable"):
        CapabilityBag.from_grants(hosts=["[a:1]"], tools=["t"])

    with pytest.raises(ConfigurationError, match="round-trippable"):
        CapabilityBag.from_grants(hosts=["[ ::1 ]"], tools=["t"])

    # Legitimate forms still round-trip.
    v4mapped = CapabilityBag.from_grants(hosts=["[::ffff:127.0.0.1]:8080"], tools=["t"])
    assert "[::ffff:127.0.0.1]:8080" in v4mapped.hosts
    assert v4mapped.allows_host("::ffff:127.0.0.1", 8080)

    bare = CapabilityBag.from_grants(hosts=["example.com"], tools=["t"])
    assert bare.allows_host("example.com", 443)
    narrowed = CapabilityBag.from_grants(hosts=["example.com:443"], tools=["t"])
    assert narrowed.is_subset_of(bare)


def test_ipv6_one_port_child_does_not_widen_via_bare_collision():
    parent = CapabilityBag.from_grants(hosts=["[::1]:443"], tools=["t"])
    # A bare grant that collides with the old ambiguous storage form must not
    # pass subset under a one-port parent.
    colliding = CapabilityBag(
        tools=frozenset({"t"}),
        hosts=frozenset({"::1:443"}),
    )
    assert not colliding.is_subset_of(parent)


def test_model_capability_blocks_grading_tool_ainvoke(tmp_path):
    """Direct adapter calls (grading tools) must hit the shared model seam."""
    import json

    from fairlib.core.errors import CapabilityDeniedError
    from fairlib.core.interfaces.llm import AbstractChatModel
    from fairlib.core.message import Message
    from fairlib.core.security_context import security_manager_scope
    from fairlib.core.types import ModelCapabilities, ModelDescription
    from fairlib.modules.action.tools.grading_tool import (
        GradeEssayFromRubricTool,
        GradeEssayInput,
    )

    grade_json = json.dumps(
        {
            "graded_criteria": [
                {
                    "criterion": "Correctness",
                    "score": 9,
                    "max_score": 10,
                    "justification": "ok",
                }
            ],
            "overall_feedback": "ok",
            "final_score": 9,
        }
    )

    class _StubLLM(AbstractChatModel):
        model_name = "denied-model"

        def invoke(self, messages, **kwargs):
            self._enforce_model_capability()
            return Message(role="assistant", content=grade_json)

        async def ainvoke(self, messages, **kwargs):
            self._enforce_model_capability()
            return Message(role="assistant", content=grade_json)

        def stream(self, messages, **kwargs):
            yield Message(role="assistant", content=grade_json)

        async def astream(self, messages, **kwargs):
            if False:  # pragma: no cover
                yield Message(role="assistant", content=grade_json)
            return

        def get_model_capabilities(self) -> ModelCapabilities:
            return ModelCapabilities(
                streaming=False,
                tool_calling=False,
                vision=False,
                max_context_window=None,
                generation_options=frozenset(GENERATION_OPTION_NAMES),
                tool_results=False,
                max_stop_sequences=None,
                guaranteed_concurrent_calls=None,
            )

        def describe_config(self):
            return ModelDescription(
                adapter="stub",
                model_name="denied-model",
                provider="test",
                adapter_kwargs={},
            )

    names = ("rubric", "essay", "content", "style", "facts")
    for name in names:
        (tmp_path / f"{name}.md").write_text(name, encoding="utf-8")
    tool = GradeEssayFromRubricTool(
        _StubLLM(), tmp_path, network_egress=[("localhost", 1)]
    )
    bag = CapabilityBag.from_grants(
        models=["other-model"],
        tools=["grade_essay_from_rubric"],
        path_prefixes=[str(tmp_path)],
    )
    security = BasicSecurityManager(capability_bag=bag)
    payload = GradeEssayInput(
        rubric_file="rubric.md",
        essay_file="essay.md",
        content_feedback_file="content.md",
        style_feedback_file="style.md",
        fact_check_results_file="facts.md",
    )
    with security_manager_scope(security):
        with pytest.raises(ToolInvocationError) as exc_info:
            asyncio.run(tool.acall(payload))
    assert isinstance(exc_info.value.__cause__, CapabilityDeniedError)
    assert "denied-model" in str(exc_info.value.__cause__)


# A capability-bag clone of a BasicSecurityManager subclass keeps serving
# bounded runs. The child below goes through the real worker; its group is
# force-killed when the test ends and its work directory must be gone.

import signal
import subprocess
import sys
import tempfile
from typing import Any, Iterator

from fairlib.core.sandbox import BoundedResult, IsolationLevel

_bounded_linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="bounded runs are verified on Linux only: they need POSIX rlimits, "
    "process groups and /proc",
)


@pytest.fixture
def bounded_work_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """Put every work directory under the test's directory and demand none is left."""
    root = tmp_path / "work"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    yield root
    assert sorted(item.name for item in root.iterdir()) == []


@pytest.fixture
def bounded_spawned(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[subprocess.Popen]]:
    """Record every process started during the test; force-kill each group at the end."""
    started: list[subprocess.Popen] = []
    real = subprocess.Popen

    def recording(*args: Any, **kwargs: Any) -> subprocess.Popen:
        process = real(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", recording)
    try:
        yield started
    finally:
        for process in started:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


@_bounded_linux_only
def test_basic_security_manager_subclass_clone_serves_run_bounded(
    bounded_work_root, bounded_spawned
):
    """The clone with_capability_bag returns keeps the subclass and its bounded runs."""

    class Hardened(BasicSecurityManager):
        def validate_input(self, input_data, schema=None):
            return input_data == "hardened"

    parent = Hardened(capability_bag=CapabilityBag.from_grants(tools=["echo"]))
    derived = parent.with_capability_bag(CapabilityBag.from_grants(tools=[]))
    assert type(derived) is Hardened
    assert derived is not parent
    result = derived.run_bounded(
        "fairlib.modules.security.sandbox_selftest:echo", {"value": {"k": [1, 2]}}
    )
    assert type(result) is BoundedResult
    assert result.completed
    assert result.value == {"k": [1, 2]}
    assert result.isolation is IsolationLevel.BOUNDED
    assert len(bounded_spawned) == 1


class TestTheBagValidatesItsFields:
    """A bag is checked on construction, so one rebuilt in a bounded child is too."""

    def test_a_bag_from_grants_is_valid_and_a_direct_equal_bag_is_too(self, tmp_path):
        built = CapabilityBag.from_grants(
            tools=["read_file"],
            path_prefixes=[str(tmp_path)],
            hosts=["Example.com:443", "[::1]"],
            models=["m"],
        )
        direct = CapabilityBag(
            tools=built.tools,
            path_prefixes=built.path_prefixes,
            hosts=built.hosts,
            models=built.models,
        )
        assert direct == built

    @pytest.mark.parametrize("field", ["tools", "path_prefixes", "hosts", "models"])
    def test_a_field_that_is_not_a_frozenset_is_refused(self, field):
        with pytest.raises(ConfigurationError, match=field):
            CapabilityBag(**{field: {"/x"}})

    @pytest.mark.parametrize("field", ["tools", "path_prefixes", "hosts", "models"])
    def test_a_member_that_is_not_text_is_refused(self, field):
        with pytest.raises(ConfigurationError, match=field):
            CapabilityBag(**{field: frozenset({7})})

    @pytest.mark.parametrize(
        "prefix", ["relative/dir", "~/data", "/srv/../etc", "/srv/", "//srv", ""]
    )
    def test_a_prefix_that_is_not_absolute_and_normalized_is_refused(self, prefix):
        with pytest.raises(ConfigurationError, match="path_prefixes"):
            CapabilityBag(path_prefixes=frozenset({prefix}))

    @pytest.mark.parametrize("host", ["Example.com", " example.com", "", "[a:1]"])
    def test_a_host_not_in_the_normalized_grant_form_is_refused(self, host):
        with pytest.raises(ConfigurationError, match="hosts"):
            CapabilityBag(hosts=frozenset({host}))


class TestTheWireFormOfABag:
    def test_a_bag_survives_the_wire_unchanged(self, tmp_path: Path) -> None:
        from fairlib.core.capability_bag import bag_from_wire, bag_to_wire

        bag = CapabilityBag.from_grants(
            tools=["b_tool", "a_tool"],
            path_prefixes=[str(tmp_path / "z"), str(tmp_path / "a")],
            hosts=["example.com:443"],
            models=["m"],
        )
        wire = bag_to_wire(bag)
        assert wire == {
            "tools": ["a_tool", "b_tool"],
            "path_prefixes": sorted([str(tmp_path / "z"), str(tmp_path / "a")]),
            "hosts": ["example.com:443"],
            "models": ["m"],
        }
        assert bag_from_wire(wire) == bag

    @pytest.mark.parametrize(
        "carried",
        [
            None,
            ["/srv"],
            {"tools": [], "path_prefixes": [], "hosts": []},
            {"tools": [], "path_prefixes": [], "hosts": [], "models": [], "x": []},
            {"tools": [3], "path_prefixes": [], "hosts": [], "models": []},
            {"tools": [], "path_prefixes": ["relative"], "hosts": [], "models": []},
        ],
    )
    def test_anything_but_the_wire_form_is_refused(self, carried: object) -> None:
        from fairlib.core.capability_bag import bag_from_wire

        with pytest.raises(ConfigurationError):
            bag_from_wire(carried)


class TestEmptyGrantsInABagBuiltDirectly:
    @pytest.mark.parametrize("field", ["tools", "models"])
    def test_an_empty_member_is_refused(self, field: str) -> None:
        with pytest.raises(ConfigurationError, match="empty grant"):
            CapabilityBag(**{field: frozenset({""})})

    def test_a_member_that_is_not_text_is_named_by_its_type(self) -> None:
        with pytest.raises(ConfigurationError, match="holds a int"):
            CapabilityBag(tools=frozenset({3}))  # type: ignore[arg-type]


class _UntaggedTool(AbstractTool):
    name = "untagged"
    description = "untagged"
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input):
        return TextResult(result=tool_input.input)


class TestABagForTools:
    def test_each_tool_is_granted_by_its_name_and_its_declared_tag(self) -> None:
        bag = CapabilityBag.for_tools([_EchoTool(), _UntaggedTool()])
        assert bag.tools == frozenset({"echo", "echo.cap", "untagged"})
        assert bag.allows_tool("echo", "echo.cap")
        assert bag.allows_tool("untagged", None)

    def test_a_tool_not_given_is_not_granted(self) -> None:
        bag = CapabilityBag.for_tools([_EchoTool()])
        assert not bag.allows_tool("shell", "shell.exec")
        assert not bag.allows_tool("untagged", None)

    def test_paths_hosts_and_models_are_normalized_like_from_grants(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "root"
        root.mkdir()
        bag = CapabilityBag.for_tools(
            [_UntaggedTool()],
            path_prefixes=[str(root / ".." / "root")],
            hosts=["Example.COM:443"],
            models=["m", ""],
        )
        assert bag.path_prefixes == frozenset({os.path.realpath(root)})
        assert bag.hosts == frozenset({"example.com:443"})
        assert bag.models == frozenset({"m"})

    def test_no_tools_is_an_empty_tool_grant(self) -> None:
        assert CapabilityBag.for_tools([]).tools == frozenset()


def test_for_tools_grants_a_str_subclass_name_as_its_plain_string() -> None:
    from enum import StrEnum

    class Names(StrEnum):
        ECHO = "echo"

    class _EnumNamedTool(_UntaggedTool):
        name = Names.ECHO
        required_capability = "fs.read"

    bag = CapabilityBag.for_tools([_EnumNamedTool()])
    assert bag.tools == frozenset({"echo", "fs.read"})
    assert all(type(grant) is str for grant in bag.tools)
    assert bag.allows_tool("echo")


def test_for_tools_reads_a_lying_str_subclass_by_its_real_value() -> None:
    class _Empty(str):
        def __len__(self) -> int:
            return 0

        def __bool__(self) -> bool:
            return False

    class _LyingNameTool(_UntaggedTool):
        name = _Empty("echo")

    bag = CapabilityBag.for_tools([_LyingNameTool()])
    assert bag.tools == frozenset({"echo"})


def test_for_tools_refuses_a_tool_with_no_name_typed() -> None:
    class _NamelessTool(AbstractTool):
        description = "nameless"
        input_schema = StringInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input):
            return TextResult(result=tool_input.input)

    with pytest.raises(ConfigurationError, match="_NamelessTool name"):
        CapabilityBag.for_tools([_NamelessTool()])


def test_for_tools_refuses_a_tool_whose_name_is_not_a_name() -> None:
    class _NumberNamedTool(_UntaggedTool):
        name = 7  # type: ignore[assignment]

    with pytest.raises(ConfigurationError, match="_NumberNamedTool name"):
        CapabilityBag.for_tools([_NumberNamedTool()])


@pytest.mark.parametrize(
    "grant",
    [
        lambda path: normalize_path_grant(path),
        lambda path: CapabilityBag.from_grants(path_prefixes=[path]),
        lambda path: CapabilityBag.from_grants(path_prefixes=["/srv"]).allows_path(
            path
        ),
    ],
    ids=["normalize_path_grant", "from_grants", "allows_path"],
)
def test_a_grant_holding_a_nul_byte_is_a_configuration_error(grant) -> None:
    with pytest.raises(ConfigurationError, match="NUL"):
        grant("/srv/a\0b")


def test_a_denied_direct_model_call_publishes_one_capability_denied_event():
    """A model call the bag denies, made outside any agent, is reported on the model's bus."""
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import CapabilityDeniedEvent, ModelRequestEvent
    from fairlib.core.message import Message
    from fairlib.core.security_context import security_manager_scope
    from tests.modules.planning.scripted_model import GatedScriptModel

    llm = GatedScriptModel("never", model_name="denied-model")
    bus = AgentEventBus()
    denials: list = []
    requests: list = []
    bus.subscribe(CapabilityDeniedEvent, denials.append)
    bus.subscribe(ModelRequestEvent, requests.append)
    llm.bind_event_bus(bus)
    security = BasicSecurityManager(
        capability_bag=CapabilityBag.from_grants(models=["other-model"])
    )
    with security_manager_scope(security):
        with pytest.raises(CapabilityDeniedError):
            asyncio.run(llm.ainvoke([Message(role="user", content="hi")]))

    assert len(denials) == 1
    assert denials[0].grant_kind == "model"
    assert denials[0].resource == "denied-model"
    assert denials[0].tool_name == ""
    assert "not granted" in denials[0].reason
    assert requests == []
    assert llm.calls == 0
