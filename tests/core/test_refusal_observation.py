# <NOT_REVIEWED>
"""A call fairlib refused reads as a refusal; a call that ran and failed reads as a failure."""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Any, List, Optional, Sequence

import pytest
from pydantic import BaseModel

from fairlib.core.authorization import Allow, AuthorizationRequest, Decision, Deny
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AuthorizationEvent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action, Thought, ToolCallBatch
from fairlib.core.sandbox import Bound, IsolationLevel
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)
from fairlib.modules.action.tools.builtin_tools.list_dir import ListDirTool
from fairlib.modules.agent.turn_normalize import normalize_step
from fairlib.modules.security.local_workspace import LocalWorkspace

PATIENCE = 10.0

END = "It has no result, and the same call will be refused again."


def refused(tool: str, reason: str) -> str:
    return f"The call to tool '{tool}' was refused: {reason} {END}"


class _Text(BaseModel):
    text: str


class _Tool(AbstractTool):
    description = "A probe."
    input_schema = _Text
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: str = "open_ticket", **declared: Any) -> None:
        self.name = name
        self.reached = 0
        for key, value in declared.items():
            setattr(self, key, value)

    async def acall(
        self, tool_input: BaseModel, context: ToolCallContext
    ) -> ToolOutput:
        self.reached += 1
        return TextResult(result="ok")


class _Raises(_Tool):
    async def acall(
        self, tool_input: BaseModel, context: ToolCallContext
    ) -> ToolOutput:
        raise RuntimeError("boom")


class _RaisesTyped(_Tool):
    async def acall(
        self, tool_input: BaseModel, context: ToolCallContext
    ) -> ToolOutput:
        raise ToolInvocationError(
            "the lookup timed out",
            tool_name=self.name,
            kind=ToolInvocationError.Kind.TIMEOUT,
        )


class _ChecksAtRunTime(_Tool):
    async def acall(
        self, tool_input: BaseModel, context: ToolCallContext
    ) -> ToolOutput:
        assert context.security is not None
        context.security.check_egress("quotes.example.net", 443)
        return TextResult(result="ok")


class _Policy(Authorizer):
    def __init__(self, name: str, decision: Decision) -> None:
        self.name = name
        self._decision = decision

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return self._decision


def _manager(**kwargs: Any) -> SecurityManager:
    return SecurityManager(LocalWorkspace(), **kwargs)


def _results(
    tools: Sequence[AbstractTool],
    calls: Sequence[Action],
    manager: Optional[SecurityManager] = None,
    authorizers: Sequence[Authorizer] = (),
    bus: Optional[AgentEventBus] = None,
) -> List[ToolCallResult]:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    executor = ToolExecutor(registry, manager, events=bus)

    async def drive() -> List[ToolCallResult]:
        found: List[ToolCallResult] = []
        async with executor.run(authorizers=authorizers):
            for step, call in enumerate(calls, start=1):
                found.extend(await executor.aexecute_batch([call], step=step))
        return found

    return asyncio.run(asyncio.wait_for(drive(), PATIENCE))


def _one(
    tool: AbstractTool,
    manager: Optional[SecurityManager] = None,
    tool_input: Optional[dict] = None,
    authorizers: Sequence[Authorizer] = (),
    name: Optional[str] = None,
) -> ToolCallResult:
    call = Action(
        tool_name=name or tool.name,
        tool_input={"text": "hi"} if tool_input is None else tool_input,
        call_id="c1",
    )
    return _results([tool], [call], manager, authorizers)[-1]


# The refusals


def test_an_authorizer_deny_reads_as_a_refusal_with_its_reason() -> None:
    policy = _Policy("ssn", Deny("No tickets that hold a Social Security number."))
    result = _one(_Tool(), _manager(), authorizers=[policy])
    assert result.observation == refused(
        "open_ticket", "No tickets that hold a Social Security number."
    )
    assert result.error is not None and result.error.refused is True
    assert result.error.kind is ToolInvocationError.Kind.REFUSED


def test_a_deny_with_no_reason_reads_as_a_refusal() -> None:
    result = _one(_Tool(), _manager(), authorizers=[_Policy("quiet", Deny(""))])
    assert result.observation == f"The call to tool 'open_ticket' was refused. {END}"


def test_a_rewrite_that_does_not_validate_reads_as_a_refusal_and_keeps_its_detail_for_the_developer() -> (
    None
):
    bus = AgentEventBus()
    events: List[AuthorizationEvent] = []
    bus.subscribe(AuthorizationEvent, events.append)
    call = Action(tool_name="open_ticket", tool_input={"text": "hi"}, call_id="c1")
    tool = _Tool()
    (result,) = _results(
        [tool],
        [call],
        _manager(),
        [_Policy("rewriter", Allow(arguments={"text": 5}))],
        bus,
    )
    assert result.observation == refused(
        "open_ticket",
        "A policy changed its arguments to ones the tool does not accept.",
    )
    assert "valid string" not in result.observation
    assert [event.kind for event in events] == ["deny"]
    assert "do not validate" in events[0].reason
    assert tool.reached == 0


def test_a_capability_denial_reads_as_a_refusal() -> None:
    manager = _manager(capability_bag=CapabilityBag(tools=frozenset({"other"})))
    result = _one(_Tool(), manager)
    assert result.observation == refused(
        "open_ticket", "Tool 'open_ticket' is not granted by the capability bag."
    )


def test_a_spent_external_budget_reads_as_a_refusal() -> None:
    tool = _Tool("send_mail", side_effect=SideEffect.EXTERNAL)
    calls = [
        Action(tool_name="send_mail", tool_input={"text": "a"}, call_id="c1"),
        Action(tool_name="send_mail", tool_input={"text": "b"}, call_id="c2"),
    ]
    results = _results([tool], calls, _manager(external_call_ceiling=1))
    assert results[0].succeeded is True
    assert results[1].observation == refused(
        "send_mail", "This run's budget of 1 external tool calls is spent."
    )
    assert results[1].error is not None
    assert results[1].error.kind is ToolInvocationError.Kind.REFUSED


def test_the_tool_input_scan_reads_as_a_refusal_naming_the_input() -> None:
    manager = _manager(patterns=[re.compile(r"\b\d{3}-\d{2}-\d{4}\b")])
    tool = _Tool()
    result = _one(tool, manager, {"text": "SSN 123-45-6789"})
    assert result.observation == refused(
        "open_ticket", "Its input holds text the security screen does not allow."
    )
    assert result.error is not None
    assert result.error.kind is ToolInvocationError.Kind.REFUSED
    assert tool.reached == 0


def test_an_egress_denial_at_dispatch_reads_as_a_refusal() -> None:
    tool = _Tool("stock_quote", network_egress=[("quotes.example.net", 443)])
    result = _one(tool, _manager(allowed_egress=[("rates.example.com", 443)]))
    assert result.observation == refused(
        "stock_quote", "Network egress to quotes.example.net:443 is not allowed."
    )


def test_an_egress_denial_from_check_egress_in_a_tool_reads_as_a_refusal() -> None:
    tool = _ChecksAtRunTime("fetch")
    result = _one(tool, _manager(allowed_egress=[("rates.example.com", 443)]))
    assert result.observation == refused(
        "fetch", "Network egress to quotes.example.net:443 is not allowed."
    )


def test_an_undeclared_network_tool_reads_as_a_refusal_with_no_declaration_names() -> (
    None
):
    tool = _Tool("headlines", reaches_network=True)
    result = _one(tool, _manager(allowed_egress=[("rates.example.com", 443)]))
    assert result.observation == refused(
        "headlines",
        "Tool 'headlines' reaches the network without naming the hosts it "
        "reaches, and only named hosts are allowed here.",
    )
    assert "network_egress" not in result.observation


@pytest.mark.parametrize("declared", [[], [("rates.example.com", 70000)]])
def test_a_declaration_that_cannot_be_checked_reads_as_a_refusal_and_logs_the_fix(
    declared: list, caplog: pytest.LogCaptureFixture
) -> None:
    tool = _Tool("fetch", network_egress=[("rates.example.com", 443)])
    registry = ToolRegistry()
    registry.register_tool(tool)
    # A declaration changed after registration meets the dispatch check.
    tool.network_egress = declared
    executor = ToolExecutor(
        registry, _manager(allowed_egress=[("rates.example.com", 443)])
    )

    async def drive() -> ToolCallResult:
        async with executor.run():
            (found,) = await executor.aexecute_batch(
                [Action(tool_name="fetch", tool_input={"text": "hi"}, call_id="c1")]
            )
        return found

    with caplog.at_level(logging.WARNING, logger="fairlib.core.tool_executor"):
        result = asyncio.run(asyncio.wait_for(drive(), PATIENCE))
    assert result.observation == refused(
        "fetch",
        "Tool 'fetch' has a network declaration that cannot be checked, so its "
        "network access is not allowed.",
    )
    assert "VERIFIED_NO_AGENT_SIDE_EGRESS" not in result.observation
    assert "network_egress" in caplog.text


def test_an_unknown_tool_reads_as_a_refusal_listing_the_tools() -> None:
    result = _one(_Tool(), _manager(), name="ls")
    assert result.observation == refused(
        "ls", "Unknown tool 'ls'. The tools are: open_ticket."
    )


def test_an_invalid_input_reads_as_a_refusal_with_its_schema_hint() -> None:
    result = _one(_Tool(), _manager(), {"txt": "hi"})
    head, hint = result.observation.split("\n", 1)
    assert head == refused(
        "open_ticket",
        "Input for tool 'open_ticket' has keys the tool does not declare: 'txt'; "
        "send only the fields below, each under the key shown.",
    )
    assert hint.startswith("Expected input for 'open_ticket':\n")


def test_a_non_json_input_reads_as_a_refusal() -> None:
    batch = ToolCallBatch(
        thought=Thought("t"),
        actions=(Action(tool_name="open_ticket", tool_input={"when": {1, 2}}),),
    )
    _, _, refusals = normalize_step(batch, max_actions_per_turn=None)
    assert refusals[0].render_observation() == refused(
        "open_ticket",
        "Its input is not JSON data (TypeError). Send the input as a JSON value.",
    )


def test_a_dispatch_the_sandbox_refused_before_any_child_reads_as_a_refusal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tool = _Tool("bounded", isolation=IsolationLevel.ISOLATED)
    with caplog.at_level(logging.WARNING, logger="fairlib.core.tool_executor"):
        result = _one(tool, None)
    assert result.observation == refused(
        "bounded",
        "Tool 'bounded' must run in a separate process at the isolated level, "
        "and none can be started for it here.",
    )
    assert "raised" not in result.observation
    assert "ToolExecutor(" not in result.observation
    error = result.error
    assert error is not None and error.kind is ToolInvocationError.Kind.REFUSED
    assert type(error.__cause__) is SandboxUnavailableError
    assert "ToolExecutor(" in str(error.__cause__)
    assert "ToolExecutor(" in caplog.text
    assert tool.reached == 0


# The failures


def test_a_tool_that_raises_keeps_the_failure_framing_byte_for_byte() -> None:
    result = _one(_Raises(), _manager())
    assert result.observation == (
        "Error in tool 'open_ticket': Tool 'open_ticket' raised: boom. The call "
        "did not work, and there is no result from it."
    )
    assert result.error is not None and result.error.refused is False


def test_a_tool_that_times_out_keeps_the_failure_framing_byte_for_byte() -> None:
    result = _one(_RaisesTyped(), _manager())
    assert result.observation == (
        "Error in tool 'open_ticket': the lookup timed out. The call did not "
        "work, and there is no result from it."
    )


def test_a_failed_child_run_says_what_failed_and_not_that_the_tool_raised() -> None:
    error = ToolInvocationError.classify(
        SandboxWorkerError(
            "the reply was malformed", kind=SandboxWorkerError.Kind.BAD_REPLY
        ),
        tool_name="calc",
    )
    assert str(error) == (
        "Running tool 'calc' in a separate process failed: the reply was malformed"
    )
    assert error.refused is False
    assert error.render_observation().startswith("Error in tool 'calc': ")


# The rule


@pytest.mark.parametrize(
    "kind",
    [
        ToolInvocationError.Kind.REFUSED,
        ToolInvocationError.Kind.CAPABILITY_DENIED,
        ToolInvocationError.Kind.EGRESS_DENIED,
        ToolInvocationError.Kind.TOOL_NOT_FOUND,
        ToolInvocationError.Kind.VALIDATION,
    ],
)
def test_a_refusal_kind_renders_as_a_refusal(kind: ToolInvocationError.Kind) -> None:
    error = ToolInvocationError("No.", tool_name="t", kind=kind)
    assert error.refused is True
    assert error.render_observation() == f"The call to tool 't' was refused: No. {END}"


@pytest.mark.parametrize(
    "kind",
    [
        ToolInvocationError.Kind.TIMEOUT,
        ToolInvocationError.Kind.CONNECTION,
        ToolInvocationError.Kind.RATE_LIMIT,
        ToolInvocationError.Kind.RESOURCE_EXHAUSTED,
        ToolInvocationError.Kind.UNKNOWN,
    ],
)
def test_a_failure_kind_renders_as_a_failure(kind: ToolInvocationError.Kind) -> None:
    error = ToolInvocationError("No.", tool_name="t", kind=kind)
    assert error.refused is False
    assert error.render_observation() == (
        "Error in tool 't': No. The call did not work, and there is no result from it."
    )


def test_a_refusal_of_several_lines_starts_its_ending_on_a_line_of_its_own() -> None:
    error = ToolInvocationError(
        "The file reads:\n--- end ---",
        tool_name="t",
        kind=ToolInvocationError.Kind.REFUSED,
    )
    assert error.render_observation() == (
        f"The call to tool 't' was refused: The file reads:\n--- end ---\n{END}"
    )


def test_a_validation_refusal_keeps_its_schema_hint_after_the_refusal() -> None:
    error = ToolInputValidationError(
        "Bad input.", tool_name="t", schema_hint="x (string)"
    )
    assert error.render_observation() == (
        f"The call to tool 't' was refused: Bad input. {END}\nExpected input for 't':\n"
        "x (string)"
    )


def test_relabeling_an_error_for_another_tool_keeps_its_message() -> None:
    inner = ToolInvocationError(
        "Its input holds text the security screen does not allow.",
        tool_name="save_note",
        kind=ToolInvocationError.Kind.REFUSED,
    )
    outer = inner.with_tool_name("mcp_notebook_save_note")
    assert str(outer) == str(inner)
    assert outer.kind is inner.kind and outer.tool_name == "mcp_notebook_save_note"


def test_a_path_out_of_a_rooted_tools_root_reads_as_a_refusal(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "outside").mkdir()
    (root / "link").symlink_to(tmp_path / "outside")
    result = _one(ListDirTool(root=str(root)), tool_input={"path": "link"})
    assert result.observation == refused(
        "list_dir", "Path 'link' resolves outside the tool's permitted root."
    )
    error = result.error
    assert error is not None and error.kind is ToolInvocationError.Kind.REFUSED
    assert error.retryable is False


# The failures whose text a refusal never takes


class _RaisesThis(_Tool):
    def __init__(self, raised: Exception) -> None:
        super().__init__()
        self.raised = raised

    async def acall(
        self, tool_input: BaseModel, context: ToolCallContext
    ) -> ToolOutput:
        raise self.raised


FAILED = "The call did not work, and there is no result from it."


@pytest.mark.parametrize(
    ("raised", "observation"),
    [
        (
            TimeoutError("the lookup took too long"),
            "Error in tool 'open_ticket': Tool 'open_ticket' raised: the lookup "
            f"took too long. {FAILED}",
        ),
        (
            SandboxWorkerError("the child died", kind=SandboxWorkerError.Kind.DIED),
            "Error in tool 'open_ticket': Running tool 'open_ticket' in a separate "
            f"process failed: the child died. {FAILED}",
        ),
        (
            ResourceBoundExceededError(
                "The run reached its wall bound of 2 seconds",
                bound=Bound.WALL,
                limit=2.0,
            ),
            "Error in tool 'open_ticket': The run reached its wall bound of 2 "
            f"seconds. {FAILED}\nThe run was stopped at its 'wall' resource bound. "
            "The same call will reach that bound again; change the input or take "
            "a different approach.",
        ),
    ],
    ids=["timeout", "sandbox_worker", "resource_exhausted"],
)
def test_a_failure_kind_keeps_the_failure_framing_byte_for_byte(
    raised: Exception, observation: str
) -> None:
    result = _one(_RaisesThis(raised), _manager())
    assert result.observation == observation
    assert result.error is not None and result.error.refused is False


def test_a_refusal_inside_a_dispatched_tool_follows_its_allow_with_no_second_event(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "outside").mkdir()
    (root / "link").symlink_to(tmp_path / "outside")
    bus = AgentEventBus()
    seen: List[AuthorizationEvent] = []
    bus.subscribe(AuthorizationEvent, seen.append)
    call = Action(tool_name="list_dir", tool_input={"path": "link"}, call_id="c1")
    (result,) = _results([ListDirTool(root=str(root))], [call], bus=bus)
    assert result.error is not None and result.error.refused
    assert result.dispatched is True
    assert [event.kind for event in seen] == ["allow"]
