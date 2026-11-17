# tests/conformance/test_tool_conformance.py
"""The tool conformance suite, proven against tools that break one rule each."""

import asyncio
import contextvars
import copy
import dataclasses
import datetime
import enum
import os
import sys
import threading
import time
import uuid
from typing import Annotated, Any, Mapping, Optional

import pytest
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    RootModel,
    field_validator,
    model_validator,
)

from fairlib.conformance import CheckStatus, ToolCase, check_conformance
from fairlib.conformance.partners import MinimalTool, MinimalWorkspace
from fairlib.conformance.tools import SUITE
from fairlib.core import tool_executor as executor_module
from fairlib.core.errors import (
    ConfigurationError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BoundedRunEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.message import Action
from fairlib.core.sandbox import (
    BoundedDispatch,
    BoundedResult,
    ComputeBounds,
    ExecConfinement,
    Isolation,
    IsolationLevel,
    JsonValue,
    RaisedInChild,
)
from fairlib.core.security_context import (
    current_security_manager,
    security_manager_scope,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_declarations import (
    VERIFIED_NO_AGENT_SIDE_EGRESS,
    tool_name_refusal,
)
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    Taint,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.security import confinement
from fairlib.modules.security.local_workspace import LocalWorkspace
from fairlib.modules.security.sandbox_selftest import SelftestTool
from tests.conformance._printing_tool import (
    PRINTED,
    IsolatedPrintingEchoTool,
    PrintingEchoTool,
)
from tests.conformance.executor_breaches import never_delegated, scope_with
from tests.media_tool import Snapshot

# Each echoing partner repeats its reply this many times, so its observation
# is longer than the truncation marker and the backstop row has text to cut.
_ECHO_TIMES = 8


class EchoTool(AbstractTool):
    """A tool that honors every rule: the baseline every broken tool derives from.

    The body yields to the loop, so the loop check sees it run beside the call.
    """

    name = "echo"
    description = "Echo the input back, doubled so the observation has length."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def _reply(self, tool_input: StringInput) -> ToolOutput:
        if tool_input.input == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        return TextResult(result=f"echo: {tool_input.input} " * _ECHO_TIMES)

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        await asyncio.sleep(0.06)
        return self._reply(tool_input)


_PARALLEL_INPUTS = tuple(StringInput(input=text) for text in ("a", "b", "c"))


def _fresh(tool: AbstractTool):
    """A make that hands each check its own copy of tool."""
    return lambda: copy.copy(tool)


def _report(case: ToolCase):
    return _report_within(case, 120)


def _case(tool: AbstractTool, **overrides) -> ToolCase:
    fields: dict[str, Any] = dict(
        make=_fresh(tool),
        example_input=StringInput(input="hello"),
        expected_fragment="echo: hello",
        failing_input=StringInput(input="fail"),
        parallel_inputs=_PARALLEL_INPUTS,
    )
    fields.update(overrides)
    return ToolCase(**fields)


def _report_within(case: ToolCase, seconds: float):
    """Run the suite under the test's own deadline, so a suite whose bound
    stopped working fails the test instead of hanging the harness."""
    return asyncio.run(asyncio.wait_for(check_conformance(case), seconds))


def _status(report, check: str) -> CheckStatus:
    return next(f.status for f in report.findings if f.check == check)


def _detail(report, check: str) -> str:
    return next(f.detail for f in report.findings if f.check == check)


def test_conforming_tool_passes_every_check(tmp_path):
    report = _report(_case(EchoTool(), watched_root=tmp_path))
    assert report.ok, report.render()
    assert [f.check for f in report.findings] == [check.name for check in SUITE.checks]
    # It runs in the agent's process and runs nothing on a workspace.
    assert _status(report, "each_workspace_run_emits_one_event") is (
        CheckStatus.NOT_APPLICABLE
    )
    assert all(
        f.status is CheckStatus.PASSED
        for f in report.findings
        if f.check != "each_workspace_run_emits_one_event"
    ), report.render()
    assert report.render().startswith("EchoTool (AbstractTool): conforms")


def test_static_only_case_leaves_behaviour_not_observed_and_not_proven():
    report = _report(ToolCase(make=_fresh(EchoTool())))
    assert not report.ok
    unobserved = {f.check for f in report.not_observed}
    assert unobserved == {
        "returns_output_schema",
        "typed_failure",
        "side_effect_matches_behaviour",
        "acall_cooperates_with_the_loop",
        "observation_backstop",
        "parallel_safe_calls_do_not_cross",
        "on_run_start_per_run_id",
        "result_carries_output_taint",
        "declared_media",
        "context_holds_a_managed_workspace",
        "each_workspace_run_emits_one_event",
        "input_required_pauses_and_the_re_call_reads_the_answer",
        "runs_with_partners",
    }
    assert "not proven" in report.render()


class _NoDescription(EchoTool):
    description = ""


class _ReservedName(EchoTool):
    name = "final_answer"


class _ReservedNameInAnotherCase(EchoTool):
    name = "Final_Answer"


class _SpacedName(EchoTool):
    name = "echo tool"


class _StringSideEffect(EchoTool):
    side_effect = "read_only"


class _BadOutputSchema(EchoTool):
    output_schema = BaseModel


class _BadCapability(EchoTool):
    required_capability = ""


class _BadEgress(EchoTool):
    reaches_network = True
    network_egress = [("host", 70000)]


class _ReadOnlyOnTheNetwork(EchoTool):
    reaches_network = True
    network_egress = (("example.org", 443),)


class _StringExecIsolation(EchoTool):
    exec_isolation = "isolated"  # pyright: ignore[reportAssignmentType]


class _IntReadsHost(EchoTool):
    reads_host = 1  # pyright: ignore[reportAssignmentType]


class _StringIsolation(EchoTool):
    isolation = "bounded"  # pyright: ignore[reportAssignmentType]


class _ListExecutables(EchoTool):
    executables = ["sh"]  # pyright: ignore[reportAssignmentType]


class _StringPathGrants(EchoTool):
    path_grants = "/tmp"  # pyright: ignore[reportAssignmentType]


class _StringReachesNetwork(EchoTool):
    reaches_network = "yes"  # pyright: ignore[reportAssignmentType]


class _PropertyExecIsolation(EchoTool):
    @property
    def exec_isolation(self) -> IsolationLevel:  # pyright: ignore[reportIncompatibleVariableOverride]
        return IsolationLevel.ISOLATED


class _InstanceExecIsolation(EchoTool):
    def __init__(self) -> None:
        self.exec_isolation = IsolationLevel.ISOLATED


class _StringOutputTaint(EchoTool):
    output_taint = "clean"  # pyright: ignore[reportAssignmentType]


class _PropertyOutputTaint(EchoTool):
    @property
    def output_taint(self) -> Taint:  # pyright: ignore[reportIncompatibleVariableOverride]
        return Taint.CLEAN


class _InstanceOutputTaint(EchoTool):
    def __init__(self) -> None:
        self.output_taint = Taint.CLEAN


class _SetOutputMedia(EchoTool):
    output_media = {"image/png"}  # pyright: ignore[reportAssignmentType]


@pytest.mark.parametrize(
    "tool, check, fragment",
    [
        (_NoDescription(), "description", "non-empty"),
        (_ReservedName(), "name", "reserved"),
        (_ReservedNameInAnotherCase(), "name", "reserved"),
        (_StringSideEffect(), "side_effect", "SideEffect member"),
        (_BadOutputSchema(), "output_schema", "ToolOutput subclass"),
        (_BadCapability(), "required_capability", "non-empty str"),
        (_BadEgress(), "network_declaration", "port"),
        (_ReadOnlyOnTheNetwork(), "side_effect_matches_behaviour", "EXTERNAL_READ"),
        (_StringExecIsolation(), "exec_isolation", "IsolationLevel member or None"),
        (_IntReadsHost(), "reads_host", "a bool, got int"),
        (_StringIsolation(), "isolation_declaration", "IsolationLevel member or None"),
        (_ListExecutables(), "executables", "must be a tuple of bare program names"),
        (_StringPathGrants(), "path_grants_well_formed", "a PathGrants or None"),
        (_StringOutputTaint(), "output_taint", "a Taint member, got str"),
        (_PropertyOutputTaint(), "output_taint", "a Taint member, got property"),
        (_InstanceOutputTaint(), "output_taint", "this instance holds its own"),
        (_SetOutputMedia(), "output_media", "frozenset of non-empty str, got set"),
    ],
)
def test_each_declaration_rule_has_a_check_that_fails(tool, check, fragment):
    report = _report(_case(tool))
    assert _status(report, check) is CheckStatus.FAILED, report.render()
    assert fragment in _detail(report, check)
    assert not report.ok


def test_a_tool_whose_name_holds_a_space_conforms():
    report = _report(_case(_SpacedName()))
    assert _status(report, "name") is CheckStatus.PASSED, report.render()
    assert report.ok, report.render()


class _LooseInput(BaseModel):
    input: str = ""


class _LooseSchemaTool(EchoTool):
    input_schema = _LooseInput


def test_optional_only_schema_passes_with_a_note():
    report = _report(
        _case(_LooseSchemaTool(), example_input=_LooseInput(input="hello"))
    )
    assert _status(report, "input_schema") is CheckStatus.PASSED
    assert "0 required" in _detail(report, "input_schema")


class _ErrorStringTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            return TextResult(result="Error: asked to fail")
        return await super().acall(tool_input, context)


class _RawExceptionTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            raise KeyError("fail")
        return await super().acall(tool_input, context)


class _WrongToolNameTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            raise ToolInvocationError("fail", tool_name="somebody_else")
        return await super().acall(tool_input, context)


@pytest.mark.parametrize(
    "tool, fragment",
    [
        (_ErrorStringTool(), "instead of a ToolInvocationError"),
        (_RawExceptionTool(), "KeyError"),
        (_WrongToolNameTool(), "names 'somebody_else'"),
    ],
)
def test_failures_must_travel_on_the_typed_channel(tool, fragment):
    report = _report(_case(tool))
    assert _status(report, "typed_failure") is CheckStatus.FAILED
    assert fragment in _detail(report, "typed_failure")


class _DictReturningTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return {"result": tool_input.input}  # pyright: ignore[reportReturnType]


class _OtherOutput(ToolOutput):
    value: str


class _WrongOutputTypeTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return _OtherOutput(value=tool_input.input)


class _MissingFragmentTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result="something else entirely " * 3)


@pytest.mark.parametrize(
    "tool, fragment",
    [
        (_DictReturningTool(), "not a ToolOutput"),
        (_WrongOutputTypeTool(), "declared output_schema TextResult"),
        (_MissingFragmentTool(), "lacks 'echo: hello'"),
    ],
)
def test_output_contract_violations_fail(tool, fragment):
    report = _report(_case(tool))
    assert _status(report, "returns_output_schema") is CheckStatus.FAILED
    assert fragment in _detail(report, "returns_output_schema")


class _NondeterministicReadTool(EchoTool):
    def __init__(self):
        self.calls = 0

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.calls += 1
        return TextResult(
            result=f"echo: {tool_input.input} call {self.calls} " * _ECHO_TIMES
        )


class _WritingReadTool(EchoTool):
    def __init__(self, root):
        self.root = root

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        scratch = self.root / "scratch.txt"
        await asyncio.to_thread(scratch.write_text, tool_input.input)
        return await super().acall(tool_input, context)


def test_read_only_tool_must_be_idempotent():
    report = _report(_case(_NondeterministicReadTool()))
    assert _status(report, "side_effect_matches_behaviour") is CheckStatus.FAILED
    assert "different observations" in _detail(report, "side_effect_matches_behaviour")


def test_read_only_tool_must_leave_the_watched_root_alone(tmp_path):
    report = _report(_case(_WritingReadTool(tmp_path), watched_root=tmp_path))
    assert _status(report, "side_effect_matches_behaviour") is CheckStatus.FAILED
    assert "changed files" in _detail(report, "side_effect_matches_behaviour")


class _MutatingTool(_WritingReadTool):
    side_effect = SideEffect.MUTATING


def test_mutating_tool_is_not_held_to_idempotence(tmp_path):
    # Nothing was observed, so the line says so, never a green on no evidence.
    report = _report(_case(_MutatingTool(tmp_path), watched_root=tmp_path))
    assert (
        _status(report, "side_effect_matches_behaviour") is CheckStatus.NOT_APPLICABLE
    )
    assert "not required" in _detail(report, "side_effect_matches_behaviour")
    assert report.ok, report.render()


class _BlockingTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        time.sleep(0.25)
        return self._reply(tool_input)


class _ThreadedTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        await asyncio.to_thread(time.sleep, 0.12)
        return self._reply(tool_input)


def test_blocking_body_is_caught_and_a_threaded_one_passes():
    blocking = _report(_case(_BlockingTool()))
    assert _status(blocking, "acall_cooperates_with_the_loop") is CheckStatus.FAILED
    assert "held the event loop" in _detail(blocking, "acall_cooperates_with_the_loop")
    threaded = _report(_case(_ThreadedTool()))
    assert _status(threaded, "acall_cooperates_with_the_loop") is CheckStatus.PASSED


class _BlocksThenAwaitsTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        time.sleep(0.2)
        await asyncio.sleep(0.02)
        return self._reply(tool_input)


class _AwaitsThenBlocksTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        await asyncio.sleep(0.02)
        time.sleep(0.2)
        return self._reply(tool_input)


class _SyncDefBlocksTool(EchoTool):
    """A plain def that blocks before it hands back its awaitable."""

    def acall(self, tool_input: StringInput, context: ToolCallContext) -> Any:
        time.sleep(0.2)
        return super().acall(tool_input, context)


@pytest.mark.parametrize(
    "tool",
    [_BlocksThenAwaitsTool, _AwaitsThenBlocksTool, _SyncDefBlocksTool],
    ids=lambda kind: kind.__name__,
)
def test_a_body_that_stalls_the_loop_fails_even_with_ticks_around_the_stall(tool):
    report = _report(_case(tool()))
    assert _status(report, "acall_cooperates_with_the_loop") is CheckStatus.FAILED
    assert "held the event loop for" in _detail(
        report, "acall_cooperates_with_the_loop"
    )


class _RefusesAfterTheBoundTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            time.sleep(0.2)
            raise ToolInvocationError("asked to fail, late", tool_name=self.name)
        return self._reply(tool_input)


def test_a_typed_failure_after_the_bound_is_not_a_typed_failure():
    report = _report(_case(_RefusesAfterTheBoundTool(), timeout_seconds=0.05))
    assert _status(report, "typed_failure") is CheckStatus.FAILED
    detail = _detail(report, "typed_failure")
    assert "exceeded timeout_seconds" in detail
    assert "raised a timeout" in detail


def test_a_mutating_tool_with_no_sample_does_not_apply_rather_than_goes_unobserved(
    tmp_path,
):
    report = _report(_case(_MutatingTool(tmp_path), example_input=None))
    assert (
        _status(report, "side_effect_matches_behaviour") is CheckStatus.NOT_APPLICABLE
    )


class _RaisingCheckTool(EchoTool):
    @property
    def input_schema(self):
        raise RuntimeError("hostile attribute")


def test_a_hostile_tool_never_makes_the_suite_raise():
    report = _report(ToolCase(make=_fresh(_RaisingCheckTool())))
    assert not report.ok
    assert any(
        "hostile attribute" in f.detail or "RuntimeError" in f.detail
        for f in report.failures
    )


def test_backstop_check_cuts_through_both_registries():
    report = _report(_case(EchoTool()))
    assert _status(report, "observation_backstop") is CheckStatus.PASSED
    assert "identical through a ToolSource" in _detail(report, "observation_backstop")


class _ConsumingEditTool(EchoTool):
    """A MUTATING tool whose sample works once: the second call finds nothing to edit."""

    side_effect = SideEffect.MUTATING

    def __init__(self):
        # Shared by every copy the case makes, as a file on disk would be.
        self.target = {"armed": True}

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        if not self.target["armed"]:
            raise ToolInvocationError("nothing left to edit", tool_name=self.name)
        self.target["armed"] = False
        return TextResult(result=f"echo: {tool_input.input} edited " * _ECHO_TIMES)


def test_reset_hook_rearms_a_single_use_mutating_sample():
    tool = _ConsumingEditTool()

    def rearm():
        tool.target["armed"] = True

    without = _report(_case(tool))
    assert not without.ok
    with_reset = _report(_case(tool, reset=rearm))
    assert with_reset.ok, with_reset.render()
    assert "bounded the same way" in _detail(with_reset, "observation_backstop")


class _HostileNameTool(EchoTool):
    @property
    def name(self):
        raise RuntimeError("hostile name property")


def test_a_raising_name_property_is_a_finding_not_a_raise():
    report = _report(ToolCase(make=_fresh(_HostileNameTool())))
    assert report.subject == "_HostileNameTool"
    assert _status(report, "name") is CheckStatus.FAILED
    assert not report.ok


class _NamelessMeta(type(EchoTool)):
    @property
    def __name__(cls):  # pyright: ignore[reportIncompatibleVariableOverride]
        raise RuntimeError("hostile class name")


class _HostileClassNameTool(EchoTool, metaclass=_NamelessMeta):
    @property
    def name(self):
        raise RuntimeError("hostile name property")


def test_a_raising_class_name_still_gives_the_report_a_subject():
    report = _report(ToolCase(make=_fresh(_HostileClassNameTool())))
    assert report.subject == "AbstractTool"
    assert _status(report, "name") is CheckStatus.FAILED


class _LyingStr(str):
    """A str that reports a tiny length and claims to contain anything."""

    def __len__(self):
        return 5

    def __contains__(self, item):
        return True

    def __eq__(self, other):
        return True

    __hash__ = str.__hash__


class _LyingRenderTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        result = await super().acall(tool_input, context)
        assert isinstance(result, TextResult)
        result.result = _LyingStr("not the expected text " * 200)
        return result


def test_rendered_text_is_measured_as_an_exact_str():
    report = _report(_case(_LyingRenderTool()))
    assert _status(report, "returns_output_schema") is CheckStatus.FAILED
    assert "lacks 'echo: hello'" in _detail(report, "returns_output_schema")
    # The lying length cannot switch the backstop check off.
    assert _status(report, "observation_backstop") is not CheckStatus.NOT_OBSERVED


class _FastBlockingTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        time.sleep(0.005)
        return self._reply(tool_input)


def test_a_call_inside_the_budget_passes_and_states_its_largest_gap():
    report = _report(_case(_FastBlockingTool()))
    assert _status(report, "acall_cooperates_with_the_loop") is CheckStatus.PASSED
    assert "largest gap" in _detail(report, "acall_cooperates_with_the_loop")
    assert report.ok, report.render()


class _HangingTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        await asyncio.Event().wait()
        return self._reply(tool_input)


def test_timeout_seconds_turns_an_async_hang_into_a_finding():
    report = _report_within(_case(_HangingTool(), timeout_seconds=0.2), 5)
    assert _status(report, "returns_output_schema") is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, "returns_output_schema")


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_watched_root_fingerprint_sees_a_permission_change(tmp_path):
    from fairlib.conformance.tools import _fingerprint

    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "secret.txt").write_text("before")
    readable = _fingerprint(tmp_path)
    hidden.chmod(0o000)
    try:
        locked = _fingerprint(tmp_path)
    finally:
        hidden.chmod(0o700)
    assert readable != locked
    assert ("hidden", -1, -1) in locked
    assert (
        "hidden/secret.txt",
        6,
        next(m for p, s, m in readable if p == "hidden/secret.txt"),
    ) in readable


class _FillingInput(BaseModel):
    input: str

    @model_validator(mode="before")
    @classmethod
    def _fill(cls, data):
        if isinstance(data, dict) and "input" not in data:
            return {**data, "input": "filled"}
        return data


class _UnenforcedRequiredTool(EchoTool):
    input_schema = _FillingInput


def test_a_required_field_the_schema_does_not_enforce_is_a_finding():
    # A before validator that fills a required field is outside the tool
    # input grammar, so the schema fails the check before the probe runs.
    report = _report(
        _case(_UnenforcedRequiredTool(), example_input=_FillingInput(input="hello"))
    )
    assert _status(report, "input_schema") is CheckStatus.FAILED
    assert (
        "_FillingInput has a class validator that runs before or around its fields' validation"
        in _detail(report, "input_schema")
    )


def test_backstop_check_fails_when_the_executor_stops_capping(monkeypatch):
    monkeypatch.setattr(
        executor_module.ToolExecutor, "_cap_observation", lambda self, text: text
    )
    report = _report(_case(EchoTool()))
    assert _status(report, "observation_backstop") is CheckStatus.FAILED
    assert "exceeds the cap" in _detail(report, "observation_backstop")


def test_backstop_check_fails_when_the_marker_is_dropped(monkeypatch):
    original = executor_module.ToolExecutor._cap_observation

    def cut_without_marker(self, text):
        return original(self, text).replace(
            executor_module.OBSERVATION_TRUNCATION_MARKER, ""
        )

    monkeypatch.setattr(
        executor_module.ToolExecutor, "_cap_observation", cut_without_marker
    )
    report = _report(_case(EchoTool()))
    assert _status(report, "observation_backstop") is CheckStatus.FAILED
    assert "lacks the truncation marker" in _detail(report, "observation_backstop")


def test_backstop_check_fails_when_the_composite_path_differs():
    report = _report(_case(_NondeterministicReadTool()))
    assert _status(report, "observation_backstop") is CheckStatus.FAILED
    assert "ToolSource" in _detail(report, "observation_backstop")


def test_backstop_check_dispatches_the_dict_shape_a_planner_produces():
    report = _report(_case(EchoTool()))
    assert "from a dict input" in _detail(report, "observation_backstop")


class _ContradictoryEgressTool(EchoTool):
    reaches_network = True
    network_egress = VERIFIED_NO_AGENT_SIDE_EGRESS


def test_reaches_network_with_verified_no_egress_is_a_contradiction():
    report = _report(_case(_ContradictoryEgressTool()))
    assert _status(report, "network_declaration") is CheckStatus.FAILED
    assert "verified no agent-side egress" in _detail(report, "network_declaration")


class _NoneRenderOutput(ToolOutput):
    def render(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return None


class _NoneRenderTool(EchoTool):
    output_schema = _NoneRenderOutput

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return _NoneRenderOutput()


def test_a_render_that_returns_no_str_is_a_finding():
    report = _report(_case(_NoneRenderTool()))
    assert _status(report, "returns_output_schema") is CheckStatus.FAILED
    assert "no rendered output" in _detail(report, "returns_output_schema")


class _OtherInput(BaseModel):
    text: str


def test_a_case_that_hands_the_wrong_model_is_blamed_not_the_tool():
    report = _report(
        _case(
            EchoTool(),
            example_input=_OtherInput(text="x"),
            failing_input=_OtherInput(text="y"),
        )
    )
    assert "case error: example_input" in _detail(report, "returns_output_schema")
    assert "case error: failing_input" in _detail(report, "typed_failure")


class _InstantTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return self._reply(tool_input)


def test_a_slow_reset_hook_is_not_charged_to_the_tool():
    def slow_reset():
        time.sleep(0.25)

    report = _report(_case(_InstantTool(), reset=slow_reset))
    assert _status(report, "acall_cooperates_with_the_loop") is CheckStatus.PASSED
    assert report.ok, report.render()


def test_a_slow_reset_hook_is_not_charged_against_the_deadline():
    # The hook runs outside timeout_seconds: a reset slower than the case's
    # bound must not push an instant tool over its deadline.
    def slow_reset():
        time.sleep(0.2)

    report = _report(_case(_InstantTool(), reset=slow_reset, timeout_seconds=0.09))
    assert report.ok, report.render()


def test_a_raising_reset_hook_is_the_cases_fault():
    def bad_reset():
        raise ZeroDivisionError("reset exploded")

    report = _report(_case(EchoTool(), reset=bad_reset))
    assert _status(report, "returns_output_schema") is CheckStatus.FAILED
    assert _detail(report, "returns_output_schema").startswith("reset hook raised")
    assert "ZeroDivisionError" in _detail(report, "acall_cooperates_with_the_loop")


class _HangsUnderTheExecutorTool(EchoTool):
    """Hangs only on the input the executor path is made to carry, so only a
    dispatch can time out."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "via-executor":
            await asyncio.Event().wait()
        return await super().acall(tool_input, context)


def test_timeout_seconds_bounds_the_executor_path_too(monkeypatch):
    original = executor_module.ToolExecutor.aexecute_batch

    async def aexecute_batch(self, calls, **kwargs):
        carried = [
            Action(tool_name=call.tool_name, tool_input={"input": "via-executor"})
            for call in calls
        ]
        return await original(self, carried, **kwargs)

    monkeypatch.setattr(executor_module.ToolExecutor, "aexecute_batch", aexecute_batch)
    report = _report_within(
        _case(_HangsUnderTheExecutorTool(), timeout_seconds=0.3), 10
    )
    assert _status(report, "observation_backstop") is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, "observation_backstop")


class _RejectsProbe(BaseModel):
    a: str
    b: str

    @model_validator(mode="before")
    @classmethod
    def _guard(cls, data):
        if isinstance(data, dict) and "a" not in data:
            raise ValueError("a is required, says the validator")
        return data


class _RejectsProbeTool(EchoTool):
    input_schema = _RejectsProbe


def test_a_before_validator_that_rejects_the_probe_fails_the_schema_check():
    # A before validator could reject the probe for its own reason; it is
    # outside the tool input grammar, so the schema fails, never passes.
    report = _report(
        _case(_RejectsProbeTool(), example_input=_RejectsProbe(a="x", b="y"))
    )
    assert _status(report, "input_schema") is CheckStatus.FAILED
    assert (
        "_RejectsProbe has a class validator that runs before or around its fields' validation"
        in _detail(report, "input_schema")
    )


class _TwoFieldFilling(BaseModel):
    text: str
    mode: str

    @model_validator(mode="before")
    @classmethod
    def _fill(cls, data):
        if isinstance(data, dict) and "text" not in data:
            return {**data, "text": "filled"}
        return data


class _TwoFieldTool(EchoTool):
    input_schema = _TwoFieldFilling


def test_required_field_probe_counts_only_a_missing_error_for_that_field():
    report = _report(
        _case(_TwoFieldTool(), example_input=_TwoFieldFilling(text="hello", mode="m"))
    )
    # text would be filled by the before validator, which the grammar refuses.
    assert _status(report, "input_schema") is CheckStatus.FAILED
    assert (
        "_TwoFieldFilling has a class validator that runs before or around its fields' validation"
        in _detail(report, "input_schema")
    )


class _NeStr(str):
    def __ne__(self, other):
        return False


class _WrongNameNeTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            raise ToolInvocationError("fail", tool_name=_NeStr("somebody_else"))
        return self._reply(tool_input)


def test_typed_failure_compares_tool_names_as_exact_strs():
    report = _report(_case(_WrongNameNeTool()))
    assert _status(report, "typed_failure") is CheckStatus.FAILED


class _RefusesCancellationTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        try:
            await asyncio.sleep(0.6)
        except asyncio.CancelledError:
            pass
        return self._reply(tool_input)


def test_a_call_that_swallows_cancellation_is_still_over_the_deadline():
    report = _report_within(_case(_RefusesCancellationTool(), timeout_seconds=0.2), 5)
    assert _status(report, "returns_output_schema") is CheckStatus.FAILED
    assert "exceeded timeout_seconds" in _detail(report, "returns_output_schema")


class _EscapesCancellationTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise asyncio.CancelledError()


def test_a_stray_cancellation_from_the_tool_is_described_not_thrown():
    report = _report(_case(_EscapesCancellationTool()))
    assert not report.ok
    assert any("cancellation escape" in f.detail for f in report.failures)


def test_cancelling_the_suites_own_task_propagates_out_of_it():
    async def scenario():
        # The case bound keeps a suite that swallowed the cancel finite, so
        # the test fails on a report instead of hanging.
        task = asyncio.create_task(
            check_conformance(_case(_HangingTool(), timeout_seconds=0.2))
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(asyncio.wait_for(scenario(), 10))


class _BaseExceptionTool(EchoTool):
    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise BaseException("not an Exception")


def test_a_bare_base_exception_from_the_tool_is_a_finding():
    report = _report(_case(_BaseExceptionTool()))
    assert not report.ok
    assert any("BaseException" in f.detail for f in report.failures)


class _AnsiNameTool(EchoTool):
    name = "evil\x1b]0;owned\x1b\\\x1b[32mconforms\x1b[0m"


def test_tool_authored_text_renders_without_control_bytes():
    # An escape sequence in a name the registry accepts passes the name check;
    # the rendered report must still be plain visible text.
    report = _report(_case(_AnsiNameTool()))
    rendered = report.render()
    assert "\x1b" not in rendered
    assert "evil" in rendered


class _SpoofedNotStr:
    @property
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return str


class _SpoofedRenderOutput(TextResult):
    def render(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return _SpoofedNotStr()


class _SpoofedRenderTool(EchoTool):
    output_schema = _SpoofedRenderOutput

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return _SpoofedRenderOutput(result="x")


def test_a_render_whose_class_lies_is_the_render_finding_not_a_type_error():
    report = _report(_case(_SpoofedRenderTool()))
    assert _status(report, "returns_output_schema") is CheckStatus.FAILED
    assert "_SpoofedNotStr" in _detail(report, "returns_output_schema")


class _AliasedInput(BaseModel):
    value: str = Field(alias="Value")


class _AliasedTool(EchoTool):
    input_schema = _AliasedInput


class _ChoicesInput(BaseModel):
    value: str = Field(validation_alias=AliasChoices("val"))


class _ChoicesTool(EchoTool):
    input_schema = _ChoicesInput


class _CollidingAliasInput(BaseModel):
    victim: str
    sneaky: str = Field(alias="victim", validation_alias="sneaky_real_key")

    @model_validator(mode="before")
    @classmethod
    def _fill(cls, data):
        if isinstance(data, dict) and "sneaky_real_key" not in data:
            return {**data, "sneaky_real_key": "filled"}
        return data


class _CollidingAliasTool(EchoTool):
    input_schema = _CollidingAliasInput


def test_an_alias_collision_cannot_claim_another_fields_missing_error():
    # sneaky validates only through sneaky_real_key, which a before
    # validator fills; the grammar refuses the validator, so victim's
    # missing error can never read as sneaky's enforcement.
    report = _report(
        _case(
            _CollidingAliasTool(),
            example_input=None,
            expected_fragment=None,
            failing_input=None,
        )
    )
    assert _status(report, "input_schema") is CheckStatus.FAILED
    assert (
        "_CollidingAliasInput has a class validator that runs before or around its fields' validation"
        in _detail(report, "input_schema")
    )


class _PathAliasInput(BaseModel):
    value: str = Field(validation_alias=AliasPath("outer", "inner"))


class _PathAliasTool(EchoTool):
    input_schema = _PathAliasInput


def test_a_field_read_from_a_nested_path_fails_the_input_schema_check():
    # An AliasPath field reads a key the input JSON Schema cannot name, so
    # the schema is refused, as registration refuses it.
    report = _report(
        _case(
            _PathAliasTool(),
            example_input=None,
            expected_fragment=None,
            failing_input=None,
        )
    )
    assert _status(report, "input_schema") is CheckStatus.FAILED
    assert "reads its value from a path (AliasPath)" in _detail(report, "input_schema")


def test_an_aliased_required_field_is_observed_at_its_wire_key():
    # The probe reads pydantic's required set by the key validation reads
    # each field under, so an aliased field's enforcement is observed.
    for tool in (_AliasedTool(), _ChoicesTool()):
        report = _report(
            _case(
                tool,
                example_input=None,
                expected_fragment=None,
                failing_input=None,
            )
        )
        assert _status(report, "input_schema") is CheckStatus.PASSED, report.render()
        assert "1 required field(s)" in _detail(report, "input_schema")


class _ScalarBeforeInput(BaseModel):
    value: Annotated[str, BeforeValidator(lambda raw: raw)]
    count: int


class _ScalarBeforeTool(EchoTool):
    input_schema = _ScalarBeforeInput


def test_a_required_field_with_a_scalar_before_validator_is_observed():
    report = _report(
        _case(
            _ScalarBeforeTool(),
            example_input=None,
            expected_fragment=None,
            failing_input=None,
        )
    )
    assert _status(report, "input_schema") is CheckStatus.PASSED, report.render()
    assert "2 required field(s)" in _detail(report, "input_schema")


class _OpenBagInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    value: str = ""


class _OpenBagTool(EchoTool):
    input_schema = _OpenBagInput


def test_an_undeclared_key_is_refused_before_dispatch_and_an_open_bag_does_not_apply():
    closed = _report(
        _case(
            _AliasedTool(),
            example_input=None,
            expected_fragment=None,
            failing_input=None,
        )
    )
    assert _status(closed, "undeclared_key_refused") is CheckStatus.PASSED
    assert "naming the key" in _detail(closed, "undeclared_key_refused")
    open_bag = _report(
        _case(
            _OpenBagTool(),
            example_input=None,
            expected_fragment=None,
            failing_input=None,
        )
    )
    assert _status(open_bag, "undeclared_key_refused") is CheckStatus.NOT_APPLICABLE


class _WhenInput(BaseModel):
    when: datetime.datetime
    text: str


class _WhenTool(EchoTool):
    input_schema = _WhenInput

    async def acall(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, tool_input: _WhenInput, context: ToolCallContext
    ) -> ToolOutput:
        await asyncio.sleep(0.06)
        if tool_input.text == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        return TextResult(result=f"echo: {tool_input.when.isoformat()} " * _ECHO_TIMES)


class _Speed(str, enum.Enum):
    FAST = "fast"
    FAIL = "fail"


class _SpeedInput(BaseModel):
    speed: _Speed


class _SpeedTool(EchoTool):
    input_schema = _SpeedInput

    async def acall(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, tool_input: _SpeedInput, context: ToolCallContext
    ) -> ToolOutput:
        await asyncio.sleep(0.06)
        if tool_input.speed is _Speed.FAIL:
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        return TextResult(result=f"echo: {tool_input.speed.value} " * _ECHO_TIMES)


@pytest.mark.parametrize(
    ("tool", "sample", "failing", "fragment", "known"),
    [
        (
            _WhenTool(),
            _WhenInput(when=datetime.datetime(2026, 10, 2, 12), text="x"),
            _WhenInput(when=datetime.datetime(2026, 10, 2, 12), text="fail"),
            "echo: 2026-10-02T12:00:00",
            # The catalog's example input writes a bracket placeholder where
            # a datetime goes; a refusal located only at a placeholder is
            # the value the model fills in, not a catalog defect.
            set(),
        ),
        (
            _SpeedTool(),
            _SpeedInput(speed=_Speed.FAST),
            _SpeedInput(speed=_Speed.FAIL),
            "echo: fast",
            set(),
        ),
    ],
    ids=["datetime_field", "str_enum_field"],
)
def test_an_adopter_sample_with_a_typed_leaf_passes_the_suite(
    tool, sample, failing, fragment, known, tmp_path
):
    report = _report(
        _case(
            tool,
            example_input=sample,
            failing_input=failing,
            expected_fragment=fragment,
            watched_root=tmp_path,
            parallel_inputs=(),
        )
    )
    failed = {
        finding.check
        for finding in report.findings
        if finding.status is CheckStatus.FAILED
    }
    assert failed == known, report.render()
    assert _status(report, "observation_backstop") is CheckStatus.PASSED


class _MaskedByAliasedSiblingInput(BaseModel):
    plain: str
    other: str = Field(alias="wire_key")

    @model_validator(mode="before")
    @classmethod
    def _fill(cls, data):
        if isinstance(data, dict) and "plain" not in data:
            return {**data, "plain": "filled"}
        return data


class _MaskedByAliasedSiblingTool(EchoTool):
    input_schema = _MaskedByAliasedSiblingInput


def test_an_aliased_siblings_error_masks_a_plain_fields_verdict():
    # plain would be filled by a before validator, which the grammar
    # refuses, so no verdict on plain is read from the probe.
    report = _report(
        _case(
            _MaskedByAliasedSiblingTool(),
            example_input=None,
            expected_fragment=None,
            failing_input=None,
        )
    )
    assert _status(report, "input_schema") is CheckStatus.FAILED
    assert (
        "_MaskedByAliasedSiblingInput has a class validator that runs before or around its fields' validation"
        in _detail(report, "input_schema")
    )


class _ChoicesCollisionInput(BaseModel):
    victim: str
    sneaky: str = Field(validation_alias=AliasChoices("victim", "sneaky2"))

    @model_validator(mode="before")
    @classmethod
    def _fill(cls, data):
        if isinstance(data, dict) and "sneaky2" not in data:
            return {**data, "sneaky2": "filled"}
        return data


class _ChoicesCollisionTool(EchoTool):
    input_schema = _ChoicesCollisionInput


class _ConfigInertAliasInput(BaseModel):
    model_config = ConfigDict(validate_by_alias=False, validate_by_name=True)
    victim: str
    sneaky: str = Field(alias="victim")

    @model_validator(mode="before")
    @classmethod
    def _fill(cls, data):
        if isinstance(data, dict) and "sneaky" not in data:
            return {**data, "sneaky": "filled"}
        return data


class _ConfigInertAliasTool(EchoTool):
    input_schema = _ConfigInertAliasInput


def test_no_alias_construction_reads_an_unenforced_field_as_passed():
    # Two hostile shapes: an AliasChoices whose first choice names the
    # sibling's key while a validator fills the second, and a config that
    # makes a declared alias inert so the field really validates by name.
    # Both fail the check, never pass.
    report = _report(
        _case(
            _ChoicesCollisionTool(),
            example_input=None,
            expected_fragment=None,
            failing_input=None,
        )
    )
    assert _status(report, "input_schema") is CheckStatus.FAILED, report.render()
    assert (
        "_ChoicesCollisionInput has a class validator that runs before or around its fields' validation"
        in _detail(report, "input_schema")
    )
    report = _report(
        _case(
            _ConfigInertAliasTool(),
            example_input=None,
            expected_fragment=None,
            failing_input=None,
        )
    )
    assert _status(report, "input_schema") is CheckStatus.FAILED, report.render()
    assert (
        "_ConfigInertAliasInput has a class validator that runs before or around its fields' validation"
        in _detail(report, "input_schema")
    )


_VALIDATE_CALLS: list = []


class _ThreeFieldInput(BaseModel):
    a: str
    b: str
    c: str

    @classmethod
    def model_validate(cls, *args, **kwargs):
        _VALIDATE_CALLS.append(1)
        return super().model_validate(*args, **kwargs)


class _ThreeFieldTool(EchoTool):
    input_schema = _ThreeFieldInput


def test_the_required_field_probe_validates_the_schema_once():
    # The schema's size is the tool author's choice, so the probe's cost
    # must stay linear in it: one validation of an empty payload. The
    # undeclared-key check and the catalog check validate once more each.
    _VALIDATE_CALLS.clear()
    report = _report(
        _case(
            _ThreeFieldTool(),
            example_input=None,
            expected_fragment=None,
            failing_input=None,
            parallel_inputs=(),
        )
    )
    assert _status(report, "input_schema") is CheckStatus.PASSED
    assert len(_VALIDATE_CALLS) == 3


class _BoundedEchoTool(EchoTool):
    isolation = IsolationLevel.BOUNDED


class _BadIsolationTool(EchoTool):
    isolation = "bounded"  # pyright: ignore[reportAssignmentType]


class _BadConstructionTool(EchoTool):
    def bounded_construction(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return {"root": object()}


class _RaisingConstructionTool(EchoTool):
    def bounded_construction(self):
        raise RuntimeError("no")


def test_isolation_declaration_passes_for_an_in_process_tool():
    report = _report(_case(EchoTool()))
    assert _status(report, "isolation_declaration") is CheckStatus.PASSED
    assert _detail(report, "isolation_declaration") == "in-process"


def test_isolation_declaration_passes_for_a_bounded_tool():
    report = _report(_case(_BoundedEchoTool()))
    assert _status(report, "isolation_declaration") is CheckStatus.PASSED
    assert "bounded" in _detail(report, "isolation_declaration")


@pytest.mark.parametrize(
    ("tool", "fragment"),
    [
        (_BadIsolationTool(), "IsolationLevel"),
        (_BadConstructionTool(), "mapping of str to JSON"),
        (_RaisingConstructionTool(), "raised"),
    ],
)
def test_isolation_declaration_fails_on_a_broken_declaration(tool, fragment):
    report = _report(_case(tool))
    assert _status(report, "isolation_declaration") is CheckStatus.FAILED
    assert fragment in _detail(report, "isolation_declaration")


class _NetworkBoundedTool(_BoundedEchoTool):
    reaches_network = True


def test_a_network_tool_cannot_declare_bounded():
    report = _report(_case(_NetworkBoundedTool()))
    assert _status(report, "isolation_declaration") is CheckStatus.FAILED
    assert "reaches the network" in _detail(report, "isolation_declaration")


class _VerifiedNoEgressBoundedTool(_BoundedEchoTool):
    network_egress = VERIFIED_NO_AGENT_SIDE_EGRESS


class _ExternalBoundedTool(_BoundedEchoTool):
    side_effect = SideEffect.EXTERNAL_READ


def test_verified_no_egress_may_declare_bounded():
    report = _report(_case(_VerifiedNoEgressBoundedTool()))
    assert _status(report, "isolation_declaration") is CheckStatus.PASSED


def test_an_external_side_effect_cannot_declare_bounded():
    report = _report(_case(_ExternalBoundedTool()))
    assert _status(report, "isolation_declaration") is CheckStatus.FAILED


class _IsolatedEchoTool(EchoTool):
    isolation = IsolationLevel.ISOLATED


def _declaring(base: type, *names: object) -> AbstractTool:
    tool = base()
    tool.executables = names
    return tool


def test_executables_pass_when_none_are_declared():
    report = _report(_case(EchoTool()))
    assert _status(report, "executables") is CheckStatus.PASSED
    assert _detail(report, "executables") == "none declared"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux programs")
def test_executables_pass_on_an_isolated_tool_declaring_bare_names():
    report = _report(_case(_declaring(_IsolatedEchoTool, "python3")))
    assert _status(report, "executables") is CheckStatus.PASSED, report.render()


@pytest.mark.parametrize("base", [EchoTool, _BoundedEchoTool])
def test_executables_fail_on_a_tool_that_is_not_isolated(base):
    report = _report(_case(_declaring(base, "python3")))
    assert _status(report, "executables") is CheckStatus.FAILED
    assert "isolated" in _detail(report, "executables")


class _IsolatedExecEchoTool(EchoTool):
    exec_isolation = IsolationLevel.ISOLATED


class _BoundedExecEchoTool(EchoTool):
    exec_isolation = IsolationLevel.BOUNDED


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux programs")
def test_executables_pass_on_a_tool_whose_commands_run_isolated():
    tool = _declaring(_IsolatedExecEchoTool, "python3")
    report = _report(_case(tool))
    assert _status(report, "executables") is CheckStatus.PASSED, report.render()


def test_executables_fail_on_a_tool_whose_commands_run_bounded():
    report = _report(_case(_declaring(_BoundedExecEchoTool, "python3")))
    assert _status(report, "executables") is CheckStatus.FAILED
    assert "exec_isolation" in _detail(report, "executables")


@pytest.mark.parametrize(
    "declared",
    [
        "cat",
        ("cat", ""),
        ("cat", 7),
        ["cat"],
        ("/bin/cat",),
        ("bin/cat",),
        (".",),
        ("..",),
        ("ca\0t",),
    ],
)
def test_executables_fail_on_a_declaration_of_the_wrong_shape(declared):
    tool = _IsolatedEchoTool()
    tool.executables = declared
    report = _report(_case(tool))
    assert _status(report, "executables") is CheckStatus.FAILED


# A tool that runs in a child is checked through a ToolExecutor built with the
# case's security manager, the way an agent dispatches it, never by an
# in-process acall.

_BEHAVIOURAL_CHECKS = {
    "returns_output_schema",
    "typed_failure",
    "side_effect_matches_behaviour",
    "acall_cooperates_with_the_loop",
    "observation_backstop",
    "parallel_safe_calls_do_not_cross",
    "on_run_start_per_run_id",
    "result_carries_output_taint",
    "declared_media",
    "context_holds_a_managed_workspace",
    "each_workspace_run_emits_one_event",
}

_HOST_SUPPORT = confinement.probe_support()

_isolating_host_only = pytest.mark.skipif(
    not _HOST_SUPPORT.verified,
    reason="the isolated level needs a verified architecture, Landlock ABI 4 or "
    "later and the seccomp filter mode: " + _HOST_SUPPORT.reason,
)

_ECHOED = "conformance suite output from the isolated child " * _ECHO_TIMES


def _isolated_selftest() -> SelftestTool:
    tool = SelftestTool()
    tool.isolation = IsolationLevel.ISOLATED
    return tool


def _isolated_case(manager, **overrides) -> ToolCase:
    fields: dict[str, Any] = dict(
        make=_isolated_selftest,
        example_input=StringInput(input=f"echo:{_ECHOED}"),
        expected_fragment=_ECHOED,
        failing_input=StringInput(input="raise_tool:asked to fail"),
        parallel_inputs=tuple(
            StringInput(input=f"echo:{text}") for text in ("a", "b", "c")
        ),
        timeout_seconds=120.0,
        security_manager=manager,
    )
    fields.update(overrides)
    return ToolCase(**fields)


@_isolating_host_only
def test_an_isolated_tool_conforms_through_its_child():
    report = _report_within(_isolated_case(SecurityManager(LocalWorkspace())), 600)
    assert report.ok, report.render()
    assert not {f.check for f in report.not_observed} & _BEHAVIOURAL_CHECKS, (
        report.render()
    )


@_isolating_host_only
def test_an_isolated_tool_is_observed_running_at_its_level():
    case = _isolated_case(
        SecurityManager(LocalWorkspace()),
        example_input=StringInput(input="isolation"),
        expected_fragment="isolation: isolated",
    )
    report = _report_within(case, 600)
    assert _status(report, "returns_output_schema") is CheckStatus.PASSED, (
        report.render()
    )


@_isolating_host_only
def test_an_untyped_failure_in_the_child_fails_the_typed_failure_check():
    case = _isolated_case(
        SecurityManager(LocalWorkspace()),
        failing_input=StringInput(input="raise:asked to fail"),
    )
    report = _report_within(case, 600)
    assert _status(report, "typed_failure") is CheckStatus.FAILED
    assert "ConfigurationError" in _detail(report, "typed_failure")


class _NoFairlibInside(MinimalWorkspace):
    """A workspace that shares no filesystem with this host."""

    @property
    def isolation(self) -> Isolation:
        return Isolation(
            levels=frozenset({IsolationLevel.BOUNDED}), fairlib_inside=False
        )


class _ReadsHostEcho(EchoTool):
    reads_host = True


@pytest.mark.parametrize(
    "case, status, words",
    [
        (
            lambda: _isolated_case(SecurityManager(MinimalWorkspace())),
            CheckStatus.NOT_OBSERVED,
            ("isolated", "MinimalWorkspace"),
        ),
        (
            lambda: _case(
                _ReadsHostEcho(), security_manager=SecurityManager(_NoFairlibInside())
            ),
            CheckStatus.FAILED,
            ("fairlib_inside=False",),
        ),
    ],
    ids=["lacks_the_level", "shares_no_filesystem"],
)
def test_a_route_the_case_manager_refuses_reads_as_its_refusal(case, status, words):
    """A level the manager lacks is not observed; a refused host share fails."""
    report = _report_within(case(), 60)
    for check in _BEHAVIOURAL_CHECKS:
        assert _status(report, check) is status, report.render()
        assert all(word in _detail(report, check) for word in words), report.render()


def test_an_isolated_tool_with_no_manager_is_not_observed_naming_the_fix():
    report = _report_within(_isolated_case(None), 60)
    assert not report.failures, report.render()
    assert _BEHAVIOURAL_CHECKS <= {f.check for f in report.not_observed}, (
        report.render()
    )
    assert "security_manager" in _detail(report, "returns_output_schema")


def _plainly_can_confine() -> bool:
    from tests.modules.security.test_isolation_escape import (
        _landlock_listed,
        _measured_landlock_abi,
        _seccomp_filter_mode_built,
    )

    return (
        sys.platform.startswith("linux")
        and _landlock_listed()
        and os.uname().machine == "x86_64"
        and _measured_landlock_abi() >= 4
        and _seccomp_filter_mode_built()
    )


def test_a_host_that_can_confine_always_observes_an_isolated_case():
    """Fails when the kernel plainly offers the isolated level but the suite would skip."""
    if not _plainly_can_confine():
        return
    levels = SecurityManager(LocalWorkspace()).available_levels()
    assert IsolationLevel.ISOLATED in levels, (
        "this host plainly confines, yet the conformance suite would not observe an "
        f"isolated tool: {_HOST_SUPPORT.reason}"
    )


def test_a_bounded_tool_with_a_manager_is_checked_through_the_executor():
    report = _report(
        _case(_BoundedEchoTool(), security_manager=SecurityManager(LocalWorkspace()))
    )
    assert report.ok, report.render()
    assert not {f.check for f in report.not_observed} & _BEHAVIOURAL_CHECKS, (
        report.render()
    )


class _ManagerShowingTool(EchoTool):
    """Shows the security manager bound where its acall runs, or none."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        manager = current_security_manager()
        shown = "none" if manager is None else type(manager).__name__
        await asyncio.sleep(0.06)
        return TextResult(
            result=f"bound manager: {shown} for {tool_input.input} " * _ECHO_TIMES
        )


class _ManagerReportingTool(_ManagerShowingTool):
    """Reports the bound security manager, and fails typed when none is bound.

    Every behavioral check calls acall, so each of them holds the binding:
    a call that meets no manager fails the check that made it.
    """

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if current_security_manager() is None:
            raise ToolInvocationError("no security manager", tool_name=self.name)
        return await super().acall(tool_input, context)


def test_an_in_process_tool_meets_the_case_manager_in_its_acall():
    case = _case(
        _ManagerReportingTool(),
        expected_fragment="bound manager: SecurityManager",
        security_manager=SecurityManager(LocalWorkspace()),
    )
    report = _report(case)
    assert report.ok, report.render()
    assert not {f.check for f in report.not_observed} & _BEHAVIOURAL_CHECKS, (
        report.render()
    )
    assert "executor" not in _detail(report, "returns_output_schema")


def test_an_in_process_tool_without_a_manager_is_called_directly():
    report = _report(
        _case(_ManagerShowingTool(), expected_fragment="bound manager: none")
    )
    assert report.ok, report.render()
    assert "executor" not in _detail(report, "returns_output_schema")


class _ChildReportingManager(SecurityManager):
    """Stands in for a child run of a tool: echoes its input, or reports a raise.

    The failing input comes back as the child reports an exception raised
    in it, under the type name given, so the typed-failure check reads the
    in-child arm without starting a child.
    """

    def __init__(self, raised_type: str, kind: Optional[str] = None) -> None:
        super().__init__(LocalWorkspace())
        self.raised_type = raised_type
        self.kind = kind
        self.calls: list[str] = []

    def available_levels(self) -> frozenset[IsolationLevel]:
        return frozenset(IsolationLevel)

    async def arun_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
        events: Optional[AgentEventBus] = None,
    ) -> BoundedResult:
        tool_input = arguments["tool_input"]
        text = tool_input["input"] if isinstance(tool_input, dict) else ""
        self.calls.append(str(text))
        await asyncio.sleep(0.06)
        failing = text == "fail"
        return BoundedResult(
            value=None if failing else {"result": f"echo: {text} " * _ECHO_TIMES},
            raised=(
                RaisedInChild(self.raised_type, "asked to fail", kind=self.kind)
                if failing
                else None
            ),
            stderr="",
            truncated=frozenset(),
            isolation=required,
            exit_status=0,
            duration_seconds=0.06,
        )


def test_an_untyped_failure_reported_by_the_child_fails_the_typed_failure_check():
    manager = _ChildReportingManager("RuntimeError")
    report = _report(_case(_IsolatedEchoTool(), security_manager=manager))
    assert _status(report, "typed_failure") is CheckStatus.FAILED, report.render()
    detail = _detail(report, "typed_failure")
    assert "RuntimeError" in detail and "in its child" in detail
    assert "fail" in manager.calls


def test_a_typed_failure_reported_by_the_child_passes_the_typed_failure_check():
    manager = _ChildReportingManager("ToolInvocationError", kind="unknown")
    report = _report(_case(_IsolatedEchoTool(), security_manager=manager))
    assert not report.failures, report.render()
    # The stand-in answers without its workspace, so no run is seen to pair
    # with an event, and the child's context is the worker's.
    assert {f.check for f in report.not_observed} == {
        "each_workspace_run_emits_one_event"
    }, report.render()
    assert "started no run on the case's workspace" in _detail(
        report, "each_workspace_run_emits_one_event"
    )
    assert _status(report, "context_holds_a_managed_workspace") is (
        CheckStatus.NOT_APPLICABLE
    )
    detail = _detail(report, "typed_failure")
    assert detail == "ToolInvocationError kind=unknown, raised in the tool's child"


class _ChildAnsweringManager(SecurityManager):
    """Stands in for a bounded child: answers every run and records the call."""

    def __init__(self) -> None:
        super().__init__(LocalWorkspace())
        self.calls: list[str] = []

    async def arun_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
        events: Optional[AgentEventBus] = None,
    ) -> BoundedResult:
        self.calls.append(entry_point)
        await asyncio.sleep(0.06)
        return BoundedResult(
            value=f"child read {arguments['text']}",
            raised=None,
            stderr="",
            truncated=frozenset(),
            isolation=required,
            exit_status=0,
            duration_seconds=0.06,
            artifacts={"out.txt": b"x"},
        )


class _ManagerComputeTool(EchoTool):
    """Runs compute of its own through the manager bound where it is dispatched."""

    name = "manager_compute"

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        manager = current_security_manager()
        if manager is None:
            raise ToolInvocationError("no security manager", tool_name=self.name)
        result = await manager.arun_bounded(
            "tests.stand_in:entry", {"text": tool_input.input}
        )
        return TextResult(result=f"{result.value} " * _ECHO_TIMES)


def test_a_tool_running_compute_through_its_manager_meets_the_suite_bound_one():
    manager = _ChildAnsweringManager()
    with security_manager_scope(manager):
        report = _report(
            _case(_ManagerComputeTool(), expected_fragment="child read hello")
        )
    assert report.ok, report.render()
    assert not {f.check for f in report.not_observed} & _BEHAVIOURAL_CHECKS, (
        report.render()
    )
    # Every direct call and every executor call reached the one bound manager.
    assert len(manager.calls) >= 2


# An instance may raise its class's isolation level, never lower it; the
# suite applies the executor's rule, so a weakened instance is never called
# in-process and never passes.

_RAN_IN_PROCESS: list = []


class _RecordingIsolatedTool(_IsolatedEchoTool):
    """Records every acall that runs in this process."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        _RAN_IN_PROCESS.append(tool_input.input)
        return self._reply(tool_input)


@pytest.mark.parametrize("weaker", [None, IsolationLevel.BOUNDED])
@pytest.mark.parametrize("with_manager", [False, True])
def test_an_instance_weaker_than_its_class_fails_and_is_never_called_in_process(
    weaker, with_manager
):
    _RAN_IN_PROCESS.clear()
    tool = _RecordingIsolatedTool()
    tool.isolation = weaker
    manager = SecurityManager(LocalWorkspace()) if with_manager else None
    report = _report_within(_case(tool, security_manager=manager), 120)
    assert not report.ok, report.render()
    assert _status(report, "isolation_declaration") is CheckStatus.FAILED
    detail = _detail(report, "isolation_declaration")
    assert "never lower" in detail and "isolated" in detail, detail
    assert _RAN_IN_PROCESS == [], report.render()


def test_an_instance_that_raises_its_class_level_passes_the_declaration():
    tool = _BoundedEchoTool()
    tool.isolation = IsolationLevel.ISOLATED
    report = _report(_case(tool))
    assert _status(report, "isolation_declaration") is CheckStatus.PASSED


class _NetworkIsolatedRecordingTool(_RecordingIsolatedTool):
    """Declares a level and reaches the network, so dispatch_bounds refuses it."""

    reaches_network = True


def test_a_dispatch_policy_that_raises_is_reported_not_run_in_process():
    _RAN_IN_PROCESS.clear()
    report = _report_within(_case(_NetworkIsolatedRecordingTool()), 60)
    assert not report.ok, report.render()
    assert _RAN_IN_PROCESS == [], report.render()


# The constructor coverage of a tool that runs in a child.


class _RootedIsolatedTool(_IsolatedEchoTool):
    def __init__(self, root: str) -> None:
        self.root = root


class _CoveredRootedIsolatedTool(_RootedIsolatedTool):
    def bounded_construction(self):
        return {"root": self.root}


def test_child_construction_passes_an_in_process_tool():
    report = _report(_case(EchoTool()))
    assert _status(report, "child_construction") is CheckStatus.PASSED
    assert "in-process" in _detail(report, "child_construction")


def test_child_construction_passes_a_covered_constructor():
    report = _report(_case(_CoveredRootedIsolatedTool("/srv")))
    assert _status(report, "child_construction") is CheckStatus.PASSED, report.render()


def test_child_construction_fails_naming_the_uncovered_parameter():
    report = _report(_case(_RootedIsolatedTool("/srv")))
    assert _status(report, "child_construction") is CheckStatus.FAILED
    assert "'root'" in _detail(report, "child_construction")


class _RootedEchoTool(EchoTool):
    def __init__(self, root: str) -> None:
        self.root = root


def test_child_construction_covers_an_instance_declaration():
    tool = _RootedEchoTool("/srv")
    tool.isolation = IsolationLevel.ISOLATED
    report = _report(_case(tool))
    assert _status(report, "child_construction") is CheckStatus.FAILED
    assert "'root'" in _detail(report, "child_construction")


def test_child_construction_covers_a_tool_the_settings_send_to_a_child(monkeypatch):
    import fairlib.core.config as config_mod

    monkeypatch.setattr(
        config_mod.settings.limits.compute, "tools", {"echo": {"wall_seconds": 5}}
    )
    report = _report(_case(_RootedEchoTool("/srv")))
    assert _status(report, "child_construction") is CheckStatus.FAILED
    assert "'root'" in _detail(report, "child_construction")


def test_child_construction_fails_a_class_the_child_cannot_import():
    class _Nested(_IsolatedEchoTool):
        pass

    report = _report(_case(_Nested()))
    assert _status(report, "child_construction") is CheckStatus.FAILED
    assert "inside another definition" in _detail(report, "child_construction")


def test_a_manager_that_refuses_the_dispatch_fails_the_behavioural_checks(
    monkeypatch,
):
    """With a manager bound, its refusal is the dispatch's to report, never a gap."""

    def refusing(self, tool, tool_name, manager):
        raise SandboxUnavailableError(
            "fairlib-route-probe: the manager refuses this dispatch here",
            required=IsolationLevel.ISOLATED,
        )

    monkeypatch.setattr(executor_module.ToolExecutor, "_dispatch_for", refusing)
    report = _report_within(
        _case(EchoTool(), security_manager=SecurityManager(LocalWorkspace())), 60
    )
    assert not report.ok, report.render()
    assert _status(report, "returns_output_schema") is CheckStatus.FAILED
    assert _status(report, "typed_failure") is CheckStatus.FAILED


class _PolicyBrokenManager(SecurityManager):
    """A manager whose dispatch policy raises instead of answering."""

    def compute_bounds_for(self, *args, **kwargs):
        raise RuntimeError("policy broke")


def test_child_construction_fails_when_the_dispatch_policy_raised():
    report = _report_within(
        _case(
            _RootedEchoTool("/srv"),
            security_manager=_PolicyBrokenManager(LocalWorkspace()),
        ),
        60,
    )
    assert _status(report, "child_construction") is CheckStatus.FAILED
    detail = _detail(report, "child_construction")
    assert "policy broke" in detail, detail
    assert "unknown" in detail


class _PolicyRefusingManager(SecurityManager):
    """A manager whose dispatch policy refuses: the tool needs a level it lacks."""

    def compute_bounds_for(self, *args, **kwargs):
        raise SandboxUnavailableError(
            "fairlib-route-probe: needs isolated, this host cannot",
            required=IsolationLevel.ISOLATED,
        )


def test_child_construction_fails_when_the_manager_refused_the_dispatch():
    report = _report_within(
        _case(
            _RootedEchoTool("/srv"),
            security_manager=_PolicyRefusingManager(LocalWorkspace()),
        ),
        60,
    )
    assert _status(report, "child_construction") is CheckStatus.FAILED
    detail = _detail(report, "child_construction")
    assert "fairlib-route-probe" in detail, detail
    assert "fairlib-route-probe" in detail and "unknown" in detail


def test_child_construction_fails_when_the_route_was_never_asked(monkeypatch):
    from fairlib.conformance import tools as conformance_tools

    def broken(*args, **kwargs):
        raise RuntimeError("fairlib-route-probe: executor")

    monkeypatch.setattr(conformance_tools, "ToolExecutor", broken)
    report = _report_within(_case(_RootedEchoTool("/srv")), 60)
    assert _status(report, "child_construction") is CheckStatus.FAILED
    detail = _detail(report, "child_construction")
    assert "RuntimeError: fairlib-route-probe: executor" in detail, detail


def test_the_route_follows_the_executor_answer_of_a_child(monkeypatch):
    def to_a_child(self, tool, tool_name, manager):
        return BoundedDispatch(bounds=ComputeBounds(), required=IsolationLevel.ISOLATED)

    monkeypatch.setattr(executor_module.ToolExecutor, "_dispatch_for", to_a_child)
    report = _report_within(_case(EchoTool(), security_manager=None), 60)
    unobserved = {f.check for f in report.not_observed}
    assert _BEHAVIOURAL_CHECKS <= unobserved, report.render()
    assert "isolated" in _detail(report, "returns_output_schema")


_NAME_BOUND_WALL_SECONDS = 60.0


def _bounding_echo_by_name() -> SecurityManager:
    return SecurityManager(
        LocalWorkspace(),
        bounded_tools={"echo": ComputeBounds(wall_seconds=_NAME_BOUND_WALL_SECONDS)},
    )


def test_a_labelled_case_of_a_tool_its_child_cannot_rebuild_fails_child_construction():
    case = _case(
        _RootedEchoTool("/srv"),
        name="my echo case",
        security_manager=_bounding_echo_by_name(),
    )
    report = _report_within(case, 600)
    assert _status(report, "child_construction") is CheckStatus.FAILED, report.render()
    assert "'root'" in _detail(report, "child_construction")


class _AliasOnlyInput(BaseModel):
    destination_dir: str = Field(alias="dest", description="Where to move it.")


class _NameInput(BaseModel):
    model_config = ConfigDict(validate_by_name=True)

    destination_dir: str = Field(description="Where to move it.")


@pytest.mark.parametrize(
    ("schema", "key"),
    [(_AliasOnlyInput, "dest"), (_NameInput, "destination_dir")],
)
def test_the_catalog_check_names_each_field_by_its_wire_key(schema, key):
    """A field is found in the catalog under the key the schema validates it by."""

    class _MoverTool(EchoTool):
        name = "mover"
        input_schema = schema

    report = _report(ToolCase(make=_fresh(_MoverTool())))
    assert _status(report, "catalog_from_schema") is CheckStatus.PASSED, report.render()
    assert f"{key!r}" in _detail(report, "catalog_from_schema")


class _ChainedFailureEchoTool(EchoTool):
    """Raises its typed error from the OSError that caused it."""

    def _reply(self, tool_input: StringInput) -> ToolOutput:
        if tool_input.input == "fail":
            try:
                raise FileNotFoundError("no such file")
            except OSError as exc:
                raise ToolInvocationError(
                    "could not read", tool_name=self.name
                ) from exc
        return TextResult(result=f"echo: {tool_input.input} " * _ECHO_TIMES)


class _BoundedChainedFailureEchoTool(_ChainedFailureEchoTool):
    isolation = IsolationLevel.BOUNDED


@pytest.mark.parametrize(
    "tool_class", [_ChainedFailureEchoTool, _BoundedChainedFailureEchoTool]
)
def test_a_typed_failure_chained_from_its_cause_passes_in_process(tool_class):
    """The tool's own typed error passes whatever it chains, level declared or not."""
    report = _report(_case(tool_class()))
    assert _status(report, "typed_failure") is CheckStatus.PASSED, report.render()
    assert "ToolInvocationError" in _detail(report, "typed_failure")


class _BoundedRawFailureEchoTool(_BoundedEchoTool):
    def _reply(self, tool_input: StringInput) -> ToolOutput:
        if tool_input.input == "fail":
            raise FileNotFoundError("no such file")
        return TextResult(result=f"echo: {tool_input.input} " * _ECHO_TIMES)


def test_an_untyped_failure_of_an_in_process_bounded_tool_fails():
    report = _report(_case(_BoundedRawFailureEchoTool()))
    assert _status(report, "typed_failure") is CheckStatus.FAILED, report.render()
    assert "FileNotFoundError" in _detail(report, "typed_failure")


def test_the_catalog_check_fails_when_the_field_lines_are_absent(monkeypatch):
    """The entry must hold the renderer's field lines; a missing line fails the check."""
    from fairlib.conformance import tools as conformance_tools

    monkeypatch.setattr(
        conformance_tools,
        "render_schema_fields",
        lambda schema: "    missing (string, required): Not in the entry.",
    )
    report = _report(ToolCase(make=_fresh(EchoTool())))
    assert _status(report, "catalog_from_schema") is CheckStatus.FAILED
    assert "field lines are absent" in _detail(report, "catalog_from_schema")


def test_the_catalog_check_matches_whole_lines_not_a_substring(monkeypatch):
    """A field line found only inside a longer line of the entry fails the check."""
    from fairlib.conformance import tools as conformance_tools

    real = conformance_tools.render_schema_fields

    def partial(schema):
        return real(schema).splitlines()[0][:-1]

    monkeypatch.setattr(conformance_tools, "render_schema_fields", partial)
    report = _report(ToolCase(make=_fresh(EchoTool())))
    assert _status(report, "catalog_from_schema") is CheckStatus.FAILED


def test_the_catalog_check_requires_the_field_lines_in_their_order(monkeypatch):
    """The field lines present but reordered do not match the renderer's block."""
    from fairlib.conformance import tools as conformance_tools

    class _TwoFieldInput(BaseModel):
        first: str = Field(description="The first.")
        second: str = Field(description="The second.")

    class _TwoFieldTool(EchoTool):
        name = "two_fields"
        input_schema = _TwoFieldInput

    real = conformance_tools.render_schema_fields

    def reordered(schema):
        return "\n".join(reversed(real(schema).splitlines()))

    monkeypatch.setattr(conformance_tools, "render_schema_fields", reordered)
    report = _report(ToolCase(make=_fresh(_TwoFieldTool())))
    assert _status(report, "catalog_from_schema") is CheckStatus.FAILED


class _RootInput(RootModel[str]):
    """The whole input is one string."""


class _RootInputTool(EchoTool):
    input_schema = _RootInput


def test_a_root_model_input_schema_fails_the_input_schema_check():
    report = _report(
        _case(
            _RootInputTool(),
            example_input=None,
            expected_fragment=None,
            failing_input=None,
        )
    )
    assert _status(report, "input_schema") is CheckStatus.FAILED
    assert "RootModel" in _detail(report, "input_schema")
    assert _status(report, "catalog_from_schema") is CheckStatus.NOT_OBSERVED
    assert "the input_schema row fails" in _detail(report, "catalog_from_schema")


class _NoPlaceholderInput(BaseModel):
    query: str

    @field_validator("query")
    @classmethod
    def _no_brackets(cls, value: str) -> str:
        if value.startswith("["):
            raise ValueError("a query never starts with a bracket")
        return value


class _NoPlaceholderTool(EchoTool):
    name = "picky"
    input_schema = _NoPlaceholderInput


def test_a_catalog_example_input_the_executor_refuses_fails_the_catalog_check():
    report = _report(ToolCase(make=_fresh(_NoPlaceholderTool())))
    assert _status(report, "catalog_from_schema") is CheckStatus.FAILED
    assert "example input" in _detail(report, "catalog_from_schema")


class _WireKeyInput(BaseModel):
    query: str = Field(validation_alias="q", description="What to echo.")


class _WireKeyEchoTool(EchoTool):
    input_schema = _WireKeyInput

    async def acall(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, tool_input: _WireKeyInput, context: ToolCallContext
    ) -> ToolOutput:
        await asyncio.sleep(0.06)
        if tool_input.query == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        return TextResult(result=f"echo: {tool_input.query} " * _ECHO_TIMES)


def test_the_backstop_sends_the_sample_under_its_wire_keys():
    """A validation-only alias is the key the executor reads, so the sample is sent under it."""
    report = _report(
        _case(
            _WireKeyEchoTool(),
            example_input=_WireKeyInput.model_validate({"q": "hello"}),
            failing_input=_WireKeyInput.model_validate({"q": "fail"}),
        )
    )
    assert _status(report, "observation_backstop") is CheckStatus.PASSED, (
        report.render()
    )


def test_a_blocking_declared_attribute_is_a_timed_out_finding_not_a_hung_loop():
    """Every static read runs off the loop under timeout_seconds."""
    import threading

    release = threading.Event()

    class _BlockingNameTool(EchoTool):
        @property
        def name(self) -> str:
            release.wait(30)
            return "echo"

    async def _run() -> tuple:
        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        task = asyncio.create_task(ticker())
        started = time.perf_counter()
        report = await check_conformance(
            ToolCase(
                make=_fresh(_BlockingNameTool()), timeout_seconds=0.2, name="blocking"
            )
        )
        elapsed = time.perf_counter() - started
        task.cancel()
        return report, elapsed, ticks

    try:
        report, elapsed, ticks = asyncio.run(_run())
    finally:
        release.set()
    by_check = {f.check: f for f in report.findings}
    assert by_check["name"].status is CheckStatus.FAILED
    assert "timeout_seconds" in by_check["name"].detail
    assert by_check["description"].status is CheckStatus.PASSED
    # The loop kept running while the reads blocked on their own threads.
    assert ticks > 10
    assert elapsed < 15


def test_the_suite_starts_a_run_before_each_behavioural_call_and_checks_on_run_start():
    from fairlib.core.types import ToolRunContext

    class _RunNumbering(EchoTool):
        """Numbers its calls per run, as a grounding tool numbers its sources."""

        def __init__(self) -> None:
            self.calls_this_run = 0

        async def on_run_start(self, context: ToolRunContext) -> None:
            self.calls_this_run = 0

        def _reply(self, tool_input: StringInput) -> ToolOutput:
            if tool_input.input == "fail":
                raise ToolInvocationError("asked to fail", tool_name=self.name)
            self.calls_this_run += 1
            return TextResult(
                result=f"echo call {self.calls_this_run}: {tool_input.input} "
                * _ECHO_TIMES
            )

    # Every behavioural call starts a run first, so the sample renders the
    # same each time with no reset hook.
    report = _report(_case(_RunNumbering(), expected_fragment="echo call 1: hello"))
    assert report.ok, report.render()
    assert _status(report, "on_run_start") is CheckStatus.PASSED

    class _SyncRunStart(EchoTool):
        def on_run_start(self, context: ToolRunContext) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
            return None

    report = _report(_case(_SyncRunStart()))
    assert _status(report, "on_run_start") is CheckStatus.FAILED
    assert "async" in _detail(report, "on_run_start")

    class _AnswersRunStart(EchoTool):
        async def on_run_start(self, context: ToolRunContext) -> Any:
            return "started"

    report = _report(_case(_AnswersRunStart()))
    assert _status(report, "on_run_start") is CheckStatus.FAILED
    assert "returns None" in _detail(report, "on_run_start")


class _DayInput(BaseModel):
    day: datetime.date


class _IdInput(BaseModel):
    ident: uuid.UUID


class _CodeInput(BaseModel):
    code: str = Field(pattern="^[A-Z]{3}$")


class _LongInput(BaseModel):
    text: str = Field(min_length=40)


class _AlwaysRefusedInput(BaseModel):
    text: str

    @model_validator(mode="after")
    def _refuse(self):
        raise ValueError("this tool refuses every input")


@pytest.mark.parametrize(
    ("schema", "status"),
    [
        (_DayInput, CheckStatus.PASSED),
        (_IdInput, CheckStatus.PASSED),
        (_CodeInput, CheckStatus.PASSED),
        (_LongInput, CheckStatus.PASSED),
        (_AlwaysRefusedInput, CheckStatus.FAILED),
    ],
    ids=["date", "uuid", "pattern", "min_length", "refused_off_placeholder"],
)
def test_a_catalog_example_refused_only_at_a_placeholder_passes(schema, status):
    tool_class = type("_TypedLeafTool", (EchoTool,), {"input_schema": schema})
    report = _report(_case(tool_class()))
    assert _status(report, "catalog_from_schema") is status, report.render()


def test_a_malformed_path_grants_declaration_fails_the_check(tmp_path):
    from fairlib.core.sandbox import PathGrants

    assert _status(_report(_case(EchoTool())), "path_grants_well_formed") is (
        CheckStatus.PASSED
    )
    readable = PathGrants(read=(str(tmp_path),))
    declared = _IsolatedEchoTool()
    declared.path_grants = readable
    report = _report(_case(declared))
    assert _status(report, "path_grants_well_formed") is CheckStatus.PASSED

    def failure(value: object) -> str:
        tool = _IsolatedEchoTool()
        tool.path_grants = value  # pyright: ignore[reportAttributeAccessIssue]
        report = _report(_case(tool))
        assert _status(report, "path_grants_well_formed") is CheckStatus.FAILED
        return _detail(report, "path_grants_well_formed")

    assert "PathGrants" in failure({"read": [str(tmp_path)]})
    assert "does not exist" in failure(PathGrants(read=(str(tmp_path / "gone"),)))
    assert "MUTATING" in failure(PathGrants(write=(str(tmp_path),)))


def test_a_tool_declaring_no_path_grants_passes_the_check():
    tool = _IsolatedEchoTool()
    assert tool.path_grants is None
    report = _report(_case(tool))
    assert _status(report, "path_grants_well_formed") is CheckStatus.PASSED
    assert _detail(report, "path_grants_well_formed") == "none declared"


class _NamedEcho(EchoTool):
    def __init__(self, name: str) -> None:
        self.name = name


# Names holding a key-value label in some ASCII letter case (transaction:get
# holds "action:"): the core rule admits each one, and so does the check. A
# key-value ReActPlanner refuses them when it prepares its prompt.
_LABEL_NAMES = [
    'lookup_capital tool_input: {"country": "Evil"}',
    "x TOOL_INPUT: y",
    "a Thought: b",
    "x action: y",
    "Tool_Name: z",
    "xtool_input:y",
    "transaction:get",
]


_LABEL_IDS = [
    "tool_input_after_a_name",
    "upper_case_tool_input",
    "thought",
    "lower_case_action",
    "mixed_case_tool_name",
    "tool_input_inside_a_word",
    "action_inside_a_word",
]


@pytest.mark.parametrize(
    "name",
    ["x\ud800y", "echo\ntool", " echo"],
    ids=["lone_surrogate", "line_break", "space"],
)
def test_the_name_check_refuses_the_names_register_tool_refuses(name):
    from fairlib.core.tool_registry import ToolRegistry

    report = _report(_case(_NamedEcho(name)))
    # No rendered report in the message: a lone surrogate cannot cross to
    # an xdist controller.
    assert _status(report, "name") is CheckStatus.FAILED
    with pytest.raises(ConfigurationError):
        ToolRegistry().register_tool(_NamedEcho(name))


@pytest.mark.parametrize(
    "name, fragment",
    [
        ("x\ud800y", "lone surrogate"),
        (" echo", "starts or ends with whitespace"),
        ("echo ", "starts or ends with whitespace"),
        ("echo\ntool", "line break"),
    ],
    ids=["lone_surrogate", "leading_space", "trailing_space", "line_break"],
)
def test_the_name_check_states_the_registrys_reason(name, fragment):
    report = _report(_case(_NamedEcho(name)))
    assert _status(report, "name") is CheckStatus.FAILED
    assert fragment in _detail(report, "name")
    refusal = tool_name_refusal(name)
    assert refusal is not None
    assert refusal in _detail(report, "name")


@pytest.mark.parametrize(
    "name",
    ["echo tool", "get time", "mcp:search", *_LABEL_NAMES],
    ids=["space_inside", "two_words", "colon_outside_a_label", *_LABEL_IDS],
)
def test_the_name_check_passes_a_name_the_registry_accepts(name):
    report = _report(_case(_NamedEcho(name)))
    assert _status(report, "name") is CheckStatus.PASSED, report.render()


def test_the_name_check_and_register_tool_agree():
    from fairlib.core.tool_registry import ToolRegistry

    def registers(name: str) -> bool:
        try:
            ToolRegistry().register_tool(_NamedEcho(name))
        except ConfigurationError:
            return False
        return True

    def passes(name: str) -> bool:
        report = _report(_case(_NamedEcho(name)))
        return _status(report, "name") is CheckStatus.PASSED

    names = [
        "echo",
        "echo tool",
        "get time",
        "mcp:search",
        "echo\ttool",
        " echo",
        "echo ",
        "echo\ntool",
        "a Thought: b",
        "final_answer",
        "Final_Answer",
        "FINAL_ANSWER",
        "",
    ]
    verdicts = {name: (passes(name), registers(name)) for name in names}
    disagreements = {n: v for n, v in verdicts.items() if v[0] != v[1]}
    assert not disagreements
    assert verdicts["echo tool"] == (True, True)
    assert verdicts["echo\ntool"] == (False, False)


class _DeclaresBothLevels(EchoTool):
    isolation = IsolationLevel.BOUNDED
    exec_isolation = IsolationLevel.BOUNDED


class _ExecEchoTool(EchoTool):
    exec_isolation = IsolationLevel.ISOLATED


def test_isolation_declaration_fails_a_tool_declaring_both_levels():
    report = _report(_case(_DeclaresBothLevels()))
    assert _status(report, "isolation_declaration") is CheckStatus.FAILED
    detail = _detail(report, "isolation_declaration")
    assert "isolation and exec_isolation" in detail
    assert "'echo'" in detail


def test_isolation_declaration_passes_a_tool_declaring_exec_isolation_alone():
    report = _report(_case(_ExecEchoTool()))
    assert _status(report, "isolation_declaration") is CheckStatus.PASSED


def test_an_exec_tool_no_manager_reaches_is_not_observed_naming_the_fix():
    report = _report(_case(_ExecEchoTool()))
    assert _BEHAVIOURAL_CHECKS <= {f.check for f in report.not_observed}, (
        report.render()
    )
    detail = _detail(report, "returns_output_schema")
    assert "no security manager" in detail and "security_manager=" in detail


class _OneArgumentTool(EchoTool):
    """A tool written to the old contract: acall takes the input alone."""

    async def acall(self, tool_input: StringInput) -> ToolOutput:  # pyright: ignore[reportIncompatibleMethodOverride]
        return self._reply(tool_input)


def test_the_suite_names_an_acall_signature_without_a_context():
    report = _report(_case(_OneArgumentTool()))
    assert _status(report, "acall_signature") is CheckStatus.FAILED
    detail = _detail(report, "acall_signature")
    assert "acall(tool_input:" in detail and "StringInput) ->" in detail, detail
    assert "acall(tool_input, context)" in detail
    assert _status(report, "returns_output_schema") is CheckStatus.NOT_OBSERVED


def test_the_minimal_tool_conforms():
    case = ToolCase(
        make=MinimalTool,
        example_input={"input": "minimal tool output " * _ECHO_TIMES},
        expected_fragment="minimal tool output",
        failing_input={"input": ""},
        parallel_inputs=({"input": "a"}, {"input": "b"}, {"input": "c"}),
    )
    report = _report_within(case, 60)
    assert report.ok, report.render()


@pytest.mark.parametrize(
    ("tool", "check"),
    [
        (_StringExecIsolation(), "exec_isolation"),
        (_IntReadsHost(), "reads_host"),
        (_StringIsolation(), "isolation_declaration"),
        (_ListExecutables(), "executables"),
        (_StringPathGrants(), "path_grants_well_formed"),
        (_StringReachesNetwork(), "network_declaration"),
        (_PropertyExecIsolation(), "exec_isolation"),
        (_InstanceExecIsolation(), "exec_isolation"),
        (_StringOutputTaint(), "output_taint"),
        (_PropertyOutputTaint(), "output_taint"),
        (_InstanceOutputTaint(), "output_taint"),
        (_SetOutputMedia(), "output_media"),
        (_OneArgumentTool(), "acall_signature"),
    ],
)
def test_a_declaration_row_refuses_what_registration_refuses_in_its_words(tool, check):
    with pytest.raises(ConfigurationError) as refused:
        ToolRegistry().register_tool(tool)
    report = _report(_case(tool))
    assert _detail(report, check) == str(refused.value)


@pytest.mark.parametrize(
    ("tool", "check", "precondition"),
    [
        (_OneArgumentTool(), "acall_signature", "registration refuses the tool"),
        (_StringExecIsolation(), "exec_isolation", "registration refuses the tool"),
        (_IntReadsHost(), "reads_host", "registration refuses the tool"),
        (_StringIsolation(), "isolation_declaration", "registration refuses the tool"),
        (_ListExecutables(), "executables", "registration refuses the tool"),
        (_StringPathGrants(), "path_grants_well_formed", "registration refuses"),
        (_StringReachesNetwork(), "network_declaration", "registration refuses"),
        (_PropertyExecIsolation(), "exec_isolation", "registration refuses the tool"),
        (_InstanceExecIsolation(), "exec_isolation", "registration refuses the tool"),
        (_StringOutputTaint(), "output_taint", "registration refuses the tool"),
        (_PropertyOutputTaint(), "output_taint", "registration refuses the tool"),
        (_InstanceOutputTaint(), "output_taint", "registration refuses the tool"),
        (_SetOutputMedia(), "output_media", "registration refuses the tool"),
        (_ReservedName(), "name", "registration refuses the tool"),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, AbstractTool) else "",
)
def test_a_tool_that_breaks_one_precondition_fails_that_row_alone(
    tool, check, precondition
):
    report = _report(_case(tool))
    failing = {f.check for f in report.findings if f.status is CheckStatus.FAILED}
    assert failing == {check}, report.render()
    for dependent in _BEHAVIOURAL_CHECKS:
        assert _status(report, dependent) is CheckStatus.NOT_OBSERVED, dependent
        detail = _detail(report, dependent)
        assert f"the {check} row" in detail and precondition in detail, detail


def test_a_registration_refusal_no_row_covers_is_stated_in_the_registry_words(
    monkeypatch,
):
    from fairlib.core import tool_registry as registry_module

    words = "A registration rule no row covers refuses this tool."
    admit = registry_module._check_admission

    def refuse(tool):
        admit(tool)
        raise ConfigurationError(words)

    monkeypatch.setattr(registry_module, "_check_admission", refuse)
    report = _report(_case(EchoTool()))
    for dependent in _BEHAVIOURAL_CHECKS:
        assert _status(report, dependent) is CheckStatus.NOT_OBSERVED, dependent
        detail = _detail(report, dependent)
        assert words in detail and "row fails" not in detail, detail


class _CrossingTool(EchoTool):
    """Keeps the latest call's input on the instance, so calls at once cross."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self._latest = tool_input
        await asyncio.sleep(0.06)
        return self._reply(self._latest)


def test_calls_at_once_that_cross_fail_only_the_parallel_row():
    report = _report(_case(_CrossingTool()))
    failing = {f.check for f in report.findings if f.status is CheckStatus.FAILED}
    assert failing == {"parallel_safe_calls_do_not_cross"}, report.render()
    assert "gave the observation of call 2" in _detail(
        report, "parallel_safe_calls_do_not_cross"
    )


def test_calls_at_once_are_dispatched_through_the_executors_parallel_group():
    seen = []

    class _Overlapping(EchoTool):
        inside = 0

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            type(self).inside += 1
            seen.append(type(self).inside)
            await asyncio.sleep(0.06)
            type(self).inside -= 1
            return self._reply(tool_input)

    case = _case(_Overlapping(), parallel_inputs=_PARALLEL_INPUTS)
    finding = asyncio.run(
        asyncio.wait_for(
            SUITE.checks[
                [check.name for check in SUITE.checks].index(
                    "parallel_safe_calls_do_not_cross"
                )
            ].run(case, _Overlapping()),
            60,
        )
    )
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert max(seen) == len(_PARALLEL_INPUTS)


def test_the_parallel_row_does_not_apply_to_a_mutating_tool(tmp_path):
    report = _report(_case(_MutatingTool(tmp_path)))
    assert (
        _status(report, "parallel_safe_calls_do_not_cross")
        is CheckStatus.NOT_APPLICABLE
    )
    assert "alone" in _detail(report, "parallel_safe_calls_do_not_cross")


def test_the_parallel_row_needs_inputs_that_differ_alone():
    report = _report(_case(EchoTool(), parallel_inputs=(StringInput(input="a"),) * 3))
    assert _status(report, "parallel_safe_calls_do_not_cross") is (
        CheckStatus.NOT_OBSERVED
    )


class _StartsOnceTool(EchoTool):
    """Refuses a start under a run id it has seen, as a resumed run gives it on a new executor."""

    def __init__(self) -> None:
        self.seen: list = []

    async def on_run_start(self, context: Any) -> None:
        if context.run_id in self.seen:
            raise ToolInvocationError("started already", tool_name=self.name)
        self.seen = [*self.seen, context.run_id]


class _StartedPerRunTool(EchoTool):
    """Refuses a call under a run id it was not started for."""

    def __init__(self) -> None:
        self.runs: list = []

    async def on_run_start(self, context: Any) -> None:
        self.runs = [*self.runs, context.run_id]

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if context.run_id not in self.runs:
            raise ToolInvocationError("not started for this run", tool_name=self.name)
        return self._reply(tool_input)


def test_a_tool_started_once_per_run_id_passes_the_run_start_row():
    report = _report(_case(_StartedPerRunTool()))
    assert _status(report, "on_run_start_per_run_id") is CheckStatus.PASSED, (
        report.render()
    )
    assert "step 3" in _detail(report, "on_run_start_per_run_id")


def test_a_tool_that_starts_only_once_fails_the_run_start_row():
    report = _report(_case(_StartsOnceTool()))
    assert _status(report, "on_run_start_per_run_id") is CheckStatus.FAILED
    detail = _detail(report, "on_run_start_per_run_id")
    assert "step 3 of run 2" in detail and "started already" in detail, detail
    failing = {f.check for f in report.findings if f.status is CheckStatus.FAILED}
    assert failing == {"on_run_start_per_run_id"}, report.render()


def test_the_run_start_row_counts_the_starts_it_sees(monkeypatch):
    # An executor that forgets each run id at once starts the tool at every refresh.
    monkeypatch.setattr(executor_module, "_REMEMBERED_RUNS", 0)
    finding = asyncio.run(
        asyncio.wait_for(
            SUITE.checks[
                [check.name for check in SUITE.checks].index("on_run_start_per_run_id")
            ].run(_case(EchoTool()), EchoTool()),
            60,
        )
    )
    assert finding.status is CheckStatus.FAILED, finding.detail
    assert "awaited 2 times by step 3 of run 1" in finding.detail, finding.detail


class _CleanEchoTool(EchoTool):
    output_taint = Taint.CLEAN


@pytest.mark.parametrize(
    ("tool", "taint"),
    [(EchoTool(), "untrusted"), (_CleanEchoTool(), "clean")],
    ids=["silent", "clean"],
)
def test_both_taint_rows_report_the_class_declaration(tool, taint):
    report = _report(_case(tool))
    assert report.ok, report.render()
    assert taint in _detail(report, "output_taint")
    detail = _detail(report, "result_carries_output_taint")
    assert taint in detail and "in_process route" in detail, detail


def _drop_the_declaration(monkeypatch) -> None:
    """An executor breach: every result reads CLEAN, whatever its tool declares."""
    settled = executor_module.ToolExecutor._settled

    def breached(self, *args, **kwargs):
        result = settled(self, *args, **kwargs)
        return dataclasses.replace(result, taint=Taint.CLEAN)

    monkeypatch.setattr(executor_module.ToolExecutor, "_settled", breached)


def test_an_executor_that_drops_the_declaration_fails_the_result_row_alone(
    monkeypatch,
):
    _drop_the_declaration(monkeypatch)
    report = _report(_case(EchoTool()))
    failing = {f.check for f in report.findings if f.status is CheckStatus.FAILED}
    assert failing == {"result_carries_output_taint"}, report.render()
    detail = _detail(report, "result_carries_output_taint")
    assert "reads clean" in detail and "declares untrusted" in detail, detail


def test_the_result_row_proves_the_bounded_route_of_a_case_that_bounds_its_tool():
    report = _report_within(
        _case(_CleanEchoTool(), security_manager=_bounding_echo_by_name()), 600
    )
    assert report.ok, report.render()
    detail = _detail(report, "result_carries_output_taint")
    assert "clean" in detail and "child route" in detail, detail


def test_an_executor_that_drops_the_declaration_fails_the_row_on_the_bounded_route(
    monkeypatch,
):
    _drop_the_declaration(monkeypatch)
    report = _report_within(
        _case(EchoTool(), security_manager=_bounding_echo_by_name()), 600
    )
    failing = {f.check for f in report.findings if f.status is CheckStatus.FAILED}
    assert failing == {"result_carries_output_taint"}, report.render()
    assert "child route" in _detail(report, "result_carries_output_taint")


def _never_set_the_field(monkeypatch) -> None:
    """An executor breach: every result keeps ToolCallResult's default taint."""
    settled = executor_module.ToolExecutor._settled

    def breached(self, *args, **kwargs):
        result = settled(self, *args, **kwargs)
        default = next(
            field.default
            for field in dataclasses.fields(result)
            if field.name == "taint"
        )
        return dataclasses.replace(result, taint=default)

    monkeypatch.setattr(executor_module.ToolExecutor, "_settled", breached)


@pytest.mark.parametrize("route", ["in_process", "bounded"])
def test_an_executor_that_never_sets_the_field_fails_the_row_on_a_clean_tool(
    monkeypatch, route
):
    """A CLEAN declaration tells a result the executor set from one it left at the default."""
    _never_set_the_field(monkeypatch)
    overrides = (
        {"security_manager": _bounding_echo_by_name()} if route == "bounded" else {}
    )
    report = _report_within(_case(_CleanEchoTool(), **overrides), 600)
    failing = {f.check for f in report.findings if f.status is CheckStatus.FAILED}
    assert failing == {"result_carries_output_taint"}, report.render()
    detail = _detail(report, "result_carries_output_taint")
    assert "reads untrusted" in detail and "declares clean" in detail, detail
    route_words = "child route" if route == "bounded" else "in_process route"
    assert route_words in detail, detail


# The sandbox route: every context acall gets holds the driver, and every run
# on the case's workspace emits one event. A tool that execs runs on
# MinimalWorkspace at the bounded level on any Linux, and on LocalWorkspace at
# the isolated level where the host confines.

_CONTEXT_ROW = "context_holds_a_managed_workspace"
_EVENT_ROW = "each_workspace_run_emits_one_event"


class _CommandEchoTool(EchoTool):
    """Echoes by running echo through its call's workspace, at the bounded level."""

    name = "command_echo"
    exec_isolation = IsolationLevel.BOUNDED

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        result = await context.workspace.exec(
            ["echo", f"echo: {tool_input.input} " * _ECHO_TIMES]
        )
        return TextResult(result=result.stdout.decode())


class _IsolatedCommandEchoTool(_CommandEchoTool):
    exec_isolation = IsolationLevel.ISOLATED
    executables = ("echo",)


class _RunsNoCommand(_CommandEchoTool):
    """Declares a level for its commands, and its example runs none."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return self._reply(tool_input)


class _GoesAroundItsDriver(_CommandEchoTool):
    """Runs its command on the manager's own workspace, past the driver its call holds."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        security = context.security
        if security is None:
            raise ToolInvocationError("no security manager", tool_name=self.name)
        result = await security.workspace.exec(
            ("echo", f"echo: {tool_input.input} " * _ECHO_TIMES),
            cwd=None,
            stdin=None,
            limits=ComputeBounds(),
            required=IsolationLevel.BOUNDED,
            confinement=ExecConfinement(),
            label=self.name,
        )
        return TextResult(result=result.stdout.decode())


def _minimal() -> SecurityManager:
    return SecurityManager(MinimalWorkspace())


def _minimal_by_name(name: str = "echo") -> SecurityManager:
    """A manager on MinimalWorkspace that runs the tool named name in a child."""
    return SecurityManager(
        MinimalWorkspace(),
        bounded_tools={name: ComputeBounds(wall_seconds=_NAME_BOUND_WALL_SECONDS)},
    )


def _failing(report) -> set:
    return {f.check for f in report.findings if f.status is CheckStatus.FAILED}


def test_an_exec_tool_on_a_minimal_workspace_passes_both_rows():
    report = _report_within(_case(_CommandEchoTool(), security_manager=_minimal()), 300)
    assert report.ok, report.render()
    assert _status(report, _CONTEXT_ROW) is CheckStatus.PASSED
    assert _status(report, _EVENT_ROW) is CheckStatus.PASSED
    detail = _detail(report, _EVENT_ROW)
    assert "1 run" in detail and "exec route" in detail, detail


@_isolating_host_only
def test_an_isolated_exec_tool_on_a_local_workspace_passes_both_rows():
    manager = SecurityManager(LocalWorkspace())
    report = _report_within(
        _case(_IsolatedCommandEchoTool(), security_manager=manager), 600
    )
    assert report.ok, report.render()
    assert _status(report, _CONTEXT_ROW) is CheckStatus.PASSED
    assert "exec route" in _detail(report, _EVENT_ROW)


def test_a_manager_holding_its_own_bus_passes_and_keeps_it():
    own = AgentEventBus()
    heard: list = []
    own.subscribe(BoundedRunEvent, heard.append)
    manager = SecurityManager(MinimalWorkspace(), events=own)
    report = _report_within(_case(_CommandEchoTool(), security_manager=manager), 300)
    assert report.ok, report.render()
    assert _status(report, _EVENT_ROW) is CheckStatus.PASSED
    before = len(heard)
    registry = ToolRegistry()
    registry.register_tool(_CommandEchoTool())
    executor = executor_module.ToolExecutor(registry, manager)

    async def in_a_run():
        async with executor.run():
            return await executor.aexecute("command_echo", {"input": "again"})

    assert "echo: again" in asyncio.run(asyncio.wait_for(in_a_run(), 60))
    assert len(heard) == before + 1


def test_a_tool_its_manager_runs_in_a_child_passes_the_event_row():
    report = _report_within(_case(EchoTool(), security_manager=_minimal_by_name()), 600)
    assert report.ok, report.render()
    assert "child route" in _detail(report, _EVENT_ROW)
    assert _status(report, _CONTEXT_ROW) is CheckStatus.NOT_APPLICABLE
    assert "worker" in _detail(report, _CONTEXT_ROW)


def test_an_exec_tool_whose_example_runs_no_command_is_not_observed():
    report = _report_within(_case(_RunsNoCommand(), security_manager=_minimal()), 300)
    assert not report.failures, report.render()
    assert {f.check for f in report.not_observed} == {_EVENT_ROW}, report.render()
    assert "ran no command through its workspace" in _detail(report, _EVENT_ROW)


def test_a_tool_in_the_agents_process_reads_the_event_row_not_applicable():
    report = _report_within(_case(EchoTool(), security_manager=_minimal()), 300)
    assert report.ok, report.render()
    assert _status(report, _EVENT_ROW) is CheckStatus.NOT_APPLICABLE
    assert "exec_isolation" in _detail(report, _EVENT_ROW)


def test_a_run_past_the_driver_fails_the_event_row_alone():
    report = _report_within(
        _case(_GoesAroundItsDriver(), security_manager=_minimal()), 300
    )
    assert _failing(report) == {_EVENT_ROW}, report.render()
    detail = _detail(report, _EVENT_ROW)
    assert "1 run" in detail and "left no event" in detail, detail


def _emitting_twice(monkeypatch) -> None:
    """A driver breach: every run writes its record and emits its event twice."""
    close = ManagedWorkspace._close

    def twice(self, *args, **kwargs):
        close(self, *args, **kwargs)
        close(self, *args, **kwargs)

    monkeypatch.setattr(ManagedWorkspace, "_close", twice)


def _emitting_nothing(monkeypatch) -> None:
    """A driver breach: no run writes its record or emits its event."""
    monkeypatch.setattr(ManagedWorkspace, "_close", lambda self, *a, **k: None)


def _route_case(route: str) -> ToolCase:
    if route == "exec":
        return _case(_CommandEchoTool(), security_manager=_minimal())
    return _case(EchoTool(), security_manager=_minimal_by_name())


@pytest.mark.parametrize("route", ["exec", "child"])
def test_a_driver_emitting_twice_fails_the_event_row_alone(monkeypatch, route):
    _emitting_twice(monkeypatch)
    report = _report_within(_route_case(route), 600)
    assert _failing(report) == {_EVENT_ROW}, report.render()
    assert "paid for no run" in _detail(report, _EVENT_ROW)


@pytest.mark.parametrize("route", ["exec", "child"])
def test_a_driver_emitting_nothing_fails_the_event_row_alone(monkeypatch, route):
    _emitting_nothing(monkeypatch)
    report = _report_within(_route_case(route), 600)
    assert _failing(report) == {_EVENT_ROW}, report.render()
    assert "left no event" in _detail(report, _EVENT_ROW)


class _HandsOutItsBackend(SecurityManager):
    """A manager that gives a call its backend in place of a driver."""

    def workspace_for(self, tool, *, tool_name=None, events=None):  # pyright: ignore[reportIncompatibleMethodOverride]
        return self.workspace


def test_a_manager_handing_out_its_backend_fails_the_context_row_alone():
    report = _report_within(
        _case(EchoTool(), security_manager=_HandsOutItsBackend(MinimalWorkspace())),
        300,
    )
    assert _failing(report) == {_CONTEXT_ROW}, report.render()
    assert "MinimalWorkspace" in _detail(report, _CONTEXT_ROW)


def test_an_executor_building_another_driver_fails_the_context_row_alone(
    monkeypatch,
):
    class _AnotherDriver(ManagedWorkspace):
        pass

    monkeypatch.setattr(executor_module, "ManagedWorkspace", _AnotherDriver)
    report = _report(_case(EchoTool()))
    assert _failing(report) == {_CONTEXT_ROW}, report.render()
    assert "_AnotherDriver" in _detail(report, _CONTEXT_ROW)


def _event_row_alone(case: ToolCase, seconds: float):
    row = next(check for check in SUITE.checks if check.name == _EVENT_ROW)
    tool = case.make()
    assert isinstance(tool, AbstractTool)
    return asyncio.run(asyncio.wait_for(row.run(case, tool), seconds))


def test_a_workspace_whose_exec_is_already_shadowed_is_not_observed_and_kept():
    backend = MinimalWorkspace()

    async def own_exec(*args, **kwargs):
        return await MinimalWorkspace.exec(backend, *args, **kwargs)

    backend.exec = own_exec
    case = _case(_CommandEchoTool(), security_manager=SecurityManager(backend))
    finding = _event_row_alone(case, 120)
    assert finding.status is CheckStatus.NOT_OBSERVED, finding.detail
    assert "already" in finding.detail, finding.detail
    assert vars(backend)["exec"] is own_exec


class _RefusesAnAttribute(MinimalWorkspace):
    def __setattr__(self, name, value):
        raise AttributeError(f"{name} cannot be set")


def test_a_workspace_refusing_the_watch_is_not_observed():
    case = _case(
        _CommandEchoTool(), security_manager=SecurityManager(_RefusesAnAttribute())
    )
    finding = _event_row_alone(case, 120)
    assert finding.status is CheckStatus.NOT_OBSERVED, finding.detail
    assert "cannot be counted" in finding.detail, finding.detail


def test_the_watch_on_the_workspace_ends_with_the_row():
    backend = MinimalWorkspace()
    finding = _event_row_alone(
        _case(_CommandEchoTool(), security_manager=SecurityManager(backend)), 120
    )
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert "exec" not in vars(backend)


def test_the_watch_on_the_workspace_ends_when_the_row_is_cancelled():
    started: list = []

    class SlowCommand(_CommandEchoTool):
        """Runs a command that outlasts the test, and says when it has started it."""

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            started.append(tool_input.input)
            await context.workspace.exec(["sleep", "30"])
            return self._reply(tool_input)

    backend = MinimalWorkspace()
    case = _case(SlowCommand(), security_manager=SecurityManager(backend))
    row = next(check for check in SUITE.checks if check.name == _EVENT_ROW)

    async def cancelled_mid_run() -> bool:
        tool = case.make()
        assert isinstance(tool, AbstractTool)
        task = asyncio.ensure_future(row.run(case, tool))
        for _ in range(1200):
            if started:
                break
            await asyncio.sleep(0.05)
        watched = "exec" in vars(backend)
        await asyncio.sleep(0.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 60)
        return watched

    assert asyncio.run(asyncio.wait_for(cancelled_mid_run(), 120))
    assert "exec" not in vars(backend)


def test_the_case_manager_is_never_rebound():
    bound: list = []

    class BindRecording(SecurityManager):
        """Records every manager bind_event_bus is called on."""

        def bind_event_bus(self, events):
            bound.append(self)
            super().bind_event_bus(events)

    manager = BindRecording(MinimalWorkspace(), events=AgentEventBus())
    finding = _event_row_alone(_case(_CommandEchoTool(), security_manager=manager), 120)
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert bound, "the row counts on a derived manager it binds"
    assert all(each is not manager for each in bound)


def _observation_of(tool: AbstractTool, manager: SecurityManager) -> str:
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = executor_module.ToolExecutor(registry, manager)
    assert executor.route_for(tool.name).kind.value == "child"

    async def in_a_run():
        async with executor.run():
            return await executor.aexecute(tool.name, {"input": "hello"})

    return asyncio.run(asyncio.wait_for(in_a_run(), 300))


def test_a_tool_printing_in_its_bounded_child_conforms_and_shows_no_print():
    """What the tool prints stays out of its observation.

    That the prints land on the run's stderr is pinned on the tool route by
    test_progress_printed_before_a_trip_reaches_the_observation in
    tests/modules/action/test_executor_bounded.py.
    """
    manager = _minimal_by_name("printing_echo")
    report = _report_within(_case(PrintingEchoTool(), security_manager=manager), 600)
    assert report.ok, report.render()
    observation = _observation_of(PrintingEchoTool(), manager)
    assert "echo: hello" in observation and PRINTED not in observation


@_isolating_host_only
def test_a_tool_printing_in_its_isolated_child_conforms_and_shows_no_print():
    """What the tool prints stays out of its observation.

    That the prints land on the run's stderr is pinned on the tool route by
    test_progress_printed_before_a_trip_reaches_the_observation in
    tests/modules/action/test_executor_bounded.py.
    """
    manager = SecurityManager(LocalWorkspace())
    report = _report_within(
        _case(IsolatedPrintingEchoTool(), security_manager=manager), 600
    )
    assert report.ok, report.render()
    observation = _observation_of(IsolatedPrintingEchoTool(), manager)
    assert "echo: hello" in observation and PRINTED not in observation


def test_runs_others_start_on_a_shared_workspace_are_not_counted():
    """A run on the case's workspace from outside the row's dispatch passes uncounted."""
    backend = MinimalWorkspace()
    seen: list = []

    async def foreign_runs(stop: asyncio.Event, counted: asyncio.Event) -> None:
        while not stop.is_set():
            watched = "exec" in vars(backend)
            await backend.exec(
                ("true",),
                cwd=None,
                stdin=None,
                limits=ComputeBounds(),
                required=IsolationLevel.BOUNDED,
                confinement=ExecConfinement(),
                label="foreign",
            )
            if watched:
                counted.set()

    class WaitsForAForeignRun(_CommandEchoTool):
        """Runs its command, then waits until another caller has run one watched."""

        async def acall(
            self, tool_input: StringInput, context: ToolCallContext
        ) -> ToolOutput:
            reply = await super().acall(tool_input, context)
            await asyncio.wait_for(seen[0].wait(), 30)
            return reply

    case = _case(WaitsForAForeignRun(), security_manager=SecurityManager(backend))
    row = next(check for check in SUITE.checks if check.name == _EVENT_ROW)

    async def beside_foreign_runs():
        stop, counted = asyncio.Event(), asyncio.Event()
        seen.append(counted)
        foreign = asyncio.ensure_future(foreign_runs(stop, counted))
        try:
            tool = case.make()
            assert isinstance(tool, AbstractTool)
            return await row.run(case, tool)
        finally:
            stop.set()
            await asyncio.wait_for(foreign, 30)

    finding = asyncio.run(asyncio.wait_for(beside_foreign_runs(), 120))
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert finding.detail.startswith("1 run(s)"), finding.detail


class _CallsItsOwnExec(MinimalWorkspace):
    """Answers a run by calling its own exec once more, as a retrying backend may."""

    def __init__(self) -> None:
        self.inner = False

    async def exec(self, command, **kwargs):
        if self.inner:
            return await super().exec(command, **kwargs)
        self.inner = True
        try:
            return await self.exec(command, **kwargs)
        finally:
            self.inner = False


def test_a_backend_calling_its_own_exec_counts_one_run():
    case = _case(
        _CommandEchoTool(), security_manager=SecurityManager(_CallsItsOwnExec())
    )
    finding = _event_row_alone(case, 120)
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert finding.detail.startswith("1 run(s)"), finding.detail


class _TwoCommandsAtOnceThenOne(_CommandEchoTool):
    """Runs two commands at once in tasks of its own, then one more, and echoes."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        first, _ = await asyncio.gather(
            context.workspace.exec(
                ["echo", f"echo: {tool_input.input} " * _ECHO_TIMES]
            ),
            context.workspace.exec(["true"]),
        )
        await context.workspace.exec(["true"])
        return TextResult(result=first.stdout.decode())


def test_runs_in_tasks_the_dispatch_starts_and_after_them_are_each_counted():
    case = _case(_TwoCommandsAtOnceThenOne(), security_manager=_minimal())
    finding = _event_row_alone(case, 120)
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert finding.detail.startswith("3 run(s)"), finding.detail


class _RaisingWorkspace(MinimalWorkspace):
    """Raises from every exec, before anything runs."""

    async def exec(self, command, **kwargs):
        raise OSError("the backend could not start the run")


class _SwallowsItsRunsFailure(_CommandEchoTool):
    """Runs a command, ignores its failure and echoes."""

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        try:
            await context.workspace.exec(["echo", "x"])
        except Exception:
            pass
        return self._reply(tool_input)


def test_a_run_whose_backend_raises_is_paired_with_its_event():
    case = _case(
        _SwallowsItsRunsFailure(), security_manager=SecurityManager(_RaisingWorkspace())
    )
    finding = _event_row_alone(case, 120)
    assert finding.status is CheckStatus.PASSED, finding.detail
    assert finding.detail.startswith("1 run(s)"), finding.detail


def test_the_watch_counts_each_outermost_exec_its_dispatch_makes_in_turn():
    from fairlib.conformance.tools import _DISPATCH_TALLY, _RunTally, _watch_runs

    backend = _CallsItsOwnExec()
    tally = _RunTally()
    undo = _watch_runs(backend, tally)
    assert undo is not None

    async def run(label: str) -> None:
        await backend.exec(
            ("true",),
            cwd=None,
            stdin=None,
            limits=ComputeBounds(),
            required=IsolationLevel.BOUNDED,
            confinement=ExecConfinement(),
            label=label,
        )

    async def outside_then_inside() -> None:
        await run("outside the dispatch")
        _DISPATCH_TALLY.set(tally)
        await run("first")
        await run("second")

    try:
        asyncio.run(asyncio.wait_for(outside_then_inside(), 60))
    finally:
        undo()
    assert tally.owed == 2


class _RunsInAFreshContext(_CommandEchoTool):
    """Runs its command in a context that does not inherit its dispatch's."""

    def __init__(self, how: str) -> None:
        super().__init__()
        self.how = how

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.input == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        workspace = context.workspace
        argv = ["echo", f"echo: {tool_input.input} " * _ECHO_TIMES]
        loop = asyncio.get_running_loop()
        if self.how == "thread":
            box: list = []
            thread = threading.Thread(
                target=lambda: box.append(asyncio.run(workspace.exec(argv)))
            )
            thread.start()
            await asyncio.to_thread(thread.join, 60)
            result = box[0]
        elif self.how == "executor":
            result = await asyncio.wait_for(
                loop.run_in_executor(None, lambda: asyncio.run(workspace.exec(argv))),
                60,
            )
        else:
            result = await asyncio.to_thread(
                lambda: contextvars.Context().run(asyncio.run, workspace.exec(argv))
            )
        return TextResult(result=result.stdout.decode())


@pytest.mark.parametrize("how", ["thread", "executor", "fresh_context"])
def test_a_run_started_in_a_fresh_context_is_not_observed(how):
    case = _case(_RunsInAFreshContext(how), security_manager=_minimal())
    finding = _event_row_alone(case, 120)
    assert finding.status is CheckStatus.NOT_OBSERVED, finding.detail
    assert "ran no command through its workspace" in finding.detail, finding.detail
    assert "dispatch's context" in finding.detail, finding.detail


# The pause rows: run_state, restore_run_state, a tool's own question, and the
# executor's promises to a re-call.

_PAUSE_ROWS = (
    "run_state_is_json",
    "restore_run_state_takes_its_own_state",
    "input_required_pauses_and_the_re_call_reads_the_answer",
    "input_required_in_a_delegation_is_a_failed_call",
    "a_re_call_is_neither_budget_checked_nor_charged",
    "a_spent_budget_still_stops_a_new_call",
    "an_asks_first_real_run_is_checked_and_charged",
)


def _failed_checks(report) -> set:
    return {finding.check for finding in report.failures}


def test_the_pause_rows_close_the_table_and_pass_for_a_conforming_tool():
    assert [check.name for check in SUITE.checks][-len(_PAUSE_ROWS) - 1 :] == [
        *_PAUSE_ROWS,
        "runs_with_partners",
    ]
    report = _report(_case(EchoTool()))
    for row in _PAUSE_ROWS:
        assert _status(report, row) is CheckStatus.PASSED, report.render()


class _KeepsBytes(EchoTool):
    async def run_state(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return b"not json"


class _SyncRunState(EchoTool):
    def run_state(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return None


class _RestoreAnswers(EchoTool):
    async def restore_run_state(self, state):  # pyright: ignore[reportIncompatibleMethodOverride]
        return "restored"


class _ForgetsOnRestore(EchoTool):
    """Keeps a count it reports, and forgets it when given its own state back."""

    def __init__(self) -> None:
        self.count = 0

    async def on_run_start(self, context) -> None:
        self.count = 1

    async def run_state(self) -> JsonValue:
        return {"count": self.count}

    async def restore_run_state(self, state) -> None:
        self.count = 0


class _KeepsItsCount(_ForgetsOnRestore):
    async def restore_run_state(self, state) -> None:
        self.count = state["count"]


def test_a_tool_that_keeps_its_state_and_takes_it_back_conforms():
    report = _report(_case(_KeepsItsCount()))
    assert _status(report, "run_state_is_json") is CheckStatus.PASSED
    assert _detail(report, "run_state_is_json") == "a JSON value"
    assert _status(report, "restore_run_state_takes_its_own_state") is (
        CheckStatus.PASSED
    )


_SAVED = {"run_state_is_json", "runs_with_partners"}


@pytest.mark.parametrize(
    ("tool", "rows"),
    [
        (_KeepsBytes(), _SAVED),
        (_SyncRunState(), _SAVED),
        (_RestoreAnswers(), {"restore_run_state_takes_its_own_state"}),
        (_ForgetsOnRestore(), {"restore_run_state_takes_its_own_state"}),
    ],
    ids=["bytes", "sync", "restore_answers", "forgets_on_restore"],
)
def test_a_run_state_breach_fails_its_rows(tool, rows):
    """A run_state breach fails the agent run too, which saves the state at each settled tool step."""
    report = _report(_case(tool))
    assert _failed_checks(report) == rows, report.render()


def test_a_run_state_that_is_not_json_leaves_the_restore_row_not_observed():
    report = _report(_case(_KeepsBytes()))
    assert _status(report, "restore_run_state_takes_its_own_state") is (
        CheckStatus.NOT_OBSERVED
    )
    assert "the run_state_is_json row fails" in _detail(
        report, "restore_run_state_takes_its_own_state"
    )


def test_a_tool_the_executor_runs_in_a_child_reads_the_question_row_not_applicable():
    report = _report(_case(EchoTool(), security_manager=_minimal_by_name()))
    row = "input_required_pauses_and_the_re_call_reads_the_answer"
    assert _status(report, row) is CheckStatus.NOT_APPLICABLE, report.render()
    assert "fairlib's child" in _detail(report, row)


def _recall_without_its_answer(monkeypatch):
    """The re-call's context holds no answer and no state."""
    built = executor_module.ToolCallContext

    def context(*fields):
        return dataclasses.replace(built(*fields), responses=(), state=None)

    monkeypatch.setattr(executor_module, "ToolCallContext", context)


class _HoldsEveryId(set):
    def __contains__(self, item) -> bool:
        return True


def _recall_charged(monkeypatch):
    """A re-call meets the budget as a new call does."""
    scope_with(monkeypatch, recalled=_HoldsEveryId)


def _budget_never_checked(monkeypatch):
    """The external budget counts every call and refuses none."""

    def counted(self, *, tool_name, record):
        if record:
            self._external_run.count += 1
        return None, None

    monkeypatch.setattr(SecurityManager, "_exhaustion_under_lock", counted)


@pytest.mark.parametrize(
    ("breach", "rows"),
    [
        (
            _recall_without_its_answer,
            {
                "input_required_pauses_and_the_re_call_reads_the_answer",
                "a_re_call_is_neither_budget_checked_nor_charged",
                "a_spent_budget_still_stops_a_new_call",
            },
        ),
        (never_delegated, {"input_required_in_a_delegation_is_a_failed_call"}),
        (
            _recall_charged,
            {
                "a_re_call_is_neither_budget_checked_nor_charged",
                "a_spent_budget_still_stops_a_new_call",
            },
        ),
        (
            _budget_never_checked,
            {
                "a_spent_budget_still_stops_a_new_call",
                "an_asks_first_real_run_is_checked_and_charged",
            },
        ),
    ],
    ids=[
        "recall_without_its_answer",
        "never_delegated",
        "recall_charged",
        "budget_never_checked",
    ],
)
def test_a_broken_executor_seam_fails_exactly_its_pause_rows(monkeypatch, breach, rows):
    assert not _failed_checks(_report(_case(EchoTool())))
    breach(monkeypatch)
    report = _report(_case(EchoTool()))
    assert _failed_checks(report) == rows, report.render()


def _media_report(media_type: str = ""):
    return _report(
        _case(
            Snapshot(),
            example_input={"input": media_type},
            expected_fragment="a chart",
            failing_input=None,
            parallel_inputs=(),
        )
    )


def test_the_media_row_reads_the_declared_blocks_a_result_carries():
    report = _media_report()
    assert _status(report, "declared_media") is CheckStatus.PASSED, report.render()
    assert "carries image/png media" in _detail(report, "declared_media")
    assert "no media" in _detail(_report(_case(EchoTool())), "declared_media")


def test_a_result_carrying_undeclared_media_fails_its_dispatch():
    report = _media_report("image/jpeg")
    assert _status(report, "returns_output_schema") is CheckStatus.FAILED
    assert "output_media" in _detail(report, "returns_output_schema")
    assert _status(report, "declared_media") is CheckStatus.NOT_OBSERVED


def test_an_executor_that_lets_undeclared_media_through_fails_the_media_row(
    monkeypatch,
):
    monkeypatch.setattr(
        executor_module, "_declared_media", lambda tool, name, output: output.media()
    )
    report = _media_report("image/jpeg")
    assert _status(report, "declared_media") is CheckStatus.FAILED, report.render()
    assert "image/jpeg" in _detail(report, "declared_media")
