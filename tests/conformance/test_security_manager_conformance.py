# <NOT_REVIEWED>
"""The security-manager conformance suite, proven against managers that break one rule each."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Mapping, Optional, Sequence

import pytest

from fairlib.conformance import (
    CheckStatus,
    SecurityManagerCase,
    check_conformance,
)
from fairlib.conformance.security_managers import SUITE
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    EgressPolicyDeniedError,
    GrantKind,
    SandboxUnavailableError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.sandbox import (
    BoundedResult,
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    JsonValue,
)
from fairlib.core.security_context import current_isolation
from fairlib.core.security_manager import SecurityManager
from fairlib.modules.security.local_workspace import LocalWorkspace


class _ReachesNoLevel(AbstractWorkspace):
    """A backend with nothing to run on, so a run at any level has a refusal to prove."""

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


class _Bare(SecurityManager):
    def __init__(self) -> None:
        super().__init__(_ReachesNoLevel())

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return True


class _RefusesABag(_Bare):
    """Stores no bag: clearing is accepted and a bag is refused, typed."""

    def set_capability_bag(self, bag: Optional[CapabilityBag]) -> None:
        if bag is not None:
            raise ConfigurationError("this manager stores no capability bag")

    def with_capability_bag(self, bag: Optional[CapabilityBag]) -> "_RefusesABag":
        raise ConfigurationError("this manager stores no capability bag")


class _Storing(_Bare):
    def __init__(self) -> None:
        super().__init__()
        self._bag: Optional[CapabilityBag] = None

    def get_capability_bag(self) -> Optional[CapabilityBag]:
        return self._bag

    def set_capability_bag(self, bag: Optional[CapabilityBag]) -> None:
        self._bag = bag

    def with_capability_bag(self, bag: Optional[CapabilityBag]) -> "_Storing":
        derived = type(self)()
        derived.set_capability_bag(bag)
        return derived


class _SilentlyIgnoresTheBag(_Bare):
    def set_capability_bag(self, bag: Optional[CapabilityBag]) -> None:
        return

    def with_capability_bag(self, bag: Optional[CapabilityBag]) -> SecurityManager:
        derived = _Storing()
        derived.set_capability_bag(bag)
        return derived


class _DeniesWithNoBag(_Bare):
    def check_tool_capability(
        self, tool_name: str, required_capability: Optional[str] = None
    ) -> None:
        raise CapabilityDeniedError("no", grant_kind=GrantKind.TOOL, resource=tool_name)


class _PermitsPathsUnderABag(_Storing):
    def check_path_capability(self, path: str) -> None:
        return


class _EgressSkipsTheHostCheck(_Bare):
    def validate_network_egress(self, host: str, port: int) -> None:
        return


class _DerivesByMutatingItself(_Storing):
    def with_capability_bag(self, bag: Optional[CapabilityBag]) -> "_Storing":
        self.set_capability_bag(bag)
        return self


class _ValidatesToText(_Bare):
    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return "yes"  # type: ignore[return-value]


class _RunsInProcess(_Bare):
    async def arun_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
    ) -> BoundedResult:
        # It refuses a nested run, so the levels rule is the one it breaks.
        if current_isolation() is not None:
            raise SandboxUnavailableError("nested", required=required, available=())
        return _completed(required)


def _completed(required: IsolationLevel) -> BoundedResult:
    return BoundedResult(
        value=None,
        raised=None,
        stdout="",
        stderr="",
        truncated=frozenset(),
        isolation=required,
        exit_status=0,
        duration_seconds=0.0,
    )


class _StartsANestedRun(_Bare):
    """Reaches every level, and runs a bounded run requested inside a bounded child."""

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
    ) -> BoundedResult:
        return _completed(required)


class _RefusesTheBus(_Bare):
    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        raise ValueError("no bus")


def _findings(manager_class) -> dict:
    report = asyncio.run(
        check_conformance(SecurityManagerCase(make=manager_class, name="probe"))
    )
    return {finding.check: finding for finding in report.findings}


def test_security_manager_passes_every_check() -> None:
    findings = _findings(lambda: SecurityManager(LocalWorkspace()))
    assert set(findings) == {check.name for check in SUITE.checks}
    failed = {
        k: f.detail for k, f in findings.items() if f.status is CheckStatus.FAILED
    }
    assert not failed
    assert findings["empty_bag_denies_every_axis"].status is CheckStatus.PASSED


def test_a_bare_subclass_passes_every_check() -> None:
    findings = _findings(_Bare)
    failed = {
        k: f.detail for k, f in findings.items() if f.status is CheckStatus.FAILED
    }
    assert not failed
    assert findings["bag_refused_or_stored"].status is CheckStatus.PASSED


@pytest.mark.parametrize(
    ("manager_class", "check"),
    [
        (_SilentlyIgnoresTheBag, "bag_refused_or_stored"),
        (_DeniesWithNoBag, "none_permits_every_axis"),
        (_PermitsPathsUnderABag, "empty_bag_denies_every_axis"),
        (_EgressSkipsTheHostCheck, "egress_reaches_host_check"),
        (_DerivesByMutatingItself, "with_capability_bag_derives"),
        (_ValidatesToText, "validate_input_returns_bool"),
        (_RunsInProcess, "levels_and_bounded_runs_consistent"),
        (_RefusesTheBus, "bind_event_bus_accepts"),
        (_StartsANestedRun, "nested_bounded_run_refused"),
    ],
    ids=lambda value: value if isinstance(value, str) else value.__name__,
)
def test_a_manager_that_breaks_a_rule_fails_that_check(manager_class, check) -> None:
    findings = _findings(manager_class)
    assert findings[check].status is CheckStatus.FAILED, findings[check].detail
    others = {
        k for k, f in findings.items() if f.status is CheckStatus.FAILED and k != check
    }
    assert not others


class _ReachesEveryLevel(_Bare):
    def available_levels(self) -> frozenset:
        return frozenset(IsolationLevel)


def test_a_manager_reaching_every_level_has_no_refusal_to_prove() -> None:
    finding = _findings(_ReachesEveryLevel)["levels_and_bounded_runs_consistent"]
    assert finding.status is CheckStatus.NOT_APPLICABLE
    assert "every level" in finding.detail


def test_a_factory_returning_one_object_twice_fails_the_case() -> None:
    shared = _Bare()
    findings = _findings(lambda: shared)
    assert {f.status for f in findings.values()} == {CheckStatus.FAILED}
    assert all("fresh subject" in f.detail for f in findings.values())


class _AllowlistFirst(_Bare):
    """An allowlist checked before the host check, admitting only its hosts."""

    allowed: frozenset = frozenset({("example.org", 443)})

    def validate_network_egress(self, host: str, port: int) -> None:
        if (host, port) not in self.allowed:
            raise EgressPolicyDeniedError("not allowlisted", host=host, port=port)
        super().validate_network_egress(host, port)


class _AllowlistAdmitsTheProbe(_AllowlistFirst):
    allowed = frozenset({("conformance.invalid", 443)})


class _AllowlistAdmitsTheProbeSkipsTheHostCheck(_AllowlistAdmitsTheProbe):
    def validate_network_egress(self, host: str, port: int) -> None:
        if (host, port) not in self.allowed:
            raise EgressPolicyDeniedError("not allowlisted", host=host, port=port)


def test_an_allowlist_refusing_the_probe_leaves_the_egress_check_not_observed() -> None:
    finding = _findings(_AllowlistFirst)["egress_reaches_host_check"]
    assert finding.status is CheckStatus.NOT_OBSERVED
    assert "conformance.invalid:443" in finding.detail
    assert "allow" in finding.detail and "not checked" in finding.detail


def test_an_allowlist_that_admits_the_probe_is_checked() -> None:
    findings = _findings(_AllowlistAdmitsTheProbe)
    assert findings["egress_reaches_host_check"].status is CheckStatus.PASSED
    skipping = _findings(_AllowlistAdmitsTheProbeSkipsTheHostCheck)
    assert skipping["egress_reaches_host_check"].status is CheckStatus.FAILED


@pytest.mark.parametrize("factory", [None, _Bare, "SecurityManager"])
def test_a_case_refuses_a_factory_that_is_not_callable(factory: Any) -> None:
    """A manager or a name in place of its factory is refused when the case is built."""
    made = factory() if callable(factory) else factory
    with pytest.raises(ConfigurationError, match="make"):
        SecurityManagerCase(make=made)


class _BuiltHoldingABag(_Storing):
    def __init__(self) -> None:
        super().__init__()
        self._bag = CapabilityBag()


def test_a_manager_built_holding_a_bag_leaves_the_no_bag_rule_not_observed() -> None:
    finding = _findings(_BuiltHoldingABag)["none_permits_every_axis"]
    assert finding.status is CheckStatus.NOT_OBSERVED


class _SealedHostCheck(_Bare):
    """Its host check cannot be replaced, so the suite cannot record the call."""

    def __setattr__(self, name: str, value: object) -> None:
        if name == "check_host_capability":
            raise AttributeError(name)
        super().__setattr__(name, value)


def test_a_host_check_that_cannot_be_recorded_is_not_observed() -> None:
    finding = _findings(_SealedHostCheck)["egress_reaches_host_check"]
    assert finding.status is CheckStatus.NOT_OBSERVED


def test_a_manager_that_refuses_a_bag_does_not_reach_the_empty_bag_rule() -> None:
    """The refusal is the manager's own answer, so the rule does not apply; it is no gap."""
    findings = _findings(_RefusesABag)
    finding = findings["empty_bag_denies_every_axis"]
    assert finding.status is CheckStatus.NOT_APPLICABLE
    assert "holds no bag" in finding.detail


def test_a_subclass_that_refuses_a_bag_conforms_with_its_gaps_not_applicable() -> None:
    """A manager that refuses a bag has nothing unobserved, so the report is proven."""
    report = asyncio.run(check_conformance(SecurityManagerCase(make=_RefusesABag)))
    assert report.ok, report.render()
    assert report.subject == "_RefusesABag"
    assert report.interface == "SecurityManager"


class _ValidateBlocks(_Bare):
    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        time.sleep(30)
        return True


def test_a_manager_that_blocks_is_a_finding_within_the_bound() -> None:
    started = time.perf_counter()
    report = asyncio.run(
        check_conformance(
            SecurityManagerCase(make=_ValidateBlocks, timeout_seconds=0.2)
        )
    )
    assert time.perf_counter() - started < 10
    (finding,) = [f for f in report.failures]
    assert finding.check == "validate_input_returns_bool"
    assert "timeout_seconds" in finding.detail


def test_an_awaitable_factory_is_awaited() -> None:
    async def make() -> _Bare:
        return _Bare()

    report = asyncio.run(check_conformance(SecurityManagerCase(make=make)))
    assert report.ok, report.render()


def test_a_factory_that_returns_no_manager_fails_every_check() -> None:
    report = asyncio.run(check_conformance(SecurityManagerCase(make=object)))
    assert {f.status for f in report.findings} == {CheckStatus.FAILED}
    assert "SecurityManager" in report.findings[0].detail
