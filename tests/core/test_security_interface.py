# <NOT_REVIEWED>
"""The AbstractSecurityManager defaults enforce the bag a manager stores."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import pytest

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import CapabilityDeniedError, ConfigurationError, GrantKind
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.security import AbstractSecurityManager


class _Bare(AbstractSecurityManager):
    """A manager that implements only the one abstract method."""

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return True


class _Storing(_Bare):
    """A manager that stores a bag and inherits every check_* default."""

    def __init__(self, bag: Optional[CapabilityBag] = None) -> None:
        self._bag = bag

    def get_capability_bag(self) -> Optional[CapabilityBag]:
        return self._bag

    def set_capability_bag(self, bag: Optional[CapabilityBag]) -> None:
        self._bag = bag


def test_a_bare_manager_refuses_a_bag() -> None:
    manager = _Bare()
    with pytest.raises(ConfigurationError) as caught:
        manager.set_capability_bag(CapabilityBag())
    message = str(caught.value)
    for method in ("get_capability_bag", "set_capability_bag", "with_capability_bag"):
        assert method in message
    assert manager.get_capability_bag() is None


def test_a_bare_manager_accepts_clearing_the_bag() -> None:
    manager = _Bare()
    manager.set_capability_bag(None)
    assert manager.get_capability_bag() is None


def test_default_egress_reaches_check_host_capability() -> None:
    seen: List[Tuple[str, int]] = []

    class _HostRecording(_Bare):
        def check_host_capability(self, host: str, port: int) -> None:
            seen.append((host, port))

    _HostRecording().validate_network_egress("api.example.com", 443)
    assert seen == [("api.example.com", 443)]


@pytest.mark.parametrize(
    ("kind", "call", "resource"),
    [
        (GrantKind.TOOL, lambda m: m.check_tool_capability("echo", "echo.cap"), "echo"),
        (GrantKind.PATH, lambda m: m.check_path_capability("/srv/x"), "/srv/x"),
        (
            GrantKind.HOST,
            lambda m: m.check_host_capability("api.example.com", 443),
            "api.example.com:443",
        ),
        (GrantKind.MODEL, lambda m: m.check_model_capability("m1"), "m1"),
    ],
    ids=["tool", "path", "host", "model"],
)
def test_the_inherited_checks_enforce_the_stored_bag(kind, call, resource) -> None:
    call(_Storing(None))
    with pytest.raises(CapabilityDeniedError) as caught:
        call(_Storing(CapabilityBag()))
    assert caught.value.grant_kind == kind.value
    assert caught.value.resource == resource
    granted = CapabilityBag.from_grants(
        tools=["echo"], path_prefixes=["/srv"], hosts=["api.example.com"], models=["m1"]
    )
    call(_Storing(granted))


def test_bind_event_bus_default_is_a_no_op() -> None:
    """A manager that emits nothing accepts a bus and a cleared bus and keeps no state."""
    manager = _Bare()
    assert manager.bind_event_bus(AgentEventBus()) is None
    assert manager.bind_event_bus(None) is None
    assert vars(manager) == {}


def _reported(level: object, value: object = 7) -> object:
    """A BoundedResult that reports level, the value a lying override answers with."""
    from fairlib.core.sandbox import BoundedResult

    return BoundedResult(
        value=value,  # type: ignore[arg-type]
        raised=None,
        stdout="",
        stderr="",
        truncated=frozenset(),
        isolation=level,  # type: ignore[arg-type]
        exit_status=0,
        duration_seconds=0.1,
    )


class _Bounded(_Bare):
    def available_levels(self) -> frozenset:
        from fairlib.core.sandbox import IsolationLevel

        return frozenset({IsolationLevel.BOUNDED})


def test_require_reached_level_returns_a_result_at_the_level() -> None:
    from fairlib.core.interfaces.security import require_reached_level
    from fairlib.core.sandbox import IsolationLevel

    result = _reported(IsolationLevel.ISOLATED)
    assert require_reached_level(_Bare(), result, IsolationLevel.ISOLATED) is result
    bounded = _reported(IsolationLevel.BOUNDED)
    assert require_reached_level(_Bare(), bounded, IsolationLevel.BOUNDED) is bounded


def test_require_reached_level_refuses_a_weaker_level() -> None:
    from fairlib.core.errors import SandboxUnavailableError
    from fairlib.core.interfaces.security import require_reached_level
    from fairlib.core.sandbox import IsolationLevel

    with pytest.raises(SandboxUnavailableError) as caught:
        require_reached_level(
            _Bounded(), _reported(IsolationLevel.BOUNDED), IsolationLevel.ISOLATED
        )
    assert caught.value.required is IsolationLevel.ISOLATED
    assert caught.value.available == frozenset({IsolationLevel.BOUNDED})
    assert "answered one at bounded" in str(caught.value)


@pytest.mark.parametrize("answer", [None, 7, {"isolation": "isolated"}])
def test_require_reached_level_refuses_what_is_not_a_bounded_result(answer) -> None:
    from fairlib.core.errors import SandboxUnavailableError
    from fairlib.core.interfaces.security import require_reached_level
    from fairlib.core.sandbox import IsolationLevel

    with pytest.raises(SandboxUnavailableError):
        require_reached_level(_Bare(), answer, IsolationLevel.ISOLATED)


def test_require_reached_level_refuses_a_reported_level_that_is_not_a_level() -> None:
    from fairlib.core.errors import SandboxUnavailableError
    from fairlib.core.interfaces.security import require_reached_level
    from fairlib.core.sandbox import IsolationLevel

    with pytest.raises(SandboxUnavailableError) as caught:
        require_reached_level(_Bare(), _reported("isolated"), IsolationLevel.ISOLATED)
    assert "answered one at str" in str(caught.value)


@pytest.mark.parametrize("required", ["isolated", None, 1])
def test_require_reached_level_refuses_a_required_level_that_is_not_a_level(
    required,
) -> None:
    from fairlib.core.interfaces.security import require_reached_level
    from fairlib.core.sandbox import IsolationLevel

    for result in (_reported(IsolationLevel.ISOLATED), _reported("isolated"), None):
        with pytest.raises(ConfigurationError, match="IsolationLevel"):
            require_reached_level(_Bare(), result, required)


def test_require_reached_level_is_exported() -> None:
    import fairlib
    from fairlib.core.interfaces import security

    assert "require_reached_level" in fairlib.__all__
    assert fairlib.require_reached_level is security.require_reached_level
