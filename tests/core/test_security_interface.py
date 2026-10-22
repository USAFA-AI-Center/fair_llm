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
