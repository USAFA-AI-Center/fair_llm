# <NOT_REVIEWED>
"""A SecurityManager's checks enforce the bag it answers, a subclass's included."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import pytest

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import CapabilityDeniedError, GrantKind
from fairlib.core.security_manager import SecurityManager
from fairlib.modules.security.local_workspace import LocalWorkspace


class _Bare(SecurityManager):
    """A subclass that overrides one screen."""

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return True


class _Storing(_Bare):
    """A manager that stores a bag of its own and inherits every check."""

    def __init__(self, bag: Optional[CapabilityBag] = None) -> None:
        super().__init__(LocalWorkspace())
        self._bag = bag

    def get_capability_bag(self) -> Optional[CapabilityBag]:
        return self._bag

    def set_capability_bag(self, bag: Optional[CapabilityBag]) -> None:
        self._bag = bag


def test_default_egress_reaches_check_host_capability() -> None:
    seen: List[Tuple[str, int]] = []

    class _HostRecording(_Bare):
        def check_host_capability(self, host: str, port: int) -> None:
            seen.append((host, port))

    _HostRecording(LocalWorkspace()).validate_network_egress("api.example.com", 443)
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
