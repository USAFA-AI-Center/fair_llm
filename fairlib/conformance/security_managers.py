# <NOT_REVIEWED>
"""The security-manager conformance suite.

Every check is written against the AbstractSecurityManager contract in
fairlib.core.interfaces.security, never against a particular manager. A
case names the manager and gives a factory; the suite calls the factory
once per check, so each check holds a fresh manager and none sees another
check's bag. A check never raises: its verdict is a ConformanceFinding, and
the findings for one manager form a ConformanceReport, as in the tool
suite. The suite is pytest-free, opens no socket and starts no process: a
bounded run is asked only for a level the manager says it does not reach,
or inside a bounded child, which the contract refuses before anything
starts.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from fairlib.conformance.tools import (
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
)
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    EgressPolicyDeniedError,
    GrantKind,
    SandboxUnavailableError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.sandbox import IsolationLevel, isolation_satisfies
from fairlib.core.security_context import _bind_isolation


@dataclass(frozen=True)
class SecurityManagerConformanceCase:
    """A manager to check: a name for the report and a factory for a fresh manager.

    make_manager returns a new manager each time it is called, built as the
    application builds it; the suite fails the case when two calls return
    the same object. A make_manager that is not callable is refused with
    ConfigurationError when the case is built.
    """

    name: str
    make_manager: Callable[[], AbstractSecurityManager]

    def __post_init__(self) -> None:
        if not callable(self.make_manager):
            raise ConfigurationError(
                f"SecurityManagerConformanceCase.make_manager is a "
                f"{type_name(self.make_manager)}; it is a callable that returns a "
                "new manager each time it is called."
            )


# A probe for each axis: the check's name, the call, its grant kind and the
# resource the refusal names.
_PROBE_HOST = "conformance.invalid"
_PROBE_PORT = 443
_AXES: Tuple[
    Tuple[str, Callable[[AbstractSecurityManager], None], GrantKind, str], ...
] = (
    (
        "tool",
        lambda m: m.check_tool_capability("conformance_tool", "conformance.tag"),
        GrantKind.TOOL,
        "conformance_tool",
    ),
    (
        "path",
        lambda m: m.check_path_capability("/conformance/probe"),
        GrantKind.PATH,
        "/conformance/probe",
    ),
    (
        "host",
        lambda m: m.check_host_capability(_PROBE_HOST, _PROBE_PORT),
        GrantKind.HOST,
        f"{_PROBE_HOST}:{_PROBE_PORT}",
    ),
    (
        "model",
        lambda m: m.check_model_capability("conformance-model"),
        GrantKind.MODEL,
        "conformance-model",
    ),
)

# The entry point a refused bounded run names; it is fairlib's own echo, and
# it never starts, because the run asks for a level the manager lacks.
_PROBE_ENTRY_POINT = "fairlib.modules.security.sandbox_selftest:echo"


def _passed(check: str, detail: str = "") -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.PASSED, detail)


def _failed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.FAILED, detail)


def _skipped(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.SKIPPED, detail)


def _raised(exc: BaseException) -> str:
    return f"{exception_type_name(exc)}: {exception_text(exc)}"


def _bagged(
    manager: AbstractSecurityManager, bag: CapabilityBag
) -> Optional[AbstractSecurityManager]:
    """A manager holding bag (manager itself, or a derived one), or None when it holds no bag.

    A manager counts as holding the bag only when get_capability_bag returns
    it. Raises whatever the manager raises other than its ConfigurationError
    refusal to hold a bag.
    """
    try:
        manager.set_capability_bag(bag)
    except ConfigurationError:
        pass
    else:
        if _holds(manager, bag):
            return manager
    try:
        derived = manager.with_capability_bag(bag)
    except ConfigurationError:
        return None
    return derived if _holds(derived, bag) else None


def _holds(manager: AbstractSecurityManager, bag: CapabilityBag) -> bool:
    held = manager.get_capability_bag()
    return held is bag or held == bag


def _check_bag_refused_or_stored(
    manager: AbstractSecurityManager,
) -> ConformanceFinding:
    check = "bag_refused_or_stored"
    bag = CapabilityBag()
    try:
        manager.set_capability_bag(bag)
    except ConfigurationError:
        held = manager.get_capability_bag()
        if held is not None:
            return _failed(check, f"refused a bag but still holds {type_name(held)}")
        stored = False
    else:
        held = manager.get_capability_bag()
        if held is not bag and held != bag:
            return _failed(
                check,
                "accepted a bag without raising but get_capability_bag returns "
                f"{type_name(held)}, so the bag is silently ignored",
            )
        stored = True
    manager.set_capability_bag(None)
    if manager.get_capability_bag() is not None:
        return _failed(check, "set_capability_bag(None) did not clear the bag")
    return _passed(check, "stores the bag" if stored else "refuses a bag, typed")


def _check_none_permits_every_axis(
    manager: AbstractSecurityManager,
) -> ConformanceFinding:
    check = "none_permits_every_axis"
    if manager.get_capability_bag() is not None:
        return _skipped(check, "the manager is built holding a bag")
    for axis, call, _, _ in _AXES:
        try:
            call(manager)
        except Exception as exc:
            return _failed(check, f"with no bag the {axis} check raised {_raised(exc)}")
    return _passed(check, "tool, path, host and model permitted with no bag")


def _check_empty_bag_denies_every_axis(
    manager: AbstractSecurityManager,
) -> ConformanceFinding:
    check = "empty_bag_denies_every_axis"
    bagged = _bagged(manager, CapabilityBag())
    if bagged is None:
        return _skipped(check, "the manager holds no bag")
    for axis, call, kind, resource in _AXES:
        try:
            call(bagged)
        except CapabilityDeniedError as exc:
            if exc.grant_kind != kind.value or exc.resource != resource:
                return _failed(
                    check,
                    f"the {axis} refusal names grant_kind {exc.grant_kind!r} and "
                    f"resource {exc.resource!r}, not {kind.value!r} and {resource!r}",
                )
            continue
        except Exception as exc:
            return _failed(
                check,
                f"the {axis} check under an empty bag raised {_raised(exc)}, not "
                "CapabilityDeniedError",
            )
        return _failed(check, f"an empty bag permitted the {axis} check")
    return _passed(check, "tool, path, host and model denied, typed")


def _check_egress_reaches_host_check(
    manager: AbstractSecurityManager,
) -> ConformanceFinding:
    check = "egress_reaches_host_check"
    seen: List[Tuple[str, int]] = []
    original = manager.check_host_capability

    def recording(host: str, port: int) -> None:
        seen.append((host, port))
        original(host, port)

    try:
        manager.check_host_capability = recording  # type: ignore[method-assign]
    except (AttributeError, TypeError):
        return _skipped(check, "the manager's check_host_capability cannot be observed")
    try:
        manager.validate_network_egress(_PROBE_HOST, _PROBE_PORT)
    except EgressPolicyDeniedError:
        if not seen:
            return _skipped(
                check,
                f"the manager's allowlist refused the probe address "
                f"{_PROBE_HOST}:{_PROBE_PORT} before its host check, so whether "
                "validate_network_egress asks check_host_capability is not "
                "checked; allow that address in the case's manager to check it",
            )
    except Exception as exc:
        return _failed(check, f"validate_network_egress raised {_raised(exc)}")
    if seen != [(_PROBE_HOST, _PROBE_PORT)]:
        return _failed(
            check, "validate_network_egress did not ask check_host_capability"
        )
    return _passed(check, "validate_network_egress asks check_host_capability")


def _check_with_capability_bag_derives(
    manager: AbstractSecurityManager,
) -> ConformanceFinding:
    check = "with_capability_bag_derives"
    before = manager.get_capability_bag()
    bag = CapabilityBag.from_grants(tools=["conformance_tool"])
    try:
        derived = manager.with_capability_bag(bag)
    except ConfigurationError:
        return _passed(check, "refuses to derive a bagged manager, typed")
    except Exception as exc:
        return _failed(check, f"with_capability_bag raised {_raised(exc)}")
    if derived is manager:
        return _failed(check, "with_capability_bag returned the manager itself")
    if not exact_isinstance(derived, AbstractSecurityManager):
        return _failed(check, f"with_capability_bag returned a {type_name(derived)}")
    held = derived.get_capability_bag()
    if held is not bag and held != bag:
        return _failed(check, "the derived manager does not hold the bag it was given")
    after = manager.get_capability_bag()
    if after is not before and after != before:
        return _failed(check, "deriving a manager changed the parent's bag")
    return _passed(check, "a new manager holds the bag; the parent is unchanged")


def _check_validate_input_returns_bool(
    manager: AbstractSecurityManager,
) -> ConformanceFinding:
    check = "validate_input_returns_bool"
    try:
        verdict = manager.validate_input("What is two plus two?")
    except Exception as exc:
        return _failed(check, f"validate_input raised {_raised(exc)}")
    if type(verdict) is not bool:
        return _failed(
            check, f"validate_input returned a {type_name(verdict)}, not a bool"
        )
    return _passed(check, f"validate_input returned {verdict}")


def _check_levels_and_bounded_runs_consistent(
    manager: AbstractSecurityManager,
) -> ConformanceFinding:
    check = "levels_and_bounded_runs_consistent"
    try:
        levels = manager.available_levels()
    except Exception as exc:
        return _failed(check, f"available_levels raised {_raised(exc)}")
    if type(levels) is not frozenset or not all(
        type(level) is IsolationLevel for level in levels
    ):
        return _failed(
            check,
            f"available_levels returned a {type_name(levels)}, not a frozenset of "
            "IsolationLevel",
        )
    missing = [
        level
        for level in IsolationLevel
        if not any(isolation_satisfies(have, level) for have in levels)
    ]
    for level in missing:
        try:
            manager.run_bounded(_PROBE_ENTRY_POINT, {"value": 0}, required=level)
        except SandboxUnavailableError:
            continue
        except Exception as exc:
            return _failed(
                check,
                f"a run at {level.value}, a level the manager does not reach, "
                f"raised {_raised(exc)}, not SandboxUnavailableError",
            )
        return _failed(
            check,
            f"a run at {level.value}, a level the manager does not reach, was not "
            "refused",
        )
    if not missing:
        return _passed(check, "every level is reachable; no run was asked for")
    return _passed(
        check,
        "a run at each unreached level is refused: "
        + ", ".join(level.value for level in missing),
    )


def _check_bind_event_bus_accepts(
    manager: AbstractSecurityManager,
) -> ConformanceFinding:
    check = "bind_event_bus_accepts"
    try:
        manager.bind_event_bus(AgentEventBus())
        manager.bind_event_bus(None)
    except Exception as exc:
        return _failed(check, f"bind_event_bus raised {_raised(exc)}")
    return _passed(check, "a bus is bound and detached without raising")


def _check_nested_bounded_run_refused(
    manager: AbstractSecurityManager,
) -> ConformanceFinding:
    """Every bounded-run entry refuses a run requested inside a bounded child.

    Run in-process on every platform: the check binds the bounded level in
    a copy of its context, as fairlib's child worker does, and asks each of
    the four entries for a run of fairlib's own echo there. A refusal from
    a manager that runs nothing bounded passes too: it never nests.
    """
    check = "nested_bounded_run_refused"
    entries: Tuple[Tuple[str, Callable[[], object]], ...] = (
        ("run_bounded", lambda: manager.run_bounded(_PROBE_ENTRY_POINT, {"value": 0})),
        (
            "arun_bounded",
            lambda: asyncio.run(manager.arun_bounded(_PROBE_ENTRY_POINT, {"value": 0})),
        ),
        ("sandbox_code_execution", lambda: manager.sandbox_code_execution("pass")),
        (
            "asandbox_code_execution",
            lambda: asyncio.run(manager.asandbox_code_execution("pass")),
        ),
    )
    for name, call in entries:
        verdict = _in_a_bounded_child(call)
        if verdict is not None:
            return _failed(check, f"{name} inside a bounded child {verdict}")
    return _passed(check, "each bounded-run entry refuses a run inside a bounded child")


def _in_a_bounded_child(call: Callable[[], object]) -> Optional[str]:
    """Run call where the bounded level is bound; None when it refused the run.

    Otherwise the text says what it did instead. It runs on a thread of its
    own, in a copy of this context, so the binding never leaks and an event
    loop running here does not stop the asynchronous entries from running
    one of their own.
    """
    verdict: List[Optional[str]] = ["started a bounded run"]

    def in_child() -> None:
        _bind_isolation(IsolationLevel.BOUNDED)
        try:
            call()
        except SandboxUnavailableError:
            verdict[0] = None
        except Exception as exc:  # noqa: BLE001 - the verdict is the check's
            verdict[0] = f"raised {_raised(exc)}, not SandboxUnavailableError"

    context = contextvars.copy_context()
    thread = threading.Thread(target=context.run, args=(in_child,), daemon=True)
    thread.start()
    thread.join()
    return verdict[0]


_CHECKS: Tuple[
    Tuple[str, Callable[[AbstractSecurityManager], ConformanceFinding]], ...
] = (
    ("bag_refused_or_stored", _check_bag_refused_or_stored),
    ("none_permits_every_axis", _check_none_permits_every_axis),
    ("empty_bag_denies_every_axis", _check_empty_bag_denies_every_axis),
    ("egress_reaches_host_check", _check_egress_reaches_host_check),
    ("with_capability_bag_derives", _check_with_capability_bag_derives),
    ("validate_input_returns_bool", _check_validate_input_returns_bool),
    ("levels_and_bounded_runs_consistent", _check_levels_and_bounded_runs_consistent),
    ("bind_event_bus_accepts", _check_bind_event_bus_accepts),
    ("nested_bounded_run_refused", _check_nested_bounded_run_refused),
)

SECURITY_MANAGER_CHECKS: Tuple[str, ...] = tuple(name for name, _ in _CHECKS)


def _run(
    case: SecurityManagerConformanceCase,
    name: str,
    check: Callable[[AbstractSecurityManager], ConformanceFinding],
) -> ConformanceFinding:
    try:
        manager = case.make_manager()
    except Exception as exc:
        return _failed(name, f"make_manager raised {_raised(exc)}")
    if not exact_isinstance(manager, AbstractSecurityManager):
        return _failed(name, f"make_manager returned a {type_name(manager)}")
    try:
        return check(manager)
    except Exception as exc:
        return _failed(name, f"the check raised {_raised(exc)}")


def check_security_manager_conformance(
    case: SecurityManagerConformanceCase,
) -> ConformanceReport:
    """Run every check, each on a fresh manager from the case, and return the report.

    The factory is called twice first: when both calls return the same
    object, every check fails, since a check would see another's bag.
    Nothing the manager raises escapes, except KeyboardInterrupt and
    SystemExit.
    """
    try:
        first = case.make_manager()
        second = case.make_manager()
    except Exception as exc:
        detail = f"make_manager raised {_raised(exc)}"
        return ConformanceReport(
            case.name,
            tuple(_failed(name, detail) for name in SECURITY_MANAGER_CHECKS),
        )
    if first is second:
        detail = (
            "make_manager returned the same object twice; each check needs a "
            "fresh manager"
        )
        return ConformanceReport(
            case.name,
            tuple(_failed(name, detail) for name in SECURITY_MANAGER_CHECKS),
        )
    return ConformanceReport(
        case.name, tuple(_run(case, name, check) for name, check in _CHECKS)
    )


__all__ = [
    "SECURITY_MANAGER_CHECKS",
    "SecurityManagerConformanceCase",
    "check_security_manager_conformance",
]
