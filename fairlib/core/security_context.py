# <NOT_REVIEWED>
"""In-flight security manager for capability enforcement.

Dispatch (tool executor) and agent runs bind the active
AbstractSecurityManager here so rooted tools and model gates can enforce
capability bags without importing a concrete executor module. When unset,
checks degrade to permit (no bag / no manager), matching the historical
back-compat posture.

This seam does not defend against the confined tool code itself: a tool is
already arbitrary Python, and the allowlist is the boundary. A tool that
clears the binding affects only its own context; the executor resets after
dispatch.

It also answers which isolation level the running code is confined under:
a bounded child's worker binds the level the child achieved before its
entry point runs, and nothing else in fairlib binds it.
"""

from __future__ import annotations

import inspect
import weakref
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, Optional

if TYPE_CHECKING:
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.interfaces.llm import AbstractChatModel
    from fairlib.core.interfaces.security import AbstractSecurityManager
    from fairlib.core.sandbox import IsolationLevel

_CURRENT_SECURITY: ContextVar[Optional["AbstractSecurityManager"]] = ContextVar(
    "fairlib_current_security", default=None
)

_CURRENT_ISOLATION: ContextVar[Optional["IsolationLevel"]] = ContextVar(
    "fairlib_current_isolation", default=None
)


# Every refusal _bag_of raised, and every per-call copy a dispatch settled
# from one, by identity while it lives: a call that failed with one of them
# as its cause was refused by its security manager, wherever the read was.
_SECURITY_REFUSALS: Dict[int, "weakref.ref[BaseException]"] = {}


def _mark_security_refusal(refusal: BaseException) -> None:
    """Record refusal as a security refusal for as long as it lives."""
    key = id(refusal)
    _SECURITY_REFUSALS[key] = weakref.ref(
        refusal, lambda _: _SECURITY_REFUSALS.pop(key, None)
    )


def _is_security_refusal(value: object) -> bool:
    """Whether value is a refusal _mark_security_refusal recorded, by identity."""
    held = _SECURITY_REFUSALS.get(id(value))
    return held is not None and held() is value


def current_security_manager() -> Optional["AbstractSecurityManager"]:
    """Return the security manager bound for the active dispatch or agent run."""
    return _CURRENT_SECURITY.get()


def set_security_manager(
    manager: Optional["AbstractSecurityManager"],
) -> Token:
    """Bind manager for this context, held to the bag already bound; return a token.

    The bag of the manager already bound is the ceiling of every binding
    under it: manager must carry a bag inside it (CapabilityBag.is_subset_of,
    which compares tool grants by name or tag literally). Binding the
    manager already bound, binding with nothing bound, or binding under a
    manager that carries no bag is allowed as it is. A manager with no bag,
    or None, under a bagged manager would grant everything and is refused
    the same way. Only the bag is held: input validation, isolation levels,
    the egress allowlist, the bounded-run policy and the EXTERNAL call
    ceiling stay manager's. The token restores the previous binding through
    reset_security_manager.

    Raises:
        CapabilityAttenuationError: When manager carries no bag, or a bag
            wider than the bound manager's, naming both managers and the
            excess; parent is the bound bag, requested manager's. Nothing
            is bound.
        ConfigurationError: When reading either manager's bag is refused
            (see the typed bag reader); a security refusal like the one
            above, so a dispatch whose binding is refused ends its agent's
            run.
    """
    _hold_to_bound(manager, current_security_manager())
    return _CURRENT_SECURITY.set(manager)


def reset_security_manager(token: Token) -> None:
    """Restore the previous security-manager binding."""
    _CURRENT_SECURITY.reset(token)


@contextmanager
def security_manager_scope(
    manager: Optional["AbstractSecurityManager"],
) -> Iterator[None]:
    """Bind manager for the duration of the with-block, held to the bag already bound.

    The binding is set_security_manager's, so the bag of the manager
    already bound is the ceiling of manager's bag, and a delegation that
    runs its worker under a manager of its own never runs it wider than the
    run delegating to it.

    Raises:
        CapabilityAttenuationError: When manager carries no bag, or a bag
            wider than the bound manager's, on entry, before the block runs.
        ConfigurationError: When reading either manager's bag is refused,
            on entry.
    """
    token = set_security_manager(manager)
    try:
        yield
    finally:
        reset_security_manager(token)


def _effective_security_manager(
    own: Optional["AbstractSecurityManager"],
) -> Optional["AbstractSecurityManager"]:
    """The manager a run or a dispatch uses: its own, held under the enclosing scope's bag.

    own is the manager the agent's executor holds. With no manager of its
    own, the run uses the manager of the enclosing security_manager_scope.
    Otherwise own is held to the enclosing scope's bag by the one hold every
    binding gets (set_security_manager).
    """
    ambient = current_security_manager()
    if own is None:
        return ambient
    _hold_to_bound(own, ambient)
    return own


def _hold_to_bound(
    manager: Optional["AbstractSecurityManager"],
    bound: Optional["AbstractSecurityManager"],
) -> None:
    """Refuse manager when its bag reaches outside the bag of bound.

    With nothing bound, the same manager, or a bound manager that carries
    no bag, manager stands. Otherwise bound's bag is the ceiling: manager
    must carry a bag inside it, else CapabilityAttenuationError names both
    managers and the excess; a manager with no bag, or None, is refused the
    same way.
    """
    if bound is None or manager is bound:
        return
    ceiling = _bag_of(bound)
    if ceiling is None:
        return
    held = None if manager is None else _bag_of(manager)
    if held is not None and held.is_subset_of(ceiling):
        return
    from fairlib.core.capability_bag import attenuate
    from fairlib.core.errors import CapabilityAttenuationError
    from fairlib.core.limits import exception_text, type_name

    if held is None:
        excess = "it carries no bag, so it grants everything"
    else:
        try:
            attenuate(ceiling, held)
            excess = "it grants outside the enclosing bag"
        except CapabilityAttenuationError as exc:
            excess = exception_text(exc)
    shown = "no security manager" if manager is None else type_name(manager)
    raise CapabilityAttenuationError(
        f"The security manager being bound ({shown}) is wider than the "
        f"enclosing scope's security manager ({type_name(bound)}): {excess}. "
        "The enclosing bag is the ceiling: bind a manager whose bag lies "
        "inside it (an executor with no manager of its own runs under the "
        "enclosing one). Tool grants compare literally, so grant the same "
        "name or tag in both bags.",
        parent=ceiling,
        requested=held,
    )


# What inspect.getattr_static answers for a name a manager does not hold.
_ABSENT = object()


def _manager_method(manager: object, name: str) -> Optional[Callable[..., Any]]:
    """The method name of manager, or None when manager holds no such attribute.

    Every read of a security manager's method that fairlib makes by name
    goes through here: the bag reader's get_capability_bag, the dispatch's
    check, budget, bounds, egress and level reads, the begin_run a run
    calls on its executor's own manager, and the selftest tool's
    get_external_tool_ceiling. An attribute manager does not hold (nothing
    on it or its type defines the name, and the read raises AttributeError)
    reads as absent, so a manager outside the interface that leaves a hook
    out is read as not offering it. One it holds that is not callable (a property or an
    instance attribute holding a value) is refused, never read as absent,
    so a check is never skipped and a bag is never dropped for it; so is
    one whose read raises any other way (a property raising AttributeError
    included), chained. A MemoryError, and a BaseException that is not an
    Exception, propagates as raised. Every refusal raised here is a
    security refusal (ToolCallResult.security_refusal reads it).

    Raises:
        ConfigurationError: When manager holds name and it is not callable,
            or reading it raises, naming the manager, the method and the
            type of what it holds or the exception.
    """
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.limits import (
        exact_isinstance,
        exception_text,
        exception_type_name,
        type_name,
    )

    try:
        value = getattr(manager, name)
    except MemoryError:
        raise
    except Exception as exc:
        if (
            exact_isinstance(exc, AttributeError)
            and inspect.getattr_static(manager, name, _ABSENT) is _ABSENT
        ):
            return None
        refusal = ConfigurationError(
            f"The security manager {type_name(manager)} raised "
            f"{exception_type_name(exc)} when its {name} was read: "
            f"{exception_text(exc)}"
        )
        _mark_security_refusal(refusal)
        raise refusal from exc
    if callable(value):
        return value
    refusal = ConfigurationError(
        f"The security manager {type_name(manager)} holds a {type_name(value)} "
        f"as {name}, which is not callable; {name} is a method, so the check it "
        "makes is refused rather than skipped."
    )
    _mark_security_refusal(refusal)
    raise refusal


def _bag_of(manager: "AbstractSecurityManager") -> Optional["CapabilityBag"]:
    """The bag manager carries, or None for a manager that reports none.

    Every read of a manager's get_capability_bag in fairlib goes through
    here. A manager that holds no get_capability_bag, or whose answer is
    None, carries none; one that holds a get_capability_bag that is not
    callable is refused (_manager_method). Any other answer that is not a
    CapabilityBag is refused,
    so a malformed answer never reads as no bag and drops the ceiling, and
    an exception the read raises that is not a ConfigurationError is
    refused the same way, chained, so an adopter's failure never crosses a
    fairlib boundary raw; a ConfigurationError the read raises passes
    unchanged, and a MemoryError, or any BaseException that is not an
    Exception, propagates as raised. Every refusal raised here is a
    security refusal (ToolCallResult.security_refusal reads it), so a
    dispatch whose read fails ends its agent's run, wherever the read was.

    Raises:
        ConfigurationError: When the answer is neither None nor a
            CapabilityBag, get_capability_bag is not callable, or the read
            raises, naming the manager and the answer's type or the
            exception.
    """
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.limits import (
        exact_isinstance,
        exception_text,
        exception_type_name,
        type_name,
    )

    try:
        read = _manager_method(manager, "get_capability_bag")
        bag = None if read is None else read()
    except MemoryError:
        raise
    except Exception as exc:
        if exact_isinstance(exc, ConfigurationError):
            _mark_security_refusal(exc)
            raise
        refusal = ConfigurationError(
            f"The security manager {type_name(manager)} raised "
            f"{exception_type_name(exc)} from get_capability_bag: "
            f"{exception_text(exc)}"
        )
        _mark_security_refusal(refusal)
        raise refusal from exc
    if bag is None or exact_isinstance(bag, CapabilityBag):
        return bag
    refusal = ConfigurationError(
        f"The security manager {type_name(manager)} answered get_capability_bag "
        f"with a {type_name(bag)}; it answers a CapabilityBag, or None when it "
        "carries no bag."
    )
    _mark_security_refusal(refusal)
    raise refusal


def current_isolation() -> Optional["IsolationLevel"]:
    """Return the isolation level the running code is confined under, or None.

    Inside a bounded child this is the level the child achieved before its
    entry point ran: IsolationLevel.ISOLATED once the kernel confinement
    took, IsolationLevel.BOUNDED for a run under resource bounds alone. It
    is None in-process and in the parent, during a dispatch and after it,
    so a tool that must never run unconfined refuses unless it reads the
    level it needs. It is read-only; fairlib binds it in the child's
    worker alone, once the child's own confinement at that level took.
    """
    return _CURRENT_ISOLATION.get()


def _bind_isolation(level: "IsolationLevel") -> Token:
    """Bind the level the bounded child achieved; the child's worker alone calls this.

    It is bound once, after the confinement took and before the entry point
    runs, and never in the parent. Anything but an IsolationLevel is
    refused with ConfigurationError.
    """
    from fairlib.core.sandbox import IsolationLevel

    if type(level) is not IsolationLevel:
        from fairlib.core.errors import ConfigurationError

        raise ConfigurationError(
            f"The isolation binding takes an IsolationLevel, not a "
            f"{type(level).__name__}."
        )
    return _CURRENT_ISOLATION.set(level)


def enforce_model_capability_for_llm(llm: "AbstractChatModel") -> None:
    """Deny the call when the bound bag does not grant the LLM's model id.

    No-op when no security manager is bound. When a bag is attached but the
    model id cannot be resolved, raises CapabilityDeniedError (fail-closed).

    Raises:
        CapabilityDeniedError: When the bag does not grant the model id, or
            the id cannot be resolved.
        ConfigurationError: When the bound manager's bag answer is refused
            (see _bag_of); a security refusal, so the agent run making the
            call ends with it.
    """
    manager = current_security_manager()
    if manager is None:
        return
    bag = _bag_of(manager)
    if bag is None:
        return
    model = getattr(llm, "model_name", None)
    if not isinstance(model, str) or not model:
        try:
            model = llm.describe_config().model_name
        except Exception as exc:
            from fairlib.core.errors import CapabilityDeniedError, GrantKind
            from fairlib.core.limits import exception_text

            raise CapabilityDeniedError(
                "Model capability bag is active but the LLM model id could "
                f"not be resolved ({exception_text(exc)}); denying the call.",
                grant_kind=GrantKind.MODEL,
                resource="<unknown>",
            ) from exc
    if not isinstance(model, str) or not model:
        from fairlib.core.errors import CapabilityDeniedError, GrantKind

        raise CapabilityDeniedError(
            "Model capability bag is active but the LLM model id could not "
            "be resolved; denying the call.",
            grant_kind=GrantKind.MODEL,
            resource="<unknown>",
        )
    manager.check_model_capability(model)


__all__ = [
    "current_isolation",
    "current_security_manager",
    "enforce_model_capability_for_llm",
    "reset_security_manager",
    "security_manager_scope",
    "set_security_manager",
]
