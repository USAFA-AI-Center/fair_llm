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

from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Iterator, Optional

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel
    from fairlib.core.interfaces.security import AbstractSecurityManager
    from fairlib.core.sandbox import IsolationLevel

_CURRENT_SECURITY: ContextVar[Optional["AbstractSecurityManager"]] = ContextVar(
    "fairlib_current_security", default=None
)

_CURRENT_ISOLATION: ContextVar[Optional["IsolationLevel"]] = ContextVar(
    "fairlib_current_isolation", default=None
)


def current_security_manager() -> Optional["AbstractSecurityManager"]:
    """Return the security manager bound for the active dispatch or agent run."""
    return _CURRENT_SECURITY.get()


def set_security_manager(
    manager: Optional["AbstractSecurityManager"],
) -> Token:
    """Bind manager for this context; return a token for reset_security_manager."""
    return _CURRENT_SECURITY.set(manager)


def reset_security_manager(token: Token) -> None:
    """Restore the previous security-manager binding."""
    _CURRENT_SECURITY.reset(token)


@contextmanager
def security_manager_scope(
    manager: Optional["AbstractSecurityManager"],
) -> Iterator[None]:
    """Bind manager for the duration of the with-block."""
    token = set_security_manager(manager)
    try:
        yield
    finally:
        reset_security_manager(token)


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
    """
    manager = current_security_manager()
    if manager is None:
        return
    bag = manager.get_capability_bag()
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
