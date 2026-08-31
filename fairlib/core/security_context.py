"""In-flight security manager for capability enforcement.

Dispatch (tool executor) and agent runs bind the active
AbstractSecurityManager here so rooted tools and model gates can enforce
capability bags without importing a concrete executor module. When unset,
checks degrade to permit (no bag / no manager), matching the historical
back-compat posture.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Iterator, Optional

if TYPE_CHECKING:
    from fairlib.core.interfaces.llm import AbstractChatModel
    from fairlib.core.interfaces.security import AbstractSecurityManager

_CURRENT_SECURITY: ContextVar[Optional["AbstractSecurityManager"]] = ContextVar(
    "fairlib_current_security", default=None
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


# Aliases kept for call sites that used the longer names briefly.
set_current_security_manager = set_security_manager
reset_current_security_manager = reset_security_manager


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


def enforce_model_capability_for_llm(llm: "AbstractChatModel") -> None:
    """Deny the call when the bound bag does not grant the LLM's model id.

    No-op when no security manager is bound. When a bag is attached but the
    model id cannot be resolved, raises CapabilityDeniedError (fail-closed).
    """
    manager = current_security_manager()
    if manager is None:
        return
    bag = (
        manager.get_capability_bag() if hasattr(manager, "get_capability_bag") else None
    )
    if bag is None:
        return
    model = getattr(llm, "model_name", None)
    if not isinstance(model, str) or not model:
        describe = getattr(llm, "describe_config", None)
        if callable(describe):
            try:
                model = describe().model_name
            except Exception:
                model = None
    if not isinstance(model, str) or not model:
        from fairlib.core.errors import CapabilityDeniedError

        raise CapabilityDeniedError(
            "Model capability bag is active but the LLM model id could not "
            "be resolved; denying the call.",
            grant_kind="model",
            resource="<unknown>",
        )
    check = getattr(manager, "check_model_capability", None)
    if callable(check):
        check(model)


__all__ = [
    "current_security_manager",
    "enforce_model_capability_for_llm",
    "reset_current_security_manager",
    "reset_security_manager",
    "security_manager_scope",
    "set_current_security_manager",
    "set_security_manager",
]
