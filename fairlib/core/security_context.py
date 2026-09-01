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
    "current_security_manager",
    "enforce_model_capability_for_llm",
    "reset_security_manager",
    "security_manager_scope",
    "set_security_manager",
]
