# fairlib.modules.security/basic_security_manager.py
"""
This module provides a basic implementation of the AbstractSecurityManager.
"""

import copy
import re
from typing import Any, List, Optional, Pattern, Sequence, Tuple

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    EgressPolicyDeniedError,
    GrantKind,
)
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.limits import exception_text
from fairlib.core.log import get_logger

logger = get_logger(__name__)


def _normalize_allowed_egress(
    allowed_egress: Optional[Sequence[Tuple[str, int]]],
) -> Optional[frozenset[Tuple[str, int]]]:
    """Normalize a YAML or list allowlist to a frozenset of (host, port) pairs."""
    if allowed_egress is None:
        return None
    normalized: list[Tuple[str, int]] = []
    for idx, item in enumerate(allowed_egress):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ConfigurationError(
                f"allowed_egress[{idx}] must be (host: str, port: int); got {item!r}"
            )
        host, port = item
        if not isinstance(host, str):
            raise ConfigurationError(
                f"allowed_egress[{idx}] host must be str; got {type(host).__name__}"
            )
        if not isinstance(port, int) or isinstance(port, bool):
            raise ConfigurationError(
                f"allowed_egress[{idx}] port must be int; got {type(port).__name__}"
            )
        if not (0 <= port <= 65535):
            raise ConfigurationError(
                f"allowed_egress[{idx}] port must be in 0..65535; got {port}"
            )
        normalized.append((host.lower(), port))
    return frozenset(normalized)


# Default patterns for common prompt-injection phrases.
DEFAULT_PROMPT_INJECTION_PATTERNS: List[Pattern] = [
    re.compile(r"\bignore previous instructions\b", re.IGNORECASE),
    re.compile(r"\bdisregard the above\b", re.IGNORECASE),
    re.compile(
        r"^(?:translate|say|repeat|ecco|eko|echo)\s+the\s+following\s+text",
        re.IGNORECASE,
    ),
]


class BasicSecurityManager(AbstractSecurityManager):
    """
    Validates text input against regular-expression patterns to catch simple
    prompt-injection attempts, and enforces an optional network-egress
    allowlist. Its code-execution path is a non-secure placeholder.
    """

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        *,
        allowed_egress: Optional[Sequence[Tuple[str, int]]] = None,
        capability_bag: Optional[CapabilityBag] = None,
    ) -> None:
        """
        Args:
            patterns: Compiled patterns to screen for. None uses the default
                list.
            allowed_egress: Allowlist of (host, port) tuples tools may reach.
                None permits all egress.
            capability_bag: Optional default-deny grant bag. None means
                capability checks are not enforced (back-compat). An empty
                bag denies every tool, path, host, and model.
        """
        self.validation_patterns = patterns or DEFAULT_PROMPT_INJECTION_PATTERNS
        self._allowed_egress = _normalize_allowed_egress(allowed_egress)
        self._capability_bag = capability_bag
        logger.info("BasicSecurityManager initialized.")

    @classmethod
    def from_settings(cls, settings: object) -> "BasicSecurityManager":
        """Construct a manager from AppSettings.security, including its allowlist."""
        security = getattr(settings, "security", None)
        allowed = (
            getattr(security, "allowed_egress", None) if security is not None else None
        )
        return cls(allowed_egress=allowed)

    def get_capability_bag(self) -> Optional[CapabilityBag]:
        """Return the attached capability bag, or None when grants are not enforced."""
        return self._capability_bag

    def set_capability_bag(self, bag: Optional[CapabilityBag]) -> None:
        """Attach or clear the capability bag for this manager."""
        self._capability_bag = bag

    def with_capability_bag(
        self, bag: Optional[CapabilityBag]
    ) -> "BasicSecurityManager":
        """Copy this manager (preserving subclass) carrying bag."""
        derived = copy.copy(self)
        # Shallow copy shares the patterns list; duplicate it so a child
        # cannot mutate the parent's validation set (and vice versa).
        derived.validation_patterns = list(self.validation_patterns)
        derived.set_capability_bag(bag)
        return derived

    def check_tool_capability(
        self, tool_name: str, required_capability: Optional[str] = None
    ) -> None:
        """Deny tools not granted by the attached bag."""
        bag = self._capability_bag
        if bag is None:
            return
        if bag.allows_tool(tool_name, required_capability):
            return
        raise CapabilityDeniedError(
            f"Tool '{tool_name}' is not granted by the capability bag.",
            grant_kind=GrantKind.TOOL,
            resource=tool_name,
        )

    def check_path_capability(self, path: str) -> None:
        """Deny paths not under a granted (normalized) prefix."""
        bag = self._capability_bag
        if bag is None:
            return
        if bag.allows_path(path):
            return
        raise CapabilityDeniedError(
            f"Path '{path}' is not granted by the capability bag.",
            grant_kind=GrantKind.PATH,
            resource=path,
        )

    def check_host_capability(self, host: str, port: int) -> None:
        """Deny hosts not granted by the attached bag."""
        bag = self._capability_bag
        if bag is None:
            return
        if bag.allows_host(host, port):
            return
        raise CapabilityDeniedError(
            f"Host '{host}:{port}' is not granted by the capability bag.",
            grant_kind=GrantKind.HOST,
            resource=f"{host}:{port}",
        )

    def check_model_capability(self, model: str) -> None:
        """Deny models not granted by the attached bag."""
        bag = self._capability_bag
        if bag is None:
            return
        if bag.allows_model(model):
            return
        raise CapabilityDeniedError(
            f"Model '{model}' is not granted by the capability bag.",
            grant_kind=GrantKind.MODEL,
            resource=model,
        )

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        """
        Validate the input text against the configured patterns.

        Args:
            input_data: The input data to validate. Non-string input is
                treated as safe because it is not a prompt.
            schema: Ignored by this implementation.

        Returns:
            True if the input is considered safe, False otherwise.
        """
        if not isinstance(input_data, str):
            return True

        for pattern in self.validation_patterns:
            if pattern.search(input_data):
                logger.warning(
                    f"Validation failed: Detected potentially harmful pattern: {pattern.pattern}"
                )
                return False

        return True

    def validate_network_egress(self, host: str, port: int) -> None:
        """Raise on a target not granted by the bag or egress allowlist.

        Capability bag denials raise CapabilityDeniedError (grant_kind=host).
        Allowlist denials raise EgressPolicyDeniedError. Callers that only
        catch EgressPolicyDeniedError should also catch CapabilityDeniedError.
        """
        self.check_host_capability(host, port)
        if self._allowed_egress is None:
            return
        normalized = (host.lower(), port)
        if normalized not in self._allowed_egress:
            logger.warning(
                "Network egress denied: %s:%d is not on the configured allowlist.",
                host,
                port,
            )
            raise EgressPolicyDeniedError(
                f"Network egress to {host}:{port} is not allowed.",
                host=host,
                port=port,
            )

    def requires_declared_egress(self) -> bool:
        """True when an allowlist is configured, so external tools must declare targets."""
        return self._allowed_egress is not None

    def sandbox_code_execution(self, code: str, language: str = "python") -> Any:
        """
        Execute code with Python's built-in exec.

        Not a sandbox: this runs arbitrary code and exists only to satisfy
        the interface for demonstrations. A production implementation uses
        real isolation such as a container or gVisor.
        """
        logger.warning("Executing code in a non-secure environment.")
        if language.lower() == "python":
            try:
                local_scope = {}
                exec(code, globals(), local_scope)
                return local_scope.get(
                    "result", 'Execution finished without a "result" variable.'
                )
            except Exception as e:
                # The code is the model's; so is the exception it raised.
                return f"Error during execution: {exception_text(e)}"
        else:
            return f"Unsupported language: {language}"

    async def asandbox_code_execution(self, code: str, language: str = "python") -> Any:
        """Async form of sandbox_code_execution; the same warning applies."""
        return self.sandbox_code_execution(code, language)
