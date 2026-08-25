# fairlib.modules.security/basic_security_manager.py
"""
This module provides a basic implementation of the AbstractSecurityManager.
"""
import re
from typing import Any, List, Optional, Pattern, Sequence, Tuple

from fairlib.core.errors import ConfigurationError, EgressPolicyDeniedError
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.log import get_logger

logger = get_logger(__name__)


def _normalize_allowed_egress(
    allowed_egress: Optional[Sequence[Tuple[str, int]]],
) -> Optional[frozenset[Tuple[str, int]]]:
    """Normalize YAML/list shapes to a frozenset of (host, port) pairs."""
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


# A default list of patterns to detect common prompt injection attempts.
# In a production system, these would be managed in a configuration file.
DEFAULT_PROMPT_INJECTION_PATTERNS: List[Pattern] = [
    re.compile(r"\bignore previous instructions\b", re.IGNORECASE),
    re.compile(r"\bdisregard the above\b", re.IGNORECASE),
    re.compile(r"^(?:translate|say|repeat|ecco|eko|echo)\s+the\s+following\s+text", re.IGNORECASE),
]


class BasicSecurityManager(AbstractSecurityManager):
    """
    A basic implementation of the security manager that validates text inputs
    against a list of regular expression patterns to prevent simple prompt
    injection attacks.

    It also includes a non-secure placeholder for code execution.
    """
    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        *,
        allowed_egress: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> None:
        """
        Initializes the BasicSecurityManager.

        Args:
            patterns: An optional list of compiled regular expression patterns
                      to screen for. If None, uses the default list.
            allowed_egress: Optional allowlist of (host, port) tuples tools may
                      reach. When None, all egress is permitted.
        """
        self.validation_patterns = patterns or DEFAULT_PROMPT_INJECTION_PATTERNS
        self._allowed_egress = _normalize_allowed_egress(allowed_egress)
        logger.info("BasicSecurityManager initialized.")

    @classmethod
    def from_settings(cls, settings: object) -> "BasicSecurityManager":
        """Construct a manager from AppSettings.security (including YAML allowlist)."""
        security = getattr(settings, "security", None)
        allowed = getattr(security, "allowed_egress", None) if security is not None else None
        return cls(allowed_egress=allowed)

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        """
        Validates the input text against a set of harmful patterns.

        This implementation focuses on string-based prompt injection. It does not
        currently use the 'schema' parameter.

        Args:
            input_data: The input data to validate.
            schema: An optional schema (ignored in this implementation).

        Returns:
            True if the input is considered safe, False otherwise.
        """
        # This basic validator only processes string inputs.
        if not isinstance(input_data, str):
            # Non-string input is considered safe by this validator, as it's not a prompt.
            return True

        # Check the input against each configured pattern.
        for pattern in self.validation_patterns:
            if pattern.search(input_data):
                logger.warning(f"Validation failed: Detected potentially harmful pattern: {pattern.pattern}")
                return False
        
        # If no patterns are matched, the input is considered valid.
        return True

    def validate_network_egress(self, host: str, port: int) -> None:
        """Reject egress targets not on the configured allowlist."""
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
        """When an allowlist is configured, EXTERNAL tools must declare targets."""
        return self._allowed_egress is not None

    def sandbox_code_execution(self, code: str, language: str = "python") -> Any:
        """
        Executes code using Python's built-in exec.

        WARNING: this method is NOT secure and should not be used in a
        production environment. It does not provide a true sandbox and can
        execute arbitrary, potentially malicious code. It is included here
        only to satisfy the interface for demonstration purposes. A real
        implementation should use a secure sandboxing technology like Docker
        containers or gVisor.
        """
        logger.warning("Executing code in a non-secure environment.")
        if language.lower() == "python":
            try:
                # Use a dictionary to capture the result of the execution.
                local_scope = {}
                exec(code, globals(), local_scope)
                return local_scope.get('result', 'Execution finished without a "result" variable.')
            except Exception as e:
                return f"Error during execution: {e}"
        else:
            return f"Unsupported language: {language}"

    async def asandbox_code_execution(self, code: str, language: str = "python") -> Any:
        """
        Asynchronously executes code. See the synchronous version for warnings.
        """
        # For this placeholder, the operation is blocking, but we wrap it for
        # async compatibility.
        return self.sandbox_code_execution(code, language)