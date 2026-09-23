"""
Abstract interface for a Security Manager: the contract for components that
sandbox code execution and validate potentially malicious input on behalf of
an agent.
"""

import abc
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from fairlib.core.capability_bag import CapabilityBag


class AbstractSecurityManager(abc.ABC):
    """
    An abstract interface for a class that handles security-sensitive operations.

    A concrete implementation has two duties: sandboxing, an isolated
    environment for running model-generated code that cannot reach or harm
    the host; and input validation, inspecting data from external sources
    (users, tools) so it is safe and conforms to the expected format.

    Capability enforcement is opt-in by design for 1.0. The default hooks
    permit access and expose no bag. A manager supporting capability bags
    treats None as no grant enforcement and any supplied bag as default-deny,
    including an empty bag, which denies every tool, path, host, and model.
    BasicSecurityManager implements this contract. Changing the enforcement
    default requires a major-version release.
    """

    def check_external_tool_budget(self, *, tool_name: str = "") -> None:
        """Refuse when a per-run EXTERNAL tool-call ceiling is exhausted.

        Default no-op so duck-typed and legacy managers stay valid. Concrete
        managers that meter EXTERNAL calls override this.
        """
        return

    def record_external_tool_call(self) -> None:
        """Record one authorized EXTERNAL / EXTERNAL_READ dispatch.

        Default no-op. Concrete managers that meter EXTERNAL calls override this.
        """
        return

    @abc.abstractmethod
    def sandbox_code_execution(self, code: str, language: str = "python") -> Any:
        """
        Synchronously executes a string of code in a sandboxed environment.

        Args:
            code: The code to execute.
            language: The programming language of the code (defaults to "python").

        Returns:
            The result of the execution: standard output, an error message, or
            a return value. Typed as Any.
        """
        ...

    @abc.abstractmethod
    async def asandbox_code_execution(self, code: str, language: str = "python") -> Any:
        """
        Asynchronously executes a string of code in a sandboxed environment.
        Preferred over sandbox_code_execution in asyncio applications.

        Args:
            code: The code to execute.
            language: The programming language of the code (defaults to "python").

        Returns:
            The result of the execution.
        """
        ...

    @abc.abstractmethod
    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        """
        Validates input data against a set of rules or a schema, such as a
        prompt-injection check, a type check, or a structural check.

        Args:
            input_data: The data to validate (a user prompt, tool arguments).
            schema: An optional validation schema (a JSON Schema or Pydantic
                    model definition) the input must satisfy.

        Returns:
            True if the input is valid and safe, False otherwise.
        """
        ...

    def validate_network_egress(self, host: str, port: int) -> None:
        """Validate that outbound access to host:port is permitted.

        This is not a network sandbox: it validates declared (host, port)
        tuples only. The executor calls it for each entry in a tool's static
        network_egress declaration before dispatch; a tool that connects to an
        input-derived host must call it again inside acall with the actual
        runtime target. Enforcement is opt-in by design. BasicSecurityManager
        checks both its capability bag and allowed_egress when supplied;
        without either, its egress policy permits all targets.

        Returns None when the egress is allowed. Denial is signaled by raising
        EgressPolicyDeniedError for an allowlist denial or CapabilityDeniedError
        for a bag denial, not by a return value. The executor wraps denials
        with the dispatching tool's name and preserves the cause.
        """
        return

    def requires_declared_egress(self) -> bool:
        """True when EXTERNAL tools must declare network_egress before dispatch."""
        return False

    def get_capability_bag(self) -> Optional["CapabilityBag"]:
        """Return the attached capability bag, or None when grants are not enforced."""
        return None

    def set_capability_bag(self, bag: Optional["CapabilityBag"]) -> None:
        """Attach or clear the capability bag. Default: ignore (no bag support)."""
        return

    def check_tool_capability(
        self, tool_name: str, required_capability: Optional[str] = None
    ) -> None:
        """Raise CapabilityDeniedError when the tool is not granted. Default: permit."""
        return

    def check_path_capability(self, path: str) -> None:
        """Raise CapabilityDeniedError when the path is not granted. Default: permit."""
        return

    def check_host_capability(self, host: str, port: int) -> None:
        """Raise CapabilityDeniedError when the host is not granted. Default: permit."""
        return

    def check_model_capability(self, model: str) -> None:
        """Raise CapabilityDeniedError when the model is not granted. Default: permit."""
        return

    def with_capability_bag(
        self, bag: Optional["CapabilityBag"]
    ) -> "AbstractSecurityManager":
        """Return a manager that enforces bag while preserving this manager's policy.

        Concrete managers own the copy: egress allowlists, validation patterns,
        and sandboxing must survive. The default raises ConfigurationError so
        unknown manager types never silently degrade to permit-all.
        """
        from fairlib.core.errors import ConfigurationError

        raise ConfigurationError(
            f"{type(self).__name__} does not implement with_capability_bag; "
            "cannot derive a child security manager without dropping policy."
        )
