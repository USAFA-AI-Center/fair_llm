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
    """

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
        runtime target. The default posture is permit-all until an allowlist
        is configured via allowed_egress.

        Returns None when the egress is allowed. Denial is signaled by raising
        EgressPolicyDeniedError (the executor relabels it with the dispatching
        tool's name), not by a return value.
        """
        return

    def validate_connected_peer(self, peer_ip: str, port: int) -> None:
        """Deny connected peers on the default denylist (DNS-rebinding guard).

        Hostname allowlist membership is not required: the name was already
        authorized before connect. The default blocks loopback, private,
        link-local, CGNAT, and cloud-metadata peer addresses so duck/abstract
        managers cannot skip rebinding checks.
        """
        import ipaddress

        from fairlib.core.errors import EgressPolicyDeniedError

        normalized = peer_ip.strip().lower().rstrip(".")
        if normalized.startswith("[") and normalized.endswith("]"):
            normalized = normalized[1:-1]
        try:
            addr = ipaddress.ip_address(normalized)
        except ValueError as exc:
            raise EgressPolicyDeniedError(
                f"Network egress peer {peer_ip!r} is not a usable IP address.",
                host=peer_ip,
                port=port,
            ) from exc
        # IPv4-mapped IPv6 must be judged as the embedded IPv4.
        if getattr(addr, "ipv4_mapped", None) is not None:
            addr = addr.ipv4_mapped
        blocked = (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
        )
        # CGNAT 100.64/10 is is_private=False on some Python builds; cover it.
        if not blocked and addr.version == 4:
            blocked = ipaddress.ip_network("100.64.0.0/10").overlaps(
                ipaddress.ip_network(f"{addr}/32")
            )
        if not blocked and addr.version == 4 and str(addr).startswith("169.254."):
            blocked = True
        # Azure IMDS / wire-server: not private under ipaddress, but cloud-internal.
        if not blocked and addr == ipaddress.ip_address("168.63.129.16"):
            blocked = True
        if blocked:
            raise EgressPolicyDeniedError(
                f"Network egress to {peer_ip}:{port} is not allowed.",
                host=peer_ip,
                port=port,
            )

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

    def check_external_tool_budget(self, *, tool_name: str = "") -> None:
        """Raise BudgetExceededError when the EXTERNAL tool-call ceiling is spent.

        Default: permit (0 / unset means unlimited). Concrete managers that
        track a per-run EXTERNAL call counter override this.
        """
        return

    def record_external_tool_call(self) -> None:
        """Count one EXTERNAL side-effect dispatch toward the per-run ceiling."""
        return

    def set_external_tool_ceiling(self, ceiling: int) -> None:
        """Set the per-run EXTERNAL tool-call ceiling; 0 means unlimited."""
        return

    def begin_run(self) -> None:
        """Reset per-run EXTERNAL counters; default is a no-op."""
        return

    def get_external_tool_ceiling(self) -> int:
        """Return the per-run EXTERNAL tool-call ceiling; 0 means unlimited."""
        return 0

    def get_external_tool_count(self) -> int:
        """Return EXTERNAL tool calls recorded this run; default 0."""
        return 0

    def bind_event_bus(self, events: object) -> None:
        """Optional bus for BudgetExceededEvent; default ignores."""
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
