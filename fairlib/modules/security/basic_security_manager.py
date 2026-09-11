# fairlib.modules.security/basic_security_manager.py
"""
This module provides a basic implementation of the AbstractSecurityManager.
"""

import copy
import ipaddress
import re
import socket
import threading
from dataclasses import dataclass, field
from typing import Any, List, Optional, Pattern, Sequence, Tuple, Union

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    BudgetExceededError,
    CapabilityDeniedError,
    ConfigurationError,
    EgressPolicyDeniedError,
    GrantKind,
)
from fairlib.core.events import BudgetExceededEvent
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.log import get_logger

logger = get_logger(__name__)

# Denied even when allowed_egress is None (permit-unlisted). Loopback may be
# allowlisted only when allow_loopback_egress is True (local LLM / Ollama).
# Private, link-local, and metadata stay denied even on an allowlist.
_DEFAULT_BLOCKED_EGRESS_HOSTS = frozenset(
    {
        "localhost",
        "127.0.0.1",
        "::1",
        "0.0.0.0",
        "169.254.169.254",
        "168.63.129.16",
        "metadata.google.internal",
        "metadata.goog",
    }
)

# Azure IMDS / wire-server; not private under ipaddress but cloud-internal.
_AZURE_IMDS_IP = ipaddress.ip_address("168.63.129.16")
# Carrier-grade NAT (RFC 6598); often fronts cloud-internal services.
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")

_IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


def _canonicalize_ip(ip: _IPAddress) -> _IPAddress:
    """Map IPv4-mapped IPv6 (::ffff:x.x.x.x) to the embedded IPv4 address."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _ip_is_blocked_default(ip: _IPAddress) -> bool:
    """True for loopback, link-local, private, multicast, CGNAT, unspecified, metadata."""
    ip = _canonicalize_ip(ip)
    if (
        ip.is_loopback
        or ip.is_link_local
        or ip.is_private
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_reserved
        or ip == _AZURE_IMDS_IP
        or ip in _CGNAT_NETWORK
    ):
        return True
    return str(ip) == "169.254.169.254"


def _ip_is_loopback(ip: _IPAddress) -> bool:
    """True when the address is loopback after IPv4-mapped canonicalize."""
    return _canonicalize_ip(ip).is_loopback


def _normalize_egress_host(host: str) -> str:
    """Lowercase, strip, drop FQDN trailing dot, and unwrap bracketed IPv6."""
    normalized = host.strip().lower().rstrip(".")
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    return normalized


def _resolved_addrs(host: str) -> list[_IPAddress]:
    """Resolve host via getaddrinfo; empty list when DNS fails."""
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return []
    addrs: list[_IPAddress] = []
    for info in infos:
        try:
            addrs.append(ipaddress.ip_address(info[4][0]))
        except (ValueError, IndexError):
            continue
    return addrs


def _is_blocked_default_egress_host(
    host: str, *, fail_closed_unresolved: bool = True
) -> bool:
    """True for loopback / private / link-local / cloud-metadata after normalize.

    String denylist and ipaddress cover literals (including IPv4-mapped forms).
    DNS names are resolved and rechecked so names that land on RFC1918,
    loopback, link-local, CGNAT, or metadata cannot bypass the denylist.
    When fail_closed_unresolved is True (permit-unlisted), an empty resolve
    is treated as blocked. Under an explicit allowlist, callers pass False so
    membership remains the gate and connect-time peer checks catch rebinding.
    """
    normalized = _normalize_egress_host(host)
    if normalized in _DEFAULT_BLOCKED_EGRESS_HOSTS:
        return True
    if normalized.startswith("127.") or normalized.startswith("169.254."):
        return True
    try:
        return _ip_is_blocked_default(ipaddress.ip_address(normalized))
    except ValueError:
        pass
    addrs = _resolved_addrs(normalized)
    if not addrs:
        return fail_closed_unresolved
    return any(_ip_is_blocked_default(addr) for addr in addrs)


def _host_is_loopback_only(host: str) -> bool:
    """True when every literal or resolved address for host is loopback."""
    normalized = _normalize_egress_host(host)
    if normalized in {"localhost", "127.0.0.1", "::1"} or normalized.startswith("127."):
        return True
    try:
        return _ip_is_loopback(ipaddress.ip_address(normalized))
    except ValueError:
        pass
    addrs = _resolved_addrs(normalized)
    return bool(addrs) and all(_ip_is_loopback(addr) for addr in addrs)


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
        normalized.append((_normalize_egress_host(host), port))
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


@dataclass
class _ExternalRunBudget:
    """Run-scoped EXTERNAL call counter shared across capability-bag clones."""

    ceiling: int = 0
    count: int = 0
    crossed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reset(self) -> None:
        with self.lock:
            self.count = 0
            self.crossed = False


class BasicSecurityManager(AbstractSecurityManager):
    """
    Validates text input against regular-expression patterns to catch simple
    prompt-injection attempts, and enforces an optional network-egress
    allowlist. Its code-execution path fails closed (no host exec).
    """

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        *,
        allowed_egress: Optional[Sequence[Tuple[str, int]]] = None,
        capability_bag: Optional[CapabilityBag] = None,
        external_call_ceiling: int = 0,
        events: Optional[AbstractEventBus] = None,
        allow_loopback_egress: bool = False,
    ) -> None:
        """
        Args:
            patterns: Compiled patterns to screen for. None uses the default
                list.
            allowed_egress: Allowlist of (host, port) tuples tools may reach.
                None permits hosts that are not on the default denylist
                (loopback / link-local / private / metadata stay denied). An
                empty list denies all egress. An allowlist hit cannot override
                the default denylist except for loopback when
                allow_loopback_egress is True (local LLM / Ollama).
            capability_bag: Optional default-deny grant bag. None means
                capability checks are not enforced (back-compat). An empty
                bag denies every tool, path, host, and model. When a bag is
                supplied and allowed_egress is omitted, egress defaults to
                deny-all (empty allowlist) so bag-only construction cannot
                widen to permit-unlisted; use with_capability_bag / an
                explicit allowlist to authorize hosts.
            external_call_ceiling: Per-run ceiling on SideEffect.EXTERNAL
                dispatches; 0 means unlimited.
            events: Optional bus for BudgetExceededEvent on first EXTERNAL
                ceiling cross.
            allow_loopback_egress: When True, an allowlisted loopback host
                (e.g. localhost:11434 for Ollama) may pass; private and
                metadata targets stay denied.
        """
        self.validation_patterns = patterns or DEFAULT_PROMPT_INJECTION_PATTERNS
        # Bag without an explicit allowlist must not widen to permit-unlisted.
        if capability_bag is not None and allowed_egress is None:
            allowed_egress = ()
        self._allowed_egress = _normalize_allowed_egress(allowed_egress)
        self._capability_bag = capability_bag
        self._external_run = _ExternalRunBudget(
            ceiling=max(0, int(external_call_ceiling))
        )
        # Clones from with_capability_bag share _external_run but must not
        # reset it when a worker agent begins its own arun().
        self._owns_external_run = True
        self._allow_loopback_egress = bool(allow_loopback_egress)
        self._events = events
        logger.info("BasicSecurityManager initialized.")

    @classmethod
    def from_settings(cls, settings: object) -> "BasicSecurityManager":
        """Construct a manager from AppSettings.security, including its allowlist."""
        security = getattr(settings, "security", None)
        allowed = (
            getattr(security, "allowed_egress", None) if security is not None else None
        )
        allow_loopback = (
            bool(getattr(security, "allow_loopback_egress", False))
            if security is not None
            else False
        )
        budget = getattr(getattr(settings, "limits", None), "budget", None)
        ceiling = int(getattr(budget, "max_external_calls", 0) or 0) if budget else 0
        return cls(
            allowed_egress=allowed,
            external_call_ceiling=ceiling,
            allow_loopback_egress=allow_loopback,
        )

    def set_external_tool_ceiling(self, ceiling: int) -> None:
        """Set the per-run EXTERNAL tool-call ceiling; 0 means unlimited."""
        with self._external_run.lock:
            self._external_run.ceiling = max(0, int(ceiling))
            self._external_run.count = 0
            self._external_run.crossed = False

    def begin_run(self) -> None:
        """Reset per-run EXTERNAL counters at the start of a top-level agent run."""
        if not self._owns_external_run:
            return
        self._external_run.reset()

    def get_external_tool_ceiling(self) -> int:
        """Return the per-run EXTERNAL tool-call ceiling; 0 means unlimited."""
        return self._external_run.ceiling

    def bind_event_bus(self, events: Optional[AbstractEventBus]) -> None:
        """Attach a bus for BudgetExceededEvent on EXTERNAL ceiling crosses."""
        self._events = events

    def get_external_tool_count(self) -> int:
        """Return EXTERNAL tool calls recorded this run."""
        return self._external_run.count

    def check_external_tool_budget(self, *, tool_name: str = "") -> None:
        """Refuse when the EXTERNAL call count has reached a finite ceiling."""
        event, error = self._exhaustion_under_lock(tool_name=tool_name, record=False)
        if event is not None and self._events is not None:
            self._events.emit(event)
        if error is not None:
            raise error

    def record_external_tool_call(self) -> None:
        """Atomically re-check the ceiling and count one EXTERNAL dispatch.

        Charge-on-attempt once authorized (after pre-dispatch checks). The
        lock makes concurrent check/record pairs fail closed at the ceiling.
        Bus emit runs outside the lock so a subscriber that reads count
        cannot deadlock.
        """
        event, error = self._exhaustion_under_lock(tool_name="", record=True)
        if event is not None and self._events is not None:
            self._events.emit(event)
        if error is not None:
            raise error

    def _exhaustion_under_lock(
        self, *, tool_name: str, record: bool
    ) -> tuple[Optional[BudgetExceededEvent], Optional[BudgetExceededError]]:
        with self._external_run.lock:
            ceiling = self._external_run.ceiling
            if ceiling <= 0:
                if record:
                    self._external_run.count += 1
                return None, None
            if self._external_run.count < ceiling:
                if record:
                    self._external_run.count += 1
                return None, None
            event = None
            if not self._external_run.crossed:
                self._external_run.crossed = True
                event = BudgetExceededEvent(
                    scope="external_tool",
                    limit=float(ceiling),
                    observed=float(self._external_run.count),
                    estimate=None,
                )
            label = f" for tool '{tool_name}'" if tool_name else ""
            error = BudgetExceededError(
                (
                    f"EXTERNAL tool-call budget exceeded{label}: "
                    f"{self._external_run.count} calls, ceiling {ceiling}."
                ),
                scope="external_tool",
                limit=float(ceiling),
                observed=float(self._external_run.count),
                estimate=None,
            )
            return event, error

    def get_capability_bag(self) -> Optional[CapabilityBag]:
        """Return the attached capability bag, or None when grants are not enforced."""
        return self._capability_bag

    def set_capability_bag(self, bag: Optional[CapabilityBag]) -> None:
        """Attach or clear the capability bag for this manager.

        Attaching a bag enables deny-all undeclared egress (empty allowlist)
        when this manager still has permit-unlisted egress (``None``), matching
        constructor-with-bag posture. Clearing the bag does not widen egress.
        """
        self._capability_bag = bag
        # Bag attach must not leave permit-unlisted egress (ctor-with-bag sets
        # allowed_egress=()). Explicit allowlists already present are kept.
        if bag is not None and self._allowed_egress is None:
            self._allowed_egress = frozenset()

    def with_capability_bag(
        self, bag: Optional[CapabilityBag]
    ) -> "BasicSecurityManager":
        """Copy this manager (preserving subclass) carrying bag.

        The EXTERNAL run budget object is shared by reference so worker clones
        cannot multiply the parent ceiling. Attaching a bag on the clone also
        enables deny-all undeclared egress when the parent was permit-unlisted.
        """
        derived = copy.copy(self)
        # Shallow copy shares the patterns list; duplicate it so a child
        # cannot mutate the parent's validation set (and vice versa).
        derived.validation_patterns = list(self.validation_patterns)
        derived._owns_external_run = False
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
        Default denylist (loopback/private/metadata) applies even when the
        host appears on an explicit allowlist, except allowlisted loopback
        when allow_loopback_egress is True.
        """
        self.check_host_capability(host, port)
        normalized_host = _normalize_egress_host(host)
        # Permit-unlisted: empty DNS must not slip past the denylist.
        # Allowlist mode: membership is required; peer recheck covers rebinding.
        blocked = _is_blocked_default_egress_host(
            normalized_host,
            fail_closed_unresolved=self._allowed_egress is None,
        )
        if self._allowed_egress is None:
            if blocked:
                logger.warning(
                    "Network egress denied: %s:%d is blocked by default "
                    "(loopback/link-local/private/metadata).",
                    host,
                    port,
                )
                raise EgressPolicyDeniedError(
                    f"Network egress to {host}:{port} is not allowed.",
                    host=host,
                    port=port,
                )
            return
        if (normalized_host, port) not in self._allowed_egress:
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
        if blocked:
            if self._allow_loopback_egress and _host_is_loopback_only(normalized_host):
                return
            logger.warning(
                "Network egress denied: %s:%d is on the allowlist but blocked by "
                "the default denylist (loopback/link-local/private/metadata).",
                host,
                port,
            )
            raise EgressPolicyDeniedError(
                f"Network egress to {host}:{port} is not allowed.",
                host=host,
                port=port,
            )

    def validate_connected_peer(self, peer_ip: str, port: int) -> None:
        """Deny a connected peer address on the default denylist (rebinding guard).

        Unlike validate_network_egress, this does not require the peer IP to
        appear on a hostname allowlist or capability-bag host grant: the
        hostname was already authorized, and the peer check only blocks
        private/metadata/CGNAT rebound targets. When ``allow_loopback_egress``
        is True, loopback-only peers are permitted so local LLM / MCP / Ollama
        paths that already passed hostname allowlisting can complete.
        """
        normalized = _normalize_egress_host(peer_ip)
        try:
            addr = ipaddress.ip_address(normalized)
        except ValueError as exc:
            raise EgressPolicyDeniedError(
                f"Network egress peer {peer_ip!r} is not a usable IP address.",
                host=peer_ip,
                port=port,
            ) from exc
        if _ip_is_blocked_default(addr):
            if self._allow_loopback_egress and _ip_is_loopback(addr):
                return
            logger.warning(
                "Network egress denied: connected peer %s:%d is blocked by default "
                "(loopback/link-local/private/metadata).",
                peer_ip,
                port,
            )
            raise EgressPolicyDeniedError(
                f"Network egress to {peer_ip}:{port} is not allowed.",
                host=peer_ip,
                port=port,
            )

    def requires_declared_egress(self) -> bool:
        """True when an allowlist is configured, so external tools must declare targets."""
        return self._allowed_egress is not None

    def sandbox_code_execution(self, code: str, language: str = "python") -> Any:
        """Refuse host exec: this manager has no isolated code sandbox.

        A production subclass runs code in a container, gVisor, or equivalent.
        In-process ``exec`` is never offered here.
        """
        raise ConfigurationError(
            "BasicSecurityManager has no isolated code sandbox; "
            "sandbox_code_execution refuses to exec on the host. "
            "Supply a manager that runs code under real isolation."
        )

    async def asandbox_code_execution(self, code: str, language: str = "python") -> Any:
        """Async form of sandbox_code_execution; the same fail-closed rule applies."""
        return self.sandbox_code_execution(code, language)
