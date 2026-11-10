# <NOT_REVIEWED>
# fairlib/core/capability_bag.py
"""Default-deny capability bags and privilege attenuation on spawn.

A CapabilityBag is the security grant set for an agent: which tools (by
name or required_capability tag), filesystem path prefixes, network hosts,
and models it may use. When a bag is attached, anything not granted is
denied. Child bags must be a subset of the parent (attenuation only
narrows). Path grants are checked only after realpath normalization.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Mapping, Optional, Tuple

from fairlib.core.errors import CapabilityAttenuationError, ConfigurationError
from fairlib.core.limits import exact_isinstance, exact_str, type_name
from fairlib.core.sandbox import JsonValue
from fairlib.core.tool_declarations import validate_tool_declarations

if TYPE_CHECKING:
    from fairlib.core.interfaces.tools import AbstractTool


def normalize_path_grant(path: str) -> str:
    """Resolve a path grant to an absolute, symlink-resolved prefix.

    Relative grants are resolved against the process cwd. Empty or
    whitespace-only paths are rejected by the bag constructor, not here. A
    path holding a NUL byte names no file and is a ConfigurationError.
    """
    if "\0" in path:
        raise ConfigurationError(
            f"Path grant {path!r} holds a NUL byte, which no path can contain."
        )
    return os.path.realpath(os.path.abspath(os.path.expanduser(path)))


def _path_covered_by_prefix(resolved: str, prefix: str) -> bool:
    """True when resolved equals prefix or is strictly under it."""
    if resolved == prefix:
        return True
    if prefix == os.sep:
        # Realpath of "/" is "/"; every absolute path is under the root grant.
        return resolved.startswith(os.sep)
    if prefix.endswith(os.sep):
        return resolved.startswith(prefix)
    return resolved.startswith(prefix + os.sep)


def cut_to_prefixes(paths: Iterable[str], prefixes: Iterable[str]) -> Tuple[str, ...]:
    """The intersection of declared paths with bag prefixes, never wider than either.

    A declared path a prefix covers is kept; a prefix a declared path covers
    is kept in its place, so a declaration wider than the bag is cut to the
    bag; a declared path no prefix meets is dropped.
    """
    held = tuple(prefixes)
    kept: set[str] = set()
    for path in paths:
        for prefix in held:
            if _path_covered_by_prefix(path, prefix):
                kept.add(path)
            elif _path_covered_by_prefix(prefix, path):
                kept.add(prefix)
    return tuple(sorted(kept))


def _split_host_port(host: str) -> Tuple[str, Optional[int]]:
    """Split a host grant into (name, port).

    Accepts bare names, name:port, bracketed IPv6 ([::1]), and [ipv6]:port.
    Returns the bare address (brackets stripped) and an optional port.
    A bracketed name with a non-numeric :suffix raises ConfigurationError
    (fail-closed).
    """
    host = host.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        if end == -1:
            raise ConfigurationError(f"unclosed bracket in host grant: {host!r}")
        name = host[1:end]
        rest = host[end + 1 :]
        if not rest:
            return name, None
        if rest.startswith(":"):
            port_s = rest[1:]
            if port_s.isdigit():
                return name, int(port_s)
            raise ConfigurationError(
                f"host grant has non-numeric port suffix: {host!r}"
            )
        raise ConfigurationError(f"malformed bracketed host grant: {host!r}")
    # Bare IPv6 has multiple colons; only treat a single :digits suffix as port.
    if host.count(":") == 1:
        name, _, port_s = host.rpartition(":")
        if port_s.isdigit():
            return name, int(port_s)
    return host, None


def _format_host_grant(name: str, port: Optional[int]) -> str:
    """Canonical stored form: [addr]:port when addr contains ':', else name:port."""
    if ":" in name:
        base = f"[{name}]"
        if port is not None:
            return f"{base}:{int(port)}"
        return name
    if port is not None:
        return f"{name}:{int(port)}"
    return name


def _normalize_host_grant(host: str) -> str:
    """Lowercase and canonicalize a host grant into a round-trippable stored form.

    Rejects forms whose stored string would parse as a different (name, port)
    than the author wrote (for example "[a:1]" must not become host "a" port 1).
    """
    name, port = _split_host_port(host)
    if not name:
        raise ConfigurationError(f"empty host grant: {host!r}")
    stored = _format_host_grant(name, port)
    if _split_host_port(stored) != (name, port):
        raise ConfigurationError(
            f"host grant {host!r} is not round-trippable (would store as {stored!r})"
        )
    return stored


def _host_outside_parent(parent: "CapabilityBag", host_grant: str) -> bool:
    """True when host_grant is not within parent's host authority."""
    name, port = _split_host_port(host_grant)
    if port is not None:
        return not parent.allows_host(name, port)
    # Bare child requires a bare parent grant (name:port alone does not
    # authorize every port on that name).
    return name not in parent.hosts


_BAG_FIELDS: Tuple[str, ...] = ("tools", "path_prefixes", "hosts", "models")


def _refuse_path_prefix(prefix: str) -> Optional[str]:
    """Say why a stored path prefix is not in normalized form, or None when it is."""
    if not os.path.isabs(prefix):
        return "is not absolute"
    if os.path.normpath(prefix) != prefix or prefix.startswith("//"):
        return "is not normalized"
    return None


def _refuse_host(host: str) -> Optional[str]:
    """Say why a stored host grant is not in normalized form, or None when it is."""
    try:
        stored = _normalize_host_grant(host)
    except ConfigurationError as exc:
        return f"is not a host grant ({exc})"
    if stored != host:
        return f"is stored as {stored!r}"
    return None


@dataclass(frozen=True)
class CapabilityBag:
    """Explicit grants for tools, paths, hosts, and models. Default deny.

    Every field is a frozenset of str, checked on construction: a path
    prefix is absolute and normalized, and a host is in the normalized grant
    form. from_grants builds a valid bag from what an author writes; a bag
    built directly, such as the one a bounded child rebuilds from its
    request, is held to the same form, and a violation is a
    ConfigurationError.
    """

    tools: frozenset[str] = frozenset()
    path_prefixes: frozenset[str] = frozenset()
    hosts: frozenset[str] = frozenset()
    models: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in _BAG_FIELDS:
            value = getattr(self, name)
            if type(value) is not frozenset:
                raise ConfigurationError(
                    f"CapabilityBag.{name} must be a frozenset of str, not a "
                    f"{type_name(value)}."
                )
            for member in value:
                if type(member) is not str:
                    raise ConfigurationError(
                        f"CapabilityBag.{name} holds a {type_name(member)}; "
                        "every grant is a str."
                    )
                if not member:
                    raise ConfigurationError(
                        f"CapabilityBag.{name} holds an empty grant; "
                        "build the bag with CapabilityBag.from_grants."
                    )
        for prefix in self.path_prefixes:
            why = _refuse_path_prefix(prefix)
            if why is not None:
                raise ConfigurationError(
                    f"CapabilityBag.path_prefixes holds {prefix!r}, which {why}; "
                    "build the bag with CapabilityBag.from_grants."
                )
        for host in self.hosts:
            why = _refuse_host(host)
            if why is not None:
                raise ConfigurationError(
                    f"CapabilityBag.hosts holds {host!r}, which {why}; build the "
                    "bag with CapabilityBag.from_grants."
                )

    @classmethod
    def from_grants(
        cls,
        *,
        tools: Optional[Iterable[str]] = None,
        path_prefixes: Optional[Iterable[str]] = None,
        hosts: Optional[Iterable[str]] = None,
        models: Optional[Iterable[str]] = None,
    ) -> "CapabilityBag":
        """Build a bag, normalizing path and host grants."""
        tool_set = frozenset(t for t in (tools or ()) if t)
        path_set = frozenset(
            normalize_path_grant(p) for p in (path_prefixes or ()) if p and p.strip()
        )
        host_set = frozenset(
            _normalize_host_grant(h) for h in (hosts or ()) if h and h.strip()
        )
        model_set = frozenset(m for m in (models or ()) if m)
        return cls(
            tools=tool_set,
            path_prefixes=path_set,
            hosts=host_set,
            models=model_set,
        )

    @classmethod
    def for_tools(
        cls,
        tools: Iterable["AbstractTool"],
        *,
        path_prefixes: Optional[Iterable[str]] = None,
        hosts: Optional[Iterable[str]] = None,
        models: Optional[Iterable[str]] = None,
    ) -> "CapabilityBag":
        """Build a bag granting exactly the given tools, plus the other grants.

        Each tool is granted by its name and, when it declares one, by its
        required_capability tag, so allows_tool admits it whichever of the
        two a parent bag it is attenuated against holds; a tool that
        declares no tag is granted by name alone. A name or tag is read as
        its plain str (a str subclass, such as a StrEnum member, grants its
        string value), and a tag that is not a non-empty str is skipped. Paths,
        hosts and models are normalized as from_grants does.

        Raises:
            ConfigurationError: When a tool does not hold what AbstractTool
                requires of it (validate_tool_declarations).
        """
        grants: set[str] = set()
        for tool in tools:
            validate_tool_declarations(tool)
            for grant in (tool.name, tool.required_capability):
                if exact_isinstance(grant, str):
                    text = exact_str(grant)
                    if text:
                        grants.add(text)
        return cls.from_grants(
            tools=grants, path_prefixes=path_prefixes, hosts=hosts, models=models
        )

    def allows_tool(
        self, tool_name: str, required_capability: Optional[str] = None
    ) -> bool:
        """True when the tool name or its required_capability tag is granted."""
        if tool_name in self.tools:
            return True
        if required_capability and required_capability in self.tools:
            return True
        return False

    def allows_path(self, path: str) -> bool:
        """True when the normalized path is under a granted prefix."""
        resolved = normalize_path_grant(path)
        for prefix in self.path_prefixes:
            if _path_covered_by_prefix(resolved, prefix):
                return True
        return False

    def allows_host(self, host: str, port: Optional[int] = None) -> bool:
        """True when host or host:port is granted."""
        name, _ = _split_host_port(host)
        if name in self.hosts:
            return True
        if port is not None and _format_host_grant(name, int(port)) in self.hosts:
            return True
        return False

    def allows_model(self, model: str) -> bool:
        """True when the model identifier is granted."""
        return model in self.models

    def is_subset_of(self, parent: "CapabilityBag") -> bool:
        """True when every grant in this bag is within parent's authority.

        Tools and models use set membership. Paths use prefix containment
        (a child path under a parent prefix is a narrowing). Hosts use
        allows_host coverage (parent bare host covers child host:port).
        """
        if not self.tools <= parent.tools:
            return False
        if not self.models <= parent.models:
            return False
        for path in self.path_prefixes:
            if not parent.allows_path(path):
                return False
        for host_grant in self.hosts:
            if _host_outside_parent(parent, host_grant):
                return False
        return True


def attenuate(parent: CapabilityBag, requested: CapabilityBag) -> CapabilityBag:
    """Return the child bag: requested within parent authority, rejecting any widen.

    If requested asks for a grant the parent lacks, raise
    CapabilityAttenuationError. Otherwise return requested (already within
    parent authority). Callers that want the intersection without a hard fail
    should build requested as the parent/desired intersection themselves.
    """
    if not requested.is_subset_of(parent):
        widen = {
            "tools": sorted(requested.tools - parent.tools),
            "path_prefixes": sorted(
                p for p in requested.path_prefixes if not parent.allows_path(p)
            ),
            "hosts": sorted(
                h for h in requested.hosts if _host_outside_parent(parent, h)
            ),
            "models": sorted(requested.models - parent.models),
        }
        details = {k: v for k, v in widen.items() if v}
        raise CapabilityAttenuationError(
            "Child capability bag widens parent grants; attenuation only "
            f"narrows. Extra grants: {details}",
            parent=parent,
            requested=requested,
        )
    return requested


def bag_to_wire(bag: CapabilityBag) -> dict[str, JsonValue]:
    """The grants of bag as the JSON object a bounded child rebuilds it from.

    The object has exactly the four bag fields, each a sorted list of str.
    bag_from_wire is its inverse.
    """
    wire: dict[str, JsonValue] = {}
    for name in _BAG_FIELDS:
        members: list[JsonValue] = [*sorted(getattr(bag, name))]
        wire[name] = members
    return wire


def bag_from_wire(carried: object) -> CapabilityBag:
    """Rebuild a bag from the object bag_to_wire made, exactly as it was sent.

    Not from_grants: the grants were normalized where the bag was built, and
    a path expanded again would resolve against another process's home and
    working directory. Anything but an object of exactly the four fields,
    each a list of str in the normalized form, is refused with
    ConfigurationError.
    """
    if not isinstance(carried, Mapping) or set(carried) != set(_BAG_FIELDS):
        raise ConfigurationError(
            "A carried capability bag is an object of exactly "
            + ", ".join(_BAG_FIELDS)
            + "."
        )
    lists: dict[str, frozenset[str]] = {}
    for name in _BAG_FIELDS:
        grants = carried[name]
        if type(grants) is not list or any(type(g) is not str for g in grants):
            raise ConfigurationError(
                f"A carried capability bag's {name} is not a list of str."
            )
        lists[name] = frozenset(grants)
    return CapabilityBag(**lists)


__all__ = [
    "CapabilityBag",
    "attenuate",
    "normalize_path_grant",
]
