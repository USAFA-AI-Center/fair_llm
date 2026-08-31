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
from typing import Iterable, Optional

from fairlib.core.errors import CapabilityAttenuationError


def normalize_path_grant(path: str) -> str:
    """Resolve a path grant to an absolute, symlink-resolved prefix.

    Relative grants are resolved against the process cwd. Empty or
    whitespace-only paths are rejected by the bag constructor, not here.
    """
    return os.path.realpath(os.path.abspath(os.path.expanduser(path)))


def _normalize_host_grant(host: str) -> str:
    """Lowercase a host grant; keep an optional :port suffix intact."""
    host = host.strip().lower()
    if ":" in host:
        name, _, port = host.rpartition(":")
        if port.isdigit():
            return f"{name}:{int(port)}"
    return host


@dataclass(frozen=True)
class CapabilityBag:
    """Explicit grants for tools, paths, hosts, and models. Default deny."""

    tools: frozenset[str] = frozenset()
    path_prefixes: frozenset[str] = frozenset()
    hosts: frozenset[str] = frozenset()
    models: frozenset[str] = frozenset()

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
            if resolved == prefix or resolved.startswith(prefix + os.sep):
                return True
        return False

    def allows_host(self, host: str, port: Optional[int] = None) -> bool:
        """True when host or host:port is granted."""
        name = host.strip().lower()
        if name in self.hosts:
            return True
        if port is not None and f"{name}:{int(port)}" in self.hosts:
            return True
        return False

    def allows_model(self, model: str) -> bool:
        """True when the model identifier is granted."""
        return model in self.models

    def is_subset_of(self, parent: "CapabilityBag") -> bool:
        """True when every grant in this bag is also in parent."""
        return (
            self.tools <= parent.tools
            and self.path_prefixes <= parent.path_prefixes
            and self.hosts <= parent.hosts
            and self.models <= parent.models
        )


def attenuate(parent: CapabilityBag, requested: CapabilityBag) -> CapabilityBag:
    """Return the child bag: requested ∩ parent, rejecting any widen.

    If requested asks for a grant the parent lacks, raise
    CapabilityAttenuationError. Otherwise return requested (already a
    subset). Callers that want the intersection without a hard fail should
    build requested as parent∩desired themselves.
    """
    if not requested.is_subset_of(parent):
        widen = {
            "tools": sorted(requested.tools - parent.tools),
            "path_prefixes": sorted(requested.path_prefixes - parent.path_prefixes),
            "hosts": sorted(requested.hosts - parent.hosts),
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


def intersect(parent: CapabilityBag, requested: CapabilityBag) -> CapabilityBag:
    """Return parent ∩ requested without raising (soft attenuation)."""
    return CapabilityBag(
        tools=parent.tools & requested.tools,
        path_prefixes=parent.path_prefixes & requested.path_prefixes,
        hosts=parent.hosts & requested.hosts,
        models=parent.models & requested.models,
    )


__all__ = [
    "CapabilityBag",
    "attenuate",
    "intersect",
    "normalize_path_grant",
]
