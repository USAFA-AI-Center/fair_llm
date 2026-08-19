# fairlib/modules/mcp/client/_caps.py
"""Shared resolution of per-server MCP caps.

The adapter and the registry both read positive-integer caps from a server
config, falling back to a module default when the field is absent or holds a
bad value (a config object without the field, or a test double). Keeping that
one rule here, imported by both peers, avoids each module hand-rolling it and
keeps the fallback behavior in a single place. The cap defaults themselves
live on MCPServerConfig in core, the single source of truth; this only
resolves a value against a config instance.
"""


def resolve_cap(config: object, field: str, default: int) -> int:
    """Return a positive integer cap read from config.field, else default.

    The guard keeps a config object without the field (or a test double) on
    the caller's module default rather than crashing or taking a bad value.
    """
    value = getattr(config, field, None)
    return value if isinstance(value, int) and value > 0 else default
