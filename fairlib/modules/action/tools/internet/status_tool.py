"""Cached Agent-Reach doctor, separate from restricted research tool groups."""

import asyncio
import json
import time
from collections.abc import Sequence

from pydantic import BaseModel

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)

from ._cli import run_cli
from ._content import InternetInput, external_content


class InternetCapabilitiesInput(InternetInput):
    """No model-controlled diagnostic flags or cache bypass."""


class InternetCapabilitiesTool(AbstractTool):
    name = "get_internet_capabilities"
    description = "Inspect cached Agent-Reach platform status and active backends. Does not install or configure anything."
    input_schema: type[BaseModel] = InternetCapabilitiesInput
    output_schema: type[ToolOutput] = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    required_capability: str | None = "internet.status"
    reaches_network = True
    # doctor probes arbitrary configured platforms. Unknown egress deliberately
    # fails closed under a restrictive manager unless the application declares it.
    network_egress: Sequence[tuple[str, int]] | object | None = None

    def __init__(
        self, *, doctor_egress: Sequence[tuple[str, int]] | None = None
    ) -> None:
        self.network_egress = (
            tuple(doctor_egress) if doctor_egress is not None else None
        )
        self._cached: TextResult | None = None
        self._expires = 0.0
        self._lock = asyncio.Lock()

    def invalidate(self) -> None:
        """Application hook after a backend failure; next authorized call refreshes."""
        self._cached = None
        self._expires = 0.0

    async def acall(self, tool_input: InternetCapabilitiesInput) -> ToolOutput:
        async with self._lock:
            if self._cached is not None and time.monotonic() < self._expires:
                return self._cached.model_copy()
            output = await run_cli(
                self.name, "agent-reach", "doctor", "--json", timeout=60
            )
            try:
                report = json.loads(output)
                if not isinstance(report, dict) or not all(
                    isinstance(v, dict) for v in report.values()
                ):
                    raise ToolInvocationError(
                        "Agent-Reach doctor returned an invalid report.",
                        tool_name=self.name,
                        retryable=False,
                    )
                # Diagnostic messages can contain local paths, cookies, or
                # configured URLs. Expose only the fields used for routing.
                safe = {
                    str(channel)[:80]: {
                        "status": row.get("status")
                        if row.get("status") in ("ok", "warn", "off", "error")
                        else "unknown",
                        "active_backend": row.get("active_backend")[:120]
                        if isinstance(row.get("active_backend"), str)
                        else None,
                    }
                    for channel, row in report.items()
                }
            except (ValueError, TypeError):
                raise ToolInvocationError(
                    "Agent-Reach doctor returned an invalid report.",
                    tool_name=self.name,
                    retryable=False,
                ) from None
            self._cached = external_content(
                json.dumps(safe), source="agent-reach doctor --json"
            )
            self._expires = time.monotonic() + 300
            return self._cached.model_copy()
