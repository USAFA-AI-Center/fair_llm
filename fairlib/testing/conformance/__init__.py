"""Conformance suites shipped with fairlib.

A conformance suite is a fixed set of named checks written against a
fairlib contract, run over a concrete implementation, and reported as data.
The tool suite in fairlib.testing.conformance.tools proves that a tool
honors the AbstractTool contract; fairlib runs it over every tool it ships,
and a tool author runs it over their own tool by declaring one
ToolConformanceCase.
"""

from fairlib.testing.conformance.tools import (
    TOOL_CHECKS,
    CallDeadlineError,
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
    ResetHookError,
    ToolConformanceCase,
    acheck_tool_conformance,
    check_tool_conformance,
)

__all__ = [
    "TOOL_CHECKS",
    "CallDeadlineError",
    "CheckStatus",
    "ConformanceFinding",
    "ConformanceReport",
    "ResetHookError",
    "ToolConformanceCase",
    "acheck_tool_conformance",
    "check_tool_conformance",
]
