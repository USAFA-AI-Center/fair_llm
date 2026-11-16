# <REVIEWED_APPROVED>
# fairlib/conformance/_report.py
"""What every conformance suite reports: a status per check, gathered per subject.

The four statuses keep apart what a check knows. PASSED and FAILED are what
it saw. NOT_APPLICABLE is the subject's own declaration saying the check does
not reach it. NOT_OBSERVED is a check that had no way to see the property it
names, so a report holding one is not proven, however green the rest is.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple

from fairlib.core.text_hygiene import log_safe


class CheckStatus(Enum):
    """The verdict of one check on one subject."""

    PASSED = "passed"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"
    NOT_OBSERVED = "not_observed"


# The longest status value, so finding lines stay in columns.
_STATUS_WIDTH = max(len(status.value) for status in CheckStatus)


@dataclass(frozen=True)
class ConformanceFinding:
    """One check's verdict and the detail that explains it."""

    check: str
    status: CheckStatus
    detail: str

    def render(self) -> str:
        # The detail can carry subject-authored text (a name, a capability, an
        # exception message); log_safe keeps it one visible line so a control
        # byte or newline cannot forge a report line on the reader's terminal.
        line = f"{self.status.value:{_STATUS_WIDTH}} {self.check}"
        return f"{line}: {log_safe(self.detail, 0)}" if self.detail else line


def passed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.PASSED, detail)


def failed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.FAILED, detail)


def not_applicable(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.NOT_APPLICABLE, detail)


def not_observed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.NOT_OBSERVED, detail)


@dataclass(frozen=True)
class ConformanceReport:
    """Every finding for one subject, in check order.

    The interface is the contract the suite proves, and the subject is the
    name of what was checked.
    """

    interface: str
    subject: str
    findings: Tuple[ConformanceFinding, ...]

    @property
    def ok(self) -> bool:
        """True when no check failed and every check that applies was observed."""
        return not self.failures and not self.not_observed

    @property
    def failures(self) -> Tuple[ConformanceFinding, ...]:
        return tuple(f for f in self.findings if f.status is CheckStatus.FAILED)

    @property
    def not_observed(self) -> Tuple[ConformanceFinding, ...]:
        return tuple(f for f in self.findings if f.status is CheckStatus.NOT_OBSERVED)

    def render(self) -> str:
        """One header line and one line per finding.

        The header says conforms only for a report that is ok; a report
        holding a not-observed check says it is not proven, so a reader who
        stops at the header does not take it as a pass.
        """
        lines = [
            f"{log_safe(self.subject, 0)} ({log_safe(self.interface, 0)}): "
            f"{self._verdict()}"
        ]
        lines.extend("  " + f.render() for f in self.findings)
        return "\n".join(lines)

    def _verdict(self) -> str:
        if self.ok:
            return "conforms"
        parts = []
        if self.failures:
            parts.append(f"{len(self.failures)} failure(s)")
        if self.not_observed:
            parts.append(f"{len(self.not_observed)} check(s) not observed")
        verdict = ", ".join(parts)
        return verdict if self.failures else f"not proven, {verdict}"


__all__ = ["CheckStatus", "ConformanceFinding", "ConformanceReport"]
