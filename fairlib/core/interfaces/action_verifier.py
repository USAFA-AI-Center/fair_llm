# <REVIEWED_APPROVED>
"""Post-action verification interface for the agent ReAct loop."""

from __future__ import annotations

from typing import Awaitable, Callable

from fairlib.core.types import VerificationContext, VerificationResult

ActionVerifier = Callable[[VerificationContext], Awaitable[VerificationResult]]
"""An async callable from VerificationContext to VerificationResult.

The agent awaits it once for each successful tool outcome, before the
observation is committed to memory. A verifier that raises, or returns
anything other than a VerificationResult with str feedback, becomes an
ActionVerificationError; a FairlibError it raises propagates as raised.
"""
