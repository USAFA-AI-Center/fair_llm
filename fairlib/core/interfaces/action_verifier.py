# <NOT_REVIEWED>
# fairlib/core/interfaces/action_verifier.py
"""Post-action verification interface for the agent ReAct loop."""

from __future__ import annotations

from typing import Awaitable, Callable

from fairlib.core.types import VerificationContext, VerificationResult

ActionVerifier = Callable[[VerificationContext], Awaitable[VerificationResult]]
"""An async callable from VerificationContext to VerificationResult.

The agent awaits it once for each successful tool outcome, before the
observation is committed to the session log. It returns a VerificationResult
with str feedback, and one that cannot verify refuses with a FairlibError.
"""
