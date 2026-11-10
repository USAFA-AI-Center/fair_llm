# <NOT_REVIEWED>
# fairlib/core/interfaces/validator.py
"""The final-answer validation contract of the agent's retry loop."""

from __future__ import annotations

from typing import Awaitable, Callable

from fairlib.core.events import Verdict

Validator = Callable[[str], Awaitable[Verdict]]
"""An async callable that judges a run's final answer, handed to SimpleAgent.arun.

It reads the answer's text and returns a Verdict: Verdict.approve() to accept it,
or Verdict.reject(feedback) to have the model try again, with str feedback saying
why so the retry has context. One that cannot judge refuses with a FairlibError.
"""
