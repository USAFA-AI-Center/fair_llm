# <NOT_REVIEWED>
# fairlib/core/interfaces/pricing.py
"""The pricing contract: what one model call costs in USD."""

from __future__ import annotations

from typing import Awaitable, Callable

from fairlib.core.message import Usage

Pricing = Callable[[Usage], Awaitable[float]]
"""An async callable that gives the USD price of a Usage, handed to CostBudget.

It answers with a finite float of 0 or more. Usage.model names the model when it
is known, so one callable can price several, and a count the usage does not carry
is None. The budget calls it with an estimate before a model call and with the
reported usage after it. One that cannot price refuses with a FairlibError. It
ends in bounded time.
"""
