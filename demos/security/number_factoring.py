# <REVIEWED_APPROVED>
# demos/security/number_factoring.py
"""
An application's own compute, registered as an entry point a bounded child may call.

Overview:
    factor_largest_number reads the largest whole number written in a piece
    of text and factors it into primes by trial division. Trial division is
    quick for a small number and grows with the square root of the number's
    largest prime factor, so a large prime keeps it busy far longer than any
    sensible CPU bound allows. Text that holds no number is refused with
    NoNumberError. The bounded_entry_point decorator registers the function,
    and JsonValue types its argument and its return, the plain JSON data that
    crosses the process boundary. The module holds no sandbox code: the
    security manager starts the child, applies the bounds and reports the
    outcome.

Used by:
    - demos/security/demo_bounded_entry_point.py
    The bounded child imports the entry point by its module path, so the
    demo names it as demos.security.number_factoring:factor_largest_number.
"""

from __future__ import annotations

import re

from fairlib import JsonValue, bounded_entry_point

# A whole number as people write it: digits, optionally grouped by commas.
NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+|\d+")


class NoNumberError(Exception):
    """The text given to factor_largest_number holds no whole number."""


@bounded_entry_point
def factor_largest_number(text: JsonValue) -> JsonValue:
    """Factor the largest whole number in text into primes, smallest first."""
    if not isinstance(text, str):
        raise NoNumberError(f"Expected text, got a {type(text).__name__}.")
    numbers = [int(match.replace(",", "")) for match in NUMBER.findall(text)]
    if not numbers:
        raise NoNumberError(f"The text holds no whole number to factor: {text!r}")
    number = max(numbers)
    factors: list[JsonValue] = []
    remaining = number
    divisor = 2
    while divisor * divisor <= remaining:
        while remaining % divisor == 0:
            factors.append(divisor)
            remaining //= divisor
        divisor += 1 if divisor == 2 else 2
    if remaining > 1:
        factors.append(remaining)
    return {"number": number, "factors": factors}
