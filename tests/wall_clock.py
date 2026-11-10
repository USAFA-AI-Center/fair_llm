# <NOT_REVIEWED>
# tests/wall_clock.py
"""A wall-clock bound for tests that pin a linear cost."""

import signal
from typing import Callable, TypeVar

_T = TypeVar("_T")


def within(seconds: float, call: Callable[[], _T]) -> _T:
    """call's result, or a failure when it runs longer than seconds.

    The bound is a SIGALRM timer, so a call that would run away fails the
    test instead of hanging it.
    """

    def expired(signum: int, frame: object) -> None:
        raise AssertionError(f"took longer than {seconds} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return call()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
