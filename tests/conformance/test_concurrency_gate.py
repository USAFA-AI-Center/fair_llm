# <NOT_REVIEWED>
"""ConcurrencyGate: holders on threads and on several event loops share one bounded gate."""

import asyncio
import threading
import time
from typing import List

import pytest

from fairlib.conformance import CheckStatus, ConcurrencyGate
from fairlib.core.errors import ConfigurationError
from tests.conformance.test_chat_model_conformance import (
    ConformingFakeModel,
    _concurrent,
)


def _hold_on_threads(gate: ConcurrencyGate, count: int) -> List[threading.Thread]:
    def _holder() -> None:
        with gate.hold():
            pass

    threads = [threading.Thread(target=_holder) for _ in range(count)]
    for thread in threads:
        thread.start()
    return threads


async def _ahold(gate: ConcurrencyGate) -> None:
    async with gate.ahold():
        pass


def test_a_gate_that_never_fills_expires_after_its_bounded_wait():
    gate = ConcurrencyGate(2, wait_seconds=0.2)
    started = time.monotonic()
    with gate.hold():
        pass
    assert time.monotonic() - started < 2.0
    assert gate.expired is True
    assert gate.opened is False
    assert gate.peak == 1


def test_tasks_on_one_loop_open_the_gate_together():
    gate = ConcurrencyGate(16, wait_seconds=5.0)

    async def main() -> None:
        await asyncio.gather(*(_ahold(gate) for _ in range(16)))

    started = time.monotonic()
    asyncio.run(main())
    # The last holder in wakes the others at once, not at their wait's end.
    assert time.monotonic() - started < 2.5
    assert gate.opened is True
    assert gate.expired is False
    assert gate.peak == 16


def test_tasks_on_sixty_four_loops_open_the_gate_together():
    gate = ConcurrencyGate(64, wait_seconds=5.0)
    threads = [
        threading.Thread(target=lambda: asyncio.run(_ahold(gate))) for _ in range(64)
    ]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10.0)
    assert not any(thread.is_alive() for thread in threads)
    assert time.monotonic() - started < 2.5
    assert gate.opened is True
    assert gate.expired is False
    assert gate.peak == 64


def test_threads_and_tasks_open_one_gate_together():
    gate = ConcurrencyGate(16, wait_seconds=5.0)
    started = time.monotonic()
    threads = _hold_on_threads(gate, 8)

    async def main() -> None:
        await asyncio.gather(*(_ahold(gate) for _ in range(8)))

    asyncio.run(main())
    for thread in threads:
        thread.join(10.0)
    assert time.monotonic() - started < 2.5
    assert gate.opened is True
    assert gate.expired is False
    assert gate.peak == 16


def test_expiry_wakes_task_holders_on_every_loop():
    gate = ConcurrencyGate(100, wait_seconds=0.3)

    async def two_holders() -> None:
        await asyncio.gather(_ahold(gate), _ahold(gate))

    threads = [
        threading.Thread(target=lambda: asyncio.run(two_holders())) for _ in range(4)
    ]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10.0)
    assert not any(thread.is_alive() for thread in threads)
    assert time.monotonic() - started < 5.0
    assert gate.expired is True
    assert gate.opened is False
    assert gate.peak == 8


def test_a_holder_cancelled_before_the_gate_opens_leaves_no_waiter():
    gate = ConcurrencyGate(2, wait_seconds=0.5)

    async def cancelled_holder() -> None:
        task = asyncio.create_task(_ahold(gate))
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    # The holder's loop is closed once asyncio.run returns.
    asyncio.run(cancelled_holder())
    assert gate._waiters == []
    # The cancelled holder left the count, so one more holder alone does
    # not open the gate, and its expiry releases nothing that has gone.
    with gate.hold():
        pass
    assert gate.opened is False
    assert gate.expired is True
    assert gate.peak == 1


def test_a_holder_that_leaves_and_comes_back_does_not_open_the_gate():
    gate = ConcurrencyGate(2, wait_seconds=0.3)

    async def main() -> None:
        first = asyncio.create_task(_ahold(gate))
        await asyncio.sleep(0.05)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        await _ahold(gate)

    asyncio.run(main())
    assert gate.opened is False
    assert gate.expired is True
    assert gate.peak == 1


def test_a_concurrency_gate_hook_that_never_holds_is_a_finding():
    import contextlib

    @contextlib.contextmanager
    def ignores_the_gate(gate: ConcurrencyGate):
        yield

    finding = _concurrent(ConformingFakeModel(), concurrency_gate=ignores_the_gate)
    assert finding.status is CheckStatus.FAILED
    assert "only 0 of 64 ainvoke calls were in flight together" in finding.detail


@pytest.mark.parametrize(
    "target", [0, -1, True, 1.5, "2"], ids=["zero", "negative", "bool", "float", "str"]
)
def test_a_target_that_is_not_a_positive_int_is_refused(target):
    with pytest.raises(ConfigurationError, match="target"):
        ConcurrencyGate(target)


@pytest.mark.parametrize(
    "wait_seconds",
    [0, -1.0, float("nan"), float("inf"), True, "1"],
    ids=["zero", "negative", "nan", "inf", "bool", "str"],
)
def test_a_wait_that_is_not_a_positive_finite_number_is_refused(wait_seconds):
    with pytest.raises(ConfigurationError, match="wait_seconds"):
        ConcurrencyGate(2, wait_seconds=wait_seconds)


def test_a_thread_holder_interrupted_while_waiting_leaves_the_count():
    class _Interrupted(threading.Condition):
        def wait(self, timeout=None):
            raise KeyboardInterrupt

    gate = ConcurrencyGate(2, wait_seconds=5.0)
    gate._condition = _Interrupted()
    with pytest.raises(KeyboardInterrupt):
        with gate.hold():
            pass
    assert gate._inside == 0
    assert gate.peak == 1
    assert gate.opened is False
