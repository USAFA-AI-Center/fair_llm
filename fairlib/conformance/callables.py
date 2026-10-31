# <NOT_REVIEWED>
"""The shared arm of a callable contract's suite.

A contract that is one stateless operation is a callable. The arm proves what
every such contract asks: it can be called, it binds the contract's arguments,
it is awaitable when the contract is async, it returns the contract's type,
its failure is typed, and it does not hold the event loop. A callable's own
case type adds its semantic rows after these.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional, Tuple, Union, cast

from fairlib.conformance._bounded import close_stray, largest_loop_gap, loop_cooperation
from fairlib.conformance._report import CheckStatus, ConformanceFinding
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    answered,
    blew_the_bound,
    bound,
    failure_text,
    start,
    touch,
)
from fairlib.core.errors import FairlibError
from fairlib.core.limits import exact_isinstance, type_name

_Subject = Callable[..., object]


@dataclass(frozen=True, kw_only=True)
class CallableCase(ConformanceCase[_Subject]):
    """A callable to check.

    failing_arguments are positional arguments the callable must refuse with
    a FairlibError; with None, whether its failure is typed is not observed.
    """

    failing_arguments: Optional[Tuple[object, ...]] = None


@dataclass(frozen=True, kw_only=True)
class CallableContract:
    """What the arm needs to know about one callable contract.

    arguments are positional samples the contract accepts, returns is the
    type its answer must really be, and asynchronous says whether calling it
    gives an awaitable.
    """

    name: str
    arguments: Tuple[object, ...]
    returns: Union[type, Tuple[type, ...]]
    asynchronous: bool = True


def _passed(check: str, detail: str = "") -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.PASSED, detail)


def _failed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.FAILED, detail)


def _not_applicable(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.NOT_APPLICABLE, detail)


def _not_observed(check: str, detail: str) -> ConformanceFinding:
    return ConformanceFinding(check, CheckStatus.NOT_OBSERVED, detail)


async def _answer(
    contract: CallableContract,
    case: CallableCase,
    subject: _Subject,
    arguments: Tuple[object, ...],
) -> object:
    """The callable's answer to arguments, awaited only under an async contract."""
    if contract.asynchronous:
        return await answered(case, lambda: subject(*arguments))
    return await touch(case, lambda: subject(*arguments))


def _is_callable(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "is_callable"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        if not callable(subject):
            shown = await touch(case, lambda: type_name(subject))
            return _failed(check, f"make returned a {shown}")
        return _passed(check)

    return Check(name=check, duty=contract.name, run=run)


def _binds(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "binds_the_contract_arguments"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        def bind() -> str:
            signature = inspect.signature(subject)
            signature.bind(*contract.arguments)
            return str(signature)

        try:
            return _passed(check, await touch(case, bind))
        except ValueError:
            return _not_observed(check, "the callable publishes no signature to read")
        except TypeError as exc:
            return _failed(check, await failure_text(case, exc))

    return Check(name=check, duty=contract.name, run=run)


def _awaitable(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "awaitable_when_async"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        if not contract.asynchronous:
            return _not_applicable(check, "the contract is synchronous")

        def started_awaitable() -> bool:
            started = subject(*contract.arguments)
            is_awaitable = inspect.isawaitable(started)
            close_stray(started)
            return is_awaitable

        if not await touch(case, started_awaitable):
            return _failed(check, "calling it did not give an awaitable")
        return _passed(check)

    return Check(name=check, duty=contract.name, run=run)


def _returns(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "returns_the_contract_type"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        try:
            answer = await _answer(contract, case, subject, contract.arguments)
        except Exception as exc:
            return _failed(check, f"the call raised {await failure_text(case, exc)}")
        close_stray(answer)
        shown = await touch(case, lambda: type_name(answer))
        if not exact_isinstance(answer, contract.returns):
            return _failed(check, f"it returned a {shown}")
        return _passed(check, f"it returned a {shown}")

    return Check(name=check, duty=contract.name, run=run)


def _failure(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "failure_is_typed"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        arguments = case.failing_arguments
        if arguments is None:
            return _not_observed(check, "the case gives no failing_arguments")
        try:
            answer = await _answer(contract, case, subject, arguments)
        except Exception as exc:
            shown = await failure_text(case, exc)
            if blew_the_bound(exc):
                return _failed(check, f"{shown}, which refuses nothing")
            if exact_isinstance(exc, FairlibError):
                return _passed(check, f"refused with {shown}")
            return _failed(check, f"it raised {shown}, not a FairlibError")
        close_stray(answer)
        shown = await touch(case, lambda: type_name(answer))
        return _failed(check, f"failing_arguments returned a {shown}")

    return Check(name=check, duty=contract.name, run=run)


def _cooperates(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "cooperates_with_the_loop"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        if not contract.asynchronous:
            return _not_applicable(check, "the contract is synchronous")
        # Started off the loop, so a body that blocks before its first await
        # costs a thread rather than the loop; the measure is of the await.
        started = await start(case, lambda: subject(*contract.arguments))
        if not await touch(case, lambda: inspect.isawaitable(started)):
            return _not_observed(check, "calling it did not give an awaitable")
        try:
            gap = await largest_loop_gap(bound(case, cast(Awaitable[object], started)))
        except Exception as exc:
            return _failed(check, f"the call raised {await failure_text(case, exc)}")
        return loop_cooperation(check, "the call", gap)

    return Check(name=check, duty=contract.name, run=run)


def callable_suite(
    contract: CallableContract,
    semantic: Tuple[Check[CallableCase, _Subject], ...] = (),
) -> Suite[CallableCase, _Subject]:
    """The suite of one callable contract: the shared arm, then its semantic rows."""
    arm = (
        _is_callable(contract),
        _binds(contract),
        _awaitable(contract),
        _returns(contract),
        _failure(contract),
        _cooperates(contract),
    )
    return Suite(interface=contract.name, checks=arm + semantic, fresh=False)


__all__ = ["CallableCase", "CallableContract", "callable_suite"]
