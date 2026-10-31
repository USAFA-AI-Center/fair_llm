# <NOT_REVIEWED>
"""The shared arm of a callable contract's suite.

A contract that is one stateless operation is a callable. The arm proves what
every such contract asks: it can be called, it binds the contract's arguments,
it is awaitable, it returns the contract's type, its failure is typed, and it
does not hold the event loop. A callable's own
case type adds its semantic rows after these.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

from fairlib.conformance._bounded import close_stray
from fairlib.conformance._report import (
    ConformanceFinding,
    failed,
    not_observed,
    passed,
)
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    answered,
    failure_text,
    members_cooperate,
    touch,
    typed_refusal,
)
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

    arguments are positional samples the contract accepts, and returns is the
    type its answer must really be. Calling a callable gives an awaitable.
    """

    name: str
    arguments: Tuple[object, ...]
    returns: Union[type, Tuple[type, ...]]


def _is_callable(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "is_callable"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        if not callable(subject):
            shown = await touch(case, lambda: type_name(subject))
            return failed(check, f"make returned a {shown}")
        return passed(check)

    return Check(name=check, duty=contract.name, run=run)


def _binds(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "binds_the_contract_arguments"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        def bind() -> str:
            signature = inspect.signature(subject)
            signature.bind(*contract.arguments)
            return str(signature)

        try:
            return passed(check, await touch(case, bind))
        except ValueError:
            return not_observed(check, "the callable publishes no signature to read")
        except TypeError as exc:
            return failed(check, await failure_text(case, exc))

    return Check(name=check, duty=contract.name, run=run)


def _awaitable(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "gives_an_awaitable"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        def started_awaitable() -> bool:
            started = subject(*contract.arguments)
            is_awaitable = inspect.isawaitable(started)
            close_stray(started)
            return is_awaitable

        if not await touch(case, started_awaitable):
            return failed(check, "calling it did not give an awaitable")
        return passed(check)

    return Check(name=check, duty=contract.name, run=run)


def _returns(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "returns_the_contract_type"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        try:
            answer = await answered(case, lambda: subject(*contract.arguments))
        except Exception as exc:
            return failed(check, f"the call raised {await failure_text(case, exc)}")
        close_stray(answer)
        shown = await touch(case, lambda: type_name(answer))
        if not exact_isinstance(answer, contract.returns):
            return failed(check, f"it returned a {shown}")
        return passed(check, f"it returned a {shown}")

    return Check(name=check, duty=contract.name, run=run)


def _failure(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "failure_is_typed"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        arguments = case.failing_arguments
        if arguments is None:
            return not_observed(check, "the case gives no failing_arguments")
        try:
            answer = await answered(case, lambda: subject(*arguments))
        except Exception as exc:
            return await typed_refusal(case, check, "it", exc)
        close_stray(answer)
        shown = await touch(case, lambda: type_name(answer))
        return failed(check, f"failing_arguments returned a {shown}")

    return Check(name=check, duty=contract.name, run=run)


def _cooperates(contract: CallableContract) -> Check[CallableCase, _Subject]:
    check = "cooperates_with_the_loop"

    async def run(case: CallableCase, subject: _Subject) -> ConformanceFinding:
        return await members_cooperate(
            case, check, (("the call", lambda: subject(*contract.arguments)),)
        )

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
