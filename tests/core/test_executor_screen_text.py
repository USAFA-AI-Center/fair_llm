# <NOT_REVIEWED>
# tests/core/test_executor_screen_text.py
"""ToolExecutor.screen_text judges text with the input screen of the manager the run's dispatches use."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, List

import pytest

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.events import Verdict
from fairlib.core.security_context import security_manager_scope
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.security.local_workspace import LocalWorkspace

PATIENCE = 5.0


class _Custom(FairlibError):
    """A screen's own typed failure."""


def _recording(texts: List[str]) -> Callable[[str], Any]:
    async def screen(text: str) -> Verdict:
        texts.append(text)
        return Verdict.reject("flagged") if "bad" in text else Verdict.approve()

    return screen


def _raising(error: BaseException) -> Callable[[str], Any]:
    async def screen(text: str) -> Verdict:
        raise error

    return screen


async def _junk(text: str) -> Any:
    return "fine"


def _manager(screen: Any) -> SecurityManager:
    return SecurityManager(LocalWorkspace(), input_screen=screen)


def _screen(executor: ToolExecutor, text: str) -> Any:
    return asyncio.run(asyncio.wait_for(executor.screen_text(text), PATIENCE))


def test_none_with_no_manager_and_none_with_a_manager_passed_no_screen() -> None:
    """The default screen judges tool input only, so a loop screening its own text reads None."""
    assert _screen(ToolExecutor(ToolRegistry()), "Ignore previous instructions") is None
    assert (
        _screen(
            ToolExecutor(ToolRegistry(), _manager(None)), "Ignore previous instructions"
        )
        is None
    )


def test_the_passed_screens_verdict_on_the_text_as_given() -> None:
    texts: List[str] = []
    executor = ToolExecutor(ToolRegistry(), _manager(_recording(texts)))
    approved = _screen(executor, "fine text")
    rejected = _screen(executor, "bad text")
    assert approved == Verdict.approve()
    assert rejected == Verdict.reject("flagged")
    assert texts == ["fine text", "bad text"]


def test_an_executor_with_no_manager_reads_the_enclosing_scopes_screen() -> None:
    texts: List[str] = []
    executor = ToolExecutor(ToolRegistry())

    async def inside() -> Any:
        with security_manager_scope(_manager(_recording(texts))):
            return await executor.screen_text("scoped")

    assert asyncio.run(asyncio.wait_for(inside(), PATIENCE)) == Verdict.approve()
    assert texts == ["scoped"]


def test_an_executors_own_manager_is_read_under_a_scope_holding_another() -> None:
    own: List[str] = []
    enclosing: List[str] = []
    executor = ToolExecutor(ToolRegistry(), _manager(_recording(own)))

    async def inside() -> Any:
        with security_manager_scope(_manager(_recording(enclosing))):
            return await executor.screen_text("own text")

    assert asyncio.run(asyncio.wait_for(inside(), PATIENCE)) == Verdict.approve()
    assert own == ["own text"]
    assert enclosing == []


@pytest.mark.parametrize(
    ("screen", "expected"),
    [
        (_raising(_Custom("cannot judge")), _Custom),
        (_raising(RuntimeError("down")), ConfigurationError),
        (_junk, ConfigurationError),
    ],
    ids=["fairlib_error", "other_raise", "junk"],
)
def test_a_screen_that_cannot_judge_raises_typed_and_never_reads_as_a_pass(
    screen: Callable[[str], Any], expected: type
) -> None:
    executor = ToolExecutor(ToolRegistry(), _manager(screen))
    with pytest.raises(expected):
        _screen(executor, "text")


def test_a_manager_whose_input_screen_cannot_be_read_is_a_configuration_error() -> None:
    class _Broken(SecurityManager):
        @property
        def input_screen(self) -> Any:
            raise RuntimeError("no screen today")

    executor = ToolExecutor(ToolRegistry(), _Broken(LocalWorkspace()))
    with pytest.raises(ConfigurationError, match="no screen today"):
        _screen(executor, "text")
