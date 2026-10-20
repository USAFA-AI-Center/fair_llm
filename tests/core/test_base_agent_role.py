# <NOT_REVIEWED>
"""BaseAgent: role_description, and the run scope every subclass's arun runs in."""

import asyncio
import inspect

import pytest

from fairlib.core.base_agent import BaseAgent
from fairlib.core.generation_options import current_generation_options


class _Agent(BaseAgent):
    async def arun(self, user_input, **kwargs):
        return ""


class _DerivedDefault(_Agent):
    def _default_role_description(self) -> str:
        return "Derived role."


def test_an_unset_role_reads_the_base_default():
    assert _Agent().role_description == "An AI agent."


def test_a_set_role_wins_and_none_returns_to_the_default():
    agent = _DerivedDefault()
    assert agent.role_description == "Derived role."
    agent.role_description = "Set role."
    assert agent.role_description == "Set role."
    agent.role_description = None
    assert agent.role_description == "Derived role."


def test_an_empty_role_is_a_set_value():
    agent = _DerivedDefault()
    agent.role_description = ""
    assert agent.role_description == ""


# Every subclass's arun runs inside the run's generation options scope.


class _NoKeyword(BaseAgent):
    async def arun(self, user_input, *, resume=False):
        return dict(current_generation_options())


class _DeclaresAndIgnores(BaseAgent):
    async def arun(self, user_input, *, resume=False, generation_options=None):
        return dict(current_generation_options())


class _Child(_NoKeyword):
    async def arun(self, user_input, *, resume=False):
        return await super().arun(user_input, resume=resume)


def _run(agent, **kwargs):
    return asyncio.run(agent.arun("go", **kwargs))


def test_an_arun_without_the_keyword_still_carries_the_options():
    assert _run(_NoKeyword(), generation_options={"seed": 7}) == {"seed": 7}


def test_an_arun_that_declares_and_ignores_the_keyword_still_carries():
    assert _run(_DeclaresAndIgnores(), generation_options={"temperature": 0}) == {
        "temperature": 0
    }


def test_a_subclass_of_a_subclass_is_wrapped_and_still_carries():
    assert _run(_Child(), generation_options={"seed": 3}) == {"seed": 3}
    assert current_generation_options() == {}


def test_the_wrapped_arun_keeps_the_written_signature():
    assert (
        str(inspect.signature(_NoKeyword.arun)) == "(self, user_input, *, resume=False)"
    )
    assert "generation_options" in str(inspect.signature(_DeclaresAndIgnores.arun))


def test_a_non_coroutine_arun_is_left_unwrapped_and_no_class_is_refused():
    def plain(self, user_input, **kwargs):
        return "sync"

    class _Plain(BaseAgent):
        arun = plain  # type: ignore[assignment]

    assert _Plain.arun is plain


def test_an_option_outside_the_vocabulary_is_refused_before_the_body_runs():
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="provider-neutral"):
        _run(_NoKeyword(), generation_options={"extra_headers": {}})


class _PositionalOptions(BaseAgent):
    async def arun(self, user_input, generation_options=None):
        return dict(current_generation_options()), generation_options


class _ForwardsKwargs(BaseAgent):
    async def arun(self, user_input, **kwargs):
        return dict(current_generation_options()), dict(kwargs)


def test_options_passed_by_position_set_the_scope_once():
    scope, given = asyncio.run(_PositionalOptions().arun("go", {"seed": 5}))
    assert scope == {"seed": 5}
    assert given == {"seed": 5}


def test_options_passed_by_keyword_reach_a_positional_parameter():
    scope, given = asyncio.run(
        _PositionalOptions().arun("go", generation_options={"seed": 6})
    )
    assert scope == {"seed": 6}
    assert given == {"seed": 6}


def test_a_kwargs_arun_sees_no_generation_options_it_was_not_given():
    scope, given = asyncio.run(_ForwardsKwargs().arun("go"))
    assert (scope, given) == ({}, {})
    scope, given = asyncio.run(
        _ForwardsKwargs().arun("go", generation_options={"seed": 2})
    )
    assert scope == {"seed": 2}
    assert given == {"generation_options": {"seed": 2}}


def test_an_arun_whose_signature_cannot_be_read_is_refused_at_class_definition(
    monkeypatch,
):
    from fairlib.core import base_agent
    from fairlib.core.errors import ConfigurationError

    def unreadable(function):
        raise ValueError("no signature")

    monkeypatch.setattr(base_agent.inspect, "signature", unreadable)
    with pytest.raises(ConfigurationError, match="cannot be read"):

        class _Unreadable(BaseAgent):
            async def arun(self, user_input):
                return None
