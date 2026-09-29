"""BaseAgent.role_description: a set value wins, unset reads the agent's default."""

from fairlib.core.base_agent import BaseAgent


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
