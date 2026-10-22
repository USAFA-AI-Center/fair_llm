# <NOT_REVIEWED>
import pytest

from fairlib.core.capabilities import (
    AgentCapability as CapabilitySurfaceAgentCapability,
)
from fairlib.core.history import History as CoreSurfaceHistory
from fairlib.core.message import Message
from fairlib.core.prompts import (
    AgentCapability,
    Example,
    FormatInstruction,
    History,
    PromptBuilder,
    PromptItem,
    RoleDefinition,
    ToolInstruction,
    WorkerInstruction,
)


def test_prompts_package_preserves_legacy_public_import_surface():
    assert issubclass(RoleDefinition, PromptItem)
    assert issubclass(ToolInstruction, PromptItem)
    assert issubclass(WorkerInstruction, PromptItem)
    assert issubclass(FormatInstruction, PromptItem)
    assert issubclass(Example, PromptItem)
    assert PromptBuilder.__name__ == "PromptBuilder"


def test_relocated_history_and_capability_remain_available_from_prompts():
    assert History is CoreSurfaceHistory
    assert AgentCapability is CapabilitySurfaceAgentCapability

    rendered = History(
        [
            Message(role="user", content="hello"),
            Message(role="assistant", content="Thought: hi"),
        ]
    ).render()

    assert "User Request: hello" in rendered
    assert "Thought: hi" in rendered

    capability = AgentCapability(name="Worker", primary_function="Does work")
    instruction = capability.to_worker_instruction()
    assert instruction.render() == "- Worker: Does work"


def test_prompt_package_star_import_uses_expected_all():
    namespace = {}
    exec("from fairlib.core.prompts import *", namespace)
    for name in [
        "PromptBuilder",
        "PromptItem",
        "RoleDefinition",
        "ToolInstruction",
        "WorkerInstruction",
        "FormatInstruction",
        "Example",
        "History",
        "AgentCapability",
    ]:
        assert name in namespace


def test_the_date_helper_is_not_exported():
    import fairlib.core.prompts as prompts

    assert "DateContextMixin" not in prompts.__all__
    with pytest.raises(ImportError):
        exec("from fairlib.core.prompts import DateContextMixin", {})
    with pytest.raises(ImportError):
        exec("from fairlib.core.prompts.items import DateContextMixin", {})


def test_the_rag_prompts_module_is_gone():
    import importlib.util

    assert importlib.util.find_spec("fairlib.utils.rag_prompts") is None
