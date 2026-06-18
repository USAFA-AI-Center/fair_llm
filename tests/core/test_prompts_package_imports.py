from fairlib.core.capabilities import AgentCapability as CapabilitySurfaceAgentCapability
from fairlib.core.message import Message
from fairlib.core.prompts import (
    AgentCapability,
    DateContextMixin,
    DelegationExample,
    EnhancedWorkerInstruction,
    Example,
    FormatInstruction,
    History,
    ManagerPromptBuilder,
    PromptBuilder,
    PromptItem,
    RoleDefinition,
    StrictFormatInstruction,
    ToolInstruction,
    WorkerInstruction,
)
from fairlib.modules.memory.history import History as MemorySurfaceHistory


def test_prompts_package_preserves_legacy_public_import_surface():
    assert issubclass(RoleDefinition, PromptItem)
    assert issubclass(ToolInstruction, PromptItem)
    assert issubclass(WorkerInstruction, PromptItem)
    assert issubclass(FormatInstruction, PromptItem)
    assert issubclass(Example, PromptItem)
    assert issubclass(StrictFormatInstruction, FormatInstruction)
    assert issubclass(DelegationExample, Example)
    assert issubclass(EnhancedWorkerInstruction, WorkerInstruction)
    assert PromptBuilder.__name__ == "PromptBuilder"
    assert ManagerPromptBuilder.__name__ == "ManagerPromptBuilder"
    assert DateContextMixin.get_current_date_context()["current_date"]


def test_relocated_history_and_capability_remain_available_from_prompts():
    assert History is MemorySurfaceHistory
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
        "ManagerPromptBuilder",
    ]:
        assert name in namespace
