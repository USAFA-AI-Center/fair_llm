# <NOT_REVIEWED>
# tests/modules/memory/test_base.py

import pytest

from fairlib.core.message import Message
from fairlib.modules.memory.base import WorkingMemory


def test_WorkingMemory():
    """
    A test for the functions of working memory
    """

    memory = WorkingMemory(max_size=3)  # Limit history size

    test_system_message = Message(
        role="system",
        content="you are an expert proofreader, you must proofread this document for clarity and diction.",
    )
    test_user_message = Message(
        role="user",
        content="Examine this sentence for clarity: 'The quick brown fox jumps over the lazy dog'",
    )
    test_assistant_message = Message(
        role="assistant", content="No clarity issues were found with this sentence."
    )

    memory.add_message(test_system_message)
    memory.add_message(test_user_message)
    memory.add_message(test_assistant_message)

    assert memory.get_history() == [
        test_system_message,
        test_user_message,
        test_assistant_message,
    ]  # ensure messages are stored properly

    memory.add_message(test_user_message)

    assert len(memory.get_history()) == 3  # Ensure history trimming works

    memory.clear()

    assert len(memory.get_history()) == 0  # ensure history clears


@pytest.mark.parametrize("max_size", [0, 1, -1, True, 2.0, "2", None])
def test_working_memory_refuses_a_max_size_below_two_or_not_an_int(max_size):
    """A turn and its request are kept together, so the smallest history is two."""
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="WorkingMemory max_size"):
        WorkingMemory(max_size=max_size)


def test_working_memory_accepts_a_max_size_of_two():
    memory = WorkingMemory(max_size=2)
    for index in range(3):
        memory.add_message(Message(role="user", content=f"m{index}"))
    assert memory.max_size == 2
    assert len(memory.get_history()) <= 2
