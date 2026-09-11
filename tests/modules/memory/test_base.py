# tests/modules/memory/test_base.py
from unittest.mock import MagicMock

import pytest

from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.message import Message
from fairlib.modules.memory.base import LongTermMemory, WorkingMemory


@pytest.fixture
def mock_components():
    """A pytest fixture to create all the mocks needed for the agent."""
    return {"vector_store": MagicMock(spec=AbstractVectorStore)}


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


class MockVectorStore(AbstractVectorStore):
    def __init__(self):
        self.documents = []

    def similarity_search(self, query, k=5, *, metadata_filter=None, **kwargs):
        if metadata_filter:
            return [
                doc
                for doc in self.documents
                if all(
                    doc.metadata.get(key) == value
                    for key, value in metadata_filter.items()
                )
            ][0:k]
        return self.documents[0:k]

    def add_documents(self, documents):
        self.documents.extend(documents)


def test_LongTermMemory(mock_components):
    memory = LongTermMemory(MockVectorStore())

    # test three cases of add document
    memory.add_document("this is a string")
    memory.add_document(["this is one string in a list"])
    memory.add_document(
        ["this is a string in a list", "this is a second string in a list"]
    )

    assert len(memory.retrieve_relevant_chunks("test", top_k=2)) == 2


def test_working_memory_preserves_pinned_on_trim():
    """A8: pinned messages survive WorkingMemory overflow trim."""
    memory = WorkingMemory(max_size=3)
    memory.add_message(Message(role="system", content="sys"))
    memory.add_message(
        Message(role="user", content="PINNED_SECRET", importance="pinned")
    )
    memory.add_message(Message(role="assistant", content="ack"))
    memory.add_message(Message(role="user", content="newer"))
    contents = [m.content for m in memory.get_history()]
    assert "PINNED_SECRET" in contents
    assert len(memory.get_history()) <= 3


def test_working_memory_max_size_one_pinned_flood_stays_bounded():
    """SYN-06: budget==0 must not use pinned[-0:] (full-slice) growth."""
    memory = WorkingMemory(max_size=1)
    for i in range(6):
        memory.add_message(
            Message(role="user", content=f"pin-{i}", importance="pinned")
        )
    assert len(memory.get_history()) == 1
    assert memory.get_history()[0].content == "pin-0"
