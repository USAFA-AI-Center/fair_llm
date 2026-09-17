import pytest

from fairlib.core.base_agent import BaseAgent
from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import ConfigurationError
from fairlib.core.message import Message
from fairlib.core.session import JsonSessionStore, SessionRegistry, SessionStatus
from fairlib.modules.memory.base import WorkingMemory
from fairlib.utils.response_pool import ResponsePool


class _CheckpointAgent(BaseAgent):
    async def arun(self, user_input):
        return str(user_input)


def test_response_pool_cycles_deterministically_and_renders():
    pool = ResponsePool(["First {name}", "Second {name}"])

    assert pool.render(name="A") == "First A"
    assert pool.render(name="B") == "Second B"
    assert pool.render(name="C") == "First C"

    state = pool.state()
    other = ResponsePool(["First {name}", "Second {name}"])
    other.load_state(state)
    assert other.render(name="D") == pool.render(name="D")


def test_checkpoint_rewinds_by_truncating_history(tmp_path):
    agent = _CheckpointAgent()
    agent.memory = WorkingMemory(max_size=10)
    agent.memory.add_message(Message(role="user", content="one"))
    checkpoint = agent.save_state(
        tmp_path / "checkpoint.json", metadata={"label": "after-one"}
    )
    agent.memory.add_message(Message(role="assistant", content="two"))

    assert len(agent.memory.history) == 2
    loaded = agent.load_state(tmp_path / "checkpoint.json")

    assert loaded.history_length == checkpoint.history_length == 1
    assert [m.content for m in agent.memory.history] == ["one"]


def test_checkpoint_migrates_legacy_position_shape():
    checkpoint = AgentCheckpoint.from_dict({"position": 3, "metadata": {"old": True}})

    assert checkpoint.history_length == 3
    assert checkpoint.metadata == {"old": True}


def test_json_session_store_roundtrip_and_registry_recovery(tmp_path):
    store = JsonSessionStore(tmp_path)
    original = _CheckpointAgent()
    original.memory = WorkingMemory(max_size=10)
    original.memory.add_message(
        Message(role="user", content="persist me", metadata={"k": "v"})
    )
    cp = original.save_state(metadata={"tag": "anchor"})

    store.save_agent("session-1", original, metadata={"owner": "test"})
    assert store.list_sessions() == ["session-1"]

    recovered = _CheckpointAgent()
    recovered.memory = WorkingMemory(max_size=10)
    registry = SessionRegistry(store)
    record = registry.recover("session-1", recovered)

    assert record.metadata == {"owner": "test"}
    assert record.checkpoints[0].checkpoint_id == cp.checkpoint_id
    assert recovered.memory.history[0].content == "persist me"
    assert recovered.memory.history[0].metadata == {"k": "v"}


def test_json_session_store_rejects_lossy_session_id(tmp_path):
    store = JsonSessionStore(tmp_path)
    with pytest.raises(ConfigurationError, match="session_id may only contain"):
        store.save("tenant/a", [])
    with pytest.raises(ConfigurationError, match="session_id may only contain"):
        store._path("tenant?a")


def test_json_session_store_rejects_mismatched_stored_id(tmp_path):
    store = JsonSessionStore(tmp_path)
    store.save("session-a", [])
    path = store._path("session-a")
    path.write_text(
        path.read_text(encoding="utf-8").replace("session-a", "session-b"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="mismatched"):
        store.load("session-a")


def test_json_session_store_search_and_interrupt_recovery(tmp_path):
    store = JsonSessionStore(tmp_path)
    agent = _CheckpointAgent()
    agent.memory = WorkingMemory(max_size=10)
    agent.memory.add_message(Message(role="user", content="algebra homework help"))
    store.save_agent(
        "math-session",
        agent,
        metadata={"topic": "algebra"},
        status=SessionStatus.RUNNING,
    )

    other = _CheckpointAgent()
    other.memory = WorkingMemory(max_size=10)
    other.memory.add_message(Message(role="user", content="biology lab report"))
    store.save_agent("bio-session", other, status=SessionStatus.COMPLETED)

    hits = store.search("algebra")
    assert len(hits) == 1
    assert hits[0].session_id == "math-session"

    recovered = store.recover_interrupted_sessions()
    assert len(recovered) == 1
    assert recovered[0].session_id == "math-session"
    assert recovered[0].status == SessionStatus.INTERRUPTED
    assert store.load("math-session").status == SessionStatus.INTERRUPTED


def test_an_enum_in_session_and_message_metadata_saves_as_its_value(tmp_path):
    from fairlib.core.events import SummarizationReason
    from fairlib.core.message import DoneReason

    store = JsonSessionStore(tmp_path)
    store.save(
        "s1",
        [Message(role="assistant", content="hi", metadata={"why": DoneReason.LENGTH})],
        metadata={"last": SummarizationReason.TOKEN_BUDGET_EXCEEDED},
    )
    record = store.load("s1")
    assert record.metadata == {"last": "token_budget_exceeded"}
    assert record.messages[0].metadata == {"why": "length"}
    assert [r.session_id for r in store.search("token_budget")] == ["s1"]


def test_an_enum_in_checkpoint_metadata_saves_as_its_value(tmp_path):
    import json

    from fairlib.core.events import SummarizationReason

    path = AgentCheckpoint(
        history_length=2,
        metadata={"reason": SummarizationReason.CAPABILITY_DENIED},
    ).save(tmp_path / "checkpoint.json")
    assert json.loads(path.read_text())["metadata"] == {"reason": "capability_denied"}
