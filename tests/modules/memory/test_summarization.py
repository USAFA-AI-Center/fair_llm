# tests/modules/memory/test_summarization.py
import pytest

import fairlib.modules.memory.summarization as summ_mod
from fairlib.core.message import Message


class _FakeLLM:
    """
    Minimal async chat model double:
    - captures the last prompt (list[Message])
    - returns a Message with predictable content
    """
    def __init__(self, response_text="This is a concise summary."):
        self.response_text = response_text
        self.calls = 0
        self.last_prompt = None

    async def ainvoke(self, prompt):
        self.calls += 1
        self.last_prompt = prompt
        return Message(role="assistant", content=self.response_text)


def _mk_msgs(n_user_assistant_pairs=6):
    """
    Create a conversation with a leading system message + alternating user/assistant.
    Total length = 1 + 2 * n_user_assistant_pairs
    """
    msgs = [Message(role="system", content="Starting user/assistant message turns.")]
    for i in range(n_user_assistant_pairs):
        msgs.append(Message(role="user", content=f"U{i+1}"))
        msgs.append(Message(role="assistant", content=f"A{i+1}"))
    return msgs


def test_init_validation_error():
    fake_llm = _FakeLLM()
    with pytest.raises(ValueError):
        summ_mod.SummarizingMemory(fake_llm, max_history_length=5, messages_to_keep_at_end=5)
    with pytest.raises(ValueError):
        summ_mod.SummarizingMemory(fake_llm, max_history_length=5, messages_to_keep_at_end=6)


def test_add_and_clear():
    mem = summ_mod.SummarizingMemory(_FakeLLM(), max_history_length=10, messages_to_keep_at_end=4)
    m1 = Message(role="user", content="hi")
    m2 = Message(role="assistant", content="hello")
    mem.add_message(m1)
    mem.add_message(m2)
    assert mem.get_history() == [m1, m2]  # under limit, returns history as-is
    mem.clear()
    assert mem.get_history() == []


def test_get_history_under_limit_sync_does_not_summarize():
    fake_llm = _FakeLLM()
    mem = summ_mod.SummarizingMemory(fake_llm, max_history_length=10, messages_to_keep_at_end=4)
    msgs = _mk_msgs(n_user_assistant_pairs=3)  # total 7 messages (< 10)
    for m in msgs:
        mem.add_message(m)

    out = mem.get_history()
    assert out == msgs  # exact same list contents
    assert fake_llm.calls == 0  # sync path under limit should not call LLM


#TODO:: refactor when sync is fully implemented!
def test_get_history_over_limit_sync_returns_placeholder_and_does_not_mutate_internal_history(capsys):
    fake_llm = _FakeLLM()
    mem = summ_mod.SummarizingMemory(fake_llm, max_history_length=6, messages_to_keep_at_end=2)

    msgs = _mk_msgs(n_user_assistant_pairs=4)  # total 9 messages (> 6)
    for m in msgs:
        mem.add_message(m)

    out = mem.get_history()

    assert len(out) == 1 + 1 + 2

    # 1) First message preserved

    assert out[0] is msgs[0]
    assert out[1].role == "system" and out[1].content == "...summary..."
    assert out[-2:] == msgs[-2:]  # last N intact

    # Internal history is NOT mutated by sync get_history()
    assert len(mem.history) == len(msgs) == 9

    # Optional: verify the warning print happened
    captured = capsys.readouterr()
    assert "sync mode is not fully implemented" in captured.out


@pytest.mark.asyncio
async def test_aget_history_under_limit_async_does_not_call_llm():
    fake_llm = _FakeLLM()
    mem = summ_mod.SummarizingMemory(fake_llm, max_history_length=8, messages_to_keep_at_end=3)

    msgs = _mk_msgs(n_user_assistant_pairs=3)  # 7 total
    for m in msgs:
        mem.add_message(m)

    out = await mem.aget_history()
    assert out == msgs
    assert fake_llm.calls == 0


@pytest.mark.asyncio
async def test_aget_history_over_limit_summarizes_and_formats_correctly():
    fake_llm = _FakeLLM(response_text="Summary of middle turns.")
    mem = summ_mod.SummarizingMemory(fake_llm, max_history_length=6, messages_to_keep_at_end=2)
    msgs = _mk_msgs(n_user_assistant_pairs=4)  # total 9
    for m in msgs:
        mem.add_message(m)

    out = await mem.aget_history()

    assert out[0] is msgs[0]
    # 2) Middle is summary system message with wrapper text
    summary_msg = out[1]
    assert summary_msg.role == "system"
    assert summary_msg.content.startswith("--- Start of Summarized Conversation ---")
    assert "Summary of middle turns." in summary_msg.content
    assert summary_msg.content.endswith("--- End of Summarized Conversation ---")
    # 3) Tail preserves the last 'messages_to_keep_at_end' messages verbatim
    assert out[-2:] == msgs[-2:]
    # 4) Length equals 1 (head) + 1 (summary) + keep_end
    assert len(out) == 1 + 1 + mem.messages_to_keep_at_end

    # The LLM should have been called exactly once with a 2-message prompt:
    #   system instruction + user block of joined messages-to-summarize
    assert fake_llm.calls == 1
    assert len(fake_llm.last_prompt) == 2
    assert fake_llm.last_prompt[0].role == "system"
    assert "concise summary" in fake_llm.last_prompt[0].content.lower()
    # The user content is the joined middle section
    user_block = fake_llm.last_prompt[1].content
    # Verify that some middle messages appear in the prompt
    assert "user: U1" in user_block and "assistant: A1" in user_block
    assert "user: U3" in user_block and "assistant: A3" in user_block

    # Internal history MUST be updated to the summarized structure
    assert mem.history == out


@pytest.mark.asyncio
async def test_aget_history_second_call_does_not_resummarize_if_within_limit():
    fake_llm = _FakeLLM()
    mem = summ_mod.SummarizingMemory(fake_llm, max_history_length=6, messages_to_keep_at_end=2)

    msgs = _mk_msgs(n_user_assistant_pairs=4)  # 9 total (will summarize once)
    for m in msgs:
        mem.add_message(m)

    out1 = await mem.aget_history()
    # After summarization, history length is 1 + 1 + keep_end = 4, now under limit
    assert len(out1) == 1 + 1 + mem.messages_to_keep_at_end
    calls_after_first = fake_llm.calls

    # Call again without adding new messages → should NOT summarize again
    out2 = await mem.aget_history()
    assert out2 == out1
    assert fake_llm.calls == calls_after_first  # no new calls