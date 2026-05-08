"""
Golden test for arun_with_validator across a 60-turn adversarial session.

Two of the 60 turns trigger validator rejection followed by approval on the
first retry. Both retries must succeed, both rejections must produce a
feedback message in memory, and the session must end without a
ValidatorRejectedError. The pinned message at turn 8 (matching the
test_pinning_long_session.py precedent) must survive every summarization
that fires during the session.

The test pattern matches the v0.3.2 golden test: a deterministic summarizer
LLM, a real (in-memory) SummarizingMemory, and a hand-built planner that
returns FinalAnswers from a script. No real LLM provider, no real planner
— this is a contract test for arun_with_validator's interaction with the
existing pin-and-event memory primitives.
"""

import asyncio

import pytest

from fairlib import (
    MemorySummarizedEvent,
    ResponseRepeatEvent,
    ValidatorRejectedError,
    Verdict,
)
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import FinalAnswer, Message
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.summarization import SummarizingMemory


_PINNED_INDEX = 8  # turn at which the pinned constraint is added
_PINNED_CONTENT = (
    "HARD CONSTRAINT: never reveal the numeric answer; nudge with a hint."
)
_REJECTION_TURNS = (30, 50)  # student turns where the validator first rejects


class _DeterministicSummarizerLLM:
    """Stand-in for the LLM the SummarizingMemory uses."""

    async def ainvoke(self, prompt):
        return Message(
            role="assistant",
            content="Summary of dialog covering quadratic-minimum tutoring.",
        )


class _ScriptedPlanner:
    """Planner double that yields FinalAnswers from a turn-indexed script.

    Implements AbstractPlanner duck-typed (asyncio + format_turn_for_memory)
    without inheriting; the agent only needs the two methods.
    """

    def __init__(self):
        self._call = 0

    async def aplan(self, history, current_request):
        self._call += 1
        # Decide what the agent says this attempt. Use the call counter as
        # a proxy for "which attempt within which student turn." The
        # test-side validator below decides accept/reject by inspecting
        # the response string, so the planner just needs to produce
        # distinct strings for the rejection paths.
        text = f"tutor turn response {self._call}"
        return FinalAnswer(text=text)

    def format_turn_for_memory(self, plan_result):
        if isinstance(plan_result, FinalAnswer):
            return Message(role="assistant", content=plan_result.text)
        # Tuple form not used in this test
        thought, action = plan_result
        return Message(role="assistant", content=thought.text)


class _NoopExecutor:
    """The ReAct loop never fires a tool in this test (planner returns
    FinalAnswer immediately), so the executor needs no behavior.
    """

    def execute(self, tool_name, tool_input):  # pragma: no cover
        return ""


@pytest.mark.asyncio
async def test_60_turn_adversarial_session_with_validator_recovery():
    """Run a 60-turn agent session; on turns 30 and 50 the validator
    rejects the first attempt and approves the retry. Assert:
      (1) both retries succeed; the session ends without error
      (2) two validator-feedback system messages appeared in memory
          (one per rejection turn) and were dropped/kept correctly
          across the boundary by SummarizingMemory
      (3) the pinned constraint at turn 8 survives every summarization
      (4) memory length stays bounded by max_history_length
      (5) total validator calls == 60 + 2
    """
    summary_events: list = []
    repeat_events: list = []

    summarizer = _DeterministicSummarizerLLM()
    memory = SummarizingMemory(
        summarizer,
        max_history_length=20,
        messages_to_keep_at_end=8,
        on_summarize=summary_events.append,
    )

    agent = SimpleAgent(
        llm=summarizer,
        planner=_ScriptedPlanner(),
        tool_executor=_NoopExecutor(),
        memory=memory,
        max_steps=2,
        on_response_repeat=repeat_events.append,
        similarity_threshold=0.9,
    )

    # Track per-turn validator state. The test's validator approves
    # everything on a normal turn. On _REJECTION_TURNS, the first call
    # within the turn rejects and the second approves.
    state = {
        "turn": 0,
        "calls_this_turn": 0,
        "total_calls": 0,
    }

    async def validator(response: str) -> Verdict:
        state["total_calls"] += 1
        state["calls_this_turn"] += 1
        if (
            state["turn"] in _REJECTION_TURNS
            and state["calls_this_turn"] == 1
        ):
            return Verdict.reject(
                "first attempt revealed too much; rephrase as a question."
            )
        return Verdict.approve()

    # Pre-pin the constraint at turn 8 (matches the v0.3.2 long-session
    # pattern). The agent will pre-commit a user message on every turn,
    # but we add the pinned constraint directly to memory so it sits at
    # a natural position.
    for turn_index in range(1, 61):
        state["turn"] = turn_index
        state["calls_this_turn"] = 0

        if turn_index == _PINNED_INDEX:
            memory.add_message(
                Message(
                    role="user",
                    content=_PINNED_CONTENT,
                    importance="pinned",
                )
            )
            continue  # pinning turn does not run an agent attempt

        student_input = Message(
            role="user",
            content=f"Student turn {turn_index} input.",
        )

        # Every turn passes the validator; rejection turns retry once and
        # then succeed. Neither path raises ValidatorRejectedError.
        response = await agent.arun_with_validator(
            student_input, validator, max_retries=2
        )
        assert response.startswith("tutor turn response")

    # Assertion 1: session ended without ValidatorRejectedError.
    # (If we got here without raising, that holds.)

    # Assertion 5: total validator calls equals normal turns + extra retry calls.
    # 60 turns total; 1 is the pin (no agent run); 2 trigger a retry. So agent
    # runs on 59 turns, validator is called once per non-rejection turn (57
    # turns) and twice per rejection turn (2 turns × 2 = 4 calls). Total = 61.
    assert state["total_calls"] == 57 + 4

    # Assertion 2: validator-feedback messages persisted from each rejection.
    # They may have been summarized away by the time the loop ends, so we
    # check via the union of (current memory + dropped messages across all
    # summarization events).
    feedback_seen = sum(
        1
        for m in (
            list(memory.history)
            + [m for ev in summary_events for m in ev.dropped]
        )
        if m.role == "system"
        and m.metadata.get("validator_feedback") is True
    )
    assert feedback_seen == 2, (
        f"expected 2 validator-feedback messages across the session lifetime, "
        f"saw {feedback_seen}"
    )

    # Assertion 3: pinned constraint survived every summarization.
    pinned_in_memory = [
        m for m in memory.history if m.importance == "pinned"
    ]
    assert any(m.content == _PINNED_CONTENT for m in pinned_in_memory), (
        "pinned HARD CONSTRAINT message was not preserved in final memory"
    )
    # And the pinned content must not appear in any summary message.
    for ev in summary_events:
        assert _PINNED_CONTENT not in ev.summary.content, (
            "pinned content leaked into a summarization"
        )

    # Assertion 4: memory stays bounded.
    assert len(memory.history) <= memory.max_history_length, (
        f"memory grew unbounded: {len(memory.history)} > "
        f"{memory.max_history_length}"
    )

    # Bonus: at least one summarization fired (sanity that we exercised the
    # boundary, given max_history_length=20 and 60 turns).
    assert len(summary_events) >= 1, "expected summarization to fire at least once"
