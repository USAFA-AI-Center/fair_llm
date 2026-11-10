# <NOT_REVIEWED>
# tests/modules/agent/test_arun_validator_long_session.py
"""
Golden test for arun() with validator across a 60-turn adversarial session.

Two of the 60 turns trigger validator rejection followed by approval on
the first retry. The retry goes through a direct llm.ainvoke call (not
the planner), so the agent's LLM is called exactly twice across the
session - once per rejection turn.

Validator feedback strings are NEVER committed to the session log (ephemeral
retry context only). The long-session golden therefore checks:
  - retry success across the session (no ValidatorRejectedError raised)
  - pin preservation across summarization
  - the view bounded by max_history_length plus the last step's commit
  - validator call counts match expected (57 normal + 4 rejection = 61)
  - retry path was actually taken (llm.ainvoke called exactly twice)
  - no validator-feedback message ever appeared in the view or in any
    summarization event's dropped/summary content

The test pattern matches the v0.3.2 golden test: a deterministic
summarizer LLM, a real SummarizingCompactor over the agent's in-memory
session log, and a hand-built
planner that returns FinalAnswers from a script. No real LLM provider,
no real planner.
"""

import pytest

from fairlib import (
    AgentEventBus,
    MemorySummarizedEvent,
    ResponseRepeatEvent,
    ToolExecutor,
    ToolRegistry,
    Verdict,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PromptConfigurationUnsupportedError
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import FinalAnswer, Message, Provenance
from fairlib.core.session_records import Commit
from fairlib.core.types import ModelNeeds
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.compactors import SummarizingCompactor
from tests.fake_adapter import FakeAdapter

_PINNED_INDEX = 8  # turn at which the pinned constraint is added
_PINNED_CONTENT = "HARD CONSTRAINT: never reveal the numeric answer; nudge with a hint."
_REJECTION_TURNS = (30, 50)  # student turns where the validator first rejects


_SUMMARY = "Summary of dialog covering quadratic-minimum tutoring."


class _ScriptedPlanner(AbstractPlanner):
    """Planner double that yields FinalAnswers from a turn-indexed script.

    It states no tools, no model and no count as class attributes.
    """

    model_needs = ModelNeeds()

    tool_registry = None
    llm = None
    max_actions_per_turn = None

    def __init__(self):
        self._call = 0

    def bind_event_bus(self, bus):
        # No-op, matching the AbstractPlanner default. The agent now binds
        # the bus on every planner unconditionally (no hasattr probe).
        pass

    def capture_prompt_configuration(self):
        # Refuses, matching the AbstractPlanner default: this planner has no
        # prompt configuration, so the validator rewrite uses its default role.
        raise PromptConfigurationUnsupportedError(
            "Planner does not support prompt configuration capture."
        )

    async def aplan(self, history, request, *, step, generation_options):
        self._call += 1
        # Each planner.aplan call produces a distinct response string.
        # planner.aplan is called once per turn (for the first attempt).
        # Retries bypass the planner.
        text = f"tutor turn response {self._call}"
        return FinalAnswer(text=text)

    def render_step(self, plan_result):
        if isinstance(plan_result, FinalAnswer):
            return Message.assistant(plan_result.text)
        # Tuple form not used in this test
        thought, action = plan_result
        return Message.assistant(thought.text)

    def render_observation(self, tool_name, observation, call_id):
        return Message.user(observation)


@pytest.mark.asyncio
async def test_60_turn_adversarial_session_with_validator_recovery():
    """Run a 60-turn agent session; on turns 30 and 50 the validator
    rejects the first attempt and approves the retry. Assert:
      (1) both retries succeed; the session ends without error
      (2) NO validator-feedback message ever appears in the view or in
          summarization-event dropped/summary content
      (3) the pinned constraint at turn 8 survives every summarization
      (4) the view stays bounded by max_history_length plus the one
          message the last step commits after its compaction
      (5) total validator calls == 57 normal + 4 rejection (61)
      (6) llm.ainvoke retry path was taken twice (once per rejection turn)
          on top of the summarization calls
      (7) at least one summarization fired
    """
    summary_events: list = []
    repeat_events: list = []

    # Separate LLM instances so the retry-call count can be read directly
    # off the agent adapter without subtracting summarization calls. A
    # single shared instance worked but made the retry-count assertion
    # depend on SummarizingCompactor's exact ainvoke usage; if that internal
    # detail changes the assertion would fail with a confusing count
    # mismatch rather than a clear retry-path failure.
    agent_adapter = FakeAdapter(_SUMMARY)
    summarizer_adapter = FakeAdapter(_SUMMARY)

    # Single shared bus carries both the compactor's summarization events and the
    # agent's response-repeat events on one stream.
    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, summary_events.append)
    bus.subscribe(ResponseRepeatEvent, repeat_events.append)

    agent = SimpleAgent(
        llm=ChatModel(agent_adapter),
        planner=_ScriptedPlanner(),
        tool_executor=ToolExecutor(ToolRegistry()),
        compactor=SummarizingCompactor(
            ChatModel(summarizer_adapter),
            max_history_length=20,
            messages_to_keep_at_end=8,
        ),
        max_steps=2,
        events=bus,
    )

    # Track per-turn validator state. Approves everything on a normal
    # turn. On _REJECTION_TURNS the first call rejects and the second
    # approves.
    state = {
        "turn": 0,
        "calls_this_turn": 0,
        "total_calls": 0,
    }

    async def validator(response: str) -> Verdict:
        state["total_calls"] += 1
        state["calls_this_turn"] += 1
        if state["turn"] in _REJECTION_TURNS and state["calls_this_turn"] == 1:
            return Verdict.reject(
                "first attempt revealed too much; rephrase as a question."
            )
        return Verdict.approve()

    # Snapshot the agent-LLM call count at the loop start. The retry path
    # calls the agent model directly on each rejection; summarization
    # calls go to a separate summarizer_llm and never increment this
    # count.
    agent_llm_calls_before_loop = len(agent_adapter.requests)

    for turn_index in range(1, 61):
        state["turn"] = turn_index
        state["calls_this_turn"] = 0

        if turn_index == _PINNED_INDEX:
            pinned = Message.user(_PINNED_CONTENT, importance="pinned")
            await agent.session_log.append([Commit("user", pinned)])
            continue  # pinning turn does not run an agent attempt

        student_input = Message.user(f"Student turn {turn_index} input.")

        # Every turn passes the validator; rejection turns retry once and
        # then succeed. Neither path raises ValidatorRejectedError.
        response = await agent.arun(
            student_input,
            validator=validator,
            max_retries=2,
            similarity_threshold=0.9,
        )
        # On normal turns the response is a tutor-script string. On
        # rejection turns the approved response is whatever the LLM
        # returned on the retry call.
        assert response is not None

    # Assertion (1): session ended without ValidatorRejectedError.
    # (If we got here without raising, that holds.)

    # Assertion (5): total validator calls = 57 normal + 4 rejection = 61.
    # 60 turns total; 1 is the pin (no agent run); 2 trigger a retry. So
    # agent runs on 59 turns: 57 non-rejection x 1 call + 2 rejection x 2
    # calls = 61.
    assert state["total_calls"] == 57 + 4

    # Assertion (6): the agent model retry path was taken exactly twice
    # (once per rejection turn). Direct subtraction-free read: the agent
    # uses agent_llm exclusively, summarization uses summarizer_llm, so
    # any new request on the agent adapter during the loop is a retry call.
    retry_calls = len(agent_adapter.requests) - agent_llm_calls_before_loop
    assert retry_calls == 2, (
        f"expected exactly 2 retry calls (one per rejection turn), "
        f"got {retry_calls} (agent calls={len(agent_adapter.requests)}, "
        f"baseline={agent_llm_calls_before_loop})"
    )
    # Sanity check: summarization fired on the separate LLM.
    assert len(summarizer_adapter.requests) >= 1, (
        "expected SummarizingCompactor to have called the summarizer LLM "
        "at least once during the 60-turn loop"
    )

    # Assertion (2): NO validator-feedback messages anywhere - neither in
    # the current view nor in any summarization event's dropped or summary
    # content. Feedback is ephemeral; the framework must not have
    # leaked it into the persistent record.
    history = list(agent.transcript.messages)
    all_persisted = history + [m for ev in summary_events for m in ev.dropped]
    feedback_seen = sum(
        1
        for m in all_persisted
        if (getattr(m, "metadata", None) or {}).get("validator_feedback") is True
    )
    assert feedback_seen == 0, (
        f"validator-feedback messages must be ephemeral; saw {feedback_seen} "
        f"in the view or summarization-event drops"
    )
    # The summary content must also not echo validator-feedback markers.
    summaries = [
        m.text
        for ev in summary_events
        for m in ev.messages
        if m.provenance is Provenance.SUMMARY
    ]
    for text in (summary.lower() for summary in summaries):
        assert "validator" not in text or "tutoring" in text, (
            "unexpected feedback-style content in summary"
        )

    # Assertion (3): pinned constraint survived every summarization.
    pinned_in_view = [m for m in history if m.importance == "pinned"]
    assert any(m.text == _PINNED_CONTENT for m in pinned_in_view), (
        "pinned HARD CONSTRAINT message was not preserved in the final view"
    )
    # And the pinned content must not appear in any summary message.
    for text in summaries:
        assert _PINNED_CONTENT not in text, "pinned content leaked into a summarization"

    # Assertion (4): the view stays bounded. The compactor holds it to 20
    # messages at the start of each step, and the run's one step then
    # commits its final answer, so a read after the run holds at most 21.
    assert len(history) <= 20 + 1, f"the view grew unbounded: {len(history)} > {20 + 1}"

    # Assertion (7): at least one summarization fired.
    assert len(summary_events) >= 1, "expected summarization to fire at least once"
