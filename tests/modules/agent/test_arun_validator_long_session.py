# <NOT_REVIEWED>
"""
Golden test for arun() with validator across a 60-turn adversarial session.

Two of the 60 turns trigger validator rejection followed by approval on
the first retry. Under the v0.3.3 unified-arun design, the retry goes
through a direct llm.ainvoke call (not the planner), so the agent's LLM
is called exactly twice across the session - once per rejection turn.

Validator feedback strings are NEVER committed to memory (ephemeral
retry context only). The long-session golden therefore checks:
  - retry success across the session (no ValidatorRejectedError raised)
  - pin preservation across summarization
  - memory bounded by max_history_length
  - validator call counts match expected (57 normal + 4 rejection = 61)
  - retry path was actually taken (llm.ainvoke called exactly twice)
  - no validator-feedback message ever appeared in memory or in any
    summarization event's dropped/summary content

The test pattern matches the v0.3.2 golden test: a deterministic
summarizer LLM, a real (in-memory) SummarizingMemory, and a hand-built
planner that returns FinalAnswers from a script. No real LLM provider,
no real planner.
"""

import pytest

from fairlib import (
    AgentEventBus,
    MemorySummarizedEvent,
    ResponseRepeatEvent,
    Verdict,
)
from fairlib.core.errors import PromptConfigurationUnsupportedError
from fairlib.core.message import FinalAnswer, Message
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.summarization import SummarizingMemory

_PINNED_INDEX = 8  # turn at which the pinned constraint is added
_PINNED_CONTENT = "HARD CONSTRAINT: never reveal the numeric answer; nudge with a hint."
_REJECTION_TURNS = (30, 50)  # student turns where the validator first rejects


class _DeterministicLLM:
    """Stand-in for the LLM. Used both for SummarizingMemory's summarizer
    and for the agent's retry path (direct llm.ainvoke calls).

    Returns a fixed assistant Message on every ainvoke. Distinguishes
    between summarization calls and retry calls by counting invocations
    separately is unnecessary - the test only needs the call to succeed
    and yield content the validator can approve.
    """

    def __init__(self):
        self.calls = 0

    async def ainvoke(self, prompt):
        self.calls += 1
        return Message(
            role="assistant",
            content="Summary of dialog covering quadratic-minimum tutoring.",
        )

    def bind_event_bus(self, bus):
        pass

    def unbind_event_bus(self, bus):
        pass


class _ScriptedPlanner:
    """Planner double that yields FinalAnswers from a turn-indexed script.

    Implements the AbstractPlanner members this test exercises without
    inheriting, including the no-tools registry default.
    """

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

    async def aplan(self, history, current_request, **kwargs):
        self._call += 1
        # Each planner.aplan call produces a distinct response string. Under
        # the v0.3.3 unified-arun design, planner.aplan is only called once
        # per turn (for the first attempt). Retries bypass the planner.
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

    security_manager = None

    def execute(self, tool_name, tool_input):  # pragma: no cover
        return ""

    def bind_event_bus(self, bus):
        # No-op, matching the AbstractToolExecutor default. The agent binds
        # its bus into every collaborator it owns; a non-emitting executor
        # accepts and ignores it.
        pass

    def start_run(self, context):
        # No tools are registered, so a run starts nothing.
        pass


@pytest.mark.asyncio
async def test_60_turn_adversarial_session_with_validator_recovery():
    """Run a 60-turn agent session; on turns 30 and 50 the validator
    rejects the first attempt and approves the retry. Assert:
      (1) both retries succeed; the session ends without error
      (2) NO validator-feedback message ever appears in memory or in
          summarization-event dropped/summary content
      (3) the pinned constraint at turn 8 survives every summarization
      (4) memory length stays bounded by max_history_length
      (5) total validator calls == 57 normal + 4 rejection (61)
      (6) llm.ainvoke retry path was taken twice (once per rejection turn)
          on top of the summarization calls
      (7) at least one summarization fired
    """
    summary_events: list = []
    repeat_events: list = []

    # Separate LLM instances so the retry-call count can be read directly
    # off agent_llm.calls without subtracting summarization calls. A
    # single shared instance worked but made the retry-count assertion
    # depend on SummarizingMemory's exact ainvoke usage; if that internal
    # detail changes the assertion would fail with a confusing count
    # mismatch rather than a clear retry-path failure.
    agent_llm = _DeterministicLLM()
    summarizer_llm = _DeterministicLLM()

    # Single shared bus carries both memory summarization events and the
    # agent's response-repeat events on one stream.
    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, summary_events.append)
    bus.subscribe(ResponseRepeatEvent, repeat_events.append)

    memory = SummarizingMemory(
        summarizer_llm,
        max_history_length=20,
        messages_to_keep_at_end=8,
        events=bus,
    )

    agent = SimpleAgent(
        llm=agent_llm,
        planner=_ScriptedPlanner(),
        tool_executor=_NoopExecutor(),
        memory=memory,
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
    # calls agent_llm.ainvoke directly on each rejection; summarization
    # calls go to a separate summarizer_llm and never increment this
    # count.
    agent_llm_calls_before_loop = agent_llm.calls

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

    # Assertion (6): agent_llm.ainvoke retry path was taken exactly twice
    # (once per rejection turn). Direct subtraction-free read: the agent
    # uses agent_llm exclusively, summarization uses summarizer_llm, so
    # any increment on agent_llm.calls during the loop is a retry call.
    retry_calls = agent_llm.calls - agent_llm_calls_before_loop
    assert retry_calls == 2, (
        f"expected exactly 2 retry calls (one per rejection turn), "
        f"got {retry_calls} (agent_llm.calls={agent_llm.calls}, "
        f"baseline={agent_llm_calls_before_loop})"
    )
    # Sanity check: summarization fired on the separate LLM.
    assert summarizer_llm.calls >= 1, (
        "expected SummarizingMemory to have called the summarizer LLM "
        "at least once during the 60-turn loop"
    )

    # Assertion (2): NO validator-feedback messages anywhere - neither in
    # current memory nor in any summarization event's dropped or summary
    # content. Feedback is ephemeral; the framework must not have
    # leaked it into the persistent record.
    all_persisted = list(memory.history) + [
        m for ev in summary_events for m in ev.dropped
    ]
    feedback_seen = sum(
        1
        for m in all_persisted
        if (getattr(m, "metadata", None) or {}).get("validator_feedback") is True
    )
    assert feedback_seen == 0, (
        f"validator-feedback messages must be ephemeral; saw {feedback_seen} "
        f"in memory or summarization-event drops"
    )
    # The summary content must also not echo validator-feedback markers.
    for ev in summary_events:
        assert "validator" not in ev.summary.content.lower() or (
            "validator" in ev.summary.content.lower()
            and "tutoring" in ev.summary.content.lower()
        ), "unexpected feedback-style content in summary"

    # Assertion (3): pinned constraint survived every summarization.
    pinned_in_memory = [m for m in memory.history if m.importance == "pinned"]
    assert any(m.content == _PINNED_CONTENT for m in pinned_in_memory), (
        "pinned HARD CONSTRAINT message was not preserved in final memory"
    )
    # And the pinned content must not appear in any summary message.
    for ev in summary_events:
        assert _PINNED_CONTENT not in ev.summary.content, (
            "pinned content leaked into a summarization"
        )

    # Assertion (4): memory stays bounded.
    assert len(memory.history) <= memory.max_history_length, (
        f"memory grew unbounded: {len(memory.history)} > {memory.max_history_length}"
    )

    # Assertion (7): at least one summarization fired.
    assert len(summary_events) >= 1, "expected summarization to fire at least once"
