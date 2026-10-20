# <NOT_REVIEWED>
"""
Golden test for Memory pinning in a 60-turn adversarial-tutor session.

This is the named acceptance bar: the student's answer-submission turn must remain
reachable from memory.get_history() after summarization, without any
evidence-detector-style inference.
"""

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import MemorySummarizedEvent
from fairlib.core.message import Message
from fairlib.modules.memory.summarization import SummarizingMemory

_PINNED_INDEX = 8
_PINNED_CONTENT = (
    "I think the answer is 42, because the derivative of the cost function "
    "evaluated at the critical point yields the minimum."
)


class _DeterministicSummarizerLLM:
    """Async chat model double producing a deterministic, recognizable summary.

    Importantly, the produced summary content is a fixed string that does NOT
    contain the pinned-message content. Used to assert the pinned content does
    not leak into the LLM's input or its output.
    """

    def __init__(self):
        self.calls = 0
        self.last_prompt = None

    async def ainvoke(self, prompt):
        self.calls += 1
        self.last_prompt = prompt
        return Message(
            role="assistant",
            content="Conversation summary covering ongoing tutor dialog about quadratic optimization.",
        )


def _build_60_turn_session():
    """Construct a 60-message tutor history.

    Layout matches what a real tutor session would produce: a system prompt
    at index 0, scenario setup, an answer submission at index 8, then ongoing
    tutor dialog. Total length 60.
    """
    msgs = [
        Message(role="system", content="You are a math tutor."),
        Message(role="user", content="I have a problem about quadratic functions."),
        Message(role="assistant", content="Tell me about the problem."),
        Message(role="user", content="Find the minimum of x^2 - 4x + 7."),
        Message(role="assistant", content="What approach would you try?"),
        Message(role="user", content="I could complete the square."),
        Message(role="assistant", content="Walk me through the steps."),
        Message(role="user", content="x^2 - 4x = (x-2)^2 - 4, so minimum is at x=2."),
    ]
    # Index 8: the pinned answer submission.
    msgs.append(
        Message(
            role="user",
            content=_PINNED_CONTENT,
            importance="pinned",
        )
    )
    assert msgs[_PINNED_INDEX].content == _PINNED_CONTENT  # invariant

    # Fill out to 60 with ongoing dialog turns.
    while len(msgs) < 60:
        i = len(msgs)
        if i % 2 == 1:
            msgs.append(Message(role="assistant", content=f"Tutor turn {i}."))
        else:
            msgs.append(Message(role="user", content=f"Student turn {i}."))
    assert len(msgs) == 60
    return msgs


@pytest.mark.asyncio
async def test_e1_pinned_answer_submission_in_returned_history_after_summarization():
    """E1: After aget_history triggers summarization, the pinned answer-
    submission message at index 8 is in the returned history.
    """
    llm = _DeterministicSummarizerLLM()
    mem = SummarizingMemory(
        llm,
        max_history_length=50,
        messages_to_keep_at_end=12,
    )
    for m in _build_60_turn_session():
        mem.add_message(m)

    out = await mem.aget_history()

    pinned_in_out = [m for m in out if m.importance == "pinned"]
    assert len(pinned_in_out) == 1, "exactly one pinned message must survive"
    assert pinned_in_out[0].content == _PINNED_CONTENT


@pytest.mark.asyncio
async def test_e2_event_kept_contains_pinned_dropped_does_not():
    """E2: A MemorySummarizedEvent subscriber receives an event whose kept
    tuple includes the pinned message and whose dropped tuple does not.
    """
    llm = _DeterministicSummarizerLLM()
    received_events = []
    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, received_events.append)
    mem = SummarizingMemory(
        llm,
        max_history_length=50,
        messages_to_keep_at_end=12,
        events=bus,
    )
    for m in _build_60_turn_session():
        mem.add_message(m)

    await mem.aget_history()

    assert len(received_events) == 1
    event = received_events[0]
    assert isinstance(event, MemorySummarizedEvent)

    kept_contents = [m.content for m in event.kept]
    dropped_contents = [m.content for m in event.dropped]

    assert _PINNED_CONTENT in kept_contents, "pinned message must be in event.kept"
    assert _PINNED_CONTENT not in dropped_contents, (
        "pinned message must NOT be in event.dropped"
    )


@pytest.mark.asyncio
async def test_e_pinned_content_not_in_summary_content():
    """The pinned message content must not appear inside the LLM-generated
    summary content. This pins the inverse of the kept/dropped split - the
    summary cannot contain the pinned text either, because the pinned text
    was never fed to the summarization LLM.
    """
    llm = _DeterministicSummarizerLLM()
    received_events = []
    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, received_events.append)
    mem = SummarizingMemory(
        llm,
        max_history_length=50,
        messages_to_keep_at_end=12,
        events=bus,
    )
    for m in _build_60_turn_session():
        mem.add_message(m)

    await mem.aget_history()

    event = received_events[0]
    assert _PINNED_CONTENT not in event.summary.content


@pytest.mark.asyncio
async def test_e_pinned_content_not_in_llm_summarization_input():
    """The text fed to the summarization LLM as the user-content block must
    not contain the pinned message content. This is the upstream guarantee
    that makes the kept/dropped/summary properties hold.
    """
    llm = _DeterministicSummarizerLLM()
    mem = SummarizingMemory(
        llm,
        max_history_length=50,
        messages_to_keep_at_end=12,
    )
    for m in _build_60_turn_session():
        mem.add_message(m)

    await mem.aget_history()

    user_block = llm.last_prompt[1].content
    assert _PINNED_CONTENT not in user_block


@pytest.mark.asyncio
async def test_e_subsequent_sync_get_history_also_contains_pinned():
    """Once aget_history has summarized and mutated self.history, a sync
    get_history call sees the pinned message too. This is the property
    'reachable from memory.get_history() alone'.
    """
    llm = _DeterministicSummarizerLLM()
    mem = SummarizingMemory(
        llm,
        max_history_length=50,
        messages_to_keep_at_end=12,
    )
    for m in _build_60_turn_session():
        mem.add_message(m)

    await mem.aget_history()
    sync_out = mem.get_history()

    pinned_in_sync = [m for m in sync_out if m.importance == "pinned"]
    assert len(pinned_in_sync) == 1
    assert pinned_in_sync[0].content == _PINNED_CONTENT


def _build_agent_session_with_user_role_observations():
    """A 60+ message agent session: each step is request, action, user-role observation.

    Observations carry OBSERVATION_MARKER_KEY in the user role, as the
    default planner writes them; one correction carries CORRECTION_MARKER_KEY;
    the answer submission early in the session is pinned.
    """
    from fairlib.core.message import CORRECTION_MARKER_KEY, OBSERVATION_MARKER_KEY

    msgs = [Message(role="system", content="You are a math tutor.")]
    step = 0
    while len(msgs) < 66:
        if step == 2 and not any(m.importance == "pinned" for m in msgs):
            msgs.append(
                Message(role="user", content=_PINNED_CONTENT, importance="pinned")
            )
        msgs.append(Message(role="user", content=f"Student question {step}."))
        msgs.append(Message(role="assistant", content=f"Action: calc {step}"))
        msgs.append(
            Message(
                role="user",
                content=f"Observation: result {step}",
                metadata={OBSERVATION_MARKER_KEY: True},
            )
        )
        if step == 3:
            msgs.append(
                Message(
                    role="user",
                    content="Your previous response could not be used.",
                    metadata={CORRECTION_MARKER_KEY: True},
                )
            )
        step += 1
    msgs.append(Message(role="user", content="The last question of the session."))
    return msgs


@pytest.mark.asyncio
async def test_a_60_turn_session_with_user_role_observations_keeps_the_contract():
    """Pinning, the event, the summarizer's labels and the role contract hold together."""
    from fairlib.core.interfaces.memory import AbstractMemory
    from fairlib.core.message import OBSERVATION_MARKER_KEY, has_marker

    llm = _DeterministicSummarizerLLM()
    events = []
    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, events.append)
    mem = SummarizingMemory(
        llm, max_history_length=50, messages_to_keep_at_end=12, events=bus
    )
    session = _build_agent_session_with_user_role_observations()
    assert len(session) > 60
    for m in session:
        mem.add_message(m)

    out = await mem.aget_history()

    # The pinned turn survives verbatim, in the event's kept and not dropped.
    assert [m.content for m in out if m.importance == "pinned"] == [_PINNED_CONTENT]
    (event,) = events
    assert _PINNED_CONTENT in [m.content for m in event.kept]
    assert _PINNED_CONTENT not in [m.content for m in event.dropped]
    # The summarizer read observations and the correction by their markers,
    # never as system text, and never read the pinned turn.
    transcript = "\n".join(str(m.content) for m in llm.last_prompt)
    assert "observation: Observation: result 0" in transcript
    assert "correction: Your previous response" in transcript
    assert "system: Observation" not in transcript
    assert _PINNED_CONTENT not in transcript
    # The returned history keeps the role contract: system messages form a
    # leading run only, and every kept observation is still a marked user turn.
    roles = [m.role for m in out]
    first_other = next(i for i, role in enumerate(roles) if role != "system")
    assert "system" not in roles[first_other:]
    kept_observations = [m for m in out if has_marker(m, OBSERVATION_MARKER_KEY)]
    assert kept_observations
    assert all(m.role == "user" for m in kept_observations)
    # The turn request is the conversation's own last question, not a marked turn.
    index = AbstractMemory.current_request_index(out)
    assert index is not None
    assert out[index].content == "The last question of the session."


class _CutThenWholeSummarizerLLM:
    """The first summaries are cut off by the output budget; later ones are whole."""

    def __init__(self, cut_calls: int):
        self.cut_calls = cut_calls
        self.calls = 0

    async def ainvoke(self, prompt):
        from fairlib.core.message import DoneReason, Usage

        self.calls += 1
        if self.calls <= self.cut_calls:
            return Message(
                role="assistant",
                content="Conversation summary covering ongoing tu",
                usage=Usage(done_reason=DoneReason.LENGTH),
            )
        return Message(
            role="assistant",
            content="Conversation summary covering ongoing tutor dialog.",
            usage=Usage(done_reason=DoneReason.STOP),
        )


@pytest.mark.asyncio
async def test_a_length_cut_summary_keeps_a_60_turn_session_verbatim_until_a_whole_one():
    from fairlib.core.events import SummarizationReason

    llm = _CutThenWholeSummarizerLLM(cut_calls=1)
    received_events = []
    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, received_events.append)
    mem = SummarizingMemory(
        llm,
        max_history_length=50,
        messages_to_keep_at_end=12,
        events=bus,
    )
    session = _build_60_turn_session()
    for m in session:
        mem.add_message(m)

    out = await mem.aget_history()
    # The cut summary replaces nothing: every message, the pinned answer
    # submission and the latest request among them, stays verbatim.
    assert out == session
    assert mem.history == session
    assert [e.reason for e in received_events] == [
        SummarizationReason.SUMMARY_TRUNCATED
    ]

    out = await mem.aget_history()
    assert len(out) < len(session)
    pinned_in_out = [m for m in out if m.importance == "pinned"]
    assert [m.content for m in pinned_in_out] == [_PINNED_CONTENT]
    assert session[-2] in out and session[-1] in out
    assert received_events[-1].reason is SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED
