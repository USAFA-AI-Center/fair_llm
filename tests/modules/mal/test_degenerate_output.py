import asyncio
from unittest.mock import MagicMock

import pytest

from fairlib.core.errors import PlannerParseError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import DegenerateOutputTrimmedEvent
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.mal.degenerate_output import sanitize_degenerate_output
from fairlib.modules.mal.resilience import Resilience
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner


def _ignore(event):
    """An emit target for a Resilience whose breaker changes the test does not read."""


def _phrase(length: int) -> str:
    return ("x" * length) + " padding text here"


def test_trims_full_duplication():
    phrase = (
        "The capital of France is Paris, which is known for art, culture, and history."
    )
    text = f"{phrase} {phrase}"
    cleaned = sanitize_degenerate_output(text)
    assert cleaned == phrase


def test_leaves_short_text_untouched():
    assert sanitize_degenerate_output("hi") == "hi"


def test_leaves_normal_long_text_untouched():
    text = "First paragraph with unique content. Second paragraph differs."
    assert sanitize_degenerate_output(text) == text


def test_leaves_bookended_text_untouched():
    opening = "The hero set out at dawn on a long journey."
    middle = " Along the way they faced rivers, storms, and doubt."
    closing = " The hero set out at dawn on a long journey."
    text = opening + middle + closing
    assert sanitize_degenerate_output(text) == text


def test_trims_exact_adjacent_double_without_separator():
    phrase = "A" * 40
    assert sanitize_degenerate_output(phrase + phrase) == phrase


def test_trims_double_with_blank_line_separator():
    phrase = "A" * 40
    text = f"{phrase}\n\n{phrase}"
    assert sanitize_degenerate_output(text) == phrase


def test_trims_comma_separated_duplication():
    phrase = "A" * 40
    text = f"{phrase}, {phrase}"
    assert sanitize_degenerate_output(text) == phrase


def test_threshold_63_chars_not_trimmed():
    phrase = "a" * 31
    assert sanitize_degenerate_output(phrase + " " + phrase) == phrase + " " + phrase


def test_threshold_64_chars_trimmed():
    phrase = "a" * 32
    assert sanitize_degenerate_output(phrase + " " + phrase) == phrase


def test_threshold_65_chars_trimmed():
    phrase = "a" * 32 + "b"
    assert sanitize_degenerate_output(phrase + " " + phrase) == phrase


def test_fixpoint_trims_quadruple_repetition():
    unit = "A" * 40 + " "
    text = unit * 4
    assert sanitize_degenerate_output(text) == "A" * 40


def test_sanitizer_helper_trims_json_duplication():
    """Helper trims exact adjacent dupes; planner only invokes it on parse failure."""
    action = (
        '{"thought": "doing it", "actions": '
        '[{"tool_name": "shell", "tool_input": "echo hi"}]}'
    )
    raw = action + action
    assert sanitize_degenerate_output(raw) == action


def _planner_parser(*, sanitizer_enabled: bool, event_bus=None):
    planner = MultiActionReActPlanner.__new__(MultiActionReActPlanner)
    planner._max_actions_per_turn = 16
    planner._sanitizer_enabled = sanitizer_enabled
    planner._provider = "ollama"
    planner._event_bus = event_bus
    return planner


def test_duplicate_json_raises_when_sanitizer_disabled():
    action = (
        '{"thought": "doing it", "actions": '
        '[{"tool_name": "shell", "tool_input": "echo hi"}]}'
    )
    with pytest.raises(PlannerParseError):
        _planner_parser(sanitizer_enabled=False)._parse_response(action + action)


def test_duplicate_json_recovers_when_sanitizer_enabled():
    action = (
        '{"thought": "doing it", "actions": '
        '[{"tool_name": "shell", "tool_input": "echo hi"}]}'
    )
    bus = AgentEventBus()
    events = []
    bus.subscribe(DegenerateOutputTrimmedEvent, events.append)
    result = _planner_parser(sanitizer_enabled=True, event_bus=bus)._parse_response(
        action + action
    )
    assert result.thought.text == "doing it"
    assert result.actions[0].tool_name == "shell"
    assert len(events) == 1
    assert events[0].provider == "ollama"
    assert events[0].original_text == action + action


def test_planner_constructor_wires_provider_from_llm():
    from fairlib.core.interfaces.llm import ModelDescription

    llm = MagicMock(spec=AbstractChatModel)
    llm.describe_config.return_value = ModelDescription(
        adapter="Mock",
        model_name="mock",
        provider="ollama",
        adapter_kwargs={},
    )

    planner = MultiActionReActPlanner(
        llm=llm,
        tool_registry=ToolRegistry(),
        sanitizer_enabled=True,
    )
    bus = AgentEventBus()
    events = []
    bus.subscribe(DegenerateOutputTrimmedEvent, events.append)
    planner.bind_event_bus(bus)

    action = (
        '{"thought": "doing it", "actions": '
        '[{"tool_name": "shell", "tool_input": "echo hi"}]}'
    )
    result = planner._parse_response(action + action)
    assert result.actions[0].tool_name == "shell"
    assert len(events) == 1
    assert events[0].provider == "ollama"


@pytest.mark.asyncio
async def test_invoke_async_does_not_mutate_content():
    duplicated = "x" * 40 + " " + "x" * 40
    msg = Message(role="assistant", content=duplicated)
    resilience = Resilience(provider="ollama", timeout=0.5, emit=_ignore)

    async def ok():
        return msg

    result = await resilience.invoke_async(ok)
    assert result.content == duplicated


@pytest.mark.asyncio
async def test_invoke_async_wait_for_branch():
    duplicated = "y" * 40 + " " + "y" * 40
    msg = Message(role="assistant", content=duplicated)
    resilience = Resilience(provider="ollama", timeout=2.0, emit=_ignore)

    async def ok():
        await asyncio.sleep(0.01)
        return msg

    result = await resilience.invoke_async(ok)
    assert result.content == duplicated


@pytest.mark.asyncio
async def test_stream_async_does_not_mutate_chunks():
    chunks = [
        Message(role="assistant", content="part one "),
        Message(role="assistant", content="part two"),
    ]

    async def stream():
        for chunk in chunks:
            yield chunk

    resilience = Resilience(provider="ollama", timeout=None, emit=_ignore)
    collected = []
    async for chunk in resilience.stream_async(stream):
        collected.append(chunk)

    assert [c.content for c in collected] == [c.content for c in chunks]
