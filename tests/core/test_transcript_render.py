# tests/core/test_transcript_render.py
"""A view renders each stored step and observation through its planner, on every read."""

from dataclasses import replace
from typing import Any, List, Optional, Union

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Observation,
    Provenance,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    Usage,
)
from fairlib.core.persistence import strict_json_data
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, Compaction, Range
from tests.core.log_view import BLOCKS, TEXT, BlockRenderer, observation_of, step_of


def _batch(*calls: Action, thought: str = "") -> ToolCallBatch:
    return ToolCallBatch(Thought(thought), calls, usage=Usage(prompt_tokens=3))


def _observed(message: Message) -> Message:
    return replace(message, provenance=Provenance.OBSERVATION)


async def _one_call(provider_call_id: Optional[str] = "p1") -> SessionLog:
    log = SessionLog()
    action = Action("f", {"x": [1, 2]}, call_id="c1", provider_call_id=provider_call_id)
    await log.append([Commit("user", Message.user("ask"))])
    await log.append(
        [
            Commit("step", _batch(action), call_ids=("c1",)),
            Commit("observation", Observation("f", "out"), call_ids=("c1",)),
        ]
    )
    return log


class _Recording(BlockRenderer):
    """Renders as BLOCKS does and records what each call was handed."""

    def __init__(self) -> None:
        self.steps: List[Union[ToolCallBatch, FinalAnswer]] = []
        self.observations: List[Any] = []

    def render_step(self, step: Union[ToolCallBatch, FinalAnswer]) -> Message:
        self.steps.append(step)
        return super().render_step(step)

    def render_observation(
        self, tool_name: str, observation: str, call_id: str
    ) -> Message:
        self.observations.append((tool_name, observation, call_id))
        return super().render_observation(tool_name, observation, call_id)


class _Observes(BlockRenderer):
    """Renders every observation as the message it was given."""

    def __init__(self, observation: Any) -> None:
        self._observation = observation

    def render_observation(self, tool_name: str, observation: str, call_id: str) -> Any:
        return self._observation


class _Raises(BlockRenderer):
    def __init__(self, error: Exception) -> None:
        self._error = error

    def render_step(self, step: Union[ToolCallBatch, FinalAnswer]) -> Message:
        raise self._error


class _RaisesObserving(BlockRenderer):
    def __init__(self, error: Exception) -> None:
        self._error = error

    def render_observation(
        self, tool_name: str, observation: str, call_id: str
    ) -> Message:
        raise self._error


class _Unprintable(RuntimeError):
    def __str__(self) -> str:
        raise RuntimeError("no text")


class TestTheView:
    @pytest.mark.asyncio
    async def test_a_view_is_of_a_session_log(self) -> None:
        with pytest.raises(ConfigurationError, match="SessionLog"):
            TranscriptView(object(), TEXT)  # pyright: ignore[reportArgumentType]

    @pytest.mark.asyncio
    async def test_a_view_over_what_is_no_planner_is_refused_typed(
        self,
    ) -> None:
        with pytest.raises(
            ConfigurationError,
            match="TranscriptView takes an AbstractPlanner; got object",
        ):
            TranscriptView(await _one_call(), object())  # pyright: ignore[reportArgumentType]

    @pytest.mark.asyncio
    async def test_a_step_and_its_observation_render_through_the_planner(
        self,
    ) -> None:
        log = await _one_call()
        assert TranscriptView(log, BLOCKS).messages == (
            Message.user("ask"),
            Message(
                "assistant",
                (ToolCallBlock("p1", "f", {"x": [1, 2]}),),
                usage=Usage(prompt_tokens=3),
            ),
            _observed(Message.tool_result("p1", "out")),
        )

    @pytest.mark.asyncio
    async def test_an_observation_is_keyed_by_fairlibs_id_without_a_provider_id(
        self,
    ) -> None:
        log = await _one_call(provider_call_id=None)
        planner = _Recording()
        TranscriptView(log, planner).messages
        assert planner.observations == [("f", "out", "c1")]

    @pytest.mark.asyncio
    async def test_the_history_reads_in_the_planner_the_view_names(self) -> None:
        log = await _one_call()
        assert TranscriptView(log, TEXT).messages == (
            Message.user("ask"),
            Message.assistant("", usage=Usage(prompt_tokens=3)),
            _observed(Message.user("out")),
        )
        assert TranscriptView(log, BLOCKS).messages[1].content == (
            ToolCallBlock("p1", "f", {"x": [1, 2]}),
        )

    @pytest.mark.asyncio
    async def test_a_final_answer_renders_with_its_usage(self) -> None:
        log = SessionLog()
        answer = FinalAnswer("done", usage=Usage(completion_tokens=2))
        await log.append([Commit("user", Message.user("ask")), Commit("step", answer)])
        assert TranscriptView(log, TEXT).messages[1] == Message.assistant(
            "done", usage=Usage(completion_tokens=2)
        )

    @pytest.mark.asyncio
    async def test_user_turns_corrections_and_range_literals_read_as_stored(
        self,
    ) -> None:
        log = SessionLog()
        user = Message.user("ask")
        correction = Message.user("again", provenance=Provenance.CORRECTION)
        literal = Message.assistant("a summary", provenance=Provenance.SUMMARY)
        await log.append([Commit("user", user), Commit("correction", correction)])
        await log.append([step_of("t", "c1"), observation_of("c1")])
        end = log.position
        await log.append([Range(end - 2, end, "compaction", (literal,))])
        planner = _Recording()
        messages = TranscriptView(log, planner).messages
        assert messages == (user, correction, literal)
        summary = log.records[-1]
        assert isinstance(summary, Range)
        assert messages[2] is summary.messages[0]
        assert planner.steps == [] and planner.observations == []
        assert TranscriptView(log, TEXT).messages == messages


class TestTheObservationsShape:
    @pytest.mark.asyncio
    async def test_a_user_observation_is_stamped_as_an_observation(self) -> None:
        log = await _one_call()
        observed = TranscriptView(log, TEXT).messages[2]
        assert observed.role == "user"
        assert observed.provenance is Provenance.OBSERVATION

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rendered, words",
        [
            ("out", "returned str; it must return a Message"),
            (Message.system("out"), "role 'system' observation"),
            (Message.tool_result("other", "out"), "breaks the tool-turn rule"),
        ],
    )
    async def test_an_observation_of_another_shape_is_refused_naming_the_planner(
        self, rendered: Any, words: str
    ) -> None:
        log = await _one_call()
        with pytest.raises(ConfigurationError) as caught:
            TranscriptView(log, _Observes(rendered)).messages
        assert "_Observes.render_observation" in str(caught.value)
        assert words in str(caught.value)

    @pytest.mark.asyncio
    async def test_a_step_that_renders_as_no_message_is_refused(self) -> None:
        class _Nothing(BlockRenderer):
            def render_step(self, step: Any) -> Any:
                return None

        log = await _one_call()
        with pytest.raises(ConfigurationError, match="_Nothing.render_step returned"):
            TranscriptView(log, _Nothing()).messages


class TestTheRenderersInput:
    @pytest.mark.asyncio
    async def test_a_renderer_is_handed_plain_data_it_cannot_change_the_log_through(
        self,
    ) -> None:
        class _Mutates(BlockRenderer):
            def render_step(self, step: Any) -> Message:
                strict_json_data(step.actions[0].tool_input, what="input")
                step.actions[0].tool_input["x"].append(3)
                return super().render_step(step)

        log = await _one_call()
        first = TranscriptView(log, _Mutates()).messages[1].content[0]
        assert isinstance(first, ToolCallBlock)
        assert tuple(first.arguments["x"]) == (1, 2, 3)
        record = log.records[1]
        assert isinstance(record, Commit)
        assert isinstance(record.content, ToolCallBatch)
        stored = record.content.actions[0].tool_input
        assert dict(stored) == {"x": (1, 2)}
        again = TranscriptView(log, _Mutates()).messages[1].content[0]
        assert isinstance(again, ToolCallBlock)
        assert tuple(again.arguments["x"]) == (1, 2, 3)

    @pytest.mark.asyncio
    async def test_a_raw_raise_is_refused_typed_naming_the_planner(self) -> None:
        log = await _one_call()
        with pytest.raises(ConfigurationError) as caught:
            TranscriptView(log, _Raises(RuntimeError("broke"))).messages
        assert "_Raises.render_step raised RuntimeError: broke" in str(caught.value)

    @pytest.mark.asyncio
    async def test_a_raw_raise_from_render_observation_is_refused_typed(self) -> None:
        log = await _one_call()
        with pytest.raises(ConfigurationError) as caught:
            TranscriptView(log, _RaisesObserving(RuntimeError("broke"))).messages
        assert "_RaisesObserving.render_observation raised RuntimeError: broke" in str(
            caught.value
        )

    @pytest.mark.parametrize("planner", [_Raises, _RaisesObserving])
    @pytest.mark.asyncio
    async def test_a_raise_whose_text_raises_is_still_refused_typed(
        self, planner: Any
    ) -> None:
        log = await _one_call()
        with pytest.raises(ConfigurationError) as caught:
            TranscriptView(log, planner(_Unprintable())).messages
        assert "raised _Unprintable: <unrenderable _Unprintable>" in str(caught.value)

    @pytest.mark.asyncio
    async def test_a_fairlib_error_passes_through_as_raised(self) -> None:
        log = await _one_call()
        refusal = ConfigurationError("too many calls")
        with pytest.raises(ConfigurationError) as caught:
            TranscriptView(log, _Raises(refusal)).messages
        assert caught.value is refusal


class TestAnOrphan:
    @pytest.mark.asyncio
    async def test_an_observation_whose_step_a_range_took_renders_under_its_provider_id(
        self,
    ) -> None:
        log = await _one_call()
        literal = Message("assistant", (ToolCallBlock("p1", "f", {}),))
        await log.append([Range(1, 2, "compaction", (literal,))])
        assert TranscriptView(log, BLOCKS).messages == (
            Message.user("ask"),
            literal,
            _observed(Message.tool_result("p1", "out")),
        )

    @pytest.mark.asyncio
    async def test_an_orphan_no_turn_answers_is_left_out(self) -> None:
        log = await _one_call()
        await log.append([Range(1, 2, "compaction", (Message.assistant("gone"),))])
        assert TranscriptView(log, BLOCKS).messages == (
            Message.user("ask"),
            Message.assistant("gone"),
        )


class _Keeps(Compactor):
    """Returns the whole view as its own replacement, the objects it read."""

    @property
    def id(self) -> str:
        return "keeps"

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        groups = view.groups
        messages = tuple(m for group in groups for m in group.messages)
        return Compaction(0, len(groups), messages)


class TestARead:
    @pytest.mark.asyncio
    async def test_a_view_holds_its_render_until_the_log_writes(self) -> None:
        log = await _one_call()
        planner = _Recording()
        view = TranscriptView(log, planner)
        first = view.messages
        assert view.messages[1] is first[1]
        assert view.groups[1].messages[0] is first[1]
        assert len(planner.steps) == 1 and len(planner.observations) == 1
        await log.append([Commit("user", Message.user("more"))])
        assert view.messages[1] is not first[1]
        assert view.messages[1] == first[1]
        assert len(planner.steps) == 2

    @pytest.mark.asyncio
    async def test_a_new_view_renders_afresh(self) -> None:
        log = await _one_call()
        planner = _Recording()
        TranscriptView(log, planner).messages
        TranscriptView(log, planner).messages
        assert len(planner.steps) == 2

    @pytest.mark.asyncio
    async def test_compact_reads_the_view_it_was_handed(self) -> None:
        log = await _one_call()
        assert await log.compact(_Keeps(), TranscriptView(log, BLOCKS)) is None
        assert await log.compact(_Keeps(), TranscriptView(log, TEXT)) is None
        assert not any(isinstance(record, Range) for record in log.records)
