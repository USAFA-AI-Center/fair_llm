# <NOT_REVIEWED>
"""The planner suite: each row passes the minimal planners and fails a planner breaking it."""

from __future__ import annotations

import asyncio
import functools
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

import fairlib
import fairlib.conformance
from fairlib import ReplyFormat
from fairlib.conformance import (
    CheckStatus,
    ConformanceReport,
    PlannerCase,
    StreamFilterCase,
    check_conformance,
)
from fairlib.conformance.partners import (
    MinimalNativePlanner,
    MinimalPlanner,
    MinimalStreamFilter,
    MinimalTool,
    ScriptedAdapter,
    _minimal_step,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    PlannerParseError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import PlannerParseErrorEvent
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Provenance,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    coalesce_user_turns,
    observation_text,
)
from fairlib.core.prompts.models import PromptCapture, PromptContent
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelNeeds
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.planning.react_planner import ReActPlanner

_ROWS = (
    "model_needs_is_a_model_needs",
    "llm_and_registry_are_the_ones_given",
    "max_actions_per_turn_is_none_or_a_count",
    "aplan_gives_an_awaitable",
    "a_final_answer_round_trips",
    "a_batch_round_trips",
    "a_framework_final_answer_renders",
    "the_observation_is_well_formed",
    "renderers_are_pure",
    "a_stored_step_renders_as_given",
    "renders_every_count_it_states",
    "a_step_carries_usage_and_raw_text",
    "the_request_is_read_once",
    "a_context_turn_joins_the_request",
    "a_continuation_answers_the_view",
    "the_model_request_is_well_formed",
    "a_compacted_view_is_read",
    "a_parse_failure_is_the_correction",
    "every_admitted_tool_name_is_handled_or_refused",
    "a_degraded_reply_passes_through",
    "bind_event_bus_takes_a_bus_and_none",
    "prompt_configuration_round_trips_or_refuses",
    "stream_filter_is_fresh_and_quiet",
    "the_filter_recovers_the_answer",
    "aplan_cooperates_with_the_loop",
)


def _check(make: Any, **kw: Any) -> ConformanceReport:
    kw.setdefault("timeout_seconds", 5)
    return asyncio.run(check_conformance(PlannerCase(make=make, **kw)))


def _failed(report: ConformanceReport) -> List[str]:
    return [item.check for item in report.failures]


def _not_passed(report: ConformanceReport) -> List[Tuple[str, str, str]]:
    return [
        (item.check, item.status.value, item.detail)
        for item in report.findings
        if item.status is not CheckStatus.PASSED
    ]


def _detail(report: ConformanceReport, row: str) -> str:
    return next(item.detail for item in report.findings if item.check == row)


def test_the_suite_has_its_rows_in_order() -> None:
    report = _check(MinimalPlanner)
    assert tuple(item.check for item in report.findings) == _ROWS
    assert report.interface == "AbstractPlanner"
    assert report.subject == "MinimalPlanner"


def test_the_entry_names_the_case_and_the_package_exports_it() -> None:
    assert "PlannerCase" in fairlib.conformance.__all__
    assert fairlib.PlannerCase is PlannerCase
    assert "PlannerCase" in fairlib.__all__


def test_the_minimal_planner_passes_every_row() -> None:
    report = _check(MinimalPlanner)
    assert _not_passed(report) == []
    assert report.ok


def test_the_minimal_native_planner_passes_with_two_rows_not_applying() -> None:
    report = _check(MinimalNativePlanner, unreadable_reply=None)
    assert _not_passed(report) == [
        (
            "a_parse_failure_is_the_correction",
            "not_applicable",
            "the case declares a planner that reads every reply",
        ),
        (
            "the_filter_recovers_the_answer",
            "not_applicable",
            "stream_filter is None: the replies hold no answer to stream",
        ),
    ]
    assert report.ok


def test_a_native_planner_declared_with_an_unreadable_reply_fails_the_parse_row() -> (
    None
):
    report = _check(MinimalNativePlanner)
    assert _failed(report) == ["a_parse_failure_is_the_correction"]
    assert "as a FinalAnswer" in _detail(report, "a_parse_failure_is_the_correction")


def test_a_reply_the_planner_reads_is_not_an_unreadable_one() -> None:
    report = _check(MinimalPlanner, unreadable_reply="ANSWER\nfine")
    assert _failed(report) == ["a_parse_failure_is_the_correction"]


@pytest.mark.parametrize("value", [7, b"bytes", ["a"]])
def test_the_case_refuses_an_unreadable_reply_that_is_not_text(value: object) -> None:
    with pytest.raises(ConfigurationError, match="unreadable_reply"):
        PlannerCase(make=MinimalPlanner, unreadable_reply=value)  # type: ignore[arg-type]


def test_make_must_return_a_planner() -> None:
    report = _check(lambda llm, registry: "a planner")
    assert _failed(report) == list(_ROWS)
    assert "an instance of str, not of AbstractPlanner" in (report.findings[0].detail)


def test_make_must_return_a_fresh_planner_each_time() -> None:
    planner = MinimalPlanner(ChatModel(_least()), ToolRegistry())
    report = _check(lambda llm, registry: planner)
    assert _failed(report) == list(_ROWS)
    assert "same object twice" in report.findings[0].detail


def _least() -> Any:
    return ScriptedAdapter([])


# Planners that break one duty each.


class _NeedsADict(MinimalPlanner):
    model_needs = {"tool_calling": False}  # type: ignore[assignment]


class _NeedsChange(MinimalPlanner):
    _reads = 0

    @property
    def model_needs(self) -> ModelNeeds:  # type: ignore[override]
        type(self)._reads += 1
        return ModelNeeds(
            generation_options=frozenset({"temperature"})
            if self._reads % 2
            else frozenset()
        )


class _OwnModel(MinimalPlanner):
    @property
    def llm(self) -> ChatModel:
        return ChatModel(_least())


class _OwnRegistry(MinimalPlanner):
    @property
    def tool_registry(self) -> ToolRegistry:
        return ToolRegistry()


class _NoActions(MinimalPlanner):
    @property
    def max_actions_per_turn(self) -> int:
        return 0


class _BoolActions(MinimalPlanner):
    @property
    def max_actions_per_turn(self) -> int:
        return True


class _SyncPlan(MinimalPlanner):
    def aplan(self, messages, request, *, step, generation_options):  # type: ignore[override]
        return FinalAnswer("done")


class _DropsUsage(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        planned = await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )
        return replace(planned, usage=None)


class _DropsRawText(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        planned = await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )
        return replace(planned, raw_text=None)


class _AppendsTheRequest(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        sent = [*messages, request] if request is not None else list(messages)
        return await super().aplan(
            sent, request, step=step, generation_options=generation_options
        )


class _TakesTheLastUserTurnAsTheRequest(MinimalPlanner):
    """Sends the request it was given in place of the last user turn it composed."""

    async def aplan(self, messages, request, *, step, generation_options):
        sent = coalesce_user_turns(messages)
        if request is not None and sent and sent[-1].role == "user":
            sent = [*sent[:-1], request]
        return await super().aplan(
            sent, request, step=step, generation_options=generation_options
        )


class _ResendsTheGoal(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        sent = list(messages)
        if request is None:
            sent.append(next(m for m in messages if m.role == "user"))
        return await super().aplan(
            sent, request, step=step, generation_options=generation_options
        )


class _JoinsNoTurns(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        reply = await self.llm.ainvoke(list(messages), **generation_options)
        return _minimal_step(reply.text, reply.usage)


class _AnswersAnotherCall(MinimalNativePlanner):
    def render_observation(self, tool_name, observation, call_id=None):
        return Message.tool_result("another-call", observation)


class _ReadsEveryReply(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        try:
            return await super().aplan(
                messages, request, step=step, generation_options=generation_options
            )
        except PlannerParseError as exc:
            return FinalAnswer(exc.raw_output or "")


class _Rewrites(MinimalPlanner):
    """Raises its own PlannerParseError in place of MinimalPlanner's."""

    fields: Dict[str, Any] = {}

    async def aplan(self, messages, request, *, step, generation_options):
        try:
            return await super().aplan(
                messages, request, step=step, generation_options=generation_options
            )
        except PlannerParseError as exc:
            fields = {
                "message": "Reply ANSWER or CALL.",
                "raw_output": exc.raw_output,
                "usage": exc.usage,
            }
            fields.update(self.fields)
            message = fields.pop("message")
            raise PlannerParseError(message, **fields) from None


class _EmptyCorrection(_Rewrites):
    fields = {"message": "  "}


class _NoRawOutput(_Rewrites):
    fields = {"raw_output": None}


class _NoParseUsage(_Rewrites):
    fields = {"usage": None}


class _ParseValueError(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        try:
            return await super().aplan(
                messages, request, step=step, generation_options=generation_options
            )
        except PlannerParseError:
            raise ValueError("unreadable") from None


def _spaced(planner: MinimalPlanner) -> bool:
    return any(" " in name for name in planner.tool_registry.get_all_tools())


class _RefusesLate(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        planned = await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )
        if _spaced(self):
            raise ConfigurationError("MinimalPlanner cannot write 'two words'.")
        return planned


class _RefusesUnnamed(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        if _spaced(self):
            raise ConfigurationError("That tool name cannot be written.")
        return await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )


class _DropsSpaces(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        planned = await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )
        if isinstance(planned, ToolCallBatch):
            actions = tuple(
                replace(a, tool_name=a.tool_name.replace(" ", "_"))
                for a in planned.actions
            )
            return replace(planned, actions=actions)
        return planned


class _CannotWriteAColon(MinimalPlanner):
    def render_step(self, step):
        if isinstance(step, ToolCallBatch) and ":" in step.actions[0].tool_name:
            raise ConfigurationError("MinimalPlanner cannot write a colon.")
        return super().render_step(step)


class _CatchesDegraded(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        try:
            return await super().aplan(
                messages, request, step=step, generation_options=generation_options
            )
        except DegradedResponse:
            return FinalAnswer("The model is unavailable.")


class _ParsesDegraded(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        try:
            return await super().aplan(
                messages, request, step=step, generation_options=generation_options
            )
        except DegradedResponse:
            raise PlannerParseError("no reply", raw_output="") from None


class _CopiesDegraded(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        try:
            return await super().aplan(
                messages, request, step=step, generation_options=generation_options
            )
        except DegradedResponse as exc:
            raise DegradedResponse.for_kind(
                exc.kind, "copied", provider="scripted"
            ) from None


class _BindReturnsSelf(MinimalPlanner):
    def bind_event_bus(self, bus):  # type: ignore[override]
        return self


class _KeepsEveryBus(MinimalPlanner):
    def __init__(self, llm: ChatModel, tool_registry: ToolRegistry) -> None:
        super().__init__(llm, tool_registry)
        self._buses: List[AgentEventBus] = []

    def bind_event_bus(self, bus: Optional[AgentEventBus]) -> None:
        if bus is not None:
            self._buses.append(bus)

    async def aplan(self, messages, request, *, step, generation_options):
        for bus in self._buses:
            bus.emit(
                PlannerParseErrorEvent(attempt=1, raw_output=None, will_retry=False)
            )
        return await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )


_CAPTURED = PromptCapture(content=PromptContent(role_definition="An echoing planner."))


class _IgnoresNone(_KeepsEveryBus):
    def bind_event_bus(self, bus: Optional[AgentEventBus]) -> None:
        if bus is not None:
            self._buses[:] = [bus]


class _CapturesOnly(MinimalPlanner):
    def capture_prompt_configuration(self) -> PromptCapture:
        return _CAPTURED


class _AppliesOnly(MinimalPlanner):
    def apply_prompt_configuration(self, content: PromptContent) -> None:
        return None


class _CaptureDrifts(MinimalPlanner):
    _captures = 0

    def capture_prompt_configuration(self) -> PromptCapture:
        self._captures += 1
        role = f"An echoing planner, capture {self._captures}."
        return PromptCapture(content=PromptContent(role_definition=role))

    def apply_prompt_configuration(self, content: PromptContent) -> None:
        return None


class _CaptureIsADict(_AppliesOnly):
    def capture_prompt_configuration(self) -> Any:
        return {"role_definition": "An echoing planner."}


class _CannotCapture(MinimalPlanner):
    def capture_prompt_configuration(self) -> PromptCapture:
        raise ConfigurationError("This planner's configuration cannot be captured.")


class _FilterCallsTheModel(MinimalPlanner):
    def stream_filter(self) -> MinimalStreamFilter:
        try:
            asyncio.run(self.llm.ainvoke([Message.user("Which filter?")]))
        except Exception:
            pass
        return MinimalStreamFilter()


class _OneFilter(MinimalPlanner):
    def __init__(self, llm: ChatModel, tool_registry: ToolRegistry) -> None:
        super().__init__(llm, tool_registry)
        self._filter = MinimalStreamFilter()

    def stream_filter(self) -> MinimalStreamFilter:
        return self._filter


class _FilterOnce(MinimalPlanner):
    _asked = False

    def stream_filter(self) -> Optional[MinimalStreamFilter]:  # type: ignore[override]
        asked, self._asked = self._asked, True
        return None if asked else MinimalStreamFilter()


class _FilterIsText(MinimalPlanner):
    def stream_filter(self) -> Any:
        return "a filter"


class _FilterAnnounces(_KeepsEveryBus):
    async def aplan(self, messages, request, *, step, generation_options):
        return await MinimalPlanner.aplan(
            self, messages, request, step=step, generation_options=generation_options
        )

    def stream_filter(self) -> MinimalStreamFilter:
        for bus in self._buses:
            bus.emit(
                PlannerParseErrorEvent(attempt=1, raw_output=None, will_retry=False)
            )
        return MinimalStreamFilter()


class _Blocks(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        time.sleep(0.2)
        return await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )


class _AnswersInCapitals(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        planned = await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )
        if isinstance(planned, FinalAnswer):
            return replace(planned, text=planned.text.upper())
        return planned


class _NativeKeepsTheFirstCall(MinimalNativePlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        planned = await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )
        if isinstance(planned, ToolCallBatch):
            return replace(planned, actions=planned.actions[:1])
        return planned


class _ReadsInputsInCapitals(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        planned = await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )
        if isinstance(planned, ToolCallBatch):
            actions = tuple(
                replace(
                    action, tool_input={"input": action.tool_input["input"].upper()}
                )
                for action in planned.actions
            )
            return replace(planned, actions=actions)
        return planned


class _WritesTheFirstLine(MinimalPlanner):
    def render_step(self, step):
        if isinstance(step, FinalAnswer):
            return Message.assistant(f"ANSWER\n{step.text.splitlines()[0]}")
        return super().render_step(step)


class _ObservesAsTheAssistant(MinimalPlanner):
    def render_observation(self, tool_name, observation, call_id=None):
        return Message.assistant(observation_text(tool_name, observation))


class _ObservesNothing(MinimalPlanner):
    def render_observation(self, tool_name, observation, call_id=None):
        return Message.user(f"The tool {tool_name} ran.")


class _ResultWithNoNeed(MinimalPlanner):
    def render_observation(self, tool_name, observation, call_id=None):
        return Message.tool_result(call_id, observation)


class _CountsRenders(MinimalPlanner):
    _renders = 0

    def render_step(self, step):
        self._renders += 1
        turn = super().render_step(step)
        return replace(turn, metadata={"render": self._renders})


class _MarksTheStep(MinimalPlanner):
    def render_step(self, step):
        for action in getattr(step, "actions", ()):
            action.tool_input["seen"] = True
        turn = super().render_step(step)
        return turn


class _AnnouncesRenders(_KeepsEveryBus):
    async def aplan(self, messages, request, *, step, generation_options):
        return await MinimalPlanner.aplan(
            self, messages, request, step=step, generation_options=generation_options
        )

    def render_observation(self, tool_name, observation, call_id=None):
        for bus in self._buses:
            bus.emit(
                PlannerParseErrorEvent(attempt=1, raw_output=None, will_retry=False)
            )
        return super().render_observation(tool_name, observation, call_id)


class _RendersItsLastStep(MinimalPlanner):
    _last = 0

    async def aplan(self, messages, request, *, step, generation_options):
        self._last = step
        return await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )

    def render_observation(self, tool_name, observation, call_id=None):
        observed = super().render_observation(tool_name, observation, call_id)
        return replace(observed, metadata={"after_step": self._last})


class _SignsItsTurns(MinimalPlanner):
    def render_step(self, step):
        turn = super().render_step(step)
        return replace(turn, metadata={"planner": id(self)})


class _RendersTheReplyText(MinimalPlanner):
    """Renders a step it parsed as the reply it read, which a stored step does not keep."""

    def render_step(self, step):
        if step.raw_text is not None:
            return Message.assistant(step.raw_text, usage=step.usage)
        return super().render_step(step)


class _RendersTwoOfThree(MinimalNativePlanner):
    """States three calls a turn but renders a batch of two at most."""

    @property
    def max_actions_per_turn(self):
        return 3

    def render_step(self, step):
        if isinstance(step, ToolCallBatch) and len(step.actions) > 2:
            raise ConfigurationError("_RendersTwoOfThree renders two calls at most.")
        return super().render_step(step)


class _ReadsAUserSummaryAsAReply(MinimalPlanner):
    """Parses a summary in the user's place, with no summary before it, as a reply."""

    async def aplan(self, messages, request, *, step, generation_options):
        for before, message in zip(messages, messages[1:]):
            if (
                message.role == "user"
                and message.provenance is Provenance.SUMMARY
                and before.provenance is not Provenance.SUMMARY
            ):
                _minimal_step(message.text, None)
        return await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )


class _ReadsOneStepOnly(MinimalPlanner):
    """Reads its first step's reply again when the view holds two of its steps."""

    async def aplan(self, messages, request, *, step, generation_options):
        steps = [
            m
            for m in messages
            if m.role == "assistant" and m.provenance is not Provenance.SUMMARY
        ]
        if len(steps) > 1:
            return _minimal_step(steps[0].text, None)
        return await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )


class _JoinsNoRequestAfterASummary(MinimalPlanner):
    """Sends a new request after a summarized view without joining it to the turn before."""

    async def aplan(self, messages, request, *, step, generation_options):
        if request is None or not any(
            m.provenance is Provenance.SUMMARY for m in messages
        ):
            return await super().aplan(
                messages, request, step=step, generation_options=generation_options
            )
        reply = await self.llm.ainvoke(list(messages), **generation_options)
        return _minimal_step(reply.text, reply.usage)


class _LeavesSummariesOut(MinimalPlanner):
    """Keeps its own history budget: no summary reaches its model call."""

    async def aplan(self, messages, request, *, step, generation_options):
        kept = [m for m in messages if m.provenance is not Provenance.SUMMARY]
        return await super().aplan(
            kept, request, step=step, generation_options=generation_options
        )


class _ReadsSummariesAsSteps(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        for message in messages:
            if message.role == "assistant":
                _minimal_step(message.text, None)
        return await super().aplan(
            messages, request, step=step, generation_options=generation_options
        )


class _JoinsNoSummary(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        if not any(m.provenance is Provenance.SUMMARY for m in messages):
            return await super().aplan(
                messages, request, step=step, generation_options=generation_options
            )
        reply = await self.llm.ainvoke(list(messages), **generation_options)
        return _minimal_step(reply.text, reply.usage)


class _WholeHeaderFilter(MinimalStreamFilter):
    """Passes an answer only when its header line arrives in one delta."""

    def __init__(self) -> None:
        super().__init__()
        self._answering: Optional[bool] = None

    def feed(self, delta: str) -> str:
        super().feed(delta)
        if self._answering is None:
            self._answering = delta.startswith("ANSWER\n")
            return delta[len("ANSWER\n") :] if self._answering else ""
        return delta if self._answering else ""


class _FiltersOnlyWholeHeaders(MinimalPlanner):
    def stream_filter(self) -> MinimalStreamFilter:
        return _WholeHeaderFilter()


class _PassEverything(MinimalStreamFilter):
    def feed(self, delta: str) -> str:
        super().feed(delta)
        return delta


class _FiltersNothingOut(MinimalPlanner):
    def stream_filter(self) -> MinimalStreamFilter:
        return _PassEverything()


class _GiveNothing(MinimalStreamFilter):
    def feed(self, delta: str) -> str:
        super().feed(delta)
        return ""


class _FiltersEverythingOut(MinimalPlanner):
    def stream_filter(self) -> MinimalStreamFilter:
        return _GiveNothing()


# Each broken planner, the row it breaks, and whether that row is the only one failing.
_BROKEN: Sequence[Tuple[type, str, bool, Dict[str, Any]]] = (
    (_NeedsADict, "model_needs_is_a_model_needs", True, {}),
    (_NeedsChange, "model_needs_is_a_model_needs", False, {}),
    (_OwnModel, "llm_and_registry_are_the_ones_given", True, {}),
    (_OwnRegistry, "llm_and_registry_are_the_ones_given", True, {}),
    (_NoActions, "max_actions_per_turn_is_none_or_a_count", True, {}),
    (_BoolActions, "max_actions_per_turn_is_none_or_a_count", True, {}),
    (_SyncPlan, "aplan_gives_an_awaitable", False, {}),
    (_AnswersInCapitals, "a_final_answer_round_trips", False, {}),
    (_NativeKeepsTheFirstCall, "a_batch_round_trips", True, {"unreadable_reply": None}),
    (_ReadsInputsInCapitals, "a_batch_round_trips", True, {}),
    (_WritesTheFirstLine, "a_framework_final_answer_renders", True, {}),
    (_ObservesAsTheAssistant, "the_observation_is_well_formed", False, {}),
    (_ObservesNothing, "the_observation_is_well_formed", True, {}),
    (_ResultWithNoNeed, "the_observation_is_well_formed", False, {}),
    (_CountsRenders, "renderers_are_pure", False, {}),
    (_MarksTheStep, "renderers_are_pure", False, {}),
    (_AnnouncesRenders, "renderers_are_pure", True, {}),
    (_RendersItsLastStep, "renderers_are_pure", True, {}),
    (_SignsItsTurns, "renderers_are_pure", True, {}),
    (_RendersTheReplyText, "a_stored_step_renders_as_given", True, {}),
    (
        _RendersTwoOfThree,
        "renders_every_count_it_states",
        True,
        {"unreadable_reply": None},
    ),
    (_DropsUsage, "a_step_carries_usage_and_raw_text", True, {}),
    (_DropsRawText, "a_step_carries_usage_and_raw_text", True, {}),
    (_AppendsTheRequest, "the_request_is_read_once", False, {}),
    (
        _TakesTheLastUserTurnAsTheRequest,
        "a_context_turn_joins_the_request",
        True,
        {},
    ),
    (_ResendsTheGoal, "a_continuation_answers_the_view", True, {}),
    (_JoinsNoTurns, "the_model_request_is_well_formed", False, {}),
    (
        _AnswersAnotherCall,
        "the_model_request_is_well_formed",
        False,
        {"unreadable_reply": None},
    ),
    (_ReadsAUserSummaryAsAReply, "a_compacted_view_is_read", True, {}),
    (_ReadsOneStepOnly, "a_compacted_view_is_read", True, {}),
    (_JoinsNoRequestAfterASummary, "a_compacted_view_is_read", True, {}),
    (_ReadsSummariesAsSteps, "a_compacted_view_is_read", True, {}),
    (_JoinsNoSummary, "a_compacted_view_is_read", True, {}),
    (_ReadsEveryReply, "a_parse_failure_is_the_correction", True, {}),
    (_EmptyCorrection, "a_parse_failure_is_the_correction", True, {}),
    (_NoRawOutput, "a_parse_failure_is_the_correction", True, {}),
    (_NoParseUsage, "a_parse_failure_is_the_correction", True, {}),
    (_ParseValueError, "a_parse_failure_is_the_correction", True, {}),
    (_RefusesLate, "every_admitted_tool_name_is_handled_or_refused", True, {}),
    (_RefusesUnnamed, "every_admitted_tool_name_is_handled_or_refused", True, {}),
    (_DropsSpaces, "every_admitted_tool_name_is_handled_or_refused", True, {}),
    (_CannotWriteAColon, "every_admitted_tool_name_is_handled_or_refused", True, {}),
    (_CatchesDegraded, "a_degraded_reply_passes_through", True, {}),
    (_ParsesDegraded, "a_degraded_reply_passes_through", True, {}),
    (_CopiesDegraded, "a_degraded_reply_passes_through", True, {}),
    (_BindReturnsSelf, "bind_event_bus_takes_a_bus_and_none", True, {}),
    (_KeepsEveryBus, "bind_event_bus_takes_a_bus_and_none", True, {}),
    (_IgnoresNone, "bind_event_bus_takes_a_bus_and_none", True, {}),
    (_CapturesOnly, "prompt_configuration_round_trips_or_refuses", True, {}),
    (_AppliesOnly, "prompt_configuration_round_trips_or_refuses", True, {}),
    (_CaptureDrifts, "prompt_configuration_round_trips_or_refuses", True, {}),
    (_CaptureIsADict, "prompt_configuration_round_trips_or_refuses", True, {}),
    (_OneFilter, "stream_filter_is_fresh_and_quiet", False, {}),
    (_FilterOnce, "stream_filter_is_fresh_and_quiet", False, {}),
    (_FilterIsText, "stream_filter_is_fresh_and_quiet", False, {}),
    (_FilterAnnounces, "stream_filter_is_fresh_and_quiet", True, {}),
    (_FilterCallsTheModel, "stream_filter_is_fresh_and_quiet", False, {}),
    (_FiltersOnlyWholeHeaders, "the_filter_recovers_the_answer", True, {}),
    (_FiltersNothingOut, "the_filter_recovers_the_answer", True, {}),
    (_FiltersEverythingOut, "the_filter_recovers_the_answer", True, {}),
    (_Blocks, "aplan_cooperates_with_the_loop", True, {}),
)


@pytest.mark.parametrize(
    ("make", "row", "only", "declared"),
    _BROKEN,
    ids=[make.__name__.lstrip("_") for make, _, _, _ in _BROKEN],
)
def test_a_planner_breaking_a_duty_fails_its_row(
    make: type, row: str, only: bool, declared: Dict[str, Any]
) -> None:
    report = _check(make, **declared)
    if only:
        assert _failed(report) == [row], _not_passed(report)
    else:
        assert row in _failed(report), _not_passed(report)


def test_a_synchronous_aplan_says_it_gave_nothing_to_await() -> None:
    report = _check(_SyncPlan)
    assert _detail(report, "aplan_gives_an_awaitable") == (
        "calling aplan did not give an awaitable"
    )
    cooperation = report.findings[_ROWS.index("aplan_cooperates_with_the_loop")]
    assert cooperation.status is CheckStatus.NOT_OBSERVED


def test_the_findings_name_what_the_planner_did() -> None:
    assert "not the model's" in _detail(
        _check(_DropsUsage), "a_step_carries_usage_and_raw_text"
    )
    assert "holds the request 2 times" in _detail(
        _check(_AppendsTheRequest), "the_request_is_read_once"
    )
    assert "two user turns in a row" in _detail(
        _check(_JoinsNoTurns), "the_model_request_is_well_formed"
    )
    names = "every_admitted_tool_name_is_handled_or_refused"
    assert "after calling the model" in _detail(_check(_RefusesLate), names)
    assert "without naming it" in _detail(_check(_RefusesUnnamed), names)
    assert "'two_words'" in _detail(_check(_DropsSpaces), names)
    assert "could not write a call of 'ns:echo'" in _detail(
        _check(_CannotWriteAColon), names
    )
    assert "gave a FinalAnswer when the model raised" in _detail(
        _check(_CatchesDegraded), "a_degraded_reply_passes_through"
    )
    assert "heard PlannerParseErrorEvent" in _detail(
        _check(_KeepsEveryBus), "bind_event_bus_takes_a_bus_and_none"
    )
    assert "the same filter twice" in _detail(
        _check(_OneFilter), "stream_filter_is_fresh_and_quiet"
    )
    assert "stream_filter called the model" in _detail(
        _check(_FilterCallsTheModel), "stream_filter_is_fresh_and_quiet"
    )


@pytest.mark.parametrize(
    "make", [_CannotCapture, _LeavesSummariesOut], ids=["no-capture", "no-summary"]
)
def test_a_planner_using_a_freedom_the_contract_leaves_passes_every_row(
    make: type,
) -> None:
    """A capture refused with ConfigurationError, and a model call without the summary."""
    report = _check(make)
    assert _failed(report) == [], _not_passed(report)


class _Hangs(MinimalPlanner):
    async def aplan(self, messages, request, *, step, generation_options):
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


def test_a_planner_that_overruns_the_bound_fails_with_a_timeout() -> None:
    started = time.monotonic()
    report = _check(_Hangs, timeout_seconds=0.2)
    assert time.monotonic() - started < 30
    assert "timeout" in _detail(report, "a_step_carries_usage_and_raw_text")
    assert "timeout" in _detail(
        report, "every_admitted_tool_name_is_handled_or_refused"
    )
    assert "model_needs_is_a_model_needs" not in _failed(report)


def test_the_render_and_pairing_findings_name_what_the_planner_did() -> None:
    assert "'THE WORD IS HELIOTROPE.'" in _detail(
        _check(_AnswersInCapitals), "a_final_answer_round_trips"
    )
    assert "'HELIOTROPE'" in _detail(
        _check(_ReadsInputsInCapitals), "a_batch_round_trips"
    )
    observed = "the_observation_is_well_formed"
    assert "does not ask for tool_results" in _detail(
        _check(_ResultWithNoNeed), observed
    )
    assert "does not hold the tool's result" in _detail(
        _check(_ObservesNothing), observed
    )
    pure = "renderers_are_pure"
    assert "rendered a second time" in _detail(_check(_CountsRenders), pure)
    assert "changed the ToolCallBatch" in _detail(_check(_MarksTheStep), pure)
    assert "emitted PlannerParseErrorEvent" in _detail(_check(_AnnouncesRenders), pure)
    assert "after a plan step" in _detail(_check(_RendersItsLastStep), pure)
    assert "by a second planner" in _detail(_check(_SignsItsTurns), pure)
    assert "the final answer read back from its record" in _detail(
        _check(_RendersTheReplyText), "a_stored_step_renders_as_given"
    )
    assert "_RendersTwoOfThree renders two calls at most" in _detail(
        _check(_RendersTwoOfThree, unreadable_reply=None),
        "renders_every_count_it_states",
    )
    compacted = "a_compacted_view_is_read"
    assert "over a view with a summary in the user's place" in _detail(
        _check(_ReadsAUserSummaryAsAReply), compacted
    )
    assert "over a view with the first step dropped" in _detail(
        _check(_ReadsOneStepOnly), compacted
    )
    assert "given a new request" in _detail(
        _check(_JoinsNoRequestAfterASummary), compacted
    )
    assert "raised PlannerParseError" in _detail(
        _check(_ReadsSummariesAsSteps), compacted
    )
    assert "two user turns in a row" in _detail(_check(_JoinsNoSummary), compacted)
    assert "one character at a time" in _detail(
        _check(_FiltersOnlyWholeHeaders), "the_filter_recovers_the_answer"
    )
    assert "'ANSWER\\nThe word is heliotrope.' for the final answer's reply" in (
        _detail(_check(_FiltersNothingOut), "the_filter_recovers_the_answer")
    )


class _ConstrainedReAct(ReActPlanner):
    """ReActPlanner on its constrained path: its bench model declares response_schema."""

    model_needs = ModelNeeds(generation_options=frozenset({"response_schema"}))

    def __init__(self, llm: ChatModel, tool_registry: ToolRegistry) -> None:
        super().__init__(llm, tool_registry, constrained_decoding=True)


_REACT = {
    "json": functools.partial(ReActPlanner, reply_format=ReplyFormat.JSON_ACTION),
    "key-value": functools.partial(ReActPlanner, reply_format=ReplyFormat.KEY_VALUE),
    "json-batch-of-3": functools.partial(ReActPlanner, max_actions_per_turn=3),
    "constrained": _ConstrainedReAct,
}


@pytest.mark.parametrize("make", list(_REACT.values()), ids=list(_REACT))
def test_the_react_planner_conforms_and_its_filter_passes_on_its_replies(
    make: Any,
) -> None:
    assert _not_passed(_check(make)) == []
    registry = ToolRegistry()
    registry.register_tool(MinimalTool())
    planner = make(ChatModel(_least()), registry)
    calls = tuple(
        Action(MinimalTool.name, {"input": word}, call_id=f"c{index}")
        for index, word in enumerate(
            ("hi", "there", "you")[: planner.max_actions_per_turn], 1
        )
    )
    answer = "forty-two, give or take"
    for reply, wanted in (
        (planner.render_step(FinalAnswer(answer)), answer),
        (planner.render_step(ToolCallBatch(Thought("echo"), calls)), ""),
    ):
        case = StreamFilterCase(
            make=planner.stream_filter,
            reply=reply.text,
            answer=wanted,
            timeout_seconds=5,
        )
        report = asyncio.run(check_conformance(case))
        assert _not_passed(report) == []


def _agent_over(make: Any, replies: Sequence[Any], native: bool) -> SimpleAgent:
    capabilities = _least().get_model_capabilities()
    if native:
        capabilities = replace(capabilities, tool_calling=True, tool_results=True)
    llm = ChatModel(ScriptedAdapter(list(replies), capabilities=capabilities))
    registry = ToolRegistry()
    registry.register_tool(MinimalTool())
    return SimpleAgent(llm, make(llm, registry), tool_executor=ToolExecutor(registry))


@pytest.mark.parametrize(
    ("make", "replies", "native", "roles"),
    [
        (
            MinimalPlanner,
            [
                'CALL\n{"tool": "minimal_echo", "input": {"input": "hi"}}',
                "ANSWER\ndone",
            ],
            False,
            ["user", "assistant", "user", "assistant"],
        ),
        (
            MinimalNativePlanner,
            [
                Message(
                    "assistant", (ToolCallBlock("p1", "minimal_echo", {"input": "hi"}),)
                ),
                "done",
            ],
            True,
            ["user", "assistant", "tool", "assistant"],
        ),
    ],
    ids=["text", "native"],
)
def test_a_simple_agent_runs_to_the_answer_with_each_minimal_planner(
    make: Any, replies: Sequence[Any], native: bool, roles: List[str]
) -> None:
    agent = _agent_over(make, replies, native)
    assert asyncio.run(asyncio.wait_for(agent.arun("echo hi"), 20)) == "done"
    messages = agent.transcript.messages
    assert [message.role for message in messages] == roles
    assert "hi" in messages[2].text
