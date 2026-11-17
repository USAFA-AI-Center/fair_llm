# tests/core/test_pause_values.py
"""The values and contracts a paused tool call is made of.

The error a tool raises to ask a person, the kind its failure carries, what a
paused result and a resume hold, the channel a person answers through, and the
state a tool may keep across a pause.
"""

import dataclasses
import importlib
import inspect
from typing import Any

import pytest

import fairlib
from fairlib.conformance import partners
from fairlib.core import errors, events, session_records, types
from fairlib.core.errors import ConfigurationError, FairlibError, ToolInvocationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.session_records import InputRequest, InputResponse
from fairlib.core.types import SideEffect, TextResult


def _paused_kind() -> ToolInvocationError.Kind:
    return ToolInvocationError.Kind["PAUSED"]


def _paused_error(
    message: str = "It needs a person's approval.",
) -> ToolInvocationError:
    return ToolInvocationError(message, tool_name="deploy", kind=_paused_kind())


def _pause(**overrides: Any) -> session_records.CallPause:
    fields: dict[str, Any] = {"requests": (InputRequest("Which region?"),)}
    fields.update(overrides)
    return session_records.CallPause(**fields)


def _result(**overrides: Any) -> types.ToolCallResult:
    fields: dict[str, Any] = {
        "tool_name": "deploy",
        "observation": "obs",
        "succeeded": False,
        "side_effect": SideEffect.MUTATING,
    }
    fields.update(overrides)
    return types.ToolCallResult(**fields)


def _post(**overrides: Any) -> events.ToolCallPostEvent:
    fields: dict[str, Any] = {
        "run_id": "run-0",
        "call_id": "call-0",
        "step": 0,
        "tool_name": "deploy",
        "tool_input": {},
        "succeeded": False,
        "observation": "obs",
        "call_index": 0,
    }
    fields.update(overrides)
    return events.ToolCallPostEvent(**fields)


def _input_channel() -> type:
    return importlib.import_module("fairlib.core.interfaces.input_channel").InputChannel


class TestInputRequired:
    def test_it_is_a_fairlib_error_holding_what_the_tool_gave(self) -> None:
        requests = [InputRequest("Which region?")]
        raised = errors.InputRequired(requests, state={"build": 7})
        assert isinstance(raised, FairlibError)
        assert raised.requests is requests
        assert raised.state == {"build": 7}

    def test_state_is_none_unless_given(self) -> None:
        assert errors.InputRequired([InputRequest("Which region?")]).state is None

    def test_the_constructor_checks_nothing_so_the_executor_settles_a_bad_raise(
        self,
    ) -> None:
        odd = object()
        raised = errors.InputRequired([], state=odd)  # pyright: ignore[reportArgumentType]
        assert raised.requests == []
        assert raised.state is odd

    def test_it_is_a_root_name(self) -> None:
        assert fairlib.InputRequired is errors.InputRequired
        assert "InputRequired" in fairlib.__all__
        assert "InputRequired" in errors.__all__


class TestThePausedKind:
    def test_it_is_neither_a_refusal_nor_retryable(self) -> None:
        paused = _paused_error()
        assert paused.kind.value == "paused"
        assert paused.refused is False
        assert paused.retryable is False

    def test_its_observation_says_the_call_waits_for_a_person(self) -> None:
        assert _paused_error().failure_text() == (
            "The call to tool 'deploy' is waiting for a person's input: It needs "
            "a person's approval. It has no result until the person answers."
        )

    def test_a_message_with_no_closing_stop_gets_one(self) -> None:
        assert _paused_error("Which region").failure_text() == (
            "The call to tool 'deploy' is waiting for a person's input: Which "
            "region. It has no result until the person answers."
        )

    def test_with_no_message_it_still_names_the_tool(self) -> None:
        assert _paused_error("").failure_text() == (
            "The call to tool 'deploy' is waiting for a person's input. It has "
            "no result until the person answers."
        )

    def test_it_keeps_its_kind_under_another_tool_name(self) -> None:
        relabeled = _paused_error().with_tool_name("outer")
        assert relabeled.kind is _paused_kind()
        assert relabeled.tool_name == "outer"


class TestUnavailable:
    def test_it_is_a_bare_value_that_says_nobody_could_answer(self) -> None:
        assert dataclasses.fields(session_records.Unavailable) == ()
        assert session_records.Unavailable() == session_records.Unavailable()

    def test_it_is_a_root_name(self) -> None:
        assert fairlib.Unavailable is session_records.Unavailable
        assert "Unavailable" in fairlib.__all__


class TestCallResume:
    def test_its_fields_and_defaults(self) -> None:
        resume = session_records.CallResume()
        assert [field.name for field in dataclasses.fields(resume)] == [
            "decision",
            "policy",
            "responses",
            "state",
            "tool_paused",
        ]
        assert (
            resume.decision,
            resume.policy,
            resume.responses,
            resume.state,
            resume.tool_paused,
        ) == (None, (), (), None, False)

    def test_a_tools_own_pause_carries_its_answers_and_state(self) -> None:
        answer = InputResponse("r-1", allowed=True, answer="eu-west")
        resume = session_records.CallResume(
            responses=[answer],  # pyright: ignore[reportArgumentType]
            state={"build": 7},
            tool_paused=True,
        )
        assert resume.responses == (answer,)
        assert resume.state == {"build": 7}
        with pytest.raises(TypeError):
            resume.state["build"] = 8  # pyright: ignore[reportArgumentType, reportCallIssue, reportIndexIssue, reportOptionalSubscript]

    def test_an_asks_answers_are_the_policy(self) -> None:
        answer = InputResponse("r-1", allowed=False)
        resume = session_records.CallResume(decision="asking", policy=[answer])  # pyright: ignore[reportArgumentType]
        assert resume.policy == (answer,)
        assert resume.decision == "asking"

    @pytest.mark.parametrize("name", ["policy", "responses"])
    def test_an_answer_that_is_not_an_input_response_is_refused(
        self, name: str
    ) -> None:
        with pytest.raises(ConfigurationError, match=f"CallResume.{name}"):
            session_records.CallResume(**{name: ["yes"], "tool_paused": True})

    @pytest.mark.parametrize("name", ["decision", "state"])
    def test_a_value_that_is_not_json_is_refused(self, name: str) -> None:
        with pytest.raises(ConfigurationError, match=f"CallResume.{name}"):
            session_records.CallResume(**{name: object(), "tool_paused": True})

    @pytest.mark.parametrize("value", [1, "yes", None])
    def test_tool_paused_is_a_real_bool(self, value: object) -> None:
        with pytest.raises(ConfigurationError, match="CallResume.tool_paused"):
            session_records.CallResume(tool_paused=value)  # pyright: ignore[reportArgumentType]

    def test_answers_for_a_tool_that_did_not_pause_are_refused(self) -> None:
        answer = InputResponse("r-1", allowed=True)
        with pytest.raises(ConfigurationError, match="tool_paused"):
            session_records.CallResume(responses=[answer])  # pyright: ignore[reportArgumentType]

    def test_state_for_a_tool_that_did_not_pause_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="tool_paused"):
            session_records.CallResume(state={"build": 7})

    def test_it_is_a_root_name(self) -> None:
        assert fairlib.CallResume is session_records.CallResume
        assert "CallResume" in fairlib.__all__


class TestCallPause:
    def test_its_fields_and_defaults(self) -> None:
        request = InputRequest("Which region?")
        pause = session_records.CallPause([request])  # pyright: ignore[reportArgumentType]
        assert [field.name for field in dataclasses.fields(pause)] == [
            "requests",
            "state",
            "decision",
            "answered",
        ]
        assert (pause.requests, pause.state, pause.decision, pause.answered) == (
            (request,),
            None,
            None,
            (),
        )

    def test_a_pause_with_nothing_to_ask_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="nothing to ask"):
            session_records.CallPause(())

    def test_a_request_that_is_not_an_input_request_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="CallPause.requests"):
            session_records.CallPause(["Which region?"])  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize("name", ["state", "decision"])
    def test_a_value_that_is_not_json_is_refused(self, name: str) -> None:
        with pytest.raises(ConfigurationError, match=f"CallPause.{name}"):
            _pause(**{name: {1, 2}})

    def test_an_answer_is_held_beside_the_request_it_answers(self) -> None:
        request = InputRequest("Run it?", origin="authorizer")
        answer = InputResponse(request.request_id, allowed=True)
        pause = _pause(answered=[(request, answer)])
        assert pause.answered == ((request, answer),)

    def test_an_answer_naming_another_request_is_refused(self) -> None:
        request = InputRequest("Run it?", origin="authorizer")
        answer = InputResponse("someone-else", allowed=True)
        with pytest.raises(ConfigurationError, match="CallPause.answered"):
            _pause(answered=[(request, answer)])

    @pytest.mark.parametrize(
        "entry",
        [
            "yes",
            (InputRequest("Run it?"),),
            [InputRequest("Run it?"), InputResponse("r", allowed=True)],
        ],
    )
    def test_an_answered_entry_that_is_not_a_pair_is_refused(
        self, entry: object
    ) -> None:
        with pytest.raises(ConfigurationError, match="CallPause.answered"):
            _pause(answered=[entry])

    def test_state_is_held_read_only(self) -> None:
        pause = _pause(state={"build": [1, 2]})
        assert pause.state == {"build": (1, 2)}
        with pytest.raises(TypeError):
            pause.state["build"] = 8  # pyright: ignore[reportArgumentType, reportCallIssue, reportIndexIssue, reportOptionalSubscript]


class TestAPausedResult:
    def test_a_result_is_neither_paused_nor_left_undispatched_by_default(
        self,
    ) -> None:
        result = _result()
        assert result.pause is None
        assert result.not_dispatched is False

    def test_a_paused_result_is_a_failed_call_with_a_paused_error(self) -> None:
        pause = _pause()
        result = _result(error=_paused_error(), pause=pause, dispatched=False)
        assert result.pause is pause
        assert result.succeeded is False

    def test_a_tools_own_pause_ran_its_tool(self) -> None:
        assert _result(error=_paused_error(), pause=_pause()).dispatched is True

    def test_a_paused_result_that_succeeded_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="paused"):
            _result(
                succeeded=True,
                output=TextResult(result="x"),
                error=_paused_error(),
                pause=_pause(),
            )

    def test_a_paused_result_with_no_error_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="PAUSED"):
            _result(pause=_pause())

    def test_a_paused_result_with_another_kind_of_error_is_refused(self) -> None:
        other = ToolInvocationError("boom", tool_name="deploy")
        with pytest.raises(ConfigurationError, match="PAUSED"):
            _result(error=other, pause=_pause())

    def test_a_paused_error_on_a_result_with_no_pause_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="CallPause"):
            _result(error=_paused_error())

    @pytest.mark.parametrize("value", [{"requests": []}, "paused", True])
    def test_a_pause_that_is_not_a_call_pause_is_refused(self, value: object) -> None:
        with pytest.raises(ConfigurationError, match="CallPause"):
            _result(error=_paused_error(), pause=value)

    def test_a_call_left_undispatched_did_not_reach_its_tool(self) -> None:
        result = _result(not_dispatched=True, dispatched=False)
        assert result.not_dispatched is True
        assert result.dispatched is False

    def test_an_undispatched_call_that_reached_its_tool_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="not_dispatched"):
            _result(not_dispatched=True)

    def test_an_undispatched_call_that_paused_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="not_dispatched"):
            _result(
                not_dispatched=True,
                dispatched=False,
                error=_paused_error(),
                pause=_pause(),
            )

    @pytest.mark.parametrize("value", [1, "yes", None])
    def test_not_dispatched_is_a_real_bool(self, value: object) -> None:
        with pytest.raises(ConfigurationError, match="not_dispatched"):
            _result(not_dispatched=value, dispatched=False)


class TestThePostEventOfAPause:
    def test_a_post_event_is_not_paused_by_default(self) -> None:
        assert _post().paused is False

    def test_a_paused_post_event_is_a_call_that_did_not_finish(self) -> None:
        assert _post(paused=True, error=_paused_error()).paused is True

    def test_a_paused_post_event_that_succeeded_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="paused"):
            _post(paused=True, succeeded=True, output=TextResult(result="x"))

    @pytest.mark.parametrize("value", [1, "yes", None])
    def test_paused_is_a_real_bool(self, value: object) -> None:
        with pytest.raises(ConfigurationError, match="paused"):
            _post(paused=value)

    def test_output_stays_the_last_field(self) -> None:
        names = [field.name for field in dataclasses.fields(events.ToolCallPostEvent)]
        assert names[-2:] == ["paused", "output"]


class TestTheInputChannelContract:
    def test_it_cannot_be_built_without_request(self) -> None:
        with pytest.raises(TypeError):
            _input_channel()()

    def test_request_is_its_one_abstract_member_and_is_async(self) -> None:
        channel = _input_channel()
        assert channel.__abstractmethods__ == frozenset({"request"})
        assert inspect.iscoroutinefunction(channel.request)
        assert list(inspect.signature(channel.request).parameters) == [
            "self",
            "request",
        ]

    def test_it_is_a_root_name(self) -> None:
        assert fairlib.InputChannel is _input_channel()
        assert "InputChannel" in fairlib.__all__

    @pytest.mark.asyncio
    async def test_the_minimal_partner_answers_unavailable_to_every_request(
        self,
    ) -> None:
        channel = partners.MinimalInputChannel()
        assert type(channel).__bases__ == (_input_channel(),)
        for request in (
            InputRequest("Run it?", origin="authorizer"),
            InputRequest("Which region?"),
        ):
            answer = await channel.request(request)
            assert type(answer) is session_records.Unavailable
        assert "MinimalInputChannel" in partners.__all__


class TestToolRunState:
    @pytest.mark.parametrize("name", ["run_state", "restore_run_state"])
    def test_both_members_are_async_and_optional(self, name: str) -> None:
        assert inspect.iscoroutinefunction(getattr(AbstractTool, name))
        assert name not in AbstractTool.__abstractmethods__

    @pytest.mark.asyncio
    async def test_a_tool_that_keeps_nothing_returns_none_and_takes_its_state_back(
        self,
    ) -> None:
        tool = partners.MinimalTool()
        state = await tool.run_state()
        assert state is None
        assert await tool.restore_run_state(state) is None

    def test_restore_takes_the_state_run_state_returned(self) -> None:
        parameters = inspect.signature(AbstractTool.restore_run_state).parameters
        assert list(parameters) == ["self", "state"]
        assert list(inspect.signature(AbstractTool.run_state).parameters) == ["self"]


class TestPauseRefused:
    def test_it_is_an_invalid_input_and_a_root_name(self) -> None:
        refused = getattr(errors, "PauseRefused")
        assert issubclass(refused, errors.InvalidAgentInputError)
        assert getattr(fairlib, "PauseRefused") is refused
        assert "PauseRefused" in errors.__all__


class TestThePausedStatus:
    """Paused is read from the fold, so no Status record holds it."""

    def test_it_is_a_session_status(self) -> None:
        assert types.SessionStatus("paused").name == "PAUSED"

    def test_a_status_record_holding_it_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="paused"):
            session_records.Status(types.SessionStatus("paused"))

    def test_a_stored_status_holding_it_is_refused(self) -> None:
        document = session_records.Status(types.SessionStatus.RUNNING).to_dict()
        document["status"] = "paused"
        with pytest.raises(ConfigurationError, match="paused"):
            session_records.record_from_dict(document)


class TestTheResumeEvents:
    @pytest.mark.parametrize(
        ("name", "fields"),
        [
            ("AuthorizerChainChangedEvent", {"saved": ("a",), "current": ("b",)}),
            ("ToolRunStateIgnoredEvent", {"tool_name": "cursor"}),
        ],
    )
    def test_each_is_a_root_event_holding_its_fields(
        self, name: str, fields: dict
    ) -> None:
        event = getattr(events, name)(**fields)
        assert type(event).__bases__ == (events.FairlibEvent,)
        assert {key: getattr(event, key) for key in fields} == fields
        assert getattr(fairlib, name) is type(event)

    def test_a_run_start_is_a_first_run_unless_it_says_otherwise(self) -> None:
        from fairlib.core.message import Message

        start = events.AgentRunStartEvent("run-1", Message.user("go"), ())
        assert getattr(start, "resume") is None
