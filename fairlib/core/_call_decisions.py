# <NOT_REVIEWED>
# fairlib/core/_call_decisions.py
"""A call's decision: the chain's verdict, and the record a paused call keeps of it.

ToolExecutor walks the authorizer chain to a verdict, records an allow or an
Ask as a paused call's decision, and on a resumed pass reads the decision
back and uses it without the chain. The texts the model reads for a paused,
refused or unstarted call live here beside them.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Set, Tuple, cast

from pydantic import BaseModel

from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    InputRequired,
    ToolInvocationError,
)
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
from fairlib.core.limits import bounded, exact_isinstance, type_name
from fairlib.core.message import Action
from fairlib.core.persistence import plain_containers
from fairlib.core.session_records import (
    CallPause,
    CallResume,
    InputRequest,
    InputResponse,
)
from fairlib.core.tool_input_schema import input_wire_dump

# What a verdict of the authorizer chain is.
_Kind = Literal["allow", "deny", "ask"]


@dataclass(frozen=True)
class _Verdict:
    """The chain's answer for one call: its kind, who decided and why, and what runs.

    arguments is the input in wire form at the verdict. rewrite is the
    arguments object of the last authorizer that rewrote the input, or of the
    person when by_person is True, or None. refusal is set when the verdict
    ends the run. told is the reason the model reads for a Deny when it is
    not reason itself. asks holds each Ask of an ask verdict as (authorizer
    name, prompt), in chain order, and requests the InputRequest minted for
    each, once a person was to be asked.
    """

    kind: _Kind
    decided_by: str
    reason: str
    arguments: Any
    rewrite: Optional[Dict[str, Any]] = None
    refusal: Optional[FairlibError] = None
    told: Optional[str] = None
    by_person: bool = False
    asks: Tuple[Tuple[str, str], ...] = ()
    requests: Tuple[InputRequest, ...] = ()


@dataclass(frozen=True)
class _Recorded:
    """A decision as a paused call records it and a resumed pass gives it back.

    verdict "allow" let the call run with arguments, and "ask" waits on a
    person for requests. tool and key name the call it was decided for: the
    tool and its input in wire form before any rewrite. rewrite says who
    changed the arguments ("authorizer" or "person"), or None. by is who
    decided an allow, or the first authorizer that asked.
    """

    verdict: Literal["allow", "ask"]
    tool: str
    key: Any
    arguments: Any
    rewrite: Optional[str]
    by: str
    requests: Tuple[InputRequest, ...] = ()

    def to_json(self) -> Dict[str, Any]:
        """The JSON a CallPause holds as its decision."""
        return {
            "verdict": self.verdict,
            "tool": self.tool,
            "input": self.key,
            "arguments": self.arguments,
            "rewrite": self.rewrite,
            "by": self.by,
            "requests": [request.to_dict() for request in self.requests],
        }


def _verdict_of(recorded: _Recorded) -> _Verdict:
    """The verdict a recorded decision stands for, used without the chain."""
    rewrite = (
        None
        if recorded.rewrite is None
        else cast(Dict[str, Any], dict(recorded.arguments))
    )
    by_person = recorded.rewrite == "person"
    if recorded.verdict == "allow":
        return _Verdict(
            "allow",
            recorded.by,
            "",
            recorded.arguments,
            rewrite=rewrite,
            by_person=by_person,
        )
    return _Verdict(
        "ask",
        recorded.by,
        recorded.requests[0].prompt,
        recorded.arguments,
        rewrite=rewrite,
        by_person=by_person,
        asks=tuple((recorded.by, request.prompt) for request in recorded.requests),
        requests=recorded.requests,
    )


def _recorded_of(
    verdict: _Verdict, kind: Literal["allow", "ask"], tool_name: str, key: Any
) -> _Recorded:
    """The decision a pause records for verdict, decided for tool_name and key."""
    rewrite = None
    if verdict.rewrite is not None:
        rewrite = "person" if verdict.by_person else "authorizer"
    return _Recorded(
        kind,
        tool_name,
        key,
        verdict.arguments,
        rewrite,
        verdict.decided_by,
        verdict.requests if kind == "ask" else (),
    )


def _pause_of(
    requests: Tuple[InputRequest, ...],
    state: Any,
    recorded: _Recorded,
    answered: Tuple[Tuple[InputRequest, InputResponse], ...],
) -> CallPause:
    """The CallPause of a call that waits on requests, holding its decision when it has JSON form.

    A decision whose input has no JSON form is left out, so a pass that
    resumes the call decides it again.
    """
    try:
        return CallPause(
            requests, state=state, decision=recorded.to_json(), answered=answered
        )
    except ConfigurationError:
        return CallPause(requests, state=state, answered=answered)


def _person_allows(verdict: _Verdict) -> _Verdict:
    """The allow a person's Yes to every Ask of verdict gives, on the arguments the person saw."""
    return _Verdict(
        "allow",
        "person",
        "",
        verdict.arguments,
        rewrite=verdict.rewrite,
        by_person=verdict.by_person,
    )


# The sentence an observation starts with when the manager's checks refuse the
# re-call of a tool's own pause, so the model knows the call ran once before.
_RECALL_NOTE = (
    "This call ran earlier and waited for a person's input. Called again with "
    "the answers, it was refused before the tool ran again.\n\n"
)


# What the model reads for a call that waits on a person.
_ASK_PAUSED = "A person must approve it before it runs."
_TOOL_PAUSED = "The tool asked a question."


# The Deny reasons a person's answer, or the lack of one, gives.
_PERSON_SAID_NO = "A person did not approve it."
_NOBODY_ASKED = "It needs a person's approval, and nobody could be asked."


def _wire_or_none(model: BaseModel) -> Any:
    """model's input in wire form, or None when it has none."""
    try:
        return input_wire_dump(model)
    except ConfigurationError:
        return None


def _recorded_from(value: object, call_id: str) -> Optional[_Recorded]:
    """Read the decision a CallResume carries, as a paused call recorded it.

    Raises:
        ConfigurationError: When value is neither None nor a decision this
            executor records, naming call_id.
    """
    if value is None:
        return None
    what = f"CallResume.decision of call '{call_id}'"
    refusal = ConfigurationError(
        f"{what} is not a decision a paused call recorded; pass the decision "
        "its CallPause holds."
    )
    plain = plain_containers(value, what=what)
    if type(plain) is not dict or set(plain) != {
        "verdict",
        "tool",
        "input",
        "arguments",
        "rewrite",
        "by",
        "requests",
    }:
        raise refusal
    verdict = plain["verdict"]
    if (
        verdict not in ("allow", "ask")
        or type(plain["tool"]) is not str
        or plain["rewrite"] not in (None, "authorizer", "person")
        or type(plain["by"]) is not str
        or type(plain["requests"]) is not list
        or (verdict == "ask") != bool(plain["requests"])
        or (plain["rewrite"] is not None and type(plain["arguments"]) is not dict)
    ):
        raise refusal
    try:
        requests = tuple(InputRequest.from_dict(entry) for entry in plain["requests"])
    except ConfigurationError as exc:
        raise refusal from exc
    return _Recorded(
        verdict,
        plain["tool"],
        plain["input"],
        plain["arguments"],
        plain["rewrite"],
        plain["by"],
        requests,
    )


def _checked_resume(
    resume: object,
) -> Tuple[Dict[str, Tuple[CallResume, Optional[_Recorded]]], Set[str]]:
    """resume as a run holds it, and the request ids it names.

    Raises:
        ConfigurationError: When resume is neither None nor a mapping of a
            non-empty str call id to a CallResume, or a CallResume holds a
            decision no paused call recorded, an Ask's decision for a tool's
            own pause, or a policy answer to no request of its Ask.
    """
    if resume is None:
        return {}, set()
    if not exact_isinstance(resume, Mapping):
        raise ConfigurationError(
            "ToolExecutor.run takes resume as a mapping of call id to "
            f"CallResume, not a {type_name(resume)}."
        )
    held: Dict[str, Tuple[CallResume, Optional[_Recorded]]] = {}
    known: Set[str] = set()
    for call_id, entry in cast(Mapping[object, object], resume).items():
        if type(call_id) is not str or not call_id:
            raise ConfigurationError(
                "ToolExecutor.run takes resume keyed by a non-empty str call id, "
                f"not a {type_name(call_id)}."
            )
        if type(entry) is not CallResume:
            raise ConfigurationError(
                f"ToolExecutor.run takes a CallResume for call '{call_id}', not a "
                f"{type_name(entry)}."
            )
        recorded = _recorded_from(entry.decision, call_id)
        asked = recorded is not None and recorded.verdict == "ask"
        if entry.tool_paused and asked:
            raise ConfigurationError(
                f"The CallResume of call '{call_id}' says its tool paused, and "
                "its decision says an authorizer asked; it never reached its tool."
            )
        ids = (
            {request.request_id for request in recorded.requests}
            if recorded is not None
            else set()
        )
        if entry.policy and (
            not asked or any(answer.request_id not in ids for answer in entry.policy)
        ):
            raise ConfigurationError(
                f"The CallResume of call '{call_id}' holds a policy answer to no "
                "request its decision asked."
            )
        known |= ids
        known |= {answer.request_id for answer in (*entry.policy, *entry.responses)}
        held[call_id] = (entry, recorded)
    return held, known


def _removed_while_paused(tool_name: str, resume: CallResume) -> ToolInvocationError:
    """The refusal of a resumed call whose tool is no longer registered, saying what happened to it."""
    happened = (
        "It ran and waited for a person's input, and no tool of that name is "
        "registered now, so the call cannot finish."
        if resume.tool_paused
        else "A person was asked to approve it, and no tool of that name is "
        "registered now, so it never ran."
    )
    return ToolInvocationError(
        happened,
        tool_name=bounded(tool_name, MAX_QUOTED_KEY_CHARS),
        kind=ToolInvocationError.Kind.TOOL_NOT_FOUND,
        retryable=False,
    )


def _not_started(action: Action) -> ToolInvocationError:
    """The error of a call a batch did not start because an earlier call of it paused."""
    return ToolInvocationError(
        "It was not started, because an earlier call of its turn waits for a "
        "person's input.",
        tool_name=bounded(action.tool_name, MAX_QUOTED_KEY_CHARS),
        retryable=False,
    )


def _rekinded(tool_name: str, paused: ToolInvocationError) -> ToolInvocationError:
    """A failed call for a paused error a tool let out: only the executor pauses a call."""
    error = ToolInvocationError(
        "A call this tool made waits for a person's input, so this call has no "
        "result of its own.",
        tool_name=tool_name,
        retryable=False,
    )
    error.__cause__ = paused
    return error


def _input_required_problem(exc: InputRequired, held: Set[str]) -> Optional[str]:
    """Why the executor refuses a tool's InputRequired, or None when it is a pause.

    held is the request ids the run already holds.
    """
    requests = exc.requests
    if type(requests) not in (list, tuple):
        return f"its requests are a {type_name(requests)}, not a list"
    if not requests:
        return "it asks nothing"
    ids: List[str] = []
    for request in requests:
        if type(request) is not InputRequest:
            return f"a request is a {type_name(request)}, not an InputRequest"
        ids.append(request.request_id)
    if len(set(ids)) != len(ids):
        return "two of its requests share an id"
    if any(request_id in held for request_id in ids):
        return "a request reuses an id this run already holds"
    return None
