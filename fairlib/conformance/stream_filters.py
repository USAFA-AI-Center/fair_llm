# <NOT_REVIEWED>
"""The stream filter conformance suite.

Each check gets a fresh filter and the reply and answer the case states: a
whole reply the filter's planner reads, and the answer text that planner
reads from it. Both members are synchronous, so every call of the filter
runs off the loop under the case's bound. That a filter does no I/O and
emits no event cannot be seen from outside it, so no row claims it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from fairlib.conformance._report import CheckStatus
from fairlib.conformance._runner import (
    ConformanceCase,
    Suite,
    Wrong,
    answered,
    body_check,
    failure_text,
    fed,
    finished,
    quoted,
    splits,
    streamed,
    touch,
    typed_refusal,
)
from fairlib.conformance._with_partners import (
    ReplyIsTheAnswer,
    missed,
    partners_row,
    runs_with_partners,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.events import ModelStreamAnswerEvent
from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.limits import exact_isinstance, type_name


@dataclass(frozen=True, kw_only=True)
class StreamFilterCase(ConformanceCase[AbstractStreamFilter]):
    """A stream filter to check, with one reply and the answer it holds.

    make returns a fresh filter and takes no arguments. reply is a whole reply
    the filter's planner reads, and answer is the final answer text that
    planner reads from it: the empty string for a reply that calls tools.
    """

    reply: str
    answer: str

    def __post_init__(self) -> None:
        super().__post_init__()
        for name, value in (("reply", self.reply), ("answer", self.answer)):
            if not exact_isinstance(value, str):
                raise ConfigurationError(
                    f"StreamFilterCase.{name} is a {type_name(value)}; it is a str."
                )


async def _fresh(case: StreamFilterCase) -> AbstractStreamFilter:
    """Another filter from make, beside the one the check was given."""
    made = await answered(case, case.make)
    if not exact_isinstance(made, AbstractStreamFilter):
        shown = await touch(case, lambda: type_name(made))
        raise Wrong(f"make returned a {shown}, not an AbstractStreamFilter")
    return made


def _off_the_answer(case: StreamFilterCase, how: str, joined: str) -> str:
    """What is wrong when joined is not the case's answer, or nothing."""
    if joined == case.answer:
        return ""
    return (
        f"the reply fed {how} joins to {quoted(joined)}, "
        f"not the answer {quoted(case.answer)}"
    )


async def _gives_text(case: StreamFilterCase, subject: AbstractStreamFilter) -> str:
    await streamed(case, subject, [case.reply])
    return ""


async def _an_empty_delta_gives_nothing(
    case: StreamFilterCase, subject: AbstractStreamFilter
) -> str:
    joined = []
    for piece in ("", *(part for char in case.reply for part in (char, ""))):
        text = await fed(case, subject, piece)
        if not piece and text:
            return f"feed('') gave {quoted(text)}; an empty delta gives nothing"
        joined.append(text)
    joined.append(await finished(case, subject))
    return _off_the_answer(
        case, "one character at a time between empty deltas", "".join(joined)
    )


async def _every_split_joins(
    case: StreamFilterCase, subject: AbstractStreamFilter
) -> str:
    for index, (how, pieces) in enumerate(splits(case.reply)):
        piece = subject if index == 0 else await _fresh(case)
        problem = _off_the_answer(case, how, await streamed(case, piece, pieces))
        if problem:
            return problem
    return ""


async def _refuses(case: StreamFilterCase, who: str, call: Callable[[], object]) -> str:
    """What is wrong unless call refuses with ConfigurationError in time."""
    try:
        await touch(case, call)
    except Exception as exc:
        finding = await typed_refusal(case, "spent_after_finish", who, exc)
        if finding.status is CheckStatus.FAILED:
            return finding.detail
        if not exact_isinstance(exc, ConfigurationError):
            shown = await failure_text(case, exc)
            return f"{who} raised {shown}, not a ConfigurationError"
        return ""
    return f"{who} returned instead of refusing with ConfigurationError"


async def _spent_after_finish(
    case: StreamFilterCase, subject: AbstractStreamFilter
) -> str:
    await streamed(case, subject, [case.reply])
    for who, call in (
        ("a feed after finish", lambda: subject.feed(case.reply)),
        ("a second finish", subject.finish),
    ):
        problem = await _refuses(case, who, call)
        if problem:
            return problem
    unfed = await _fresh(case)
    await finished(case, unfed)
    return await _refuses(
        case, "a feed after a finish with nothing fed", lambda: unfed.feed(case.reply)
    )


async def _instances_share_nothing(
    case: StreamFilterCase, subject: AbstractStreamFilter
) -> str:
    """Two filters fed in turn, one character each; the second ends after the first."""
    other = await _fresh(case)
    reply = case.reply
    half = len(reply) // 2
    mine, theirs = [], []
    for index, char in enumerate(reply):
        mine.append(await fed(case, subject, char))
        if index < half:
            theirs.append(await fed(case, other, char))
    mine.append(await finished(case, subject))
    for char in reply[half:]:
        theirs.append(await fed(case, other, char))
    theirs.append(await finished(case, other))
    return _off_the_answer(
        case, "beside a second filter", "".join(mine)
    ) or _off_the_answer(case, "after a second filter finished", "".join(theirs))


async def _runs_with_partners(
    case: StreamFilterCase, subject: AbstractStreamFilter
) -> str:
    """The filter on a planner that streams the reply, whose answer events join to the answer."""
    ran = await runs_with_partners(
        case,
        replies=(case.reply,),
        planner=lambda llm, registry: ReplyIsTheAnswer(llm, subject),
    )
    joined = "".join(event.text for event in ran.of(ModelStreamAnswerEvent))
    problem = await missed(case, ran, answer=case.reply)
    return problem or _off_the_answer(case, "in a run", joined)


SUITE: Suite[StreamFilterCase, AbstractStreamFilter] = Suite(
    interface="AbstractStreamFilter",
    checks=(
        body_check(
            "feed_and_finish_give_text", "AbstractStreamFilter.feed", _gives_text
        ),
        body_check(
            "an_empty_delta_gives_nothing",
            "AbstractStreamFilter.feed",
            _an_empty_delta_gives_nothing,
        ),
        body_check(
            "every_split_joins_to_the_answer",
            "AbstractStreamFilter.feed",
            _every_split_joins,
        ),
        body_check(
            "spent_after_finish", "AbstractStreamFilter.finish", _spent_after_finish
        ),
        body_check(
            "instances_share_nothing", "AbstractStreamFilter", _instances_share_nothing
        ),
        partners_row("AbstractStreamFilter.feed", _runs_with_partners),
    ),
    subject_type=AbstractStreamFilter,
)


__all__ = ["StreamFilterCase"]
