# tests/core/test_session_store_checks.py
"""The checks every session store shares, each refusal on its own."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from fairlib import (
    checked_batch,
    checked_drop,
    checked_fork,
    checked_search,
    checked_start,
    search_text,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Observation,
    Thought,
    ToolCallBatch,
)
from fairlib.core.session_records import Commit, Rewound, Status
from fairlib.core.types import SessionStatus


def _commits(session_id: str, start: int, count: int) -> tuple:
    return tuple(
        Commit(
            kind="user",
            content=Message.user(f"turn {start + i}"),
            session_id=session_id,
            position=start + i,
            boundary=i == count - 1,
        )
        for i in range(count)
    )


# checked_batch


def test_a_batch_stamped_from_the_expected_position_with_a_boundary_on_its_last_is_returned():
    batch = _commits("s1", 2, 3)
    assert checked_batch(list(batch), "s1", 2) == batch


def test_a_batch_of_one_record_marked_as_the_boundary_is_returned():
    batch = _commits("s1", 0, 1)
    assert checked_batch(batch, "s1", 0) == batch


@pytest.mark.parametrize(
    "records",
    [
        (),
        _commits("s1", 1, 2),
        _commits("s2", 0, 2),
        (_commits("s1", 0, 1)[0], _commits("s1", 7, 1)[0]),
    ],
    ids=["empty", "from 1 not 0", "another session", "a gap"],
)
def test_an_empty_batch_or_one_stamped_otherwise_is_refused(records: Any):
    with pytest.raises(ConfigurationError, match="stamped"):
        checked_batch(records, "s1", 0)


@pytest.mark.parametrize(
    "flags",
    [(False, False), (True, True), (True, False), (False, True, False)],
    ids=["none", "both", "first only", "middle"],
)
def test_a_batch_whose_boundary_is_not_on_its_last_record_alone_is_refused(
    flags: tuple,
):
    batch = tuple(
        replace(record, boundary=flag)
        for record, flag in zip(_commits("s1", 0, len(flags)), flags)
    )
    with pytest.raises(ConfigurationError, match="boundary"):
        checked_batch(batch, "s1", 0)


@pytest.mark.parametrize("bad", ["0", None, True, 1.0])
def test_an_expected_position_that_is_not_an_int_is_refused(bad: Any):
    with pytest.raises(ConfigurationError, match="expected position"):
        checked_batch(_commits("s1", 0, 1), "s1", bad)


def test_a_batch_holding_something_that_is_not_a_record_is_refused():
    with pytest.raises(ConfigurationError, match="session record"):
        checked_batch((_commits("s1", 0, 1)[0], "not a record"), "s1", 0)  # pyright: ignore[reportArgumentType]


def test_a_batch_that_is_a_str_is_refused():
    with pytest.raises(ConfigurationError):
        checked_batch("records", "s1", 0)  # pyright: ignore[reportArgumentType]


# checked_start


def test_a_read_start_is_returned_as_an_int():
    assert checked_start(0) == 0
    assert checked_start(7) == 7


@pytest.mark.parametrize("bad", ["1", None, True, -1, 2.0])
def test_a_read_start_that_is_not_a_non_negative_int_is_refused(bad: Any):
    with pytest.raises(ConfigurationError, match="read start"):
        checked_start(bad)


# checked_fork


def test_a_fork_one_past_a_held_position_onto_a_free_id_is_returned():
    assert checked_fork("s1", "s2", 3, held={0, 1, 2}, target_held=False) == 3
    assert checked_fork("s1", "s2", 1, held={0, 2}, target_held=False) == 1


@pytest.mark.parametrize("position", [0, 2, 4, 9])
def test_a_fork_at_0_or_not_one_past_a_held_position_is_refused(position: int):
    with pytest.raises(ConfigurationError):
        checked_fork("s1", "s2", position, held={0, 2}, target_held=False)


def test_a_fork_of_a_source_not_held_is_refused():
    with pytest.raises(ConfigurationError, match="not held"):
        checked_fork("s1", "s2", 1, held=set(), target_held=False)


def test_a_fork_onto_an_id_already_held_is_refused():
    with pytest.raises(ConfigurationError, match="already held"):
        checked_fork("s1", "s2", 1, held={0}, target_held=True)


@pytest.mark.parametrize("bad", ["1", None, True, 1.0])
def test_a_fork_position_that_is_not_an_int_is_refused(bad: Any):
    with pytest.raises(ConfigurationError, match="fork position"):
        checked_fork("s1", "s2", bad, held={0}, target_held=False)


# checked_drop


def test_a_drop_of_held_positions_below_the_last_is_returned_sorted():
    assert checked_drop("s1", [2, 0], held={0, 1, 2, 3}) == (0, 2)
    assert checked_drop("s1", (), held={0, 1}) == ()


def test_a_drop_naming_a_position_not_held_is_refused():
    with pytest.raises(ConfigurationError, match="not held"):
        checked_drop("s1", [1, 5], held={0, 1, 2})


def test_a_drop_naming_the_last_record_is_refused():
    with pytest.raises(ConfigurationError, match="last record"):
        checked_drop("s1", [2], held={0, 1, 2})


@pytest.mark.parametrize("bad", ["1", None, True, 1.0])
def test_a_dropped_position_that_is_not_an_int_is_refused(bad: Any):
    with pytest.raises(ConfigurationError, match="dropped position"):
        checked_drop("s1", [0, bad], held={0, 1, 2})


@pytest.mark.parametrize("bad", [3, None, "01", b"01", {0: 1}, {0}])
def test_a_drop_whose_positions_are_not_a_list_or_tuple_is_refused(bad: Any):
    with pytest.raises(ConfigurationError, match="list or tuple"):
        checked_drop("s1", bad, held={0, 1, 2})


# checked_search


def test_a_query_is_lower_cased_and_the_limit_returned():
    assert checked_search("Needle", None) == ("needle", None)
    assert checked_search("Needle", 2) == ("needle", 2)
    assert checked_search("", 0) == ("", 0)


@pytest.mark.parametrize("bad", [None, 7, b"x"])
def test_a_query_that_is_not_a_str_is_refused(bad: Any):
    with pytest.raises(ConfigurationError, match="query"):
        checked_search(bad, None)


@pytest.mark.parametrize("bad", ["2", True, -1, 1.0])
def test_a_limit_that_is_not_none_or_a_non_negative_int_is_refused(bad: Any):
    with pytest.raises(ConfigurationError, match="limit"):
        checked_search("needle", bad)


# search_text


def test_search_text_is_a_commits_message_text_lower_cased():
    commit = Commit(
        kind="user", content=Message.user("The Needle"), session_id="s1", position=0
    )
    assert search_text(commit) == "the needle"


def test_search_text_of_a_step_is_its_thought_and_each_calls_name_and_input():
    batch = ToolCallBatch(
        Thought("Look It Up"),
        (
            Action("Web_Search", {"Query": "Caf\u00e9"}, call_id="a"),
            Action("clock", "Now", call_id="b"),
        ),
    )
    text = search_text(Commit("step", batch, call_ids=("a", "b")))
    assert "look it up" in text
    assert "web_search" in text
    assert '{"query": "caf\u00e9"}' in text
    assert "clock" in text
    assert '"now"' in text


def test_search_text_of_a_final_answer_and_an_observation_is_their_text():
    assert search_text(Commit("step", FinalAnswer("The Answer"))) == "the answer"
    seen = Commit("observation", Observation("echo", "Two Hits"), call_ids=("a",))
    assert search_text(seen) == "two hits"


def test_search_text_is_a_status_metadata_as_json_lower_cased():
    status = Status(
        status=SessionStatus.IDLE,
        metadata={"Job": "Needle"},
        session_id="s1",
        position=0,
    )
    assert search_text(status) == '{"job": "needle"}'


def test_search_text_is_empty_for_every_other_record():
    assert search_text(Rewound(0, session_id="s1", position=0)) == ""
