# <NOT_REVIEWED>
# tests/modules/agent/test_console_records.py
"""An outcome a typed event or error reports logs below WARNING."""

from __future__ import annotations

import logging

import pytest

import fairlib.core.config as config_mod
from fairlib.core.errors import (
    InvalidAgentInputError,
    LoopGuardStoppedError,
    MaxStepsExceeded,
    PlannerParseError,
)
from fairlib.core.events import (
    AuthorizationEvent,
    LoopGuardTrippedEvent,
    NetworkEgressDeniedEvent,
    PlannerParseErrorEvent,
)
from tests.modules.agent.test_input_screen_sites import (
    FLAG,
    _agent,
    _manager,
    _Probe,
    _run,
    _Screen,
    _turn,
)


class _Reaching(_Probe):
    name = "reaching"
    network_egress = (("blocked.example", 443),)


_ALLOWLIST = [("allowed.example", 443)]
# Each row: the planner's steps, the manager, the user turn, the event the
# outcome publishes and the typed error it raises.
_ROWS = {
    "egress denial": (
        [_turn("reaching", {"input": "a"})],
        _manager(None, allowed_egress=_ALLOWLIST),
        "go",
        NetworkEgressDeniedEvent,
        None,
    ),
    "parse retry": (
        [PlannerParseError("no action", raw_output="?")],
        None,
        "go",
        PlannerParseErrorEvent,
        None,
    ),
    "loop guard": (
        [_turn("probe", {"input": "a"})] * 2,
        None,
        "go",
        LoopGuardTrippedEvent,
        LoopGuardStoppedError,
    ),
    "step limit": (
        [_turn("probe", {"input": c}) for c in "abcd"],
        None,
        "go",
        None,
        MaxStepsExceeded,
    ),
    "tool input screen": (
        [_turn("probe", {"input": FLAG})],
        _manager(_Screen()),
        "go",
        AuthorizationEvent,
        None,
    ),
    "user turn screen": ([], _manager(_Screen()), FLAG, None, InvalidAgentInputError),
}


@pytest.mark.parametrize("row", list(_ROWS))
def test_a_handled_outcome_logs_below_warning(
    row, caplog, restore_settings_singleton
) -> None:
    steps, manager, text, event_type, error_type = _ROWS[row]
    config_mod.settings.agent.loop_guard.stop_on_trip = True
    agent = _agent(_Probe(), _Reaching(), steps=steps, manager=manager)
    agent.max_steps = 3
    seen: list = []
    if event_type is not None:
        agent.events.subscribe(event_type, seen.append)
    with caplog.at_level(logging.INFO, logger="fairlib"):
        if error_type is None:
            _run(agent, text)
        else:
            with pytest.raises(error_type):
                _run(agent, text)
    loud = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert loud == []
    assert caplog.records, "the outcome keeps its record, at INFO"
    assert event_type is None or seen
