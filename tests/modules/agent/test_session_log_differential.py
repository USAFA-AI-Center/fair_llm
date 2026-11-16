# tests/modules/agent/test_session_log_differential.py
"""The agent's requests, answers and events over nine scenarios, against a recording.

fixtures/session_log_differential.json was recorded once, by observe below, from
the agent whose shipped memories each held a list of their own. For every cell of
scenario, compactor, planner and validator path it holds what each planner call
received, a digest of each model request with and without the observations at its
front, the answers and a digest of the event types in order. A cell matches its
recording unless EXPECTED names it, and a named cell differs exactly as its kind
says. The ninth scenario, a rewind and two agents opened on the log over a store,
was recorded later, from the agent that reads the session log through the view,
so no kind names a parent difference for it.

Every cell runs with the JSON format's batch text as recorded, which ends at the
data flow fact, before the sentence that puts independent calls in one turn and
its two-call example, and with the catalog's schedule wording as recorded, where
a call that runs by itself runs alone. Every cell also runs with the field line,
the compaction cut markers, the recap request and the summarizer instruction as
recorded, where a field with no description said no description.

The recording stores every final answer under the thought (final answer), and
the agent under the model's own thought or an empty one, so every cell runs
with a FinalAnswer built without a thought holding that one.

The parent committed the plain path's user turn after step 0 and the validator
path's before it; the agent commits it before step 0 on both. In the user turn
at step zero kind, each turn's first planner input ends with its user turn and
nothing else differs. In the always-approve path kind, the plain path runs
exactly as its cell's always-approve validator path, which moves a compaction
one message earlier, and the unanswered request kind holds once each first
input has its user turn. In the pinned once kind, the request at the step 0 of
a pinned turn holds it once.

In the unanswered request kind, a user turn whose run failed with no settled
step is dropped by the next run, and after a request that failed past a settled
step the next request opens with a note saying so; answers stand. In the orphan rule
kind, where the recorded window of 20 messages cut a step from its observations,
the planner reads the window without those observations, and nothing else
differs. In the role gate kind, on the native planner, the recorded cut reached
the model as a tool turn with no call and the role gate refused the turn with
ConfigurationError; the agent refuses no turn, so the answers of those turns
differ. In the aliasing kind, the recorded memory lost what a planner
removed from the list it was handed; the agent's log keeps it. In the resume
continuation kind, a run resumed over a turn whose last user turn has no
answer plans its first step as a continuation: the planner reads the
same messages with no request, where the recording passed it the resume's
input, so that step's model request is the only call that differs. Two kinds
named together with "and" hold both.

The session log publishes its records on the agent's bus, so the event types it
adds (RECORD_EVENTS) are left out of the comparison, and so are the events the
agent publishes as a run starts, as a context provider adds to a request, as
a validator rejects a draft and as a run ends (RUN_EVENTS). The executor publishes one
AuthorizationEvent for each tool call it decides, in a run with no authorizer
too, and none for a call refused before a decision, such as an unknown tool; a
cell that heard any holds their count under "authorizations", and its event
digest leaves them out. In the one AuthorizationEvent per tool call kind, the
cell heard that many, and nothing else differs. In the refusal framing kind, a
call the executor refused, such as an unknown tool, reads as a refusal where the
recording read it as a failure: run again with the failure framing in its
place, the cell is as its other kinds say, and the messages that differ are
that many observations. In the correction framing kind, a correction reads as
the neutral frame and the planner's own error text, where the recording read
the error between two sentences of the agent's: run again with the correction
as recorded, the cell is as its other kinds say, the messages that differ are
that many corrections, and each reads the neutral frame or the budget sentence.
In a cell that names a continuations count, that many model requests after a
correction with no observation since its request reach the model without the
continuation turn the recording ended on, and differ from it by that alone.

A cell's compactor column names what its agent compacts with: working is a
WindowCompactor of 20 messages, as the recorded window held, and
summarizing a SummarizingCompactor. Each compacts at the start of a step.

The SummarizingCompactor summarizer's model publishes on the bus the agent
binds into the compactor for the run, the agent's bus here, so each request it
sends is heard as one ModelRequestEvent and one ModelInvocationEvent, which the
recording lacks. Its model reports its own model name, so a cell that heard any
holds them under "summarizer_requests", and its event digest leaves them out. In
a cell that names a summaries count, the summarizer was called that many times,
each call was heard as that pair and nothing else, and nothing else differs.

The WindowCompactor window trims through SessionLog.compact, which keeps every
pinned group and publishes MemorySummarizedEvent for each trim; the recorded
window dropped a pinned turn like any other and published nothing. In a cell
that names a window count, run again with the window as recorded, the cell is
as its other kinds say; the run itself differs from that one only in its
MemorySummarizedEvents and in that many planner inputs, each holding a user
turn the recorded window had dropped.
"""

import asyncio
import contextlib
import functools
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    cast,
)
from unittest.mock import patch

import pytest

from fairlib.core import session_log as session_log_module
from fairlib.core.chat_model import ChatModel
from fairlib.core.config import settings_overlay
from fairlib.core.errors import (
    DegradedResponse,
    FairlibError,
    PlannerParseError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import Verdict
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    DoneReason,
    FinalAnswer,
    Message,
    Provenance,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    Usage,
    coalesce_user_turns,
)
from fairlib.core.prompts import builders as builders_module
from fairlib.core.prompts import items as items_module
from fairlib.core.prompts import schema_render as schema_render_module
from fairlib.core.session_log import SessionLog
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelDescription,
    ModelNeeds,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent import simple_agent as simple_agent_module
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory import _compaction_text as compaction_text_module
from fairlib.modules.memory import compactors as compactors_module
from fairlib.modules.memory.compactors import SummarizingCompactor, WindowCompactor
from fairlib.modules.planning import react_planner as react_planner_module
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities

FIXTURE = Path(__file__).parent / "fixtures" / "session_log_differential.json"
STOP = Usage(prompt_tokens=1, completion_tokens=1, done_reason=DoneReason.STOP)
CUT = Usage(prompt_tokens=1, completion_tokens=1, done_reason=DoneReason.LENGTH)
COMPACTORS = ("working", "summarizing")
PLANNERS = ("json", "native")
PATHS = ("none", "validator_approve", "validator_rewrite", "validator_exhaust")
CELL_SECONDS = 60
SUMMARIZED_PAST = 10
REFUSED = "EXC ConfigurationError"
OBSERVATION_OPEN = "<observation"
OBSERVATION_CLOSE = "</observation>"
RECORD_EVENTS = frozenset({"Commit", "Pending", "Range", "Reset", "Rewound", "Status"})
RUN_EVENTS = frozenset(
    {
        "AgentRunStartEvent",
        "AgentRunEndEvent",
        "ContextContributedEvent",
        "DraftRejectedEvent",
    }
)
AUTHORIZATION_EVENT = "AuthorizationEvent"
# The model name the summarizer's model reports, which its model events carry.
SUMMARIZER = "summarizer"
# What the bus hears for each request the summarizer sends.
SUMMARIZER_REQUEST = ["ModelRequestEvent", "ModelInvocationEvent"]
# The kind of a table entry that is an observation, a rendered one included.
OBSERVATION = "o"

Cell = Tuple[str, str, str, str]


class Moved(NamedTuple):
    """How a named cell differs from its recording.

    kind names the change in the session log, a key of CHECKS, or is None
    for none, and count is the number that kind is held to: the planner
    inputs that differ, the turns the parent refused (role gate) or the
    requests that differ (pinned once). authorizations is the run's
    AuthorizationEvent count, the only event the recording lacks. refusals
    is how many observations read as a refusal where the recording framed
    a failure. corrections is how many messages read in the neutral
    correction frame where the recording read the one it was recorded with.
    continuations is how many model requests after such a correction lack
    the continuation turn the recording ended on.
    window is how many planner inputs hold a pinned turn the
    recorded window dropped. summaries is how many requests
    the SummarizingCompactor summarizer sent, each heard as a model request
    the recording lacks.
    """

    kind: Optional[str] = None
    count: Any = None
    authorizations: int = 0
    refusals: int = 0
    corrections: int = 0
    continuations: int = 0
    window: int = 0
    summaries: int = 0


# Each named cell and how it moved. The parent committed the plain path's
# user turn after step 0 and the validator path's before it.
EXPECTED: Dict[Cell, Moved] = {
    ("1_answer_only", "working", "json", "none"): Moved("user turn at step zero", 1),
    ("1_answer_only", "working", "native", "none"): Moved("user turn at step zero", 1),
    ("1_answer_only", "summarizing", "json", "none"): Moved(
        "user turn at step zero", 1
    ),
    ("1_answer_only", "summarizing", "native", "none"): Moved(
        "user turn at step zero", 1
    ),
    ("2_one_tool", "working", "json", "none"): Moved(
        "user turn at step zero", 1, authorizations=1
    ),
    ("2_one_tool", "working", "native", "none"): Moved(
        "user turn at step zero", 1, authorizations=1
    ),
    ("2_one_tool", "summarizing", "json", "none"): Moved(
        "user turn at step zero", 1, authorizations=1
    ),
    ("2_one_tool", "summarizing", "native", "none"): Moved(
        "user turn at step zero", 1, authorizations=1
    ),
    ("3_batch", "working", "json", "none"): Moved(
        "user turn at step zero", 1, authorizations=5
    ),
    ("3_batch", "working", "native", "none"): Moved(
        "user turn at step zero", 1, authorizations=5
    ),
    ("3_batch", "summarizing", "json", "none"): Moved(
        "user turn at step zero", 1, authorizations=5
    ),
    ("3_batch", "summarizing", "native", "none"): Moved(
        "user turn at step zero", 1, authorizations=5
    ),
    ("5_length_cut", "working", "json", "none"): Moved(
        "user turn at step zero", 4, authorizations=1, corrections=1, continuations=3
    ),
    ("5_length_cut", "working", "native", "none"): Moved(
        "user turn at step zero", 4, authorizations=1, corrections=1
    ),
    ("6_tool_failure", "working", "json", "none"): Moved(
        "user turn at step zero", 3, authorizations=2, refusals=1
    ),
    ("6_tool_failure", "working", "native", "none"): Moved(
        "user turn at step zero", 3, authorizations=2, refusals=1
    ),
    ("6_tool_failure", "summarizing", "json", "none"): Moved(
        "user turn at step zero", 3, authorizations=2, refusals=1, summaries=1
    ),
    ("6_tool_failure", "summarizing", "native", "none"): Moved(
        "user turn at step zero", 3, authorizations=2, refusals=1, summaries=1
    ),
    ("9_rewind_reopen", "working", "json", "none"): Moved(authorizations=5),
    ("9_rewind_reopen", "working", "native", "none"): Moved(authorizations=5),
    ("9_rewind_reopen", "summarizing", "json", "none"): Moved(
        authorizations=5, summaries=3
    ),
    ("9_rewind_reopen", "summarizing", "native", "none"): Moved(
        authorizations=5, summaries=3
    ),
    ("aliasing_planner_edits_its_list", "summarizing", "json", "none"): Moved(
        "user turn at step zero", 3, authorizations=3, summaries=1
    ),
    ("aliasing_planner_edits_its_list", "summarizing", "native", "none"): Moved(
        "user turn at step zero", 3, authorizations=3, summaries=1
    ),
    ("4_parse_failure", "working", "json", "none"): Moved(
        "user turn at step zero and unanswered request",
        (4, 1),
        authorizations=2,
        corrections=1,
        continuations=2,
    ),
    ("4_parse_failure", "working", "native", "none"): Moved(
        "user turn at step zero and unanswered request",
        (4, 1),
        authorizations=2,
        corrections=1,
    ),
    ("4_parse_failure", "summarizing", "json", "none"): Moved(
        "always-approve path",
        5,
        authorizations=2,
        summaries=2,
        corrections=1,
        continuations=1,
    ),
    ("4_parse_failure", "summarizing", "native", "none"): Moved(
        "always-approve path", 5, authorizations=2, summaries=2, corrections=1
    ),
    ("5_length_cut", "summarizing", "json", "none"): Moved(
        "always-approve path",
        5,
        authorizations=1,
        summaries=1,
        corrections=1,
        continuations=2,
    ),
    ("5_length_cut", "summarizing", "native", "none"): Moved(
        "always-approve path", 5, authorizations=1, summaries=1, corrections=1
    ),
    ("7_degraded", "working", "json", "none"): Moved(
        "user turn at step zero and unanswered request", (4, 1), authorizations=1
    ),
    ("7_degraded", "working", "native", "none"): Moved(
        "user turn at step zero and unanswered request", (4, 1), authorizations=1
    ),
    ("7_degraded", "summarizing", "json", "none"): Moved(
        "user turn at step zero and unanswered request", (4, 1), authorizations=1
    ),
    ("7_degraded", "summarizing", "native", "none"): Moved(
        "user turn at step zero and unanswered request", (4, 1), authorizations=1
    ),
    ("8_sixty_turn", "working", "json", "none"): Moved(
        "always-approve path",
        70,
        authorizations=54,
        window=108,
        corrections=1,
        continuations=5,
    ),
    ("8_sixty_turn", "working", "native", "none"): Moved(
        "always-approve path", 61, authorizations=54, window=108, corrections=1
    ),
    ("8_sixty_turn", "summarizing", "json", "none"): Moved(
        "always-approve path",
        103,
        authorizations=54,
        summaries=85,
        corrections=1,
        continuations=1,
    ),
    ("8_sixty_turn", "summarizing", "native", "none"): Moved(
        "always-approve path", 103, authorizations=54, summaries=85, corrections=1
    ),
    ("aliasing_planner_edits_its_list", "working", "json", "none"): Moved(
        "aliasing", 4, authorizations=3
    ),
    ("aliasing_planner_edits_its_list", "working", "native", "none"): Moved(
        "aliasing", 2, authorizations=3
    ),
    ("8_sixty_turn", "summarizing", "json", "validator_approve"): Moved(
        "pinned once",
        5,
        authorizations=54,
        summaries=85,
        corrections=1,
        continuations=5,
    ),
    ("8_sixty_turn", "summarizing", "json", "validator_rewrite"): Moved(
        "pinned once",
        5,
        authorizations=54,
        summaries=85,
        corrections=1,
        continuations=5,
    ),
    ("8_sixty_turn", "working", "json", "validator_approve"): Moved(
        "orphan rule and pinned once",
        (18, 5),
        authorizations=54,
        window=108,
        corrections=1,
        continuations=5,
    ),
    ("8_sixty_turn", "working", "json", "validator_rewrite"): Moved(
        "orphan rule and pinned once",
        (18, 5),
        authorizations=54,
        window=108,
        corrections=1,
        continuations=5,
    ),
    ("8_sixty_turn", "working", "native", "validator_approve"): Moved(
        "role gate", 15, authorizations=54, window=108, corrections=1
    ),
    ("8_sixty_turn", "working", "native", "validator_rewrite"): Moved(
        "role gate", 15, authorizations=54, window=108, corrections=1
    ),
    ("4_parse_failure", "working", "json", "validator_approve"): Moved(
        "unanswered request", 1, authorizations=2, corrections=1, continuations=2
    ),
    ("4_parse_failure", "working", "json", "validator_rewrite"): Moved(
        "unanswered request", 1, authorizations=2, corrections=1, continuations=2
    ),
    ("4_parse_failure", "working", "json", "validator_exhaust"): Moved(
        "unanswered request", 6, authorizations=2, corrections=1, continuations=1
    ),
    ("4_parse_failure", "working", "native", "validator_approve"): Moved(
        "unanswered request", 1, authorizations=2, corrections=1
    ),
    ("4_parse_failure", "working", "native", "validator_rewrite"): Moved(
        "unanswered request", 1, authorizations=2, corrections=1
    ),
    ("4_parse_failure", "working", "native", "validator_exhaust"): Moved(
        "unanswered request", 6, authorizations=2, corrections=1
    ),
    ("4_parse_failure", "summarizing", "json", "validator_approve"): Moved(
        "unanswered request",
        1,
        authorizations=2,
        summaries=2,
        corrections=1,
        continuations=2,
    ),
    ("4_parse_failure", "summarizing", "json", "validator_rewrite"): Moved(
        "unanswered request",
        1,
        authorizations=2,
        summaries=2,
        corrections=1,
        continuations=2,
    ),
    ("4_parse_failure", "summarizing", "json", "validator_exhaust"): Moved(
        "unanswered request",
        6,
        authorizations=2,
        summaries=2,
        corrections=1,
        continuations=1,
    ),
    ("4_parse_failure", "summarizing", "native", "validator_approve"): Moved(
        "unanswered request", 1, authorizations=2, summaries=2, corrections=1
    ),
    ("4_parse_failure", "summarizing", "native", "validator_rewrite"): Moved(
        "unanswered request", 1, authorizations=2, summaries=2, corrections=1
    ),
    ("4_parse_failure", "summarizing", "native", "validator_exhaust"): Moved(
        "unanswered request", 6, authorizations=2, summaries=2, corrections=1
    ),
    ("5_length_cut", "working", "json", "validator_exhaust"): Moved(
        "unanswered request", 5, authorizations=1, corrections=1, continuations=1
    ),
    ("5_length_cut", "working", "native", "validator_exhaust"): Moved(
        "unanswered request", 5, authorizations=1, corrections=1
    ),
    ("5_length_cut", "summarizing", "json", "validator_exhaust"): Moved(
        "unanswered request", 5, authorizations=1, corrections=1, continuations=1
    ),
    ("5_length_cut", "summarizing", "native", "validator_exhaust"): Moved(
        "unanswered request", 5, authorizations=1, corrections=1
    ),
    ("6_tool_failure", "working", "json", "validator_exhaust"): Moved(
        "unanswered request", 4, authorizations=2, refusals=1
    ),
    ("6_tool_failure", "working", "native", "validator_exhaust"): Moved(
        "unanswered request", 4, authorizations=2, refusals=1
    ),
    ("6_tool_failure", "summarizing", "json", "validator_exhaust"): Moved(
        "unanswered request", 4, authorizations=2, refusals=1, summaries=1
    ),
    ("6_tool_failure", "summarizing", "native", "validator_exhaust"): Moved(
        "unanswered request", 4, authorizations=2, refusals=1, summaries=1
    ),
    ("7_degraded", "working", "json", "validator_approve"): Moved(
        "unanswered request", 4, authorizations=1
    ),
    ("7_degraded", "working", "json", "validator_rewrite"): Moved(
        "unanswered request", 6, authorizations=1
    ),
    ("7_degraded", "working", "json", "validator_exhaust"): Moved(
        "unanswered request", 4, authorizations=1
    ),
    ("7_degraded", "working", "native", "validator_approve"): Moved(
        "unanswered request", 4, authorizations=1
    ),
    ("7_degraded", "working", "native", "validator_rewrite"): Moved(
        "unanswered request", 6, authorizations=1
    ),
    ("7_degraded", "working", "native", "validator_exhaust"): Moved(
        "unanswered request", 4, authorizations=1
    ),
    ("7_degraded", "summarizing", "json", "validator_approve"): Moved(
        "unanswered request", 4, authorizations=1
    ),
    ("7_degraded", "summarizing", "json", "validator_rewrite"): Moved(
        "unanswered request", 6, authorizations=1
    ),
    ("7_degraded", "summarizing", "json", "validator_exhaust"): Moved(
        "unanswered request", 4, authorizations=1
    ),
    ("7_degraded", "summarizing", "native", "validator_approve"): Moved(
        "unanswered request", 4, authorizations=1
    ),
    ("7_degraded", "summarizing", "native", "validator_rewrite"): Moved(
        "unanswered request", 6, authorizations=1
    ),
    ("7_degraded", "summarizing", "native", "validator_exhaust"): Moved(
        "unanswered request", 4, authorizations=1
    ),
    ("8_sixty_turn", "working", "json", "validator_exhaust"): Moved(
        "unanswered request", 117, authorizations=54, window=107, corrections=1
    ),
    ("8_sixty_turn", "summarizing", "json", "validator_exhaust"): Moved(
        "unanswered request", 117, authorizations=54, summaries=85, corrections=1
    ),
    ("8_sixty_turn", "summarizing", "native", "validator_exhaust"): Moved(
        "unanswered request", 117, authorizations=54, summaries=85, corrections=1
    ),
    ("9_rewind_reopen", "working", "json", "validator_exhaust"): Moved(
        "resume continuation", 1, authorizations=5
    ),
    ("9_rewind_reopen", "working", "native", "validator_exhaust"): Moved(
        "resume continuation", 1, authorizations=5
    ),
    ("9_rewind_reopen", "summarizing", "json", "validator_exhaust"): Moved(
        "resume continuation", 1, authorizations=5, summaries=2
    ),
    ("9_rewind_reopen", "summarizing", "native", "validator_exhaust"): Moved(
        "resume continuation", 1, authorizations=5, summaries=2
    ),
    ("8_sixty_turn", "working", "native", "validator_exhaust"): Moved(
        "role gate and unanswered request",
        25,
        authorizations=54,
        window=107,
        corrections=1,
    ),
    ("2_one_tool", "working", "json", "validator_approve"): Moved(authorizations=1),
    ("2_one_tool", "working", "json", "validator_rewrite"): Moved(authorizations=1),
    ("2_one_tool", "working", "json", "validator_exhaust"): Moved(authorizations=1),
    ("2_one_tool", "working", "native", "validator_approve"): Moved(authorizations=1),
    ("2_one_tool", "working", "native", "validator_rewrite"): Moved(authorizations=1),
    ("2_one_tool", "working", "native", "validator_exhaust"): Moved(authorizations=1),
    ("2_one_tool", "summarizing", "json", "validator_approve"): Moved(authorizations=1),
    ("2_one_tool", "summarizing", "json", "validator_rewrite"): Moved(authorizations=1),
    ("2_one_tool", "summarizing", "json", "validator_exhaust"): Moved(authorizations=1),
    ("2_one_tool", "summarizing", "native", "validator_approve"): Moved(
        authorizations=1
    ),
    ("2_one_tool", "summarizing", "native", "validator_rewrite"): Moved(
        authorizations=1
    ),
    ("2_one_tool", "summarizing", "native", "validator_exhaust"): Moved(
        authorizations=1
    ),
    ("3_batch", "working", "json", "validator_approve"): Moved(authorizations=5),
    ("3_batch", "working", "json", "validator_rewrite"): Moved(authorizations=5),
    ("3_batch", "working", "json", "validator_exhaust"): Moved(authorizations=5),
    ("3_batch", "working", "native", "validator_approve"): Moved(authorizations=5),
    ("3_batch", "working", "native", "validator_rewrite"): Moved(authorizations=5),
    ("3_batch", "working", "native", "validator_exhaust"): Moved(authorizations=5),
    ("3_batch", "summarizing", "json", "validator_approve"): Moved(authorizations=5),
    ("3_batch", "summarizing", "json", "validator_rewrite"): Moved(authorizations=5),
    ("3_batch", "summarizing", "json", "validator_exhaust"): Moved(authorizations=5),
    ("3_batch", "summarizing", "native", "validator_approve"): Moved(authorizations=5),
    ("3_batch", "summarizing", "native", "validator_rewrite"): Moved(authorizations=5),
    ("3_batch", "summarizing", "native", "validator_exhaust"): Moved(authorizations=5),
    ("5_length_cut", "working", "json", "validator_approve"): Moved(
        authorizations=1, corrections=1, continuations=3
    ),
    ("5_length_cut", "working", "json", "validator_rewrite"): Moved(
        authorizations=1, corrections=1, continuations=3
    ),
    ("5_length_cut", "working", "native", "validator_approve"): Moved(
        authorizations=1, corrections=1
    ),
    ("5_length_cut", "working", "native", "validator_rewrite"): Moved(
        authorizations=1, corrections=1
    ),
    ("5_length_cut", "summarizing", "json", "validator_approve"): Moved(
        authorizations=1, summaries=1, corrections=1, continuations=3
    ),
    ("5_length_cut", "summarizing", "json", "validator_rewrite"): Moved(
        authorizations=1, summaries=1, corrections=1, continuations=3
    ),
    ("5_length_cut", "summarizing", "native", "validator_approve"): Moved(
        authorizations=1, summaries=1, corrections=1
    ),
    ("5_length_cut", "summarizing", "native", "validator_rewrite"): Moved(
        authorizations=1, summaries=1, corrections=1
    ),
    ("6_tool_failure", "working", "json", "validator_approve"): Moved(
        authorizations=2, refusals=1
    ),
    ("6_tool_failure", "working", "json", "validator_rewrite"): Moved(
        authorizations=2, refusals=1
    ),
    ("6_tool_failure", "working", "native", "validator_approve"): Moved(
        authorizations=2, refusals=1
    ),
    ("6_tool_failure", "working", "native", "validator_rewrite"): Moved(
        authorizations=2, refusals=1
    ),
    ("6_tool_failure", "summarizing", "json", "validator_approve"): Moved(
        authorizations=2, refusals=1, summaries=1
    ),
    ("6_tool_failure", "summarizing", "json", "validator_rewrite"): Moved(
        authorizations=2, refusals=1, summaries=1
    ),
    ("6_tool_failure", "summarizing", "native", "validator_approve"): Moved(
        authorizations=2, refusals=1, summaries=1
    ),
    ("6_tool_failure", "summarizing", "native", "validator_rewrite"): Moved(
        authorizations=2, refusals=1, summaries=1
    ),
    ("8_sixty_turn", "summarizing", "native", "validator_approve"): Moved(
        authorizations=54, summaries=85, corrections=1
    ),
    ("8_sixty_turn", "summarizing", "native", "validator_rewrite"): Moved(
        authorizations=54, summaries=85, corrections=1
    ),
    ("9_rewind_reopen", "working", "json", "validator_approve"): Moved(
        authorizations=5
    ),
    ("9_rewind_reopen", "working", "json", "validator_rewrite"): Moved(
        authorizations=5
    ),
    ("9_rewind_reopen", "working", "native", "validator_approve"): Moved(
        authorizations=5
    ),
    ("9_rewind_reopen", "working", "native", "validator_rewrite"): Moved(
        authorizations=5
    ),
    ("9_rewind_reopen", "summarizing", "json", "validator_approve"): Moved(
        authorizations=5, summaries=3
    ),
    ("9_rewind_reopen", "summarizing", "json", "validator_rewrite"): Moved(
        authorizations=5, summaries=3
    ),
    ("9_rewind_reopen", "summarizing", "native", "validator_approve"): Moved(
        authorizations=5, summaries=3
    ),
    ("9_rewind_reopen", "summarizing", "native", "validator_rewrite"): Moved(
        authorizations=5, summaries=3
    ),
}


def digest(data: Any) -> str:
    """A short stable digest of plain data."""
    text = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


# The entry of the note that opens a request after one left without an answer.
UNANSWERED_NOTE = (
    digest(
        Message.user(
            "The previous request ended without an answer. "
            "The next message is a new request.",
            provenance=Provenance.CORRECTION,
        ).to_dict()
    )
    + "u"
)


def _text(data: Dict[str, Any]) -> str:
    return "".join(b.get("text", "") for b in data["content"] if b["type"] == "text")


def _kind(data: Dict[str, Any]) -> str:
    """o for an observation, a rendered one included; else the role's first letter."""
    if data.get("provenance") == "observation" or data["role"] == "tool":
        return OBSERVATION
    if data["role"] == "user" and _text(data).startswith(OBSERVATION_OPEN):
        return OBSERVATION
    return data["role"][0]


def front_stripped_text(dicts: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Each message's role and text, with the observations opening the history taken out.

    The history opens after the system messages. A rendered observation joined with
    the user turns after it loses its own text only, and the joined turn's other
    fields cannot be told apart from it, so a model request is compared by role and
    text here, while a planner's input is compared whole.
    """
    pairs = [(data["role"], _text(data)) for data in dicts]
    lead = 0
    while lead < len(pairs) and pairs[lead][0] == "system":
        lead += 1
    rest = pairs[lead:]
    joined = OBSERVATION_CLOSE + "\n\n"
    while rest and (
        rest[0][0] == "tool"
        or (rest[0][0] == "user" and rest[0][1].startswith(OBSERVATION_OPEN))
    ):
        role, text = rest[0]
        if role == "user" and joined in text:
            remainder = text.split(joined, 1)[1]
            rest[0] = (role, remainder)
            if not remainder.startswith(OBSERVATION_OPEN):
                break
        else:
            rest.pop(0)
    return pairs[:lead] + rest


def _encode(lists: List[List[int]]) -> List[list]:
    """Each list as the count cut from the front of the one before and what follows."""
    out: List[list] = []
    previous: List[int] = []
    for current in lists:
        cut = next(
            s
            for s in range(len(previous) + 1)
            if current[: len(previous) - s] == previous[s:]
        )
        out.append([cut, current[len(previous) - cut :]])
        previous = current
    return out


def _decode(coded: List[list]) -> List[List[int]]:
    out: List[List[int]] = []
    previous: List[int] = []
    for cut, added in coded:
        previous = previous[cut:] + list(added)
        out.append(previous)
    return out


class _Echo(AbstractTool):
    name = "echo"
    description = "Echo the input."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result="OBS " + tool_input.input)


class _Boom(AbstractTool):
    name = "boom"
    description = "Always fails."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise ToolInvocationError("boom failed", tool_name="boom")


class _Crash(AbstractTool):
    name = "crash"
    description = "Raises an untyped error."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise ValueError("raw crash " + tool_input.input)


class _NativePlanner(AbstractPlanner):
    """Calls tools by ToolCallBlock and reads results back as keyed tool turns."""

    def __init__(self, llm: ChatModel, registry: ToolRegistry) -> None:
        self._llm, self._registry = llm, registry
        self.minted = 0

    @property
    def llm(self) -> ChatModel:
        return self._llm

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._registry

    @property
    def max_actions_per_turn(self) -> int:
        return 3

    model_needs = ModelNeeds(tool_calling=True, tool_results=True)

    async def aplan(self, messages, request, *, step, generation_options):
        reply = await self._llm.ainvoke([Message.system("native system"), *messages])
        try:
            data = json.loads(reply.text)
        except ValueError:
            raise PlannerParseError(
                "not native json", raw_output=reply.text, usage=reply.usage
            )
        if "final" in data:
            return FinalAnswer(text=data["final"], usage=reply.usage)
        actions = []
        for call in data["tool"]:
            self.minted += 1
            actions.append(
                Action(
                    call["name"],
                    call["input"],
                    provider_call_id=f"call{self.minted}",
                )
            )
        return ToolCallBatch(Thought(""), tuple(actions), usage=reply.usage)

    def render_step(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text, usage=step.usage)
        blocks = []
        for a in step.actions:
            assert a.provider_call_id is not None
            blocks.append(ToolCallBlock(a.provider_call_id, a.tool_name, a.tool_input))
        return Message(role="assistant", content=tuple(blocks), usage=step.usage)

    def render_observation(self, tool_name, observation, call_id=None):
        return Message.tool_result(call_id, observation)


class _Cell:
    """One run of a scenario: its bus, models, agents and what they saw."""

    def __init__(self, compactor: str, planner: str, path: str, tmp: Path) -> None:
        self.compactor_kind, self.planner_kind = compactor, planner
        self.path = path
        self.tmp = tmp
        self.bus = AgentEventBus()
        self.events: List[str] = []
        self.summarizer_events: List[str] = []
        self.bus.subscribe_all(self._heard)
        self.table: Dict[str, int] = {}
        self.plans: List[list] = []
        self.calls: List[list] = []
        self.requests: List[List[Message]] = []
        self.texts: Dict[str, str] = {}
        self.answers: List[str] = []
        self.queues: Dict[str, List[Any]] = {"model": [], "summ": []}
        self.summaries = 0
        self.model = self._model("model", planner == "native")
        self.summ = self._model("summ", False, SUMMARIZER)
        self.counter = 0
        self.turns = 0
        self.agent: Optional[SimpleAgent] = None
        self.agents = 0

    def _heard(self, event: Any) -> None:
        name = type(event).__name__
        if getattr(event, "model_name", None) == SUMMARIZER:
            self.summarizer_events.append(name)
        else:
            self.events.append(name)

    def _model(self, name: str, native: bool, model_name: str = "fake") -> ChatModel:
        capabilities = fake_capabilities(
            streaming=False, tool_calling=native, tool_results=native
        )
        return ChatModel(
            FakeAdapter(
                lambda request: self._reply(name, request),
                capabilities=capabilities,
                description=ModelDescription("fake", model_name, "fake", {}),
            )
        )

    def _reply(self, name: str, request: Any) -> Any:
        dicts = [message.to_dict() for message in request.messages]
        self.calls.append([name, digest(dicts), digest(front_stripped_text(dicts))])
        self.requests.append(list(request.messages))
        queue = self.queues[name]
        if queue:
            return queue.pop(0)
        if name == "summ":
            self.summaries += 1
            return Message.assistant(f"SUMMARY {self.summaries}", usage=STOP)
        return DegradedResponse.for_kind(
            DegradedResponse.Kind.UNKNOWN, "SCRIPT EXHAUSTED " + name
        )

    def _index(self, message: Message) -> int:
        data = message.to_dict()
        entry = digest(data) + _kind(data)
        self.texts[entry] = message.text
        return self.table.setdefault(entry, len(self.table))

    def record_plan(self, agent: int, messages: List[Message], request: Any) -> None:
        if isinstance(request, Message):
            request = request.to_dict()
        indices = [self._index(message) for message in messages]
        self.plans.append([self.turns, agent, digest(request), indices])

    def new_compactor(self) -> Compactor:
        if self.compactor_kind == "working":
            return WindowCompactor(20)
        return SummarizingCompactor(
            self.summ, max_history_length=SUMMARIZED_PAST, messages_to_keep_at_end=4
        )

    def new_agent(self, batch: bool = False) -> SimpleAgent:
        registry = ToolRegistry()
        for tool in (_Echo(), _Boom(), _Crash()):
            registry.register_tool(tool)
        planner: AbstractPlanner
        if self.planner_kind == "native":
            planner = _NativePlanner(self.model, registry)
        else:
            planner = ReActPlanner(
                self.model,
                registry,
                max_actions_per_turn=3 if batch else 1,
                stream=False,
            )
        index = self.agents
        self.agents += 1
        original = planner.aplan

        async def recording(messages, request, **kwargs):
            text = None if request is None else request.text
            self.record_plan(index, list(messages), text)
            return await original(messages, request, **kwargs)

        planner.aplan = recording  # type: ignore[method-assign]
        agent = SimpleAgent(
            self.model,
            planner,
            compactor=self.new_compactor(),
            max_steps=12,
            tool_executor=ToolExecutor(registry, events=self.bus),
            events=self.bus,
            stream=False,
        )
        self.agent = agent
        return agent

    def tool(self, *names: str, usage: Usage = STOP) -> Message:
        self.counter += 1
        actions = tuple(
            Action(name, {"input": f"in{self.counter}.{i}"})
            for i, name in enumerate(names)
        )
        if self.planner_kind == "native":
            calls = [{"name": a.tool_name, "input": a.tool_input} for a in actions]
            return Message.assistant(json.dumps({"tool": calls}), usage=usage)
        assert self.agent is not None
        step = ToolCallBatch(Thought(f"thinking {self.counter}"), actions)
        text = self.agent.planner.render_step(step).text
        return Message.assistant(text, usage=usage)

    def final(self, text: str, usage: Usage = STOP) -> Message:
        if self.planner_kind == "native":
            return Message.assistant(json.dumps({"final": text}), usage=usage)
        assert self.agent is not None
        content = self.agent.planner.render_step(FinalAnswer(text)).text
        return Message.assistant(content, usage=usage)

    def garbage(self, usage: Usage = STOP) -> Message:
        return Message.assistant("@@ not a reply any reader can use @@", usage=usage)

    def degraded(self) -> DegradedResponse:
        return DegradedResponse.for_kind(
            DegradedResponse.Kind.RATE_LIMIT, "scripted 429", provider="fake"
        )

    def validator_options(self) -> Dict[str, Any]:
        if self.path == "none":
            return {}
        if self.path == "validator_approve":

            async def approve(text: str) -> Verdict:
                return Verdict.approve()

            return {"validator": approve}
        if self.path == "validator_rewrite":

            async def prefixed(text: str) -> Verdict:
                if text.startswith("OK-"):
                    return Verdict.approve()
                return Verdict.reject("must start with OK-")

            return {"validator": prefixed, "max_retries": 2}

        async def never(text: str) -> Verdict:
            return Verdict.reject("never good enough")

        return {"validator": never, "max_retries": 1}

    async def turn(
        self,
        question: Any,
        replies: List[Any],
        agent: Optional[SimpleAgent] = None,
        **options: Any,
    ) -> None:
        agent = agent or self.agent
        assert agent is not None
        self.counter += 1
        queue = self.queues["model"]
        queue.extend(replies)
        if self.path == "validator_rewrite":
            queue.append(Message.assistant(f"OK-rewrite {self.counter}", usage=STOP))
        elif self.path == "validator_exhaust":
            queue.append(Message.assistant(f"still bad {self.counter}", usage=STOP))
        try:
            answer = await agent.arun(question, **self.validator_options(), **options)
            self.answers.append(str(answer))
        except FairlibError as exc:
            self.answers.append("EXC " + type(exc).__name__)
        finally:
            queue.clear()
            self.turns += 1

    def observation(self) -> Dict[str, Any]:
        events = [
            name
            for name in self.events
            if name not in RECORD_EVENTS | RUN_EVENTS and name != AUTHORIZATION_EVENT
        ]
        observed: Dict[str, Any] = {
            "table": list(self.table),
            "plans": [
                [turn, agent, request, *coded]
                for (turn, agent, request, _), coded in zip(
                    self.plans, _encode([plan[3] for plan in self.plans])
                )
            ],
            "calls": self.calls,
            "answers": self.answers,
            "events": [len(events), digest(events)],
        }
        decided = self.events.count(AUTHORIZATION_EVENT)
        if decided:
            observed["authorizations"] = decided
        heard = self.summarizer_events
        if heard:
            observed["summarizer_requests"] = [len(heard), digest(heard)]
        return observed


async def _answer_only(c: _Cell) -> None:
    c.new_agent()
    await c.turn("What is one?", [c.final("draft one")])


async def _one_tool(c: _Cell) -> None:
    c.new_agent()
    await c.turn("Use echo.", [c.tool("echo"), c.final("draft two")])


async def _batch(c: _Cell) -> None:
    c.new_agent(batch=True)
    replies = [
        c.tool("echo", "echo"),
        c.tool("echo", "boom", "echo"),
        c.final("draft three"),
    ]
    await c.turn("Use echo twice.", replies)


async def _parse_failure(c: _Cell) -> None:
    c.new_agent()
    await c.turn("First.", [c.garbage(), c.tool("echo"), c.final("draft a")])
    await c.turn("Second.", [c.tool("echo"), c.garbage(), c.final("draft b")])
    await c.turn("Third.", [c.garbage(), c.garbage()])
    await c.turn("Fourth.", [c.final("draft c")])


async def _length_cut(c: _Cell) -> None:
    c.new_agent()
    await c.turn(
        "First.", [c.tool("echo", usage=CUT), c.tool("echo"), c.final("draft a")]
    )
    await c.turn("Second.", [c.final("draft b cut", usage=CUT)])
    await c.turn("Third.", [c.garbage(usage=CUT), c.final("draft c")])
    with settings_overlay({"limits.agent.length_retry_max_tokens_step": 64}):
        await c.turn("Fourth.", [c.final("draft d cut", usage=CUT), c.final("draft d")])
        if c.path == "validator_rewrite":
            cut_rewrite = Message.assistant("OK-cut rewrite", usage=CUT)
            await c.turn("Fifth.", [c.final("draft e"), cut_rewrite])


async def _tool_failure(c: _Cell) -> None:
    c.new_agent()
    await c.turn("Fail typed.", [c.tool("boom"), c.final("draft a")])
    await c.turn("Fail raw.", [c.tool("crash"), c.final("draft b")])
    await c.turn("Unknown tool.", [c.tool("nosuch"), c.final("draft c")])


async def _degraded(c: _Cell) -> None:
    c.new_agent()
    await c.turn("First.", [c.degraded()])
    await c.turn("Second.", [c.final("draft a")])
    await c.turn("Third.", [c.tool("echo"), c.degraded()])
    await c.turn("Fourth.", [c.final("draft b")])
    if c.path == "validator_rewrite":
        await c.turn("Fifth.", [c.final("draft c"), c.degraded()])
        await c.turn("Sixth.", [c.final("draft d")])


async def _sixty_turn(c: _Cell) -> None:
    c.new_agent()
    for i in range(60):
        question: Any = f"Question number {i}."
        if i % 13 == 0:
            question = Message.user(question, importance="pinned")
        if i % 5 == 4:
            replies = [c.final(f"draft {i}")]
        elif i % 11 == 3:
            replies = [c.garbage(), c.tool("echo"), c.final(f"draft {i}")]
        elif i % 7 == 2:
            replies = [c.tool("echo"), c.tool("boom"), c.final(f"draft {i}")]
        else:
            replies = [c.tool("echo"), c.final(f"draft {i}")]
        await c.turn(question, replies)


async def _rewind_and_reopen(c: _Cell) -> None:
    store = FileSessionStore(c.tmp / "sessions")
    first = c.new_agent()
    first.session_log = await SessionLog.open(store, "s1")
    await c.turn("One.", [c.tool("echo"), c.final("draft 1")])
    await c.turn("Two.", [c.tool("echo"), c.final("draft 2")])
    position = first.session_log.position
    await c.turn("Three.", [c.tool("echo"), c.final("draft 3")])
    await first.session_log.rewind(position)
    await c.turn("Four.", [c.final("draft 4")])
    second = c.new_agent()
    second.session_log = await SessionLog.open(store, "s1")
    await c.turn("Five.", [c.tool("echo"), c.final("draft 5")], agent=second)
    third = c.new_agent()
    third.session_log = await SessionLog.open(store, "s1")
    await c.turn("Six.", [c.tool("echo"), c.final("draft 6")], agent=third, resume=True)


async def _filler(c: _Cell, count: int, prefix: str) -> None:
    for i in range(count):
        await c.turn(f"{prefix}{i}?", [c.tool("echo"), c.final(f"draft {prefix}{i}")])


async def _planner_edits_its_list(c: _Cell) -> None:
    agent = c.new_agent()
    recording = agent.planner.aplan

    async def editing(messages, request, **kwargs):
        result = await recording(list(messages), request, **kwargs)
        if len(messages) >= 2:
            del messages[0]
        return result

    agent.planner.aplan = editing  # type: ignore[method-assign]
    await _filler(c, 3, "T")


SCENARIOS: Dict[str, Callable[[_Cell], Any]] = {
    "1_answer_only": _answer_only,
    "2_one_tool": _one_tool,
    "3_batch": _batch,
    "4_parse_failure": _parse_failure,
    "5_length_cut": _length_cut,
    "6_tool_failure": _tool_failure,
    "7_degraded": _degraded,
    "8_sixty_turn": _sixty_turn,
    "9_rewind_reopen": _rewind_and_reopen,
    "aliasing_planner_edits_its_list": _planner_edits_its_list,
}
NINE = [name for name in SCENARIOS if name[0].isdigit()]


def cell_names() -> List[Cell]:
    return [
        (scenario, compactor, planner, path)
        for scenario in SCENARIOS
        for compactor in COMPACTORS
        for planner in PLANNERS
        for path in (PATHS if scenario in NINE else ("none",))
    ]


_SHIPPED_FORMAT = react_planner_module.json_format_instructions
_ONE_TURN = " Calls that do not need each other's results go in the same turn."


def _format_as_recorded(max_actions_per_turn: int = 1) -> List[Any]:
    """The JSON format with its batch text as recorded, which ended at the data flow."""
    first, *rest = _SHIPPED_FORMAT(max_actions_per_turn)
    cut = first.text.find(_ONE_TURN)
    assert (cut >= 0) == (max_actions_per_turn > 1), "the batch text to cut changed"
    return [first if cut < 0 else type(first)(first.text[:cut], first.name), *rest]


_BY_ITSELF = (
    "runs by itself, after the calls before it in the turn, still in that turn.",
    "runs by itself, after the calls before it, still in that turn.",
)


def _schedule_as_recorded(render: Callable[..., str]) -> Callable[..., str]:
    """The schedule renderer with its wording as recorded, where such a call runs alone."""
    return lambda *args: functools.reduce(
        lambda text, said: text.replace(said, "runs alone."), _BY_ITSELF, render(*args)
    )


def _fields_as_recorded(render: Callable[..., str]) -> Callable[..., str]:
    """The field renderer as recorded, where a field with no description said so."""
    return lambda schema: re.sub(
        r"^(\s+\S+ \([^)]*\))$", r"\1: no description", render(schema), flags=re.M
    )


def run_cell(scenario: str, compactor: str, planner: str, path: str) -> _Cell:
    """Run one cell to its end, bounded, with the texts as recorded, and return it."""
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(
            react_planner_module, "json_format_instructions", _format_as_recorded
        ),
        patch.object(
            builders_module,
            "render_scheduling_rule",
            _schedule_as_recorded(builders_module.render_scheduling_rule),
        ),
        patch.object(
            items_module,
            "render_side_effect_hint",
            _schedule_as_recorded(items_module.render_side_effect_hint),
        ),
        patch.object(
            schema_render_module,
            "render_schema_fields",
            _fields_as_recorded(schema_render_module.render_schema_fields),
        ),
        patch.multiple(
            compactors_module,
            _SUMMARY_USER_PROMPT="Please provide a brief recap of our earlier "
            "conversation turns that were compacted above.",
            _SUMMARIZER_INSTRUCTION="You are a conversation summarizer. Please "
            "provide a concise summary of the following exchange.",
            _SUMMARIZER_EXCHANGE="{}",
            cut_marker=lambda omitted: f"...[snipped {omitted} chars]...",
        ),
        patch.object(
            compaction_text_module,
            "cut_marker",
            lambda omitted: f"...[truncated {omitted} chars]...",
        ),
    ):
        cell = _Cell(compactor, planner, path, Path(tmp))
        asyncio.run(asyncio.wait_for(SCENARIOS[scenario](cell), CELL_SECONDS))
        return cell


def observe(scenario: str, compactor: str, planner: str, path: str) -> Dict[str, Any]:
    """Run one cell as run_cell does and return what it saw."""
    return run_cell(scenario, compactor, planner, path).observation()


def _plans(observed: Dict[str, Any]) -> List[list]:
    """Each planner input as its turn, agent, request digest and message entries."""
    table = observed["table"]
    lists = _decode([plan[3:] for plan in observed["plans"]])
    return [
        [*plan[:3], [table[i] for i in messages]]
        for plan, messages in zip(observed["plans"], lists)
    ]


def _without_front_entries(entries: List[str]) -> List[str]:
    rest = list(entries)
    while rest and rest[0].endswith(OBSERVATION):
        rest.pop(0)
    return rest


def _is_subsequence(short: List[str], long: List[str]) -> bool:
    items = iter(long)
    return all(any(entry == item for item in items) for entry in short)


def orphans(observed: Dict[str, Any]) -> int:
    """The planner inputs holding an observation whose step is not before it."""
    count = 0
    for *_, entries in _plans(observed):
        kinds = [entry[-1] for entry in entries]
        if any(
            k == "o" and (i == 0 or kinds[i - 1] not in "ao")
            for i, k in enumerate(kinds)
        ):
            count += 1
    return count


def differences(recorded: Dict[str, Any], observed: Dict[str, Any]) -> Dict[str, Any]:
    """What differs between a cell's recording and its run, field by field."""
    before, after = _plans(recorded), _plans(observed)
    return {
        "plans": [i for i, (p, q) in enumerate(zip(before, after)) if p != q],
        "plan_counts": (len(before), len(after)),
        "calls": [
            i
            for i, (p, q) in enumerate(zip(recorded["calls"], observed["calls"]))
            if p != q
        ],
        "call_counts": (len(recorded["calls"]), len(observed["calls"])),
        "answers": [
            i
            for i, (p, q) in enumerate(zip(recorded["answers"], observed["answers"]))
            if p != q
        ],
        "answer_counts": (len(recorded["answers"]), len(observed["answers"])),
        "events": recorded["events"] != observed["events"],
    }


def check_orphan_rule(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: int
):
    """Only the observations a window cut from their step leave the planner's input."""
    found = differences(recorded, observed)
    assert recorded["answers"] == observed["answers"]
    assert recorded["events"] == observed["events"]
    assert found["plan_counts"][0] == found["plan_counts"][1]
    assert found["call_counts"][0] == found["call_counts"][1]
    assert len(found["plans"]) == count
    before, after = _plans(recorded), _plans(observed)
    for i in found["plans"]:
        assert before[i][:3] == after[i][:3]
        assert _without_front_entries(before[i][3]) == after[i][3] != before[i][3]
    for i in found["calls"]:
        assert recorded["calls"][i][::2] == observed["calls"][i][::2]


def check_role_gate(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: int
):
    """The turns the recorded role gate refused run; every other answer stands."""
    refused = _refused_answers(recorded, observed, count)
    found = differences(recorded, observed)
    before, after = _plans(recorded), _plans(observed)
    first = found["plans"][0]
    assert before[first][0] == refused[0]
    assert before[first][:3] == after[first][:3]
    assert _without_front_entries(before[first][3]) == after[first][3]


def _refused_answers(
    recorded: Dict[str, Any], observed: Dict[str, Any], count: int
) -> List[int]:
    """The turns the recorded role gate refused, the only answers that differ."""
    refused = [i for i, a in enumerate(recorded["answers"]) if a == REFUSED]
    assert len(refused) == count
    assert REFUSED not in observed["answers"]
    found = differences(recorded, observed)
    assert found["answer_counts"][0] == found["answer_counts"][1]
    assert set(found["answers"]) <= set(refused)
    return refused


def check_aliasing(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: int
):
    """What an edit of a returned list removed is still in the planner's input.

    Each turn's first input also holds its user turn, which is taken out first.
    """
    observed = _step_zero_user_taken_out(recorded, observed)
    refused = [i for i, a in enumerate(recorded["answers"]) if a == REFUSED]
    assert REFUSED not in observed["answers"]
    found = differences(recorded, observed)
    assert set(found["answers"]) <= set(refused)
    if not refused:
        assert recorded["events"] == observed["events"]
    stop = refused[0] if refused else len(recorded["answers"])
    before, after = _plans(recorded), _plans(observed)
    changed = 0
    for p, q in zip(before, after):
        if p[0] > stop or p[0] != q[0]:
            break
        assert p[1:3] == q[1:3]
        if p[3] != q[3]:
            assert _is_subsequence(p[3], q[3])
            changed += 1
    assert changed == count


def _first_plans(plans: List[list]) -> List[int]:
    """The position of each turn's first planner input."""
    return [i for i, plan in enumerate(plans) if i == 0 or plan[:2] != plans[i - 1][:2]]


def _turns(plans: List[list]) -> List[Tuple[int, int]]:
    """Each turn's planner inputs, as the range of their positions."""
    firsts = _first_plans(plans)
    return list(zip(firsts, firsts[1:] + [len(plans)]))


def _with_plans(observed: Dict[str, Any], plans: List[list]) -> Dict[str, Any]:
    """observed with its planner inputs replaced, encoded as a recording holds them."""
    table = list(observed["table"])
    held = set(table)
    table += [
        entry
        for entry in dict.fromkeys(e for plan in plans for e in plan[3])
        if entry not in held
    ]
    index = {entry: i for i, entry in enumerate(table)}
    coded = _encode([[index[entry] for entry in plan[3]] for plan in plans])
    return dict(
        observed, table=table, plans=[[*p[:3], *c] for p, c in zip(plans, coded)]
    )


def _step_zero_user_taken_out(
    recorded: Dict[str, Any], observed: Dict[str, Any]
) -> Dict[str, Any]:
    """observed with the user turn each turn's first planner input gained taken out."""
    before, after = _plans(recorded), _plans(observed)
    for i in _first_plans(after):
        assert after[i][:3] == before[i][:3]
        entries = after[i][3]
        if entries[-1:] != before[i][3][-1:]:
            assert entries[-1].endswith("u")
            after[i] = [*after[i][:3], entries[:-1]]
    return _with_plans(observed, after)


def _step_zero_user_added(
    recorded: Dict[str, Any], observed: Dict[str, Any]
) -> Tuple[Dict[str, Any], int]:
    """recorded with the user turn each turn's first planner input gained added.

    A first input gains the user turn the run's own first input ends with when
    the recording does not hold it there. Turns are added while the two runs
    line up, and the count of inputs that gained one comes back with it.
    """
    before, after = _plans(recorded), _plans(observed)
    added = 0
    for i in _first_plans(before):
        if i >= len(after) or after[i][:3] != before[i][:3]:
            break
        last = after[i][3][-1:]
        if last and last[0].endswith("u") and last[0] not in before[i][3]:
            before[i] = [*before[i][:3], [*before[i][3], last[0]]]
            added += 1
    return _with_plans(recorded, before), added


def check_resume_continuation(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: int
):
    """A resumed turn's first planner input has no request, and only its model call differs.

    The differing model call is not compared further, because its request is
    the planner's own rendering of the changed plan.
    """
    assert recorded["answers"] == observed["answers"]
    assert recorded["events"] == observed["events"]
    found = differences(recorded, observed)
    assert found["plan_counts"][0] == found["plan_counts"][1]
    assert found["call_counts"][0] == found["call_counts"][1]
    assert len(found["plans"]) == count
    assert len(found["calls"]) == count
    assert all(observed["calls"][i][0] == "model" for i in found["calls"])
    before, after = _plans(recorded), _plans(observed)
    assert set(found["plans"]) <= set(_first_plans(after))
    for i in found["plans"]:
        assert before[i][:2] == after[i][:2]
        assert before[i][3] == after[i][3]
        assert before[i][2] != digest(None)
        assert after[i][2] == digest(None)


def check_user_turn_at_step_zero(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: int
):
    """A turn's first planner input ends with its user turn, and nothing else differs."""
    assert recorded["calls"] == observed["calls"]
    assert recorded["answers"] == observed["answers"]
    assert recorded["events"] == observed["events"]
    found = differences(recorded, observed)
    assert set(found["plans"]) <= set(_first_plans(_plans(observed)))
    assert len(found["plans"]) == count
    assert _plans(_step_zero_user_taken_out(recorded, observed)) == _plans(recorded)


def check_always_approve_path(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: int
):
    """The plain path runs exactly as the cell's always-approve validator path.

    The always-approve cell is held to its recording by its own kind, its
    AuthorizationEvent count included, so it is left out here. The plain path
    is also held to its own recording: up to a turn the recorded role gate
    refused, each turn's first planner input gains its user turn and the
    unanswered request kind holds, so a defect both paths share still fails.
    """
    approving = observe(cell[0], cell[1], cell[2], "validator_approve")
    approving.pop("authorizations", None)
    approving.pop("summarizer_requests", None)
    assert observed == approving
    assert len(differences(recorded, observed)["plans"]) == count
    refused = [i for i, a in enumerate(recorded["answers"]) if a == REFUSED]
    until = refused[0] if refused else len(_turns(_plans(recorded)))
    added, _ = _step_zero_user_added(recorded, observed)
    _unanswered_inputs(cell, added, observed, until)


def _pinned_calls(
    recorded: Dict[str, Any], observed: Dict[str, Any], count: int
) -> List[int]:
    """The model requests that differ in their text, as many as the pinned turns."""
    found = differences(recorded, observed)
    assert found["call_counts"][0] == found["call_counts"][1]
    moved = [
        i
        for i in found["calls"]
        if recorded["calls"][i][::2] != observed["calls"][i][::2]
    ]
    assert len(moved) == count
    assert all(observed["calls"][i][0] == "model" for i in moved)
    return moved


def check_pinned_once(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: int
):
    """Only the request at the step 0 of each pinned turn differs: it holds the turn once."""
    assert recorded["plans"] == observed["plans"]
    assert recorded["answers"] == observed["answers"]
    assert recorded["events"] == observed["events"]
    found = differences(recorded, observed)
    assert found["calls"] == _pinned_calls(recorded, observed, count)


def check_orphan_rule_and_pinned_once(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: Any
):
    """The orphan rule kind, once the pinned turns' requests are set aside."""
    orphaned, pinned = count
    calls = list(recorded["calls"])
    for i in _pinned_calls(recorded, observed, pinned):
        calls[i] = observed["calls"][i]
    check_orphan_rule(cell, dict(recorded, calls=calls), observed, orphaned)


def _after(entries: List[str], entry: Optional[str]) -> List[str]:
    """The entries after the last place entry holds, or all of them."""
    if entry not in entries:
        return list(entries)
    return entries[len(entries) - entries[::-1].index(entry) :]


def _stitched(views: List[List[str]]) -> List[List[str]]:
    """Each input's whole history, joining inputs that a window cut from the front."""
    history: List[str] = []
    out: List[List[str]] = []
    for view in views:
        overlap = next(
            k
            for k in range(min(len(history), len(view)), -1, -1)
            if history[len(history) - k :] == view[:k]
        )
        history = history + view[overlap:]
        out.append(history)
    return out


def _unanswered_view(
    entries: List[str], users: Set[str], dropped: Set[str], noted: Set[str]
) -> List[str]:
    """A recorded input with the dropped turns gone and each note in its place.

    A dropped turn goes with the corrections after it, up to the next turn.
    """
    out: List[str] = []
    skipping = False
    for entry in entries:
        if entry in users:
            skipping = entry in dropped
            if not skipping and entry in noted:
                out.append(UNANSWERED_NOTE)
        elif not (skipping and entry.endswith("u")):
            skipping = False
        if not skipping:
            out.append(entry)
    return out


def _unanswered_inputs(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], until: int
) -> int:
    """Hold the planner inputs of the first until turns; return how many differ.

    A turn that failed with no settled step, its user turn followed by nothing
    or by corrections only, is bare: the agent's next turn drops it. A turn
    that failed after a settled step left its request unanswered: the next turn
    on the agent, past any it dropped, opens with the note. A restore replaces
    the history, and the turn after it reads neither rule. An input that holds
    the whole history is the recorded one with those edits, and one a window
    cut is the tail of the recorded history with those edits. Where a compaction
    cut it, the turn's own part is, and a compaction may take the note into its
    summary.
    """
    before, after = _plans(recorded), _plans(observed)
    turns = _turns(before)
    answers = recorded["answers"]
    # A resumed turn commits no user turn, so its first input ends otherwise.
    users: List[Optional[str]] = []
    for first, _ in turns:
        last = before[first][3][-1:]
        users.append(last[0] if last and last[0].endswith("u") else None)
    origin = before[0][3][:1]
    whole = cell[1] == "working" and all(plan[3][:1] == origin for plan in before)
    histories = _stitched([plan[3] for plan in before])
    bare = []
    for t, (first, end) in enumerate(turns):
        own = _after(before[end - 1][3], users[t])
        settled = any(entry.endswith(OBSERVATION) for entry in own)
        bare.append(
            users[t] is not None and answers[t].startswith("EXC ") and not settled
        )
    user_set = {user for user in users if user is not None}
    dropped: Set[str] = set()
    noted: Set[str] = set()
    changed = 0
    compacted = False
    for t, (first, end) in enumerate(turns[:until]):
        agent = before[first][1]
        previous = turns[t - 1][1] - 1 if t else 0
        runs_on = (
            t > 0
            and users[t] is not None
            and before[previous][1] == agent
            and set(before[previous][3][-1:]) <= set(before[first][3])
        )
        if runs_on:
            q = t - 1
            while q >= 0 and bare[q] and before[turns[q][0]][1] == agent:
                dropped.add(cast(str, users[q]))
                q -= 1
            if q >= 0 and before[turns[q][0]][1] == agent:
                if answers[q].startswith("EXC "):
                    noted.add(cast(str, users[t]))
        for i in range(first, end):
            assert before[i][:3] == after[i][:3]
            expected = _unanswered_view(before[i][3], user_set, dropped, noted)
            got = after[i][3]
            changed += before[i] != after[i]
            if whole:
                assert got == expected
                continue
            if cell[1] == "working":
                full = _unanswered_view(histories[i], user_set, dropped, noted)
                assert full[len(full) - len(got) :] == got
                continue
            # SummarizingCompactor compacts once the view runs past its limit.
            compacted = compacted or len(expected) > SUMMARIZED_PAST
            if before[i][3] == histories[i] and not compacted:
                assert got == expected
                continue
            user = users[t]
            tail = expected[expected.index(user) :] if user else []
            head = got[: len(got) - len(tail)]
            assert got[len(head) :] == tail
            if users[t] not in noted:
                assert head[-1:] != [UNANSWERED_NOTE]
    return changed


def check_unanswered_request(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: int
):
    """A bare user turn is dropped and an unanswered request is noted; answers stand."""
    assert recorded["answers"] == observed["answers"]
    assert len(_plans(recorded)) == len(_plans(observed))
    models = [[c for c in o["calls"] if c[0] == "model"] for o in (recorded, observed)]
    assert len(models[0]) == len(models[1])
    if cell[1] == "working":
        assert recorded["events"] == observed["events"]
        assert len(recorded["calls"]) == len(observed["calls"])
    turns = len(_turns(_plans(recorded)))
    assert _unanswered_inputs(cell, recorded, observed, turns) == count


def check_role_gate_and_unanswered_request(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: int
):
    """The role gate kind's answers, and the unanswered request kind up to the gate."""
    refused = _refused_answers(recorded, observed, count)
    assert _unanswered_inputs(cell, recorded, observed, refused[0]) > 0


def check_user_turn_at_step_zero_and_unanswered_request(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], count: Any
):
    """The unanswered request kind, once each first planner input has its user turn."""
    gained, changed = count
    assert recorded["events"] == observed["events"]
    added, found = _step_zero_user_added(recorded, observed)
    assert found == gained
    check_unanswered_request(cell, added, observed, changed)


def _without_authorizations(observed: Dict[str, Any], count: int) -> Dict[str, Any]:
    """The cell's run without its AuthorizationEvent count, which is held to count."""
    assert observed["authorizations"] == count
    return {key: value for key, value in observed.items() if key != "authorizations"}


def _without_summarizer_requests(
    observed: Dict[str, Any], count: int
) -> Dict[str, Any]:
    """The cell's run without its summarizer's model events, which are held to count.

    Each request the summarizer sent is one call to it and is heard as one
    ModelRequestEvent and one ModelInvocationEvent, in that order.
    """
    heard = SUMMARIZER_REQUEST * count
    assert observed.get("summarizer_requests") == [len(heard), digest(heard)]
    assert sum(1 for call in observed["calls"] if call[0] == "summ") == count
    return {k: v for k, v in observed.items() if k != "summarizer_requests"}


CHECKS: Dict[str, Callable[[Cell, Dict[str, Any], Dict[str, Any], Any], None]] = {
    "user turn at step zero": check_user_turn_at_step_zero,
    "user turn at step zero and unanswered request": (
        check_user_turn_at_step_zero_and_unanswered_request
    ),
    "always-approve path": check_always_approve_path,
    "aliasing": check_aliasing,
    "pinned once": check_pinned_once,
    "orphan rule and pinned once": check_orphan_rule_and_pinned_once,
    "role gate": check_role_gate,
    "unanswered request": check_unanswered_request,
    "role gate and unanswered request": check_role_gate_and_unanswered_request,
    "resume continuation": check_resume_continuation,
}


@pytest.fixture(autouse=True)
def _final_answers_stored_as_recorded():
    """The recording stores every final answer under the thought (final answer)."""
    with patch.dict(
        FinalAnswer.__init__.__kwdefaults__, thought=Thought("(final answer)")
    ):
        yield


@functools.lru_cache(maxsize=1)
def _recording() -> Dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_the_recording_and_the_expectations_name_the_same_cells():
    assert sorted(_recording()) == sorted("|".join(cell) for cell in cell_names())
    assert set(EXPECTED) <= set(cell_names())


def _with_failure_framing(cell: Cell) -> Dict[str, Any]:
    """The cell run with every refused call framed as a failure, as when it was recorded."""
    with patch.object(ToolInvocationError, "refused", property(lambda self: False)):
        return observe(*cell)


def _as_framed_when_recorded(
    cell: Cell, observed: Dict[str, Any], refusals: int
) -> Dict[str, Any]:
    """The cell run with the failure framing it was recorded with.

    The refused calls' observations, refusals of them, are the only messages
    that differ, and the run with the failure framing is held to the rest.
    """
    as_recorded = _with_failure_framing(cell)
    assert len(observed["table"]) == len(as_recorded["table"])
    assert [plan[3:] for plan in observed["plans"]] == [
        plan[3:] for plan in as_recorded["plans"]
    ]
    differing = [
        entry
        for entry, before in zip(observed["table"], as_recorded["table"])
        if entry != before
    ]
    assert len(differing) == refusals
    assert all(entry.endswith(OBSERVATION) for entry in differing)
    return as_recorded


# The correction after a reply cut off by the output budget, as recorded.
TRUNCATED_CORRECTION_AS_RECORDED = (
    "Your previous response was cut off by the output budget before it was "
    "complete. Restate your thought process concisely and finish the Action block."
)


class _FrameAsRecorded(str):
    """The correction frame the cells were recorded with.

    The agent writes its frame followed by the planner's error text; this frame
    puts that text between the two sentences the recording read around it.
    """

    def __add__(self, wording: str) -> str:
        return (
            f"Your previous response could not be used: {wording} Restate your "
            "thought process and try again. You MUST adhere to formatting "
            "instructions!"
        )


# The frame the agent writes before a planner's error text, and the sentence
# it sends after a reply the output budget cut off.
CORRECTION_FRAME = "Your previous response could not be used:\n"
TRUNCATED_CORRECTION = (
    "Your previous response was cut off by the output budget before it was "
    "complete. Reply again, more briefly."
)


def _corrections_as_recorded() -> Any:
    """Write each correction as when recorded.

    The cells were recorded from an agent whose corrections held the error text
    between two sentences of its own.
    """
    stack = contextlib.ExitStack()
    stack.enter_context(
        patch.object(simple_agent_module, "_CORRECTION_FRAME", _FrameAsRecorded())
    )
    stack.enter_context(
        patch.object(
            simple_agent_module,
            "_TRUNCATED_CORRECTION",
            TRUNCATED_CORRECTION_AS_RECORDED,
        )
    )
    return stack


def _as_corrected_when_recorded(
    cell: Cell, observed: Dict[str, Any], corrections: int
) -> Dict[str, Any]:
    """The cell run with the corrections it was recorded with.

    The corrections are the only messages that differ, each in the neutral
    frame or the budget sentence, and the requests that read them, to the
    model or the summarizer, the only calls; the run as recorded is held to
    the rest.
    """
    now = run_cell(*cell)
    assert now.observation() == observed
    with _corrections_as_recorded():
        as_recorded = observe(*cell)
    assert observed["plans"] == as_recorded["plans"]
    assert observed["answers"] == as_recorded["answers"]
    assert observed["events"] == as_recorded["events"]
    assert len(observed["table"]) == len(as_recorded["table"])
    differing = [
        entry
        for entry, before in zip(observed["table"], as_recorded["table"])
        if entry != before
    ]
    assert len(differing) == corrections
    assert all(entry.endswith("u") for entry in differing)
    for entry in differing:
        text = now.texts[entry]
        assert text.startswith(CORRECTION_FRAME) or text == TRUNCATED_CORRECTION
        assert "Restate" not in text
        assert "MUST adhere" not in text
    assert [call[0] for call in observed["calls"]] == [
        call[0] for call in as_recorded["calls"]
    ]
    return as_recorded


def _with_continuations_absent(
    cell: Cell, recorded: Dict[str, Any], continuations: int
) -> Dict[str, Any]:
    """The recording with the continuation turns the cell no longer sends taken out.

    Run with the corrections as recorded, the cell sends continuations model
    requests that are recorded ones without the continuation turn they ended
    on, and those calls are written into the recording as sent. A request
    another kind moves too matches its recorded one in its text alone, and
    only its text is written.
    """
    with _corrections_as_recorded():
        run = run_cell(*cell)
    turn = Message.user(react_planner_module._CONTINUATION_PROMPT)
    adjusted = [list(call) for call in recorded["calls"]]
    absent = 0
    for i, (call, messages) in enumerate(zip(run.calls, run.requests)):
        if call in adjusted:
            continue
        dicts = [
            message.to_dict() for message in coalesce_user_turns([*messages, turn])
        ]
        ended = [call[0], digest(dicts), digest(front_stripped_text(dicts))]
        at = [j for j, before in enumerate(adjusted) if before == ended]
        if at:
            adjusted[i if i in at else at[0]] = call
        elif i < len(adjusted) and adjusted[i][::2] == ended[::2]:
            adjusted[i] = [call[0], adjusted[i][1], call[2]]
        else:
            continue
        assert call[0] == "model"
        absent += 1
    assert absent == continuations
    return {**recorded, "calls": adjusted}


def _window_trims_unheard() -> Any:
    """Leave the MemorySummarizedEvents out of a run's event digest."""
    return patch.object(
        sys.modules[__name__],
        "RECORD_EVENTS",
        RECORD_EVENTS | {"MemorySummarizedEvent"},
    )


def _window_as_recorded() -> Any:
    """Read no group as pinned, so the window drops a pinned turn like any other.

    The patch stands in for the window the cells were recorded with, which kept
    no pinned turn.
    """
    return patch.object(session_log_module, "_pinned", lambda group: False)


def _hold_the_window(
    cell: Cell, observed: Dict[str, Any], window: int
) -> Dict[str, Any]:
    """The cell run with the window it was recorded with.

    The run itself differs from that one only in its MemorySummarizedEvents and
    in window planner inputs, each holding a user turn the recorded window had
    dropped; the run as recorded is held to the rest.
    """
    with _window_trims_unheard():
        unheard = observe(*cell)
        with _window_as_recorded():
            as_recorded = observe(*cell)
    assert {**unheard, "events": None} == {**observed, "events": None}
    assert observed["events"][0] > unheard["events"][0]
    assert unheard["events"] == as_recorded["events"]
    assert unheard["answers"] == as_recorded["answers"]
    assert len(unheard["calls"]) == len(as_recorded["calls"])
    found = differences(as_recorded, unheard)
    assert found["plan_counts"][0] == found["plan_counts"][1]
    assert len(found["plans"]) == window
    before, after = _plans(as_recorded), _plans(unheard)
    for i in found["plans"]:
        assert before[i][:3] == after[i][:3]
        assert any(
            entry.endswith("u") and entry not in before[i][3] for entry in after[i][3]
        )
    return as_recorded


@pytest.mark.parametrize("cell", cell_names(), ids="|".join)
def test_a_cell_matches_its_recording_but_for_its_named_difference(cell: Cell):
    recorded = _recording()["|".join(cell)]
    observed = observe(*cell)
    assert orphans(observed) == 0
    if cell not in EXPECTED:
        assert observed == recorded
        return
    moved = EXPECTED[cell]
    if moved.window:
        observed = _hold_the_window(cell, observed, moved.window)
        with _window_trims_unheard(), _window_as_recorded():
            _held_to_its_kinds(cell, recorded, observed, moved)
        return
    _held_to_its_kinds(cell, recorded, observed, moved)


def _held_to_its_kinds(
    cell: Cell, recorded: Dict[str, Any], observed: Dict[str, Any], moved: Moved
) -> None:
    """Hold a named cell's run to its recording as its kinds say."""
    if moved.corrections:
        observed = _as_corrected_when_recorded(cell, observed, moved.corrections)
        recorded = _with_continuations_absent(cell, recorded, moved.continuations)
        with _corrections_as_recorded():
            _held_to_its_kinds(
                cell,
                recorded,
                observed,
                moved._replace(corrections=0, continuations=0),
            )
        return
    assert not moved.continuations
    if moved.refusals:
        observed = _as_framed_when_recorded(cell, observed, moved.refusals)
    if moved.authorizations:
        observed = _without_authorizations(observed, moved.authorizations)
    else:
        assert "authorizations" not in observed
    if moved.summaries:
        observed = _without_summarizer_requests(observed, moved.summaries)
    else:
        assert "summarizer_requests" not in observed
    if moved.kind is None:
        assert observed == recorded
    else:
        CHECKS[moved.kind](cell, recorded, observed, moved.count)
