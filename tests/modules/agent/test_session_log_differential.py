# <NOT_REVIEWED>
"""The agent's requests, answers and events over nine scenarios, against a recording.

fixtures/session_log_differential.json was recorded once, by observe below, from
the agent whose shipped memories each held a list of their own. For every cell of
scenario, memory, planner and validator path it holds what each planner call
received, a digest of each model request with and without the observations at its
front, the answers and a digest of the event types in order. A cell matches its
recording unless EXPECTED names it, and a named cell differs exactly as its kind
says.

In the orphan rule kind, where the recorded WorkingMemory window cut a step from
its observations, the planner reads the window without those observations, and
nothing else differs. In the role gate kind, on the native planner, the recorded
cut reached the model as a tool turn with no call and the role gate refused the
turn with ConfigurationError; the agent refuses no turn, so the answers of those
turns differ. In the aliasing kind, the recorded memory lost what a caller or a
planner removed from the list it was handed; the agent's memory keeps it.

The session log publishes its records on the agent's bus, so the event types it
adds (RECORD_EVENTS) are left out of the comparison. A memory other than the two
shipped ones is refused in every scenario.
"""

import asyncio
import functools
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.config import settings_overlay
from fairlib.core.errors import (
    ConfigurationError,
    DegradedResponse,
    FairlibError,
    PlannerParseError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import Verdict
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    DoneReason,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    Usage,
    current_request_index,
)
from fairlib.core.session import JsonSessionStore
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.memory.summarization import SummarizingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities

FIXTURE = Path(__file__).parent / "fixtures" / "session_log_differential.json"
STOP = Usage(prompt_tokens=1, completion_tokens=1, done_reason=DoneReason.STOP)
CUT = Usage(prompt_tokens=1, completion_tokens=1, done_reason=DoneReason.LENGTH)
MEMORIES = ("working", "summarizing")
PLANNERS = ("json", "native")
PATHS = ("none", "validator_approve", "validator_rewrite", "validator_exhaust")
CELL_SECONDS = 60
REFUSED = "EXC ConfigurationError"
OBSERVATION_OPEN = "<observation"
OBSERVATION_CLOSE = "</observation>"
RECORD_EVENTS = frozenset({"Commit", "Range", "Reset"})

Cell = Tuple[str, str, str, str]

# Each named cell: its kind and the count the kind is held to, which is the
# planner inputs that differ (orphan rule, aliasing) or the turns the parent
# refused (role gate). Only the sixty-turn scenario runs past WorkingMemory's
# window, and SummarizingMemory differs nowhere.
EXPECTED: Dict[Cell, Tuple[str, int]] = {
    ("8_sixty_turn", "working", "json", "none"): ("orphan rule", 25),
    ("8_sixty_turn", "working", "json", "validator_approve"): ("orphan rule", 18),
    ("8_sixty_turn", "working", "json", "validator_rewrite"): ("orphan rule", 18),
    ("8_sixty_turn", "working", "json", "validator_exhaust"): ("orphan rule", 35),
    ("8_sixty_turn", "working", "native", "none"): ("role gate", 53),
    ("8_sixty_turn", "working", "native", "validator_approve"): ("role gate", 15),
    ("8_sixty_turn", "working", "native", "validator_rewrite"): ("role gate", 15),
    ("8_sixty_turn", "working", "native", "validator_exhaust"): ("role gate", 25),
    ("aliasing_planner_edits_its_list", "working", "json", "none"): ("aliasing", 4),
    ("aliasing_planner_edits_its_list", "working", "native", "none"): ("aliasing", 2),
    ("aliasing_caller_clears_its_list", "working", "json", "none"): ("aliasing", 4),
    ("aliasing_caller_clears_its_list", "working", "native", "none"): ("aliasing", 4),
}


def digest(data: Any) -> str:
    """A short stable digest of plain data."""
    text = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def _text(data: Dict[str, Any]) -> str:
    return "".join(b.get("text", "") for b in data["content"] if b["type"] == "text")


def _kind(data: Dict[str, Any]) -> str:
    """o for an observation, a rendered one included; else the role's first letter."""
    if data.get("provenance") == "observation" or data["role"] == "tool":
        return "o"
    if data["role"] == "user" and _text(data).startswith(OBSERVATION_OPEN):
        return "o"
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


class _FileMemory(AbstractMemory):
    """A memory kept in a JSON Lines file whose reads window to the newest messages."""

    def __init__(self, path: Path, window: int = 3) -> None:
        self.path = path
        self.window = window
        self.path.touch()

    def add_message(self, message: Message) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(message.to_dict()) + "\n")

    def get_history(self) -> List[Message]:
        stored = self.stored_history()
        start = max(len(stored) - self.window, 0)
        request_at = current_request_index(stored)
        if request_at is None or request_at >= start:
            return stored[start:]
        return [stored[request_at]] + stored[start + 1 :]

    def clear(self) -> None:
        self.path.write_text("", encoding="utf-8")

    def stored_history(self) -> List[Message]:
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [Message.from_dict(json.loads(line)) for line in lines]

    def replace_history(self, messages: Sequence[Message]) -> None:
        text = "".join(json.dumps(m.to_dict()) + "\n" for m in messages)
        self.path.write_text(text, encoding="utf-8")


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

    def plan(self, messages, user_input=None, **kwargs):
        raise NotImplementedError

    async def aplan(self, messages, user_input=None, **kwargs):
        request = [Message.system("native system"), *messages]
        if user_input and (not messages or messages[-1].text != user_input):
            request.append(Message.user(user_input))
        reply = await self._llm.ainvoke(request)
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
                Action(call["name"], call["input"], call_id=f"call{self.minted}")
            )
        return ToolCallBatch(Thought(""), tuple(actions), usage=reply.usage)

    def format_turn_for_memory(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text, usage=step.usage)
        blocks = tuple(
            ToolCallBlock(a.call_id, a.tool_name, a.tool_input) for a in step.actions
        )
        return Message(role="assistant", content=blocks, usage=step.usage)

    def format_observation_for_memory(self, tool_name, observation, call_id=None):
        return Message.tool_result(call_id, observation)


class _Cell:
    """One run of a scenario: its bus, models, agents and what they saw."""

    def __init__(self, memory: str, planner: str, path: str, tmp: Path) -> None:
        self.memory_kind, self.planner_kind, self.path = memory, planner, path
        self.tmp = tmp
        self.bus = AgentEventBus()
        self.events: List[str] = []
        self.bus.subscribe_all(lambda event: self.events.append(type(event).__name__))
        self.table: Dict[str, int] = {}
        self.plans: List[list] = []
        self.calls: List[list] = []
        self.answers: List[str] = []
        self.queues: Dict[str, List[Any]] = {"model": [], "summ": []}
        self.summaries = 0
        self.model = self._model("model", planner == "native")
        self.summ = self._model("summ", False)
        self.counter = 0
        self.turns = 0
        self.agent: Optional[SimpleAgent] = None
        self.agents = 0
        self.files = 0

    def _model(self, name: str, native: bool) -> ChatModel:
        capabilities = fake_capabilities(
            streaming=False, tool_calling=native, tool_results=native
        )
        return ChatModel(
            FakeAdapter(
                lambda request: self._reply(name, request), capabilities=capabilities
            )
        )

    def _reply(self, name: str, request: Any) -> Any:
        dicts = [message.to_dict() for message in request.messages]
        self.calls.append([name, digest(dicts), digest(front_stripped_text(dicts))])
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
        return self.table.setdefault(digest(data) + _kind(data), len(self.table))

    def record_plan(self, agent: int, messages: List[Message], request: Any) -> None:
        if isinstance(request, Message):
            request = request.to_dict()
        indices = [self._index(message) for message in messages]
        self.plans.append([self.turns, agent, digest(request), indices])

    def new_memory(self) -> AbstractMemory:
        if self.memory_kind == "working":
            return WorkingMemory()
        if self.memory_kind == "summarizing":
            return SummarizingMemory(
                self.summ,
                max_history_length=10,
                messages_to_keep_at_end=4,
                events=self.bus,
            )
        self.files += 1
        return _FileMemory(self.tmp / f"mem{self.files}.jsonl")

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

        async def recording(messages, user_input=None, **kwargs):
            self.record_plan(index, list(messages), user_input)
            return await original(messages, user_input, **kwargs)

        planner.aplan = recording  # type: ignore[method-assign]
        agent = SimpleAgent(
            self.model,
            planner,
            self.new_memory(),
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
        text = self.agent.planner.format_turn_for_memory(step).text
        return Message.assistant(text, usage=usage)

    def final(self, text: str, usage: Usage = STOP) -> Message:
        if self.planner_kind == "native":
            return Message.assistant(json.dumps({"final": text}), usage=usage)
        assert self.agent is not None
        content = self.agent.planner.format_turn_for_memory(FinalAnswer(text)).text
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
        events = [name for name in self.events if name not in RECORD_EVENTS]
        return {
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


async def _save_restore(c: _Cell) -> None:
    first = c.new_agent()
    await c.turn("One.", [c.tool("echo"), c.final("draft 1")])
    await c.turn("Two.", [c.tool("echo"), c.final("draft 2")])
    checkpoint = first.save_state()
    await c.turn("Three.", [c.tool("echo"), c.final("draft 3")])
    first.load_state(checkpoint)
    await c.turn("Four.", [c.final("draft 4")])
    store = JsonSessionStore(c.tmp / "sessions")
    store.save_agent("s1", first)
    second = c.new_agent()
    store.restore_agent("s1", second)
    await c.turn("Five.", [c.tool("echo"), c.final("draft 5")], agent=second)
    store.save_agent("s2", second)
    third = c.new_agent()
    store.restore_agent("s2", third)
    await c.turn("Six.", [c.tool("echo"), c.final("draft 6")], agent=third, resume=True)


async def _filler(c: _Cell, count: int, prefix: str) -> None:
    for i in range(count):
        await c.turn(f"{prefix}{i}?", [c.tool("echo"), c.final(f"draft {prefix}{i}")])


async def _planner_edits_its_list(c: _Cell) -> None:
    agent = c.new_agent()
    recording = agent.planner.aplan

    async def editing(messages, user_input=None, **kwargs):
        result = await recording(list(messages), user_input, **kwargs)
        if len(messages) >= 2:
            del messages[0]
        return result

    agent.planner.aplan = editing  # type: ignore[method-assign]
    await _filler(c, 3, "T")


async def _caller_clears_its_list(c: _Cell) -> None:
    agent = c.new_agent()
    await _filler(c, 2, "T")
    agent.memory.get_history().clear()
    await _filler(c, 2, "U")


SCENARIOS: Dict[str, Callable[[_Cell], Any]] = {
    "1_answer_only": _answer_only,
    "2_one_tool": _one_tool,
    "3_batch": _batch,
    "4_parse_failure": _parse_failure,
    "5_length_cut": _length_cut,
    "6_tool_failure": _tool_failure,
    "7_degraded": _degraded,
    "8_sixty_turn": _sixty_turn,
    "9_save_restore": _save_restore,
    "aliasing_planner_edits_its_list": _planner_edits_its_list,
    "aliasing_caller_clears_its_list": _caller_clears_its_list,
}
NINE = [name for name in SCENARIOS if name[0].isdigit()]


def cell_names() -> List[Cell]:
    return [
        (scenario, memory, planner, path)
        for scenario in SCENARIOS
        for memory in MEMORIES
        for planner in PLANNERS
        for path in (PATHS if scenario in NINE else ("none",))
    ]


def observe(scenario: str, memory: str, planner: str, path: str) -> Dict[str, Any]:
    """Run one cell to its end, bounded, and return what it saw."""
    with tempfile.TemporaryDirectory() as tmp:
        cell = _Cell(memory, planner, path, Path(tmp))
        asyncio.run(asyncio.wait_for(SCENARIOS[scenario](cell), CELL_SECONDS))
        return cell.observation()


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
    while rest and rest[0].endswith("o"):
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


def check_orphan_rule(recorded: Dict[str, Any], observed: Dict[str, Any], count: int):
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


def check_role_gate(recorded: Dict[str, Any], observed: Dict[str, Any], count: int):
    """The turns the recorded role gate refused run; every other answer stands."""
    refused = [i for i, a in enumerate(recorded["answers"]) if a == REFUSED]
    assert len(refused) == count
    assert REFUSED not in observed["answers"]
    found = differences(recorded, observed)
    assert found["answer_counts"][0] == found["answer_counts"][1]
    assert set(found["answers"]) <= set(refused)
    before, after = _plans(recorded), _plans(observed)
    first = found["plans"][0]
    assert before[first][0] == refused[0]
    assert before[first][:3] == after[first][:3]
    assert _without_front_entries(before[first][3]) == after[first][3]


def check_aliasing(recorded: Dict[str, Any], observed: Dict[str, Any], count: int):
    """What an edit of a returned list removed is still in the planner's input."""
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


CHECKS = {
    "orphan rule": check_orphan_rule,
    "role gate": check_role_gate,
    "aliasing": check_aliasing,
}


@functools.lru_cache(maxsize=1)
def _recording() -> Dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_the_recording_and_the_expectations_name_the_same_cells():
    assert sorted(_recording()) == sorted("|".join(cell) for cell in cell_names())
    assert set(EXPECTED) <= set(cell_names())


@pytest.mark.parametrize("cell", cell_names(), ids="|".join)
def test_a_cell_matches_its_recording_but_for_its_named_difference(cell: Cell):
    recorded = _recording()["|".join(cell)]
    observed = observe(*cell)
    assert orphans(observed) == 0
    if cell not in EXPECTED:
        assert observed == recorded
        return
    kind, count = EXPECTED[cell]
    CHECKS[kind](recorded, observed, count)


@pytest.mark.parametrize("scenario", NINE)
def test_a_memory_of_its_own_is_refused_in_every_scenario(scenario: str):
    with pytest.raises(ConfigurationError, match="_FileMemory"):
        observe(scenario, "file", "json", "none")
