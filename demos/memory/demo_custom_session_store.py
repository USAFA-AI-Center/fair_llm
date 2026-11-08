# <NOT_REVIEWED>
"""
Write your own session store by implementing AbstractSessionStore, then run agents on it.

Overview:
    The demo writes JsonLinesSessionStore, which keeps each session in a
    JSON Lines file, one record per line, and proves it with the session
    store conformance suite before any agent runs. A first agent, on a log
    opened over the store, answers a calculator question and the demo holds
    the log's position. A second agent, built later over a new store object
    on the same directory, answers a follow-up that needs the first turn,
    then rewinds the log to the held position and resets it.

Teaches:
    - AbstractSessionStore: the eight async members every store implements,
        each record kept as its to_dict() document and read back through
        record_from_dict
    - checked_batch, checked_start, checked_fork, checked_drop,
        checked_search and search_text: the checks a store calls, so it
        refuses what the contract refuses in fairlib's own words
    - SessionStoreCase and check_conformance: the suite that proves a store,
        a crash in the middle of an append included
    - SessionLog.open and SimpleAgent(session_log=): an agent on a log over
        the store, which writes the store first on every append, a completed
        tool step saving the run's state in a Pending beside it
    - position, rewind and reset: hold a place in the log, return the view
        to it, and empty the view, with every record kept in the file

You will see:
    The suite's report on the store, the file after the first turn, the
    second agent's answer to "Add 100 to that result.", which should be 280,
    and the messages it read. The rewind adds one line to the file and
    brings the view back to the first turn; the reset adds another and
    empties the view.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/memory/demo_custom_session_store.py
"""

import asyncio
import fcntl
import functools
import json
import os
import re
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

from fairlib import (
    AbstractSessionStore,
    ChatModel,
    Commit,
    ConfigurationError,
    FinalAnswer,
    HuggingFaceAdapter,
    LogRecord,
    Observation,
    Pending,
    PositionConflict,
    ReActPlanner,
    Rewound,
    RoleDefinition,
    SafeCalculatorTool,
    SessionLog,
    SessionStoreCase,
    SimpleAgent,
    Status,
    ToolCallBatch,
    ToolExecutor,
    ToolRegistry,
    check_conformance,
    checked_batch,
    checked_drop,
    checked_fork,
    checked_search,
    checked_start,
    record_from_dict,
    search_text,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
SESSION_ID = "classroom"

FIRST_QUESTION = "What is 12 * 15?"
FOLLOW_UP = "Add 100 to that result."

# A session id names a file, so it is held to letters, digits, underscore,
# dot and hyphen, and may not start with a dot.
SESSION_ID_PATTERN = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}")

Change = Callable[[Tuple[LogRecord, ...]], Sequence[LogRecord]]


class JsonLinesSessionStore(AbstractSessionStore):
    """Each session in <directory>/<session id>.jsonl, one record's to_dict() per line.

    Every write rewrites the session's file whole: the lines go to a
    temporary file, which is synced and renamed over the old one, so a
    process killed mid-write leaves the old file or the new one, never a part
    of an append. The writers of a directory, in this process or another,
    take turns on one lock file. The file work runs in a worker thread, so
    the event loop never waits on the disk.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    async def append(
        self,
        session_id: str,
        records: Sequence[LogRecord],
        *,
        expected_position: int,
    ) -> None:
        batch = checked_batch(records, session_id, expected_position)

        def appended(held: Tuple[LogRecord, ...]) -> Sequence[LogRecord]:
            actual = held[-1].position + 1 if held else 0
            if actual != expected_position:
                raise PositionConflict(session_id, expected_position, actual)
            return held + batch

        await asyncio.to_thread(self._update, session_id, appended)

    async def read(self, session_id: str, *, start: int = 0) -> Tuple[LogRecord, ...]:
        first = checked_start(start)
        held = await asyncio.to_thread(self._load, session_id)
        return tuple(record for record in held if record.position >= first)

    async def fork(self, session_id: str, new_id: str, position: int) -> None:
        def copied(target: Tuple[LogRecord, ...]) -> Sequence[LogRecord]:
            source = self._load(session_id)
            at = checked_fork(
                session_id,
                new_id,
                position,
                held={record.position for record in source},
                target_held=bool(target),
            )
            return [
                replace(record, session_id=new_id)
                for record in source
                if record.position < at
            ]

        await asyncio.to_thread(self._update, new_id, copied)

    async def exists(self, session_id: str) -> bool:
        return await asyncio.to_thread(self._file(session_id).exists)

    async def delete(self, session_id: str) -> None:
        await asyncio.to_thread(self._update, session_id, lambda held: ())

    async def drop(self, session_id: str, positions: Sequence[int]) -> None:
        def kept(held: Tuple[LogRecord, ...]) -> Sequence[LogRecord]:
            dropped = checked_drop(
                session_id, positions, held={record.position for record in held}
            )
            return [record for record in held if record.position not in dropped]

        await asyncio.to_thread(self._update, session_id, kept)

    async def list_sessions(self) -> Tuple[str, ...]:
        def held() -> Tuple[str, ...]:
            return tuple(sorted(path.stem for path in self.directory.glob("*.jsonl")))

        return await asyncio.to_thread(held)

    async def search(
        self, query: str, *, limit: Optional[int] = None
    ) -> Tuple[str, ...]:
        needle, most = checked_search(query, limit)
        found = []
        for session_id in await self.list_sessions():
            records = await self.read(session_id)
            if needle and any(needle in search_text(record) for record in records):
                found.append(session_id)
        return tuple(found[:most])

    def _file(self, session_id: str) -> Path:
        if not isinstance(session_id, str) or not SESSION_ID_PATTERN.fullmatch(
            session_id
        ):
            raise ConfigurationError(
                "A session id is 1 to 128 letters, digits, underscores, dots and "
                "hyphens, not starting with a dot."
            )
        return self.directory / f"{session_id}.jsonl"

    def _load(self, session_id: str) -> Tuple[LogRecord, ...]:
        path = self._file(session_id)
        if not path.exists():
            return ()
        lines = path.read_text(encoding="utf-8").splitlines()
        return tuple(record_from_dict(json.loads(line)) for line in lines)

    def _update(self, session_id: str, change: Change) -> None:
        """Rewrite one session's file as change makes it from what it holds, under the lock.

        change raises to refuse, and then nothing is written. A session left
        with no record has no file.
        """
        path = self._file(session_id)
        with open(self.directory / ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            records = change(self._load(session_id))
            if not records:
                path.unlink(missing_ok=True)
                return
            temporary = path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record.to_dict()) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)


def build_agent(llm: ChatModel, session_log: SessionLog) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a helpful assistant with a calculator. "
        "Use it for each calculation, then answer concisely."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        max_steps=6,
        session_log=session_log,
    )


def show_file(path: Path) -> None:
    """Print each line of a session file as the record it holds."""
    lines = path.read_text(encoding="utf-8").splitlines()
    print(f"{path.name} holds {len(lines)} lines:")
    for line in lines:
        record = record_from_dict(json.loads(line))
        if isinstance(record, Commit):
            # A user turn holds its Message, a step its ToolCallBatch or
            # FinalAnswer and an observation its Observation; the planner
            # renders the steps and observations each time the view is read.
            content = record.content
            if isinstance(content, ToolCallBatch):
                text = "calls " + ", ".join(a.tool_name for a in content.actions)
            elif isinstance(content, FinalAnswer):
                text = "answers " + content.text
            elif isinstance(content, Observation):
                text = content.tool_output
            else:
                text = content.text
            text = " ".join(text.split())
            detail = f"{record.kind}: {text[:80]}"
        elif isinstance(record, Status):
            detail = record.status.value
        elif isinstance(record, Rewound):
            detail = f"to position {record.to_position}"
        elif isinstance(record, Pending) and record.calls:
            detail = "waits on " + ", ".join(c.call_id for c in record.calls)
        elif isinstance(record, Pending):
            detail = f"saves the run's state, next step {record.run_state.step}"
        else:
            detail = ""
        print(f"  {record.position:>2} {type(record).__name__} {detail}")


def show_view(agent: SimpleAgent) -> None:
    messages = agent.transcript.messages
    print(f"The view the model reads ({len(messages)} messages):")
    for message in messages:
        text = " ".join(message.text.split())
        print(f"  [{message.role}] {text[:100]}")


async def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        sessions = Path(directory)

        print("The session store conformance suite on JsonLinesSessionStore")
        case = SessionStoreCase(make=functools.partial(JsonLinesSessionStore, sessions))
        print((await check_conformance(case)).render())

        print(f"\nLoading {MODEL_NAME} via the HuggingFaceAdapter...")
        llm = ChatModel(
            HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
        )

        print("\n--- First agent ---")
        store = JsonLinesSessionStore(sessions)
        first_agent = build_agent(llm, await SessionLog.open(store, SESSION_ID))
        print(f"You: {FIRST_QUESTION}")
        print(f"Agent: {await first_agent.arun(FIRST_QUESTION)}")
        print("Expected: 180 (12 * 15)")
        show_file(sessions / f"{SESSION_ID}.jsonl")
        position = first_agent.session_log.position
        print(f"Held position: {position}")

        # A second agent over a new store object on the same directory, as a
        # later process would build it.
        print("\n--- Second agent, built over the same directory ---")
        store = JsonLinesSessionStore(sessions)
        second_agent = build_agent(llm, await SessionLog.open(store, SESSION_ID))
        print(f"You: {FOLLOW_UP}")
        print(f"Agent: {await second_agent.arun(FOLLOW_UP)}")
        print("Expected: 280 (the first turn's 180, plus 100)")
        show_view(second_agent)

        print(f"\n--- Rewind to position {position} ---")
        await second_agent.session_log.rewind(position)
        show_file(sessions / f"{SESSION_ID}.jsonl")
        show_view(second_agent)

        print("\n--- Reset ---")
        await second_agent.session_log.reset()
        show_file(sessions / f"{SESSION_ID}.jsonl")
        show_view(second_agent)


if __name__ == "__main__":
    asyncio.run(main())
