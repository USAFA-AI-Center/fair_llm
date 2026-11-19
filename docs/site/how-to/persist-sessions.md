<!-- guide: ch09 "The Agent's Mind - Architecting Advanced Memory Systems", sections "Short-Term Memory: The Conversational Context", "Scoped and Persistent Memory: Giving Each User Their Own Brain"; ch12 "The Horizon - Present Power and Future Potential", section "What fairlib Leaves to Your Deployment" -->

# How to persist sessions

By default an agent's session log lives in the process and is lost when the process ends.
Persist it when a conversation must outlive the process, such as a web service that restarts, or a run that a crash may interrupt.

## 1. Pick a session store

Build a store over a path on the local disk:

=== "Files"

    ```python
    from fairlib import FileSessionStore

    sessions = FileSessionStore("./data/sessions")
    ```

=== "SQLite"

    ```python
    from fairlib import SqliteSessionStore

    sessions = SqliteSessionStore("./data/sessions.db")
    ```

## 2. Open the user's log

Give each user, or each conversation, a session id.
Open the log for that id over the store:

```python
from fairlib import SessionLog

log = await SessionLog.open(sessions, "user_12345")
```

A log over a store writes the store first on every append.
So a crash loses nothing the log appended.

## 3. Build the agent on that log

Pass the log as `session_log=`:

```python
from fairlib import SimpleAgent

agent = SimpleAgent(llm, planner, tool_executor=executor, session_log=log)
print(await agent.arun("My budget is 900 USD."))
```

## 4. Reopen it later

A later process builds a store over the same path and opens the same id.
An agent over that log carries on where the conversation ended:

```python
sessions = FileSessionStore("./data/sessions")
log = await SessionLog.open(sessions, "user_12345")
agent = SimpleAgent(llm, planner, tool_executor=executor, session_log=log)

for message in agent.transcript.messages:  # (1)!
    print(message.role, message.text)
print(await agent.arun("What is my budget?"))
```

1.  The earlier turns, read back from the store.

## 5. Recover a run a crash interrupted

A run that dies mid-turn leaves its session marked running.
At start-up, a `SessionRegistry` over the store marks each such session interrupted and returns its id:

```python
from fairlib import SessionRegistry

registry = SessionRegistry(sessions)
for session_id in await registry.recover_interrupted():
    print(session_id, (await registry.status(session_id)).value)
```

Open the log of each recovered id and build a new agent over it, as in step 4.

## The result

The second agent reads the first agent's turns before it answers.
The assistant turn is shortened here:

```text
user My budget is 900 USD.
assistant {"thought": "...", "action": {"tool_name": "final_answer", ...}}
Your budget is 900 USD.
```

After a crash, the registry prints the session id with the status `interrupted`.

??? note "Many machines need a shared store"
    `FileSessionStore` and `SqliteSessionStore` keep their data on one host.
    A service that runs on many machines needs a store they all share.
    Write it as one more `AbstractSessionStore`, over a database server such as Redis or Postgres.
    Prove it with `check_conformance(SessionStoreCase(make=...))`, as [How to run conformance](run-conformance.md) shows.
    The demo [`demo_custom_session_store.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/memory/demo_custom_session_store.py) writes one.

## See also

- Concept: [Memory](../concepts/memory.md#persistent-sessions), the persistent sessions section.
- Demos in `demos/persistence/`:
    - [`demo_session_crash_recovery.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/persistence/demo_session_crash_recovery.py): a run cancelled mid-turn, recovered by a later process;
    - [`demo_save_load_single_agent.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/persistence/demo_save_load_single_agent.py) and [`demo_save_load_multi_agent.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/persistence/demo_save_load_multi_agent.py): save an agent's or a team's configuration to a YAML file and load it back;
    - [`demo_orchestration_layer.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/persistence/demo_orchestration_layer.py): queue jobs that workers run, each on its own session;
    - [`demo_work_queue.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/persistence/demo_work_queue.py): a job store of your own, written on `AbstractJobStore`.
- Guide: chapter "The Agent's Mind - Architecting Advanced Memory Systems", section "Scoped and Persistent Memory: Giving Each User Their Own Brain".
