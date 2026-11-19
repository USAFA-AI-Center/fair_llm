<!-- guide: ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "Built-In Tools as Learning Examples", "Declaring What a Tool Touches", "Security Notes You Should Take Seriously"; ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", section "Practical Security Considerations" (subsection "Technical Implementation:"); ch13 "Installing fairlib and Running the Demos", section "What Each Demo Family Needs"; code from demos/file_tools/demo_agentic_search.py, demos/file_tools/demo_sandboxed_edit_run.py -->

# File tools

fairlib ships tools that read, search, change and run the files of a project.
Each one works only under the root folder it is built with.
This tutorial reads two demos.
In the first, an agent answers questions about a small project by searching it.
In the second, an agent finds a bug, fixes it and checks the fix in a confined shell.
In the [learning path](index.md) this page follows security: the shell runs under a security manager, as the previous page shows.
The [Tools](../concepts/tools.md) page explains what a tool declares, and [Give an agent file access](../how-to/give-file-access.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_agentic_search.py` | `local` | two GPUs, about 60 GB in total | `qwen3-coder-30b` |
| `demo_sandboxed_edit_run.py` | `local` | two GPUs, about 60 GB in total; Linux x86_64 with Landlock ABI 4 or later and seccomp | `qwen3-coder-30b` |
| `demo_write_run_fix.py` | `local` | two GPUs, about 60 GB in total; Linux x86_64 with Landlock ABI 4 or later and seccomp | `qwen3-coder-30b` |

Install the extra as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## Search a project

This demo writes a small project into a temporary folder.
It gives one agent four read-only tools, all rooted at that folder: `ListDirTool`, `GlobTool`, `GrepTool` and `ReadFileTool`.
Then it asks six questions, one per file.

<!-- fmt: off -->

```python title="demos/file_tools/demo_agentic_search.py"
--8<-- "demos/file_tools/demo_agentic_search.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/file_tools/demo_agentic_search.py
```

### What to look for

- **One root for every tool.** Each tool is built with the folder `build_fixture` filled. The agent can move freely inside it and cannot reach anything above it. `ReadFileTool(root, max_bytes=READ_MAX_BYTES)` also caps one read at 4096 bytes.
- **Typed results.** `on_tool_call` reads `event.output`, the typed result a `ToolCallPostEvent` carries. It branches on the result's type and prints its fields: a `DirListing` with its entries, `GlobMatches` with the paths, a `GrepResult` with each matching line, and a `FileContent` with its lines. A failed call has no output, so `on_tool_call` prints the observation the model read.
- **A fresh agent for each question.** The loop builds a new `SimpleAgent`, with its own session log, for every question. Nothing found for an earlier question is in context, so the agent must search for each answer. The planner and the executor are shared.
- **One bus.** An executor serves one event bus, and every agent shares the executor. So the demo makes one `AgentEventBus`, subscribes `on_tool_call` once, and passes the bus to each agent as `events=`.
- **The answers.** Each answer names the files the agent drew on. A question the agent cannot finish in 12 steps raises `MaxStepsExceeded`, and the demo prints it and moves on.

## Fix a bug and run the check

This demo's project has a check script that fails.
The agent gets the read tools, `EditFileTool` and a `ShellTool`.
The shell runs each command in an isolated child, and only the host programs the application allows.

<!-- fmt: off -->

??? example "demos/file_tools/demo_sandboxed_edit_run.py"

    ```python title="demos/file_tools/demo_sandboxed_edit_run.py"
    --8<-- "demos/file_tools/demo_sandboxed_edit_run.py"
    ```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/file_tools/demo_sandboxed_edit_run.py
```

### What to look for

- **The programs the shell may run.** `ShellTool(root, executables=SHELL_PROGRAMS)` names `python3`, `ls` and `cat`. `sh` and `python3` are always added, and the demo prints the whole set.
- **One capability bag.** `CapabilityBag.from_grants` grants the tools by the capability they require (`shell.exec`, `filesystem.read` and `filesystem.write`), the project root and the agent's model. `security.with_capability_bag(bag)` gives the executor a manager that holds the bag. Each tool declares its root as its path grant, and the bag's prefixes cut that grant down.
- **A timeout from settings.** `settings_overlay` sets `limits.shell.default_timeout_seconds` to 60 for the run. A shell call that passes no timeout of its own runs under it.
- **Each call.** `on_tool_call` prints a shell run as its command, exit code, `timed_out`, stdout and stderr, from the `ShellResult`. It prints an edit as its path, the bytes written and the new text, from the `EditResult`. `on_bounded_run` prints a `BoundedRunEvent` for each shell call, with the level required and the level the child reached.
- **The ground truth.** `keep_shell_result` keeps every `ShellResult`, so the demo prints the last check's result whole. Then it prints `app/calculator.py` as it is on disk, so you see the change the agent really made.
- **A read with no bag.** Last, an isolated `ReadFileTool` runs under a manager with no bag. Its declaration alone applies: the demo prints its `path_grants`, the root, read only. The read inside the root runs in a child. The read of a file outside the root is refused, and the demo prints the typed error.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_write_run_fix.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/file_tools/demo_write_run_fix.py) | `EditFileTool`, `ReplaceFileTool` and `ReadFileTool` change, rewrite and read the files of one folder. `RunPythonTool` runs a script of the folder in an isolated child and gives no shell; a `BoundedRunEvent` reports the level the child reached. `SecurityManager.from_settings` builds the manager that confines each run. `ToolCallPostEvent.output` carries a `PythonRunResult` or a `ReplaceResult`. |

## Try this next

1. In the search demo, add a file to `FIXTURE_FILES` and a question that only it answers.
2. In the fix demo, plant another bug in `FIXTURE_FILES`, such as `return a - b`. The check still fails, and the agent must find the new cause.
3. Read `demo_write_run_fix.py` beside the fix demo. It gives the agent a tool that runs only Python, with no shell.
