<!-- guide: ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "Built-In Tools as Learning Examples", "Security Notes You Should Take Seriously"; ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", section "Practical Security Considerations"; ch04 "The Expert's Guide - Building a Self-Diagnosing Agent", section "What fairlib Already Gives You for This Design" -->

# How to give an agent file access

Give an agent file access when it must search, read or fix the files of a project.
Every shipped file tool works only under the root folder it is built with.
The tools that run code also need a security manager that can start a confined child.

## 1. Choose the root

For a tool that writes or runs code, make the root a scratch copy of the project, never a live repository.

## 2. Give it the read tools

Four tools read, and each declares `READ_ONLY`:

```python
from fairlib import GlobTool, GrepTool, ListDirTool, ReadFileTool, ToolRegistry

root = "./scratch/project"
registry = ToolRegistry()
for tool in [ListDirTool(root), GlobTool(root), GrepTool(root), ReadFileTool(root)]:
    registry.register_tool(tool)
```

The model calls them as `list_dir`, `glob`, `grep` and `read_file`, with paths relative to the root.
A path that resolves outside the root is refused.

## 3. Let it change files

Three tools write, and each declares `MUTATING`:

| Tool | What it does |
|---|---|
| `WriteFileTool` (`write_file`) | Creates a new file. It fails if the file exists. |
| `EditFileTool` (`edit_file`) | Replaces one exact piece of text in a file. |
| `ReplaceFileTool` (`replace_file`) | Gives an existing file a new text. |

```python
from fairlib import EditFileTool

registry.register_tool(EditFileTool(root))
```

## 4. Let it run code, in a confined child

Three tools run code a model wrote, each in an isolated child:

| Tool | What it runs |
|---|---|
| `RunPythonTool(root, wall_seconds=...)` | A script of the root, on copies of the root's files |
| `CodeExecutionTool(root, wall_seconds=...)` | A pytest test file of the root, against the code beside it |
| `ShellTool(root, executables=...)` | A shell command, from the root, with only the host programs in `executables` |

Each runs only under a `SecurityManager` whose workspace reaches the isolated level, as [Security](../concepts/security.md#where-a-tool-runs) explains:

```python
from fairlib import (
    LocalWorkspace,
    ReActPlanner,
    RunPythonTool,
    SecurityManager,
    SimpleAgent,
    ToolExecutor,
)

registry.register_tool(RunPythonTool(root, wall_seconds=30))  # (1)!

manager = SecurityManager(LocalWorkspace())
print(manager.available_levels())  # (2)!
agent = SimpleAgent(
    llm, ReActPlanner(llm, registry), tool_executor=ToolExecutor(registry, manager)
)
print(await agent.arun("check.py fails. Find the bug in calc.py and fix it."))
```

1.  `wall_seconds` is required and greater than 0, so a run that hangs always returns.
2.  `LocalWorkspace` reaches the isolated level on Linux x86_64 with Landlock ABI 4 or later and seccomp.

[Security](../concepts/security.md#refusals-the-model-reads-and-refusals-that-end-the-run) lists which refusals the model reads and which end the run.

## 5. Narrow what the agent may use

A `CapabilityBag` grants the tools, paths, hosts and models one agent may use, and denies the rest.
This bag fits a search-only agent:

```python
from fairlib import CapabilityBag

bag = CapabilityBag.from_grants(
    tools=["list_dir", "glob", "grep", "read_file"],
    path_prefixes=[root],
    models=[llm.describe_config().model_name],  # (1)!
)
manager = SecurityManager(LocalWorkspace(), capability_bag=bag)
```

1.  The model's name, as its adapter reports it.
    A bag that grants no model denies every model call, and the run ends with `CapabilityDeniedError`.

## The result

The agent runs the check, searches, edits and runs the check again:

```text
run_python {'file': 'check.py'} -> Python run (exit 1): ... FAIL
grep {'pattern': 'def add'} -> calc.py:1: def add(a, b):
edit_file {'path': 'calc.py', 'old_string': 'return a - b', 'new_string': 'return a + b'} -> Edited calc.py (32 bytes). ...
run_python {'file': 'check.py'} -> Python run (exit 0): ... PASS
```

The lines come from a `ToolCallPostEvent` callback, shortened here.
The exit code of `check.py` decides whether the fix works, not the model's claim.
Under the bag of step 5, a call to a tool the bag leaves out, such as `edit_file`, is refused, and the model reads that it is not granted.

## See also

- Concept: [Security](../concepts/security.md#where-a-tool-runs), with where a tool runs, the workspace and the capability bag, and [Tools](../concepts/tools.md#declaring-what-a-tool-touches).
- Demos in `demos/file_tools/`:
    - [`demo_agentic_search.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/file_tools/demo_agentic_search.py): questions about a file tree, answered by searching it;
    - [`demo_sandboxed_edit_run.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/file_tools/demo_sandboxed_edit_run.py): a bug found, fixed and checked in a confined shell;
    - [`demo_write_run_fix.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/file_tools/demo_write_run_fix.py): buggy code repaired until the application's check passes, with `RunPythonTool` and no shell.
- Guide: chapter "Advanced Capabilities - From Single Agents to Collaborative Systems", section "Practical Security Considerations"; chapter "The Agent's Toolkit: Building and Integrating Tools", section "Built-In Tools as Learning Examples".
