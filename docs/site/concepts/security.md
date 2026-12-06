<!-- guide: ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", section "Practical Security Considerations" (subsections "Philosophy:", "Technical Implementation:"); ch04 "The Expert's Guide - Building a Self-Diagnosing Agent", sections "What You Would Still Need to Build", "Security and Realism"; ch09 "The Agent's Mind - Architecting Advanced Memory Systems", section "Dynamic Memory: Remember and Recall"; ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "What the Executor Does Around Every Call", "Declaring What a Tool Touches" -->

# Security

An agent that runs code or reads outside data has a larger attack surface than a chatbot.
fairlib puts security in one component, the `SecurityManager`.
When you pass one to the executor, it takes part in every tool call.
This page covers what the manager does, where it runs a tool, and the policies you add to it.

## The idea

A tool declares what it touches: its side effect, its network targets and where it must run.
The [Tools](tools.md#declaring-what-a-tool-touches) page covers those declarations.
The tool does not enforce them itself.

The `SecurityManager`, in `core/security_manager.py`, enforces them.
It acts only when you pass one to the `ToolExecutor`:

```python
from fairlib import LocalWorkspace, SecurityManager, ToolExecutor

executor = ToolExecutor(registry, SecurityManager(LocalWorkspace()))
```

The manager takes a workspace, which runs its child processes.
`LocalWorkspace` runs them on this host.

## Why it matters

Security cannot be an afterthought.
It must be part of the agent's design from the start.

The single most important measure is this: code a model wrote runs only inside a real sandbox.
fairlib's code tools run only through an executor whose security manager can give them one.

## A small example

With no security manager, nothing is screened.
A tool that must run in a child is refused.
`RunPythonTool` is one such tool.
This agent holds it, with no manager:

```python
from fairlib import ReActPlanner, RunPythonTool, SimpleAgent, ToolRegistry

registry = ToolRegistry()
registry.register_tool(RunPythonTool("./scratch_project", wall_seconds=10))
agent = SimpleAgent(llm, ReActPlanner(llm, registry))
```

When the model calls the tool, the call fails as a `ToolInvocationError` of kind `REFUSED`.
Its cause is a `SandboxUnavailableError`.
The model reads this observation (wrapped here), and the run goes on:

```text
The call to tool 'run_python' was refused: Tool 'run_python' must run in a separate
process at the isolated level, and none can be started for it here. It has no
result, and the same call will be refused again.
```

Build `ToolExecutor(registry, SecurityManager(LocalWorkspace()))` and pass it to the agent as `tool_executor=`.
Then, on a host that reaches the isolated level, the call runs in an isolated child.

## The full picture

### What the manager checks

For each call, after the input is validated and the authorizers allow it, the manager applies:

- the capability bag's grants, when it holds a bag;
- the external-call budget;
- the input screen;
- the egress check of the tool's `network_egress`.

Then the executor runs the tool where its declarations say.

### The input screen

Before a tool runs, the manager judges the call's input with an input screen.
With no screen passed, it uses `default_input_screen`.
That screen matches regular-expression patterns for basic prompt injection, such as "ignore previous instructions".
It is not foolproof against a careful attacker, but it is an essential safeguard.

A screen is an `InputScreen`: an async callable that takes one text and returns a `Verdict`.
Pass your own as `input_screen=`:

```python
from fairlib import LocalWorkspace, SecurityManager, Verdict


async def screen(text: str) -> Verdict:
    if "ignore previous instructions" in text.lower():
        return Verdict.reject("prompt-injection phrase")  # (1)!
    return Verdict.approve()


manager = SecurityManager(LocalWorkspace(), input_screen=screen)
```

1.  The reason goes to the log, never to the model.

A screen you pass also judges each user turn and each tool result.
With none passed, those are not screened.
This hardening is off by default.

### Where a tool runs

A tool's `isolation` or `exec_isolation` declaration names a level.
The security manager the executor holds runs the tool at that level.

| Level | What it gives |
|---|---|
| `IsolationLevel.BOUNDED` | A child process held to the `limits.compute` bounds in `settings.yml`: CPU seconds, address space, wall clock, output bytes, the size of each file it writes, and the number of processes and threads. With every bound 0, the default, the tool runs in the agent's process. |
| `IsolationLevel.ISOLATED` | A confined child. It reads only what it needs to run, writes only its own working directory, and opens no network socket. The parent sends it settings that hold no API key. |

A bounded child is a resource bound and nothing more.
It runs as the same user and can read that user's files.
So it is for fairlib's own compute, never for code a model wrote.

Model-written code runs only at the isolated level.
These are the tools that run model-written code:

- `CodeExecutionTool` runs a pytest test file against the code beside it and returns a `CodeTestReport`.
- `RunPythonTool` runs a script and returns its exit code and output.
- `ShellTool` runs every command as `sh -c`.

All three declare `exec_isolation = IsolationLevel.ISOLATED`.
`CodeExecutionTool` and `RunPythonTool` read the files of their root in the agent's process and send copies to the child.
The child is never granted the root, so the run cannot change the originals.
`CodeExecutionTool` and `RunPythonTool` require a `wall_seconds` greater than 0, so a run that hangs always returns.

### The workspace decides what the levels reach

The `SecurityManager` takes any `AbstractWorkspace`.
The workspace decides which levels this host reaches.
`manager.available_levels()` says which ones.

A run that requires a level the workspace cannot reach raises `SandboxUnavailableError`.
It never falls back to a weaker level or to the agent's own process.
With a security manager whose workspace cannot reach a tool's level, the tool is refused when the run starts.
That `SandboxUnavailableError` ends the run, and no model reads it.

??? note "What LocalWorkspace reaches"
    These facts belong to `LocalWorkspace`, not to the security manager.

    - The isolated level runs on Linux x86_64 with Landlock ABI 4 or later (kernel 6.7 and later) and seccomp.
    - The bounded level runs on Linux.
    - The isolated child reads only the interpreter, its libraries, the fairlib packages and the module it runs.
    - It writes only its own working directory.
    - It opens no network or listening socket, reads no `/proc`, uses no System V IPC, and signals nothing outside its own process group.

Landlock and seccomp confine a process inside one kernel.
The Agentic System Design Blueprint names two stronger boundaries: a container with a restricted filesystem and network, or a user-space kernel or microVM (gVisor, Firecracker) between the code and the host kernel.
fairlib ships neither.
Write one as an `AbstractWorkspace` and pass it to the `SecurityManager`.

### The capability bag

A `CapabilityBag` grants the tools, paths, hosts and models an agent may use.
Build one with `CapabilityBag.from_grants(tools=..., path_prefixes=..., hosts=..., models=...)` and pass it as `SecurityManager(..., capability_bag=bag)`.

With no bag, the default, grants are not enforced.
Any bag denies whatever it does not grant.
An empty bag denies every tool, path, host and model.

A security manager carries its bag into the child.
At the isolated level, a tool reaches the host paths its `path_grants` declares.
Under a bag, it reaches only the part of those paths that the bag's path prefixes also grant.

### Authorizers and taint

An authorizer decides whether one tool call may run.
It implements `Authorizer`: a `name`, and an async `authorize(request)` that returns `Allow`, `Deny` or `Ask`.
A security manager can hold authorizers of its own, passed as `SecurityManager(..., authorizers=[...])`.
The executor asks those first, then those passed to `arun(authorizers=[...])`.
A `Deny` stops the call before the tool runs.

The request carries the call's `taint`: how far the text in the run's context can be trusted.
`Taint` orders `CLEAN` below `UNKNOWN` below `UNTRUSTED`.
A run whose `RecallContextProvider` recalls anything is tainted from its first step.

fairlib ships no taint authorizer, so you write one.
This one refuses every mutating call in a run that read untrusted text:

```python
from fairlib import (
    Allow,
    AuthorizationRequest,
    Authorizer,
    Decision,
    Deny,
    SideEffect,
    Taint,
)


class NoChangesWhenTainted(Authorizer):
    name = "no_changes_when_tainted"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        if (
            request.taint is Taint.UNTRUSTED
            and request.side_effect is SideEffect.MUTATING
        ):
            return Deny("This run read untrusted text, so it may not change state.")
        return Allow()


answer = await agent.arun(question, authorizers=[NoChangesWhenTainted()])
```

After a recall, it refuses `RememberTool`.
The model reads the refusal as the call's observation.

### Refusals the model reads, and refusals that end the run

Most refusals fail one call.
The call's `ToolInvocationError` names the refusal by its `kind`, and the model reads it as the observation:

- a tool that must run in a child, on an executor with no security manager (`REFUSED`);
- a tool the capability bag does not grant (`CAPABILITY_DENIED`);
- an authorizer's `Deny(reason)` (`REFUSED`).

A few refusals end the run instead, and no model reads them:

- An authorizer's `Deny(reason, ends_run=True)` raises `AuthorizationDeniedError`.
- A tool whose level the manager's workspace cannot reach raises `SandboxUnavailableError` when the run starts.
- A model the capability bag does not grant raises `CapabilityDeniedError`.

### What is still yours

- Grant the shell a scratch copy of a project, never a live repository.
  Hooks, Makefiles and other files the confined child writes may later run unconfined on the host.
- The `CodeExecutionTool`'s grade is what the confined run reports, not a tamper-proof one.
  The code under test shares the interpreter with pytest.
- The task bound, `limits.compute.max_tasks`, counts threads as well as processes and needs a user systemd session.
  Without one, a run that sets it is refused.
- The file bound holds each file, not the total a child writes.
- Choose the capability grants and the `wall_seconds` of `CodeExecutionTool` and `RunPythonTool`.

The [security configuration](https://github.com/USAFA-AI-Center/fair_llm/blob/main/docs/SECURITY.md) shows a copyable secure setup and lists the typed refusals.
The [threat model](https://github.com/USAFA-AI-Center/fair_llm/blob/main/docs/THREAT_MODEL.md) states what fairlib defends and what it leaves to you.
