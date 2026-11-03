<!-- <NOT_REVIEWED> -->
# Agent security configuration

## The 1.0 default

Capability enforcement is **opt-in by design**.
`SecurityManager(LocalWorkspace())` and `SecurityManager(LocalWorkspace(), capability_bag=None)` do
not enforce grants. Supplying a bag enables default-deny for tools, paths,
hosts, and models; an empty `CapabilityBag()` denies all four.
Changing this default requires a major-version release. fairlib defaults
every cap and hygiene control to off; hardening is opt-in. See the
[design record](design/0001-capability-enforcement-default.md).

## Copyable secure configuration

Use this builder with your chat model adapter and tool registry. The exact
opt-in is `SecurityManager(LocalWorkspace(), capability_bag=CapabilityBag())`, attached to
the agent through `ToolExecutor`. This builder defaults to that empty bag.
`CapabilityBag` is immutable, so sharing this empty default is safe.

```python
from fairlib import (
    CapabilityBag,
    ChatModel,
    LocalWorkspace,
    ReActPlanner,
    SecurityManager,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)


def build_secure_agent(
    llm: ChatModel,
    registry: ToolRegistry,
    *,
    grants: CapabilityBag = CapabilityBag(),
) -> SimpleAgent:
    """Enable capability enforcement with no grants unless explicitly supplied."""
    security = SecurityManager(LocalWorkspace(), capability_bag=grants)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, stream=False),
        tool_executor=ToolExecutor(registry, security_manager=security),
        memory=WorkingMemory(),
        max_steps=3,
    )
```

Calling `build_secure_agent(llm, registry)` denies even the first model call.
To enable a specific workflow, explicitly supply only its grants. For example,
after creating a `workspace/public` directory and configuring `llm` with the
approved model identity:

```python
from pathlib import Path

from fairlib import ReadFileTool, ToolRegistry

root = Path("workspace").resolve()
registry = ToolRegistry()
registry.register_tool(ReadFileTool(root=root))
agent = build_secure_agent(
    llm,
    registry,
    grants=CapabilityBag.from_grants(
        tools=["read_file"],
        path_prefixes=[str(root / "public")],
        hosts=[],
        models=["approved-model"],
    ),
)
```

Replace `approved-model` with the exact model identity you intend to authorize.
This example grants one tool and a path prefix while leaving all checked hosts
denied. Registering a tool only advertises it; registration does not grant it.
Each grant axis is independent: granting `read_file` does not grant any path,
and granting a network tool does not grant its hosts. Tool grants can also name
a tool's `required_capability` tag; a tag may authorize multiple tools.
Path grants use normalized, symlink-resolved prefixes; pass absolute paths (or
resolve them yourself), because a relative grant is resolved against the process
cwd at construction. Host grants can include a port (`reports.example:443`); a
bare hostname grants every port.

## Enforcement and typed refusals

The agent binds its executor's security manager while planning and executing.
The executor checks tool grants and declared network targets; rooted file tools
check resolved paths; model adapters check model grants before provider calls.

A `SecurityManager` subclass that keeps its bag elsewhere overrides
`get_capability_bag`, `set_capability_bag` and `with_capability_bag`; the
inherited `check_tool_capability`, `check_path_capability`,
`check_host_capability` and `check_model_capability` enforce the bag
`get_capability_bag` returns, and the inherited `check_egress` asks
`check_host_capability`, so an override that adds an allowlist keeps that
call. The base class refuses a bag it cannot store with `ConfigurationError`.
`fairlib.conformance.check_conformance` with a `SecurityManagerCase` checks a
manager against this contract.

The security manager raises the typed `CapabilityDeniedError` with `grant_kind`
(`"tool"`, `"path"`, `"host"`, or `"model"`) and `resource`.
Model refusals propagate from `agent.arun`. For tool grants, declared hosts,
and rooted file paths, dispatch wraps the denial in
`ToolInvocationError` with `kind=CAPABILITY_DENIED`, `retryable=False`, and
the original `CapabilityDeniedError` as `__cause__`. The agent's batch loop
records that failure as an observation and can continue planning; inspect
`ToolCallPostEvent.error` for the typed error rather than expecting every
tool denial to escape `arun`. A runtime network tool can instead wrap a host
denial in `NetworkEgressDeniedError`, preserving the capability error as its
cause. `CapabilityDeniedEvent` reports all four axes: a model denial is
published by the model itself, once, on every bus bound to it (an agent binds
its bus for the run), so a direct call outside an agent is reported to the
buses its caller bound; a tool, path or host denial is published by the
executor, and a registry that refuses a lookup with `CapabilityDeniedError` is
reported the same way.

The separate `allowed_egress` allowlist is also opt-in. When both a bag and an
allowlist are supplied, both must permit the checked host. Bag denials occur
first; allowlist denials raise `EgressPolicyDeniedError`.
`SecurityManager.from_settings(settings, LocalWorkspace())` configures the allowlist, the
external-call ceiling and, when `security.grants` is set, the capability bag:

```yaml
security:
  grants:
    tools: [read_file, grep]
    path_prefixes: ["~/workspace"]   # absolute after ~ expansion; relative refused
    hosts: ["<provider-host>:443"]   # the provider endpoint the agent calls
    models: ["Qwen/Qwen2.5-7B-Instruct"]   # model ids, not models: aliases
```

`grants: null`, the default, attaches no bag, so no grants are enforced; an
empty block (`grants: {}`) attaches an empty bag that denies everything. The
agent factory builds its manager through `from_settings`, so its agents run
under the same bag. Code may also attach a bag explicitly with the construction
above; `with_capability_bag` replaces the bag a manager holds.

A team built by the factory under `security.grants` runs its workers under that
bag: the manager's executor checks each worker's tool name against
`security.grants.tools` on every delegation, so the worker names are listed
there beside the workers' own tools, and `models` lists each model id the
manager and the workers run. Each worker runs under the attenuation of the bag
(its own registered tools and its model), and a nested worker document runs
under the same settings bag, never wider. In code, `build_worker_manager` refuses
a security manager that carries a bag unless `capability_bag=` names the bag the
workers run under, and that bag must lie inside the manager's own.

A manager that holds a capability bag runs bounded and isolated tools with
the bag's grants intact. The bag travels to the child, and a manager built
from that bag alone (it reads no settings and holds no key, bounds, allowlist,
or bus) is bound around the tool's `acall`, so a rooted file tool checks every
path against the grants it meets in-process. At `IsolationLevel.ISOLATED`
the tool's declared `path_grants` are kernel rules in the child: with no bag
the declaration alone, under a bag the intersection of the declaration and the
bag's path prefixes (a declared path wider than a prefix is cut to that
prefix, one no prefix meets is dropped). A rooted file tool declares its root,
read for a read-only tool and written by a mutating one, so a bag's wider read
prefixes never widen what `ShellTool` writes. A tool that declares no path
grants gets each bag prefix as a rule, read-only for a tool that does not
declare `SideEffect.MUTATING` and read-write for one that does. A granted path
must exist before an isolated dispatch; a missing one is
refused with `ConfigurationError` before any child starts, and nothing is
created for it. So is a granted path the child is never given: the filesystem
root, the interpreter's prefix, the fairlib package or its configuration, for
reading or for writing, and a declared path that has come to pass a link since
the declaration was built. Those rules are the only host paths an isolated tool
reaches beyond the code it runs and its own working directory. A denial in the
child is a `CapabilityDeniedError` and a
`CapabilityDeniedEvent` only when the manager's own bag denies that resource,
so a child cannot forge an audited denial. Tool grants, the budget, input
screening, and egress are decided in the parent before dispatch. A tool that
reaches the network runs in-process: declaring `IsolationLevel.ISOLATED` on
it is refused with `ConfigurationError`, and so is declaring
`IsolationLevel.BOUNDED` on it or, unless it declares `exec_isolation`, naming
it under `limits.compute.tools` while a compute bound is configured. A bounded
child does not start another:
a bounded run requested inside one is refused with `SandboxUnavailableError`,
and a tool declaring `exec_isolation`, such as `CodeExecutionTool`, stays in
the agent's process when named under `limits.compute.tools`: the entry bounds
each run it starts through `context.workspace`.
The whole package directory of an ISOLATED tool's module is readable by the
child. Keep secrets (keys, `.env` files, credentials) out of that package; a
plain top-level module exposes only its own file.

The grant checks authorize resources at cooperating framework call sites.
In-process they do not isolate arbitrary Python or intercept every network
connection. fairlib runs model-written code only in a child at
`IsolationLevel.ISOLATED`: `asandbox_code_execution` runs it there,
and `CodeExecutionTool` runs a pytest test file against the code beside it
and `RunPythonTool` a script, each through a driver of fairlib's own that
the tool runs with `context.workspace.run_entry_point` at
`IsolationLevel.ISOLATED`, on the workspace of the manager the executor holds;
each works on copies of the files of its root (the child is never granted
the root). Each driver reads `current_isolation()` and refuses below that level,
as `asandbox_code_execution`'s entry point does, so both tools need fairlib's
isolated worker, which alone binds that level. `ShellTool` declares
`exec_isolation` as `IsolationLevel.ISOLATED` and runs every command as
`sh -c` by `context.workspace.exec`, with its root as the working directory;
each stream keeps its first 1 MiB, clamped by `limits.compute.output_bytes`,
and a wall returns the partial output marked timed out. See the [threat model](THREAT_MODEL.md) for
boundaries and deployment responsibilities.

A bounded run reaches its child through one seam. `SecurityManager(workspace)`
takes an `AbstractWorkspace`, the contract of where a run executes, as its first
required argument, and builds none. `ManagedWorkspace` is the driver above it:
`arun_bounded`, `arun_tool_bounded` and `asandbox_code_execution` go through its
`run_entry_point`, which holds the bounds, the frames, the walk and the event, so a
backend writes only `isolation` and `exec`, and `available_levels` is what the
backend declares. A tool's call holds a driver the manager builds over its workspace,
bus, bag and bounds, `context.workspace`, so a tool declaring `exec_isolation` awaits
`context.workspace.exec(argv)` and passes none of them; a manager from
`with_capability_bag` keeps the workspace, so a worker's tools reach it. Under a bag
a tool's `exec` is granted only its `path_grants` cut to the bag's prefixes, so a tool
declaring none is granted nothing. `executables` and `path_grants` bound a command at
`ISOLATED`, and below that level they bound nothing. A `limits.compute.tools` entry
under the name of a tool declaring `exec_isolation` bounds each command it runs and
never moves its `acall` to a child. The driver refuses a level the backend does not
declare, and a call inside a bounded child, before the backend is called, and the
executor refuses a tool whose declarations can never work when the tool first becomes
visible in a run, a tool a source adds at a later step included: one declaring both
`isolation` and `exec_isolation` on any backend and with no manager, and, where
`Isolation.fairlib_inside` is False, one declaring `reads_host`, `isolation` or
`path_grants`. The refusal is `ConfigurationError`, raised to the caller, and no
model reads it, a manager's model around a worker included. `LocalWorkspace`'s launcher proves its own confinement from the
kernel after it confines itself and before anything runs, at `ISOLATED`, and a
check that fails refuses the run; another backend holds its level by the
conformance suite's escape rows, since a backend that lies cannot be caught at run
time.

A tool's `executables` names the host programs its isolated child may
execute beyond the interpreter. It is a read and execute grant of each
program's file, not an allowlist: the confinement is the boundary, and a
program the child runs, or writes and runs, is confined like the child.
Each is a bare program name, never a path, and resolves on a fixed search
path (the interpreter's directory, then `/usr/local/bin`, `/usr/bin`,
`/bin`), never the agent's `PATH`, and a name that does not resolve refuses
the run before any child starts. `python3` and `python` start the running
interpreter as it was started: from the interpreter's directory when its
entry of that name resolves to the running interpreter (a virtual
environment's `bin`), otherwise through a script in the child's work
directory run by `sh`. A script needs the temporary directory on a mount
that allows execution; on a `noexec` one the dispatch is refused before the
child starts, naming the fix. The `systemd-run` that starts a child with a
task bound is looked up in `/usr/bin` and `/bin` only, never the agent's
`PATH`. An isolated dispatch whose write grants hold, or lie inside, what a
child starts from or a declared program's lookup reads (the interpreter and
its environment and the home it names, its library directories as the
interpreter reports them and at their real paths, each link at the top of a
library directory (a linked `.pth` file, `sitecustomize` or package) and what
it reaches, fairlib's package, the sandbox launcher, the worker,
the task scope launcher, each declared program and every link on the way)
is refused before the child starts; grant a scratch copy. A grant binds to
the object at its real path when the child starts: the parent walks each
granted path once and sends the path that walk reached, a link on its way
that one of the bag's paths or a write grant of the dispatch holds is
refused, for a reading dispatch too, before the child starts, and the child adds each rule without following a
link, so a link put on a granted path later
refuses the child rather than moving the grant. A write grant that is, or
holds, the temp directory the child's work directory is made in is refused
before the child starts; grant a directory inside it.
`current_isolation()` returns the level the running code is confined under
(the achieved level inside a child, `None` in-process). The driver reads
`exec_isolation` from the tool's class, never an instance, so `ShellTool`'s
commands run at `IsolationLevel.ISOLATED` or not at all. The
executor refuses a tool instance whose `isolation` does not satisfy its
class declaration with `SandboxUnavailableError`, so a caller cannot lower
a tool's level on an instance.

The executor screens a tool input by passing its JSON text to the security
manager's `validate_input`, so a pattern anchored to the start of a field or
spanning a newline, tab, quote or backslash does not match the way it would
against the raw field; a policy that parses a field reads it from the JSON.
For `ShellTool` the confinement, not the screen, is the boundary.

`ShellTool` is `SideEffect.MUTATING`, and its command writes its root, cut
to the bag's path prefixes; a root the bag leaves ungranted is refused before
anything runs, as a `ToolInvocationError` naming the `CapabilityBag` grant.
Build its manager with a bag that holds its root (and `shell.exec` and the
model), and grant a scratch copy of a project rather than a live repository: files the shell writes there
(git hooks, Makefiles, `.pth` files, symlinks) may later be read or run
unconfined on the host.

## Authorizers: a policy on each tool call

An `Authorizer` (`fairlib.core.interfaces.authorizer`) answers whether one tool
call may run, and with what arguments. It declares `name`, which each
`AuthorizationEvent` names it by, and implements `async authorize(request)`,
returning `Allow(arguments=None)`, `Deny(reason, ends_run=False)` or
`Ask(prompt)`. The request carries the tool's name, the validated input as
JSON data in wire form, the call and run ids, the step, the taint of the run's
context, the tool's `side_effect`, `required_capability`, `reaches_network` and
`network_egress`, and `confinement`, the isolation level the dispatch will reach
(None for a call in the agent's process).

```python
class ReadOnlyWhenTainted(Authorizer):
    name = "read-only-when-tainted"

    async def authorize(self, request):
        if (
            request.taint is not Taint.CLEAN
            and request.side_effect is SideEffect.MUTATING
            and request.confinement is not IsolationLevel.ISOLATED
        ):
            return Deny("Not with text in context that nothing vouches for.")
        return Allow()


SecurityManager(LocalWorkspace(), authorizers=[ReadOnlyWhenTainted()])  # every run
await agent.arun(goal, authorizers=[TurnPolicy(evidence)])  # this run and its workers
```

- **Where they sit.** `SecurityManager(authorizers=)` holds the ones every
  dispatch under the manager meets; a manager derived with
  `with_capability_bag` keeps them. `agent.arun(..., authorizers=)` (and
  `ToolExecutor.run(authorizers=)` for a custom loop) adds ones for that run
  and the runs its tools open, a worker's included.
- **Order.** A dispatch runs the wiring check, the tool's start, input
  validation, then the chain, then the manager's own checks (the capability
  bag, the external call budget, the tool-input screen and egress), then the
  tool. The chain is the manager's authorizers, then those a delegating run
  passed down, then the run's own. The pass stops at the first `Deny`, so any
  deny is final, and goes on past an `Ask`. The manager's checks are not
  authorizers: they run at every dispatch and judge the arguments that will
  run. `Allow(arguments)` that differ from the input in wire form are a
  rewrite, validated against the tool's schema again, passed to the next
  authorizer and named to the model in the call's observation; a rewrite
  that does not validate is a deny.
- **One at a time per run, held per call id.** The chain decides one call at a
  time per run, in the order the calls were dispatched, so a counting policy
  cannot race inside a parallel group. A delegated run is a run of its own,
  so a policy shared across parallel delegations that awaits between a read
  and a write holds a lock of its own. A decision is held per call id for the
  run: a retry of the same call neither asks again nor counts again, and a
  call of another tool or with other input under that id is decided again. A
  call whose `call_id` is None is decided at every dispatch; a custom loop
  that wants a decision held mints ids on its `Action`s.
- **What a decision does.** `Deny(reason)` refuses the call: the model reads
  the reason, and the call is never retried. `Deny(reason, ends_run=True)`
  ends the run with `AuthorizationDeniedError`, which the model never reads
  and which crosses `WorkerAgentTool` to end a manager's run. An authorizer
  that raises or returns anything but a decision ends the run the same way
  (its `FairlibError`, or a `ConfigurationError`). An `Ask` nobody denied ends
  the run with a `ConfigurationError`, since the executor has no input
  channel to ask a person through.
- **One event per dispatch.** Each dispatch that reaches the chain emits one
  `AuthorizationEvent`, in a run with no authorizer too: an allow, a deny
  naming the authorizer or the manager's check that refused (beside that
  check's own event), or an ask. It is one per dispatch, not per call id: a
  retry of a held call emits its own, carrying the held verdict, since the
  manager's checks judge every dispatch again; a call refused before the
  chain (an unknown tool, an input that does not validate or is not JSON
  data, a route no child can run) has none. An allow means the call was
  dispatched; the tool may still refuse inside it (a rooted tool's path
  grant), which settles as a refusal with no second event.
- **A host learned while running.** A tool that learns a host while it runs
  calls `context.security.check_egress(host, port)`, which holds the host to
  the bag and the allowlist and raises typed, with its event.
  `context.security` is None with no manager bound and in a bounded child, so
  a tool that may run there checks for it and declares its hosts.

## What the model reads for a refused call

A refused call and a failed call read differently, so a model does not resend
a call that will be refused again, and does not take a refusal for a crash.
A call a check refused reads:

```text
The call to tool 'open_ticket' was refused: Its input holds text the security screen does not allow. It has no result, and the same call will be refused again.
```

That is the observation for an authorizer's `Deny`, a rewrite that does not
validate, the capability bag, the external call budget, the tool-input screen,
the egress check (at dispatch and from `check_egress` in a tool), an unknown
tool, an input that does not validate or is not JSON data, and a dispatch
whose isolation cannot be given here. A call that ran and failed (a raise
inside the tool, a timeout, a bad reply from a child) reads "Error in tool
'x': ... The call did not work, and there is no result from it." The error's
kind decides which (`ToolInvocationError.refused`), never its text. The reason
the model reads is one it can act on; what a developer must bind, declare or
fix stays in the exception's cause and the log.

An MCP server built on fairlib returns a failed call's own text, unframed,
and marks a refused call with `"fairlib/refused": true` in the tool error's
`_meta`; a refusal by the server's security configuration reads "The
server's security configuration refused this call.", its detail kept in the
server's log. A fairlib client reads a refusal from that mark alone, so the
client's model reads one framing layer, and an error from any other server
reads as a failure.

## Run the example and verification

From an installed source checkout with `fair-llm[local]`, the
secure-configuration demo (`demos/security/demo_secure_configuration.py`) loads a
local HuggingFace model (`FAIR_LLM_DEMO_MODEL`, default `qwen25-7b`) and shows
an empty-bag model refusal, a granted path read, an ungranted path
`CAPABILITY_DENIED`, and the grants written as `security.grants` and built by
`SecurityManager.from_settings`, where `security.grants.hosts` refuses a
tool whose declared `network_egress` host it does not name before the tool
runs. It then declares `ReadFileTool` `IsolationLevel.ISOLATED`: on an executor
with no security manager the read is refused with `SandboxUnavailableError`
rather than run in-process, and under a manager the child reaches only the
granted paths:

```bash
python -m demos.security.demo_secure_configuration
python -m pytest tests/modules/security/test_secure_configuration.py -q
```

The tests pin the builder and the narrow-grant snippet on this page to the
test-tree helper and exercise `agent.arun` through a real planner, executor,
file tool, and model adapter with a mocked provider transport, proving
ungranted tools, paths, hosts, and models are refused before their effects.
