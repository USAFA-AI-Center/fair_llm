<!-- <NOT_REVIEWED> -->
# Agent threat model

This page describes the capability-enforcement boundary for the 1.0 contract.
It covers resource grants for tools, paths, hosts, and models - not every
deployment threat.

## Trust and assets

Treat user prompts, model output, retrieved documents, and tool results as
untrusted inputs. A model can propose actions outside the application's intended
permissions. Protect files, network destinations, tool side effects, and access
to models with explicit grants.

The application, its configuration, registered tool implementations, and model
adapters are trusted. They select the security manager and must honor its
checks. An adversary able to replace those components or run arbitrary Python
in the process is outside this authorization boundary.

## Default and secure configuration

Capability enforcement is **opt-in by design**. For 1.0,
`SecurityManager(LocalWorkspace(), capability_bag=None)`
does not enforce grants. Any supplied bag enables enforcement, and an empty
bag denies every tool, path, host, and model. fairlib defaults every cap and
hygiene control to off; hardening is opt-in. Changing this default is a
major-version change; see the
[design record](design/0001-capability-enforcement-default.md).

Copy this construction to start an agent with default-deny:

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
        max_steps=3,
    )
```

Call `build_secure_agent(llm, registry)` to deny every capability, including
the first model call. Supply an explicit `CapabilityBag.from_grants(...)`
through `grants=` to authorize only the resources needed for a workflow.
The [security guide](SECURITY.md) shows a narrowly granted file-reading
example and explains typed error handling. Never substitute `None` for an
empty bag when the intent is to deny everything.

## Enforcement boundaries

| Attempt | Check | Refusal evidence |
| --- | --- | --- |
| Model proposes an ungranted registered tool | Executor checks tool name or required capability before dispatch | `ToolInvocationError(CAPABILITY_DENIED)` caused by `CapabilityDeniedError(TOOL)` |
| A tool name that would read as reply syntax | Registry refuses a name that is not one line, has surrounding whitespace, holds a lone surrogate or holds a `KEY_VALUE` label | `ConfigurationError` at `register_tool`; MCP discovery drops the tool with a warning |
| Granted rooted tool requests an ungranted path | Resolved path checked before file access | Same wrapper caused by `CapabilityDeniedError(PATH)` |
| Granted tool declares an ungranted host | Security manager checks each declared host and port before dispatch | `CapabilityDeniedError(HOST)`; dispatch preserves it as the cause of a typed tool error |
| Planner or another cooperating caller invokes an ungranted model | Adapter checks the ambient bag before the provider call | `CapabilityDeniedError(MODEL)` |
| A tool runs a sub-agent, or a caller runs an agent, whose executor holds a manager with no bag or a wider bag inside a bagged `security_manager_scope` | The run's effective manager is held to the enclosing bag before any model call or dispatch (an executor with no manager of its own runs under the enclosing one) | `CapabilityAttenuationError`; inside a batch the call settles failed carrying it as `ToolCallResult.security_refusal`, and the agent raises it before the model or the session log sees it |
| A tool binds a security manager of its own (a delegation tool running a worker under `security_manager_scope`) with no bag or a wider bag than the one already bound | `set_security_manager` and `security_manager_scope` hold every binding to the bound bag before the block runs | `CapabilityAttenuationError` naming both managers; inside a batch it settles and ends the agent's run as above |
| An authorizer denies a call | The chain (the manager's authorizers, those a delegating run passed down, the run's own) decides each call once per call id per run (the same tool and input), one call at a time per run, before the manager's checks; any `Deny` is final | `ToolInvocationError(REFUSED)`, `retryable=False`, read by the model as a refusal; `Deny(ends_run=True)` raises `AuthorizationDeniedError`, which ends the run and a manager's run across `WorkerAgentTool`; one `AuthorizationEvent` either way |
| An authorizer raises or returns something other than a decision, or the input channel raises, returns something other than an answer or answers another request | The executor never reads such an answer as an allow | The run ends with the `FairlibError` raised or a `ConfigurationError`, marked as a security refusal (`ToolCallResult.security_refusal`) |
| An authorizer asks and nobody can answer (no input channel, or `Unavailable`) | The call never runs on an unanswered Ask; in a delegated run nobody is asked | A top-level call pauses (`ToolCallResult.pause`, `ToolInvocationError(PAUSED)`); a delegated call is a `ToolInvocationError(REFUSED)` deny the model reads |
| A tool asks a person (`InputRequired`) where nobody can answer | Only a top-level call in the agent's process pauses | A delegated run, a bounded child and a worker that lets it out of `arun` give a failed call; a child-reported pause reads as `UNKNOWN`; `MCPServer` returns a fixed tool error |
| A tool reaches a host it learned while running | The tool calls `context.security.check_egress(host, port)` before it connects | `NetworkEgressDeniedError` or a capability denial, read by the model as a refusal |

The enclosing bag is the ceiling; the other policies are the executor
manager's: the input screen, isolation levels, the egress allowlist, the
bounded-run policy and the EXTERNAL call ceiling are never intersected with
the enclosing manager's, and a run resets the EXTERNAL count of its
executor's own manager only (a resumed run restores the count it saved),
never of an enclosing manager it inherits. A
tool that catches the refusal and returns normally, or an executor that
settles it without chaining it as the cause, turns it into an observation.

A call a check refused reads to the model as a refusal ("The call to tool
'x' was refused: <reason> It has no result, and the same call will be refused
again."), and a call that ran and failed reads as a failure ("Error in tool
'x': ... The call did not work, and there is no result from it."); the error's
kind decides which, never its text. The reason the model reads carries no
configuration detail or developer fix: those stay in the error's cause and the
log. An MCP server built on fairlib returns a refused call's text with the
`"fairlib/refused"` mark in the tool error's `_meta`, and a refusal by its
security configuration with a fixed text whose detail stays in the server's
log; a fairlib client reads a refusal from that mark alone, so a hostile server
can make its error read as a refusal, which is never retried, but cannot make
a refusal read as anything else.

The integration tests (`tests/modules/security/test_secure_configuration.py`)
build agents from this configuration and exercise all four refusals. They
also confirm explicitly permitted operations succeed and the no-bag default
remains permissive for grant checks.

## Message roles and tool output

Tool output and a worker's reply reach a model as user-role turns or as
native tool turns, never as system text. `ChatModel` enforces the message-role
contract before any provider call: the leading run of system messages
is the only system instruction, and a system message anywhere after the
conversation begins is refused with `ConfigurationError`, never moved into
the instruction or sent in place. Only an assistant message carries
`tool_calls`; `tool_calls` on any other role is refused the same way. A role
"tool" message reaches a provider only on a model that declares
`tool_results`, and only when it answers a `tool_calls` entry of the
assistant turn before it (`tool_turn_violation`); a message's `provenance` is
the framework's to write, and user input carrying one is refused.

A resumed session comes from the session store, which is trusted storage:
whoever can write it can write the conversation. A leading stored system
record is the system instruction of the resumed run. A system record after
the conversation began is upgraded at load, without reading its content, to
a user turn whose provenance is written by its position.

A user-role observation carries the authority of a user turn: the model
reads tool output with the same standing as the person's own request, and
its provenance is a field the model never sees. The role keeps tool output out
of the system instruction; it does not make that output trustworthy. The
mitigation for instructions inside tool output is narrow capability grants
and an input screen passed to the manager (with none, no tool result is
screened), not the role.

The contract holds at the token level too, for the tokens a model declares.
Every chat model declares its control-token texts (`control_token_texts`; the
default refuses, so an undeclared adapter is never read as having none), and
`ChatModel` passes every message of the adapter it drives through one
neutralizing step, which
writes an ASCII space after the first character of each declared text in a message's text, a tool result's name and tool_call_id, and a tool
call's id, function name and arguments (`<|im_end|>` becomes `< |im_end|>`).
A tool output, a user input, a resumed session record or a worker reply that
spells `<|im_end|>` followed by `<|im_start|>system` therefore reaches the
model as text and opens no turn. The vocabulary is the model's own: its
control tokens always, the added tokens the chat template the adapter formats
with names (Qwen's `<tool_call>` and `</tool_call>`), and every added token
when the formatter is not a template whose text the adapter can read (an
Ollama model the server formats with a built-in `RENDERER`, or whose template
names no control token, such as qwen3-vl's tool-response and think tags).
Ollama reads the vocabulary from its verbose `/api/show` reply in `settle`,
which `ChatModel` awaits on every call before the gates, so no message goes out
before the read. A server whose reply carries no tokenizer arrays fails every
call with `DegradedResponse` (refuse, not degrade), so it cannot serve that
model at all.
The hosted adapters (OpenAI, Anthropic, Gemini) declare none: their wire
carries roles as structure. `LoadBalancerAdapter` declares none either: it
posts OpenAI-format messages to a remote manager whose nodes apply their chat
template on the server side, and it cannot know their vocabulary, so control
text in its messages is not neutralized and that server-side template is the
residual named below.

What stays open:

- On HuggingFace, a non-special added token the chat template does not name
  stays one token when text spells it (Qwen's `<|fim_prefix|>`,
  `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<|repo_name|>`,
  `<|file_sep|>`; Qwen3-Coder's `<think>` and `</think>`; gemma's HTML-like
  tags and `<unusedN>`). None opens or
  closes a turn in the template the adapter formats with, but a model may
  react to it. On Ollama the same Qwen texts are control tokens and covered.
- A server-side formatter whose framing strings are not tokens at all
  (plain text such as `### Instruction:`) has no token-level forgery; the
  residual there is semantic. A Go template that builds a token's text
  indirectly, so the literal never occurs in it, would leave that added
  token out of the vocabulary.
- `ChatModel` neutralizes every text its adapter declares, which fairlib's own
  tests prove. A declaration is compared with the model's real vocabulary by the
  conformance check `control_token_texts_complete` only when the case states
  that vocabulary (`expected_control_texts`); an empty declaration for a
  templated model with no expected set is the adapter author's word.
  OpenAI-compatible servers and the load balancer's nodes, which apply a
  template on their side, are a residual too: fairlib sends them structured
  messages and neutralizes nothing.
- Semantic injection remains: a model told in plain text to ignore its
  instructions may comply. Narrow capability grants stay the defense for
  agents that read untrusted text. An input screen passed to the manager
  can judge user turns and tool results, and an authorizer that reads the
  run's taint can refuse mutating calls once untrusted text is in context
  (docs/SECURITY.md); both are opt-in.

## Limits and deployment responsibilities

- A capability bag is not an OS sandbox. Kernel confinement comes from the
  isolation level, not the bag: fairlib runs model-written code only in a
  child at
  `IsolationLevel.ISOLATED` (Landlock and seccomp, Linux x86_64 with Landlock
  ABI 4 or later), and refuses with `SandboxUnavailableError` on any other
  host; nothing runs model-written code in the agent's process. On such a
  host a run that registers `ShellTool`, `RunPythonTool` or
  `CodeExecutionTool` under a security manager ends at run entry with that
  error, before any model call.
  `CodeExecutionTool` runs a pytest test file against the code beside it,
  and `RunPythonTool` a script, each through a driver of fairlib's own that
  the tool runs with `context.workspace.run_entry_point` at
  `IsolationLevel.ISOLATED`, one `BoundedRunEvent` per run, and that
  reads `current_isolation()` before it runs anything and refuses below that
  level; both work on copies of the files of the tool's root, which the child is
  never granted. Both tools declare `exec_isolation = ISOLATED` and read nothing
  of the kernel: they need fairlib's isolated worker, which alone binds the level
  they read. So a backend that shares this host's filesystem and reaches the level,
  given as `SecurityManager(workspace)`, can run them, and only `LocalWorkspace`
  has been measured doing so. A backend declaring `Isolation(fairlib_inside=False)` is
  refused every named run with `SandboxUnavailableError`, before its `exec` is called,
  since the worker's command names this host's interpreter and paths, and a tool
  declaring `reads_host`, `isolation` or `path_grants` is refused with
  `ConfigurationError` when it first becomes visible in a run, a tool a source adds
  at a later step included. A backend that declares no level satisfying a run's is
  refused the same run by the driver before its `exec` is called. `ShellTool` declares `exec_isolation` as `ISOLATED` and
  runs every command by its call's workspace's `exec` at that level, with its root as the working
  directory; a call with no backend, or none reaching that level, is refused. Where a stronger boundary than one kernel's Landlock and seccomp is
  required, use container or microVM isolation around the agent.
- A tool's `executables` is a read and execute grant of named host programs,
  not an allowlist of what its isolated child runs. The child can run what it
  writes (a script in its working directory or a granted path), and that
  program is confined like the child. A multi-call binary such as busybox or
  uutils is one file, so declaring one of its names grants every applet it
  holds. The fixed search path starts with the interpreter's directory, so in
  a virtual environment a script there named like a declared program (a
  `sort` or `find` installed by a package) shadows the system one. `python3`
  and `python` are never looked up on the search path: each starts the
  running interpreter, as it was started. When the interpreter's directory
  holds an entry of that name that resolves to the running interpreter (a
  virtual environment's `bin`), the child runs it from there and that
  entry's chain is checked like a declared program's. Otherwise the parent
  writes a script into the child's work directory, first on the child's
  `PATH`, run by `sh`, which such a name also grants; a work directory on a
  `noexec` mount refuses the dispatch before the child starts. The child
  can edit those scripts, as it can set its own `PATH`; an edited script
  reaches only programs the child may already run, and the work directory
  is new for each run. An isolated dispatch whose write grants (the bag's paths of a
  `SideEffect.MUTATING` tool such as `ShellTool`) hold, or lie inside,
  anything the next child's start or a declared program's resolution reads
  is refused before the child starts, naming it and the grant: the
  interpreter and every link and directory on its path, its `pyvenv.cfg`
  and the `home` it names, its library directories as the interpreter
  reports them and at their real paths, each link at the top of a library
  directory (a linked `.pth` file, `sitecustomize` or top-level package) and
  what it reaches, fairlib's package, the sandbox launcher the child starts
  on and the worker and confinement module it loads by path, the
  `systemd-run` launcher when a task bound is set (looked up in `/usr/bin`
  and `/bin` only, never the agent's `PATH`), each declared program and
  every link and directory on its way, a script's interpreter and a
  loader's directory. A grant binds to the object at its real path when
  the child starts. The parent walks each granted path once, the bag's and
  the origin rules' alike, and sends the path that one checked walk
  reached, never a second lookup of it; its startup, link and
  temp-directory checks read those same paths; a link on a granted
  path's way that one of the bag's paths or a write grant of the dispatch
  holds, whether this dispatch writes or only reads (a bag holding
  `/w` and `/w/out` where `/w/out` is, or has become, a link) is refused
  before the child starts, naming it, while a host link no path of the bag
  holds (`/home` pointing elsewhere) is followed there. The child adds each
  rule without following a link at any component, so a link put on a
  granted path after the parent's checks refuses the child instead of
  moving the grant. The work directory is made in the temp directory, a
  write grant that is or holds that directory is refused before the child
  starts (grant a directory inside it), and the child confines itself only
  when it runs in the object at the work directory's path. One call of that
  dispatch therefore cannot plant or replace what its next call starts,
  nor move what it is granted. A project granted whole
  with its in-tree virtual environment is refused; grant a scratch copy. The
  rest of the import path is not checked and stays the caller's to keep
  apart. The paths the child derives itself are each resolved by one walk
  that checks every link it follows against the child's write grants and
  work directory, and each rule is on the path that walk reached, never on
  a second lookup, so a link put on the way after the check leaves the rule
  on a path the no-follow open refuses. Its interpreter, its `pyvenv.cfg`,
  its library directories and fairlib's package refuse the child when a
  link on the way lies under one of those or the walk cannot finish (more
  than 40 links, a link that cannot be read). An entry beside fairlib's
  package or a `sys.path` directory reached through a link beneath any path
  the bag grants the child, or its work directory, gets no rule, and neither
  does one whose walk cannot finish, so a link that another dispatch under
  the same bag may write (a reading tool beside a mutating one) moves no
  rule either. The rules for the child's own code (the tool module's
  origin rules) do not count there, since no dispatch writes them: a
  package linked into site-packages keeps its rule. The refusal sees only the write grants of the dispatch being
  resolved: a path that another manager's bag grants is outside it, and so is
  the declared write root of another tool run with no bag; a program planted
  there shadows a declared one as a package's script does. A declared path
  grant is held to more: any link on its way is refused, since the
  declaration resolved it when it was built.
  A declared program whose loader the interpreter's
  own library directories do not hold (an interpreter built apart from the
  system's, as uv, pyenv, conda and setup-python install, or a host whose
  `/usr` is not merged) is granted the loader's directory and its twin across
  `/usr`, read and execute, when the loader lies in a system library
  directory (`/lib`, `/lib64`, `/usr/lib` and their kin); a loader anywhere
  else, or one under a writable path, refuses the dispatch.
- An isolated tool that declares `SideEffect.MUTATING` and no `path_grants`
  writes every path its manager's bag grants, not only the tool's own root.
  `ShellTool`'s command writes only its root, cut to the bag's path prefixes,
  and the driver refuses a root the bag leaves ungranted before anything runs,
  which the tool reports as a `ToolInvocationError` naming the
  `CapabilityBag` grant. Grant it a
  scratch copy of a project, never a live repository or a home directory:
  git hooks, Makefiles, `.pth` files and other files the command writes there
  may later run unconfined on the host, and a symlink it plants (such as
  `ln -s /etc/passwd x`) may mislead a later unconfined reader of that tree.
- The executor screens a tool input by passing its JSON text to the security
  manager's input screen. A pattern anchored to the start of a command,
  or one spanning a newline, tab, quote or backslash, does not match the
  JSON form the way it would the raw text, and a policy that parses a
  command must read the `command` field from the JSON. Screening is not the
  shell's boundary; the confinement is.
- `CodeExecutionTool`'s grade is what the confined run reports, not a
  tamper-proof one: the code under test shares the interpreter with pytest
  and the driver, and can change what pytest reports and what the driver
  returns, a forged setup-failure report included, so a tampered run can
  also end as a `ConfigurationError` that names a setup cause. A result of any shape but the driver's is never a
  pass, and a worker failure is never a grade. A `MemoryError` raised in a
  test or during collection ends the run, as the memory bound under one and
  as a not-passed raise with none; the code under test can raise one itself
  to end the run that way, never as a pass. Its `wall_seconds` is required
  and greater than 0, so a grade that hangs ends at that bound as a
  timed-out report; set it per assignment.
- `SecurityManager`'s `check_*` methods enforce the bag `get_capability_bag`
  returns and its `check_egress` asks `check_host_capability`; the concrete
  class holds that rule and its own unit tests prove it. A policy is passed
  in (`authorizers=`, `input_screen=`, the capability bag, the
  `allowed_egress=` allowlist, the compute bounds). A subclass that
  overrides `check_egress` or a `check_*` method keeps the bag rule itself,
  and nothing in fairlib checks that it does.
- A subclass whose `arun_bounded` runs tool children without
  fairlib's bounded worker does not bind the level `current_isolation()`
  reads in the child: it stays `None` there, so the code tools'
  drivers refuse under that manager. Such a subclass also resolves and grants an
  isolated request's `executables` itself, or refuses the run with
  `ConfigurationError` before the child starts; `SecurityManager` itself does both.
- Host checks validate declared targets. They do not intercept sockets,
  provider SDK traffic, redirects, DNS changes, or undeclared connections
  automatically. Model grants authorize model identity; they do not constrain
  the provider's endpoint. Use OS/network controls where complete egress
  confinement is required. A destination a tool takes from its input is not
  checked.
- Rooted file checks and normalized path grants do not provide kernel-enforced
  filesystem isolation in-process or in a bounded child, and they do not
  eliminate filesystem races with hostile local code; an isolated child's
  granted paths are kernel rules.
- An authorizer chain decides one call at a time within a run, not across
  parallel delegations: each delegated run is a run of its own, so a policy
  shared across them that awaits between a read and a write holds a lock of
  its own. An authorizer's own durable state, such as a quota across
  processes, is its own job.
- The per-run chain and the taint reach a run a tool opens through one
  context variable, which crosses `asyncio.gather`, a spawned task and
  `asyncio.to_thread`, but not `run_in_executor`, a queue or a bounded child.
  Past that limit a run reads as a top-level run for both: the per-run
  policies of the runs around it do not reach its calls, and its user turn
  reads `CLEAN`, so text it was handed from an untrusted source does not
  count against it; in a bounded child `ToolCallContext.taint` reads
  `UNKNOWN`. A caller that hands work across that limit passes a strict
  `authorizers=` to that run itself.
- Taint is a declaration, not a measurement. A tool that declares
  `output_taint = Taint.CLEAN` while its text holds anything but the model's
  own text and what it computed lowers the run's taint for every later
  call. A custom loop that passes no taint reads `UNKNOWN`, one that passes
  a weaker taint than its context holds is believed at the top level, and
  only a loop a tool runs is held to the taint of its dispatch. A policy that
  reads `request.taint` is only as strict as those declarations.
- Prompt screening is a heuristic, not proof that content is safe or that an
  agent will follow instructions. Resource grants remain necessary even when
  input passes screening. Screening beyond tool input is opt-in: a manager
  given no `input_screen` screens tool input with `default_input_screen` and
  screens no user turn and no tool result. A screen passed in judges all
  three, and the default patterns passed that way refuse some ordinary
  requests, such as one that starts "Translate the following text". A
  withheld result is still a call that ran: its effect stands, and the
  model reads only that its result is withheld.
- Resource authorization does not set spend, timeout, size, or hygiene limits.
  Configure those independently for the deployment. No limit bounds media:
  `max_observation_chars` bounds a result's text only, and the session store
  and a trace keep each media block whole, as base64. Narrow delegated worker
  grants using attenuation; a child must never gain its parent's ungranted
  resources.
- A manager that holds a capability bag carries it into a bounded or isolated
  child, where a manager built from that bag alone checks the grants a tool
  checks in `acall`; that check is as cooperative as it is in-process. At
  `ISOLATED` the granted paths (the tool's declared `path_grants`, cut to the
  bag's prefixes) are also Landlock rules, each bound to the object at the
  path's real path when the child starts, so code in the
  child reaches no host path beyond its own code, its working directory and
  those grants, even past the tool's own checks (the next item says what the
  child's code covers); at
  `BOUNDED` nothing beneath those checks enforces the grants. A denial the
  child reports is audited only when the parent's own bag denies that
  resource. A bounded child is a resource bound, not isolation: it runs as the
  same user and is for fairlib's own compute, never model-written code.
- A bounded child does not start a bounded child: the bounded-run
  methods of `SecurityManager` refuse a run requested inside one with
  `SandboxUnavailableError`, reading `current_isolation()`. That level is a
  context variable: the thread the entry point runs on and the
  `asyncio.to_thread` and `copy_context().run` calls fairlib makes carry it,
  but a plain `threading.Thread`, a `ThreadPoolExecutor.submit` or a
  `loop.run_in_executor` that the entry point's own code starts does not, so
  a run requested from such a thread is not refused. Only the code an adopter
  writes for the child starts those threads; model-written code runs at
  `ISOLATED`, under the seccomp and Landlock rules a further child inherits.
- An isolated child reaches a host path beyond its code and working directory
  only through its tool's declared `path_grants`, cut to the bag's path
  prefixes when a bag is carried (the intersection, never wider than either),
  or, for a tool that declares none, through the bag's path prefixes. With no
  bag the declaration alone applies: an isolated rooted file tool reads its
  root, and `ShellTool`'s command or an isolated rooted write tool writes its
  root, and only its root. A declared path is resolved when the declaration is built,
  so a dispatch whose declared path has come to pass a link is refused before
  any child starts. The whole package directory of
  an isolated tool's module is readable by the child, so keep secrets out of
  that package.
- The isolated child's seccomp filter lets a call that names a process by pid
  (resource limits, scheduling, priority, memory placement) name only 0 or the
  child itself; a second thread of the child that names itself by its thread
  id is refused too. System V IPC and POSIX message queues, clone with
  `CLONE_PARENT`, the fcntl commands that point a file's signals at a process,
  every change of a file's mode, owner, extended attributes or times (by path
  or by descriptor), inotify, the mount listing, the socket address calls (so
  the child's Unix stream pair takes no abstract name), raising the dumpable
  flag, and the calls that change the host itself are refused outright. ioctl
  is limited to a few descriptor queries and close-on-exec; every other
  command, the ones that set a file's inode flags included, is answered with
  ENOTTY. The filter classifies every call number through the last one Linux
  6.8 defines and answers with ENOSYS any higher number and any lower number
  6.8 leaves unassigned, so a call a later kernel adds stays closed until it
  is reviewed.
- Known limits of the isolated child: on kernels before 6.12 (Landlock ABI
  below 6) a seccomp rule scopes its signals to its own process group, so
  `Popen.kill()` of its own child and `subprocess.run(timeout=)` inside it
  fail with EPERM, and in a `ShellTool` command so does a `kill` of a process
  the command started. At every ABI the filter refuses a new process group, so
  job control fails, and the `timeout` command, unable to lead a group of its
  own, signals the group the command leads; so does `kill 0`: either ends the
  command with exit -15, and the call returns the output it wrote by then. A
  wall, the call's own timeout or one from `limits.compute`, the manager's
  `compute_bounds` or an entry named for the tool, kills the group and the
  call returns the partial output marked timed out. The group dies when the
  command's foreground exits, so output a background process writes after
  that is lost. A command that stops its own group (`kill -STOP 0`) stops
  every process of it; the agent's side finds the run stopped, kills its
  process group and ends the call as a `SandboxWorkerError`, at every ABI and
  with no wall clock set. The command's parent is outside its group and its
  confinement, so `kill -STOP $PPID` is refused with EPERM. The filter refuses every change of a file's
  mode, owner or times, so `touch`, `chmod`, `cp -p`, `cp -a`, `tar x` and
  `install` fail, and `sed -i` and `cp -r` warn; `multiprocessing` fails,
  because `/dev/shm` is not granted;
  a MEMORY bound trip reported by an isolated child is the child's own report,
  so treat the attribution as advisory. Landlock does not govern reading file
  metadata, so the child can stat, access and readlink any path, read extended
  attributes and filesystem statistics, and learn from `/proc/<pid>` which
  processes exist and whose they are, though it can read no file there. The
  child runs with the agent's user and privileges, so run the agent
  unprivileged. The filter lets a process clear its dumpable flag, the one value
  it accepts with both words of the argument 0, and never set it, so a child
  cannot set the flag back with `prctl`. `exec` still sets it back: a program
  the child executes, which starts dumpable, can be read through
  `/proc/<pid>` by the agent's user, and holds the child's core size limit of 1,
  which no process under the filter may change, lower included: the kernel
  writes no core file below a page and hands no dump to a `core_pattern` pipe
  helper (such as apport) at exactly 1. On a host whose hard core limit is 0
  the child keeps 0, which a pipe crash handler ignores, so there a crash of a
  program the child executes can reach it; that host's own crash-handler
  policy governs. A host whose crash handling works another way runs outside
  the confinement; on a host that runs model-written code, review it.
- A child starts on `modules/security/sandbox_launcher.py` under `python -I`,
  which runs unconfined until it has confined the child, so it imports the
  standard library only and a test holds it there. It loads
  `core/sandbox_worker.py` and `modules/security/confinement.py` by path; the
  worker loads no file by path and starts no process, and refuses the isolated
  level when it has neither a launcher nor a backend's word for it.
- A request to the launcher names a command, which only the launcher runs: the
  child confines itself, attests on a pipe private to it and execs, so the command keeps
  the leader's pid and its standard output and error are the command's own. A
  command that cannot start is the `not_runnable` status, and at `ISOLATED` so is
  a working directory outside the child's rules, since Landlock does not govern
  a change of directory. No thread survives the exec, so a forked watcher in the
  group holds the request pipe and kills the group when the parent is gone. It
  ignores the signals a command sends its group (`kill 0`, the `timeout` program)
  and stays not dumpable. A process of the group can still end it at `BOUNDED`,
  and at a Landlock ABI that scopes signals, where the filter does not limit
  which pid `kill` names; from there the group outlives its agent. A group stopped whole by `kill -STOP 0` holds
  the watcher stopped too: its parent finds the stopped leader and ends it, and
  with the parent gone it stays stopped until something outside ends it.
- A named run replies on the worker's standard output, since a backend carries
  only a command's streams: the worker takes the stream for itself and points
  descriptor 1 at descriptor 2 before it reads anything. It confines nothing.
  Started by `ManagedWorkspace.run_entry_point`, whose command says a backend holds
  the level, it states the level its request names, so that level is the backend's
  word, which cannot be checked at run time. Started without that argument it
  refuses the isolated level. Bytes on the
  stream it did not write refuse the reply when the run ends, not before: a
  `.pth` file that writes at interpreter start refuses every run, and a run that
  writes to the stream and then sleeps runs until its wall clock. The worker has
  no liveness channel, so its group outlives a dead parent unless
  the backend kills it, as `LocalWorkspace`'s launcher does.
- `LocalWorkspace`'s call returns once its killed group is dead, not at the kill,
  so nothing of the group can finish a system call it was in after the call
  returned. A process stays alive until the kernel has run it after SIGKILL and
  unmapped its memory. The wait is bounded at 30 seconds, for a process the kernel
  holds in an uninterruptible wait, and the call then fails typed. At `ISOLATED`
  the filter refuses `setsid` and `setpgid`, so no process leaves the group the
  kill reaches; at `BOUNDED` a process that leaves it with `setsid` survives the call.
- `AbstractWorkspace` declares the levels a backend reaches and runs a command at
  one. fairlib reads the level a backend reports and cannot check it: a backend
  that lies cannot be caught at run time. What holds it is the workspace suite,
  `check_conformance(WorkspaceCase(make=...))`, whose escape rows, one for each
  clause of the isolated level's promise, run fairlib's escape attempts through
  the backend at `ISOLATED` and fail on any that gets through; a backend that does
  not declare the level reads them not applicable. What the level does not
  promise, such as System V IPC, a message queue, io_uring and another process's
  limits, priority and scheduling, is `LocalWorkspace`'s own, held by its own
  escape tests and judged by no suite row. `LocalWorkspace` holds its level by the launcher above. Once
  the launcher has confined itself, and before it attests the level or execs
  anything, it asks the kernel for the seccomp filter mode and no_new_privs and
  checks that a path outside every Landlock rule is denied, for every run at
  `ISOLATED`, a plain command as much as a Python run. A check that fails is
  `SandboxUnavailableError` with nothing run. That proof is private to the backend:
  fairlib's code above it reads the level the backend reports. A command run
  through `LocalWorkspace` dies with its group when `exec` returns and when `exec`
  is cancelled. It dies with its agent only if it has not killed its watcher,
  which sits in its group. A killed agent leaves behind a work directory it made.
  A Python run through it, one that names its modules, also reads
  `/etc/ld.so.cache` and those modules' files.
- A tool never holds a backend: it calls `ManagedWorkspace.exec`, which does the
  walk for every backend. At `ISOLATED` it cuts the tool's `path_grants` to the
  bag, walks each path and the working directory once, and refuses before anything
  runs a walk that cannot finish, a declared path that now passes any link, and a
  working directory reached through a link a write grant of the dispatch or any
  path of its bag holds, whether this dispatch writes or only reads, or one no
  granted path covers. It also refuses a path left after the cut and the walk that
  does not exist, or that an isolated child is never granted, a bag prefix the cut
  put in a declared path's place included: the filesystem root, `/usr`, the
  interpreter's prefix, and a path that holds or lies inside fairlib's settings,
  `/proc` or `/dev/shm`. A link nothing under the bag can write resolves once, and
  the backend is sent the real paths that walk reached, never a second lookup of
  them. A swap after the walk is each backend's window, for `paths` and for
  `code_modules`, and another backend answers for its own. `LocalWorkspace` walks
  the paths it is sent again and adds each rule without following a link, so a swap
  of a granted path refuses the run instead of moving the grant. `code_modules`
  crosses by name, and that second walk checks a module's path against the dispatch's
  own write grants alone. So from outside the dispatch, whoever can write the module's
  directory can swap the module for a link between the driver's walk and that second
  walk, a window that includes the wait for the pool, and make the run read the link's
  target in the module's place, in the child, under the child's confinement. Rights on
  the directory are enough: a read-only module file can be replaced by one who cannot
  write to it. Since the driver hands over only what the cut left, a backend that ignores
  the bag is told nothing outside it; the workspace suite's path rows
  hold it to what it is told. A bag does not bound a `BOUNDED` `exec`, which reads the user's
  files by definition. An instance cannot lower its tool's level, since the driver
  reads `exec_isolation` from the tool's type. The audit line of a call comes from
  the driver on every backend and holds no pid.
- A command under a file bound runs with `PYTHONDONTWRITEBYTECODE=1`. A write past
  the bound is cut short with no error, so a Python program would otherwise leave
  a short bytecode file, in any directory it can write at `BOUNDED`, that breaks
  every later import of its module.
- Before its entry point is imported, and before the isolated level's kernel
  confinement, a bounded or isolated child marks every descriptor above 2
  close-on-exec, closing none, so a program the entry point starts (with
  `close_fds=False`, `os.system`, `os.exec*` or `os.posix_spawn`) inherits only
  descriptors 0, 1 and 2. A library may hold a descriptor it opened without
  close-on-exec: libffi before 3.5.2, which Python 3.14 initializes when ctypes
  is imported, keeps the interpreter's executable open for the life of the
  process. The child marks them with one `close_range` call, or, when the
  kernel or the C library refuses it or the machine has no number for it, by
  walking `/proc/self/fd`; a child that can do neither refuses the run with
  `SandboxUnavailableError` and no available level, at `BOUNDED` and at
  `ISOLATED`, and never runs the entry point unsealed. Residual: a descriptor
  opened after the seal - the entry point's own, including one its module's
  import opens - is not covered. The entry point itself can still read the
  sealed descriptors in process; the one libffi holds names the interpreter
  file, which the child already reads, or, in an isolated child, which cannot
  read `/proc` to find that file, an unnamed owner-only file libffi makes in the
  scratch directory and holds read-write and close-on-exec, which gives the
  child nothing a temporary file of its own would not. The agent process holds
  the same inheritable descriptor after it imports ctypes on such a Python;
  fairlib's own spawns all close descriptors, but a program an adopter starts
  from the agent process with `close_fds=False` inherits it.
- If the agent process dies, the forked watcher holding the request pipe and the
  child's own interval timer are what end an isolated child, and model code
  in that group can reset the timer and, where the filter does not limit which pid
  `kill` names, end the watcher: it then keeps running, with
  its process group, until something outside ends it, and its working
  directory stays. Only `limits.compute.max_tasks`, whose systemd scope
  carries the wall clock as its runtime limit when `wall_seconds` is set,
  ends such a child without the agent.
- `limits.compute.memory_bytes` bounds the child's address space. A memory bound
  below about 72 MiB may stop the interpreter while it starts, and such a run fails
  typed, though not always naming the bound; a bound of 28 MiB or under does name it.
- `limits.compute.file_bytes` bounds each file a child writes, not the total;
  a child can write many files, each under the bound, until the wall clock
  ends it. `limits.compute.max_tasks` bounds the processes and threads of the
  child's tree through a `systemd-run --user --scope` and needs a user
  systemd session with the pids controller (a login session, or lingering
  for a service account); without one a run with it set is refused with
  `SandboxUnavailableError` before any child starts. Without `max_tasks` a
  child that forks in a loop is ended only by the wall clock.
- `AbstractTool.on_run_start` is not a dispatch: it runs in the agent's
  process, on the parent's tool instance, outside isolation, egress checks and
  resource bounds, for an `ISOLATED` tool too, so any I/O it awaits has none of
  those checks; a tool that needs them does that work in `acall`.
- A `ToolSource` runs in the agent's process with no isolation or egress check
  on its `open`, `tools` and `close`. Every tool it lists is held to what
  registration asks, and a name another source or a registered tool holds is
  refused, so a source cannot shadow a tool. A source that fetches its list
  from elsewhere, as `MCPToolSource` does, is a trust boundary.
- `FaissVectorStore` reads and writes no pickle: its `mapping.json` is strict
  JSON read through `read_json_document`, and a directory holding only a
  `mapping.pkl` is refused. The index directory stays trusted input:
  `faiss.read_index` parses `index.faiss` as a binary file, so load an index
  only from a directory the deployment controls.

The [repository security policy](../SECURITY.md) covers vulnerability reporting
and dependency controls.
