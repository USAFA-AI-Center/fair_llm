# Changelog

All notable changes to `fair-llm` will be documented in this file.

The format is loosely based on the Keep a Changelog 1.1.0 convention, and from 1.0.0 this
project follows Semantic Versioning 2.0.0 as
[the versioning and deprecation policy](VERSIONING.md) describes.

## [Unreleased]

## [1.2.0] - 2026-12-08

### Added
- `OllamaAdapter` accepts the provider option `think`, on a settings row (`kwargs.options.think`), at construction and per call. It is sent as the top-level `think` field of `/api/chat`: `true`, `false`, or a level name such as `"low"`. `false` turns thinking off on a model that can turn it off; for a thinking model that cannot, such as gpt-oss, set a level such as `"low"`. Unset or `None`, the request is unchanged. Any other value, a blank string and a string that spells a boolean or a null (`"true"`, `"false"`, `"yes"`, `"no"`, `"on"`, `"off"`, `"none"`, `"null"`; any letter case, spaces around it ignored) are refused with `ConfigurationError` before the chat request. Thinking text stays out of the reply's text. Every other adapter refuses `think` as an option it does not accept. `demos/models/demo_ollama_adapter.py` asks its first question again with `think=False` and prints each reply's completion tokens.

### Fixed
- The lock pins `filelock` 4.3.3, which fixes the 30 known vulnerabilities pip-audit reports in 4.2.11. `filelock` is a transitive dependency; no public API changes.

## [1.1.0] - 2026-12-07

`fairlib.__all__` and every public signature are unchanged since 1.0.0, and `core/interfaces/` changes in docstrings only. The new `code` and `docs` extras are additions. No migration is needed.

### Added
- The `docs` extra installs the tools that build the documentation site: `mkdocs`, `mkdocs-material`, `mkdocstrings` with its Python handler, and `ruff`, which formats the API reference's signatures. `mkdocs build` reads `mkdocs.yml` at the repository root. `all` does not include it.
- The site's API reference covers every name in `fairlib.__all__`, one page per topic. `docs/gen_reference.py`, a MkDocs hook, lists the public names on the pages during the build, and mkdocstrings renders their docstrings.
- The `code` extra (`pip install "fair-llm[code]"`) installs pytest for `CodeExecutionTool`, and `fair-llm[all]` includes it.

### Changed
- Every package under `fairlib/` except `fairlib/config` and `modules/security/selftest_probes` holds an `__init__.py`, so each is a regular package. The wheel holds each `__init__.py`.
- The README and the package description introduce fairlib. PyPI shows the README as the package's page.
- `CodeExecutionTool` without pytest installed still builds, and its first call raises `ConfigurationError` naming `pip install "fair-llm[code]"`.
- The README quickstart and the demos build a `SimpleAgent` with no `tool_executor=` when the executor would only wrap the planner's registry; the agent builds that executor itself. `AgentFactory` describes a worker that has no `description` by the worker's `role_description`, which is never None. No behavior changes.

## [1.0.0] - 2026-11-17

### Added
- `JobRunner.run(agent, *, goal_key="goal", until_empty=False)` keeps a worker going: it runs jobs one after another, each as `run_one` runs it. When no job is pending it waits `limits.orchestration.poll_seconds` (new, default 1.0, must be > 0, read when the runner is built) and looks again; with `until_empty=True` it returns instead. A cancel leaves the job in hand claimed until its lease runs out. `demos/persistence/demo_orchestration_layer.py` is rewritten around it: an instructor queues five cadet answers and two workers grade them with `run(agent, until_empty=True)`, then the grades are read back with `queue.list_jobs()`.
- `FailedCall` (`fairlib.core.types`, exported from `fairlib`), a frozen value type naming one failed tool call of a worker run: `tool_name`, `kind` (`ToolInvocationError.Kind`) and `retryable`.
- `AbstractTool.bind_event_bus(events)` routes a tool's own events, such as its collaborators', to `events`; the default does nothing. `ToolExecutor.run` binds every tool the run reads, at entry, at `refresh_tools` or at a dispatch, to the executor's bus, and on every exit detaches it with None unless another run of the executor still holds it.
- `RememberTool` and `RecallTool` forward `bind_event_bus` to their long-term memory, so a memory that publishes events reaches the agent's bus when it is wired through the tools alone.
- A tool result carries media blocks beside its text. `ToolOutput.media()` returns the `MediaBlock`s the model reads after the rendered text, `()` by default; `MediaResult(result=, blocks=)` (a root name, a `TextResult`) is the shared output schema of a tool that returns some, its JSON form writing the bytes as base64 so it crosses a bounded child whole. A tool declares the media types its results may hold as `AbstractTool.output_media`, a frozenset of non-empty str, empty by default; registration refuses any other value, and the tool suite's `output_media` row checks it while its `declared_media` row holds the example's result to the blocks `media()` returned, each of a declared type.
- `ToolExecutor` fails a call whose `media()` answers anything but a tuple of `MediaBlock`, or a block of a type the tool's `output_media` does not declare, as a typed `ToolInvocationError`. A succeeded call's `ToolCallResult.media` holds the blocks and its observation ends, past any cap, with one line per block naming its media type and size (`attached_media_note` in `core.tool_observations`), so the post-tool hook, the verifier, the input screen and `aexecute` read that media follows.
- `Observation.media` holds a committed result's blocks, written to the stored document under `media`; a view renders the planner's turn for the observation and then appends them. A result the input screen withholds keeps none; a result verification rejects keeps them.
- `SimpleAgent` refuses with `ConfigurationError`, when a run starts and after each read of the tool sources, before any model call, a visible tool whose `output_media` names a type the model's `input_media` does not, or that declares any media while the planner's `model_needs` asks for `tool_results`, since a role "tool" turn carries no media.
- `MCPServerConfig.output_media` (empty by default) names the media types of a server's image and audio results that reach the model as `MediaBlock`s; data that is not base64 fails the call typed. `MCPServer` sends a served result's blocks after its text, an `image/*` block as image content and an `audio/*` block as audio content, and refuses with `ConfigurationError` when it is built a served tool whose `output_media` names any other type. A new demo, `demos/mcp/demo_mcp_image_result.py`, lets an MCP server's PNG chart reach a vision model.
- `AbstractLongTermMemory` (`core/interfaces/long_term_memory.py`, a root name) is the contract of a memory that outlives a session: `remember(message)` keeps a message's text and metadata (metadata under the document rule of `core.metadata_filter`; a non-scalar or a message with no text raises `ConfigurationError` and keeps nothing), `recall(query, top_k=5)` answers at most `top_k` user Messages nearest the query, each holding one remembered text and its metadata whole, a query equal to a remembered text first, and `forget(metadata_filter)` removes the matching messages and returns how many, refusing None, an empty mapping and a filter outside the vocabulary with `ConfigurationError`. `bind_event_bus(events)` defaults to doing nothing. A tool or a context provider calls it; no agent keyword drives it.
- `VectorLongTermMemory(store)` (a root name) implements it over any `AbstractVectorStore`: each remembered message is one document, recall is the store's similarity search and forget its delete. One store or collection holds one tenant's memory.
- `RecallContextProvider(memory, *, top_k=3, id="recall")` (a root name) recalls by the turn's request text before every model request and adds one user message: a line saying the texts are facts kept from earlier, which may be out of date and give way to this conversation, then each text on one line, its line breaks collapsed to spaces so it cannot forge another entry, bounded to `limits.observation.max_result_chars` and cleaned as untrusted text; with no request or nothing recalled it adds nothing. Its `bind_event_bus` binds the memory's.
- `RememberTool(memory)` (`remember`, mutating, `output_taint` CLEAN) keeps a fact stamped with the call's `run_id` and `taint`, so `memory.forget({"run_id": ...})` or `forget({"taint": "untrusted"})` undoes what a run kept; `RecallTool(memory, top_k=3)` (`recall`, read-only, untrusted output) lists what the memory recalls. Both are root names, and a memory's failure reaches the model as `ToolInvocationError`.
- `LongTermMemoryCase(make)` (a root name) runs the long-term memory suite through `check_conformance`: the members give awaitables and cooperate with the loop, each message comes back first and whole by its own text, recall answers user Messages, `top_k` is a ceiling, an empty memory, an empty query and a `top_k` below 1 answer nothing, remember refuses non-scalar metadata and an empty text and forget refuses no filter and a filter outside the vocabulary, each keeping and removing nothing, forget removes what matches and counts it, concurrent remembers lose none, and `bind_event_bus` takes a bus and None. `MinimalLongTermMemory()` (`fairlib.conformance.partners`) is its minimal partner.
- `AgentCase(make, goal, pause_goal=None, tool_goal=None)` (a root name) runs the agent suite through `check_conformance`: the declared members read plainly as None or their type (a property that raises fails the row), `goal` answers a non-empty str, answers to no request raise `PauseRefused` and an `object()` turn is taken or refused with `InvalidAgentInputError`, `arun` cooperates with the loop, a declared bus carries one `AgentStepEvent` per step numbered from 0, a `session_log` holds the user turn by the first model call, after a traced run its bus hears no call on its model made outside every run (`an_idle_agents_bus_hears_no_model_call`), `pause_goal` returns `NeedsInput` whose answers continue the run, answers to no request during it are refused with nothing written, `tool_goal` reads the tool sources for every step and ends its run with `AuthorizationDeniedError` on a `Deny(ends_run=True)`, and the agent settles a delegated `pause_goal` as one call, runs in an `arun_cell` cell, runs as a job of a `JobRunner` to its end (`runs_as_a_job_of_a_job_runner`), and in its last row, `runs_with_partners`, runs as a worker of a `SimpleAgent`. A row whose turn or member is None is not applicable.
- Every conformance suite ends with a row named `runs_with_partners`, which runs the subject inside a real `SimpleAgent` with minimal partners and fails when that run does not go as the partners say. The long-term memory, vector store, embedder, retriever and cross-encoder scorer suites, whose subject no seam of the agent takes, have a suite's own tool keep and find, recall, retrieve or score through the subject inside the run and hold its result to what was kept.
- `fairlib.conformance.callables.callable_suite(partners=)` takes a suite's `runs_with_partners` row; with none, a suite's own tool calls the subject on the contract's samples inside the run.
- `MinimalScorer` (`fairlib.conformance.partners`) is the cross-encoder scorer suite's minimal partner: each pair scores the number of words its passage shares with its query.
- `MinimalAgent(pause_on=None)` (`fairlib.conformance.partners`) is the agent suite's minimal partner: one answer and one `AgentStepEvent` per run on a bus of its own; a turn of the `pause_on` text pauses with one request, and only a `ResumeInput` answering it continues. It replaces the private `_MinimalAgent`, and `minimal_agent_builder` builds one.
- `SessionLog.entry_records(message, *, resume=False, taint=Taint.CLEAN)` returns the records a run appends together at its entry and writes nothing: a `Rewound` dropping a bare user turn, `Status(RUNNING)`, a correction when the last request ended without an answer, and `message` as the user turn under `taint`; `resume=True` while the last user turn has no final answer, which `SessionLog.resume_continues_turn` says, gives `Status(RUNNING)` alone. `SimpleAgent` appends what it gives, and a loop of an adopter's own appends the same.
- `WorkerAgentTool(compose_task=None)` takes a callable that turns each validated input into the task text the worker runs, a str; None forwards `subtask`. Anything but a callable or None is refused with `ConfigurationError`, a task that is not a str fails the call with `ToolInvocationError`, and an `input_schema` with fields beyond `subtask` and no `compose_task` logs the dropped-fields warning. The private `_compose_task` hook is gone. Migration: a subclass overriding `_compose_task` passes that function as `compose_task=` to `WorkerAgentTool`.
- `build_worker_manager(planner=None)` takes the manager's planner in place of the `ReActPlanner` it builds; the worker tools are registered into the planner's `tool_registry`, which must be a `ToolRegistry`, and its `max_actions_per_turn` is the manager's per-turn ceiling. Anything but an `AbstractPlanner` is refused with `ConfigurationError`, as is `prompt_builder` or `max_actions_per_turn` passed with it, before any tool is changed.
- `AbstractAgent` states that fairlib never starts a second run of one agent while one is in flight, that a loop holding a `session_log` appends the records `session_log.entry_records` gives for its turn before its first model call, and that run start and end events are optional: a trace of an agent that publishes none has `run_id` None.
- `AbstractDurableExecutor` (`core/interfaces/durable_executor.py`, a root name) is the contract of a durable execution engine at an agent's two seams: `model_call(call, *, run_id, step, attempt)` runs each model request of a step (the planner's call with the call ids its step is normalized to) or of a validator rewrite, and `tool_call(call, *, run_id, call_id, tool_name, attempt)` runs the effect of each tool call, after its authorization, any question to a person and its budget check. Each returns what `call` returned or raises what it raised. The abstract property `replays` declares whether a repeated activity answers from its record: False promises every invocation awaits `call`, True that an activity awaits it at most once and a repeat returns or raises what it did. `attempt` counts from 1 per step of each run for the model, and per call id for a tool, so a rewrite and a tool retry are new activities. Whether a call id survives a replay, and what a paused run or a store-bound session log does under an executor that replays, is not promised.
- `SimpleAgent(durable_executor=None)` takes one; None awaits each call directly, anything but an `AbstractDurableExecutor` is refused with `ConfigurationError` at construction, and a run the agent delegates to gets none of it. `ToolExecutor.run(durable_executor=None)` takes the one the run's tool effects go through, and refuses anything else with `ConfigurationError` before the run opens.
- `DurableExecutorCase` (a root name) runs the durable executor suite: `replays` is a stable bool, both members give awaitables, answer what their call returned, pass its raise on and let a cancellation of the awaiting task reach the call and propagate, every invocation awaits under `replays` False, a repeat answers its record, a recorded raise raises again and distinct activities each await under `replays` True, and both members cooperate with the loop. A row that does not apply to the declared `replays` is not applicable. `MinimalDurableExecutor()` (`fairlib.conformance.partners`), which awaits every call and declares `replays` False, is its minimal partner.
- `PreModelHook` and `PostToolHook` (`core/interfaces/lifecycle_hooks.py`, root names) are the lifecycle hook contracts, two async callables. A `PreModelHook` reads a `PreModelHookContext` once per step before the planner is called and returns None to go on or a `HookVeto` to end the run, its reason the answer. A `PostToolHook` reads a `PostToolHookContext` once for each settled call (succeeded, failed, or did not run, `dispatched=False` for an authorizer's `Deny` or an input refused before dispatch), after the input screen and before the verifier, and returns None or an `ObservationRewrite` whose text the verifier, the session log and the model read in place of the observation, framed as the call's observation; the tool's output stays as it returned it. A hook that raises a `FairlibError` ends the run with it as raised; any other raise, or an answer its point does not allow, ends the run with `LifecycleHookError`, and no `LifecycleHookEvent` fires for it.
- `LifecycleHooks(pre_model=None, post_tool=None)`, `HookVeto(reason)` and `ObservationRewrite(observation, reason="")` (`core/lifecycle_hooks.py`, root names) are the hook record and the hooks' answers; `PreModelHookContext` and `PostToolHookContext` live there too. `LifecycleHooks` refuses a hook that is not callable, `HookVeto` a reason that is not a non-empty str, and `ObservationRewrite` an observation that is not a non-empty str or a reason that is not a str, each with `ConfigurationError`.
- `PreModelHookCase` and `PostToolHookCase` (root names) run the callable suite's shared arm over a hook, called on a sample step or a sample settled call; the answer is None or a `HookVeto`, or None or an `ObservationRewrite`, and each record refuses an empty text when it is built. `minimal_pre_model_hook` and `minimal_post_tool_hook` in `fairlib.conformance.partners`, each answering None, are their minimal partners.
- `Perception` (`core/interfaces/perception.py`, a root name) is the contract of an async callable from what `arun` is given, of any type, to the user `Message` the run commits: role "user", non-empty text, no provenance. Redaction belongs to Perception: it runs before anything is stored, so what it returns is all the log, the model and the trace keep of the input. `SimpleAgent(perception=)` takes one; None takes a str or a user Message as the turn, and anything not callable is refused with `ConfigurationError` at construction.
- `PerceptionCase(raw=None)` (a root name) runs the callable suite over a Perception: the shared arm, then `returns_a_user_turn`, which holds the answer to the check `SimpleAgent` makes of a turn. `minimal_perception` in `fairlib.conformance.partners` is its minimal partner.
- `InputRequired(requests, state=None)` (`core/errors.py`, a root name) is the `FairlibError` a tool's `acall` raises to ask a person for input: `requests` holds one `InputRequest` per question and `state` the JSON the tool wants back on its re-call. It holds what it is given unchecked, so the executor, not the constructor, settles a bad raise as a typed failed call. `AbstractTool.acall`'s docstring states that any tool in the parent may raise it, that its re-call reads `context.responses` and `context.state`, and that in a bounded child it is refused and inside a delegation it is a failed call.
- `ToolInvocationError.Kind.PAUSED` names a call that waits for a person's input: neither a refusal nor retryable. Its `failure_text()` reads "The call to tool 'x' is waiting for a person's input: " and the message, then "It has no result until the person answers."
- `InputChannel` (`core/interfaces/input_channel.py`, a root name) is the contract of the channel that carries an authorizer's `Ask` to a person: one async abstract member, `request(request: InputRequest) -> InputResponse | Unavailable`, answered once per request and awaitable for several requests at once. A raise or any other return fails the run closed and never reads as an answer, and a cancellation propagates. A tool's own `InputRequired` is never sent to a channel. `MinimalInputChannel()` (`fairlib.conformance.partners`) is its minimal partner, answering `Unavailable` to every request.
- `Unavailable()` (`core/session_records.py`, a root name) is what an `InputChannel` returns when nobody can answer now, the normal no-answer. It holds nothing; a channel that wants a reason logged writes its own log.
- `CallResume(decision=None, policy=(), responses=(), state=None, tool_paused=False)` (`core/session_records.py`, a root name) is what the records say about one unsettled call on a resume pass: the decision recorded for it, the answers to its Asks in `policy`, and for a tool that paused itself (`tool_paused=True`) every answer to its own requests in `responses` and the state it raised with. Answers that are not `InputResponse`s, a `decision` or `state` that is not JSON, a `tool_paused` that is not a bool, and `responses` or `state` with `tool_paused=False` are refused with `ConfigurationError`.
- `CallPause(requests, state=None, decision=None, answered=())` (`core/session_records.py`) is what a paused `ToolCallResult` holds: the requests its call waits on, the tool's state, the decision recorded for the call, and each channel answer given on a call still paused beside the request it answers. An empty `requests`, an entry that is not an `InputRequest`, a value that is not JSON and an `answered` entry that is not a pair of a request and the response naming it are refused with `ConfigurationError`.
- `ToolCallResult.pause` (a `CallPause` or None, the default) and `ToolCallResult.not_dispatched` (a bool, False by default). A paused result has `succeeded=False` and a `ToolInvocationError` of kind `PAUSED` as its error, which no result without a pause carries; `not_dispatched=True` marks a call a batch did not start because an earlier call paused, so it has `dispatched=False` and no pause. A result that contradicts either is refused with `ConfigurationError`.
- `ToolCallPostEvent.paused` (a bool, False by default) is True when the call waits for a person's input; `succeeded` is then False, which means not finished. A paused event that succeeded, and a `paused` that is not a bool, are refused with `ConfigurationError`. A trace's post-event records carry `paused`.
- `AbstractTool.run_state()` and `AbstractTool.restore_run_state(state)` are optional async members: `run_state` returns the tool's per-run state as JSON, and `restore_run_state` accepts only a value this tool's `run_state` returned. The defaults return None and do nothing. The tool suite's `run_state_is_json` and `restore_run_state_takes_its_own_state` rows check them.
- **Breaking:** `ToolCallContext` holds `responses` (on the re-call of a pause the tool raised `InputRequired` for, every answer to its own requests so far; empty otherwise) and `state` (on that re-call, the state the tool raised with; None otherwise), both required. Migration: append `(), None` to a `ToolCallContext(...)` a test builds.
- `SecurityManager(..., input_channel=None)` takes the `InputChannel` an authorizer's `Ask` reaches a person through, read back as the read-only `input_channel`; a manager derived with `with_capability_bag` shares it, so a worker under a derived manager asks the same person. Anything but an `InputChannel` or None is refused with `ConfigurationError`.
- **Breaking:** an `Ask` nobody denied goes to a person and never ends the run by itself. The pass keeps every `Ask` and goes on to the first `Deny`; when nobody denied, the call leaves the run's line and one `InputRequest` per `Ask` (origin `"authorizer"`, the tool's name, and the arguments the call would run with) goes to the effective manager's `input_channel`, in chain order, so parallel calls ask together. The first No is a `Deny` the model reads ("A person did not approve it."); all Yes runs the arguments the person saw; an answer whose `arguments` differ in wire form is validated and goes to the chain again as a new request under a fresh turn, and one that does not validate, or two answers that rewrite apart, read as `Unavailable`. With no channel, or `Unavailable`, a top-level call settles paused: its `ToolCallResult` has `pause` set, `dispatched=False` and a `PAUSED` error, its `CallPause` holds the requests, the channel answers already given and the recorded decision, and it is not a security refusal. A channel that raises, or returns anything but `Unavailable` or an `InputResponse` naming the request, ends the run like an authorizer's raise: its `FairlibError` as raised, anything else as a `ConfigurationError`, marked as a security refusal. Migration: a run that relied on an `Ask` ending it passes an `input_channel`, or a `Deny(ends_run=True)`.
- `AuthorizationEvent.decided_by` is `"person"` when a person's answer decided the call and `"channel"` when the input channel failed; a call that waits for a person emits one event of kind `"ask"` naming the first authorizer that asked.
- A tool running in the agent's process that raises `InputRequired` settles paused: its `ToolCallResult` has `pause` set, `dispatched=True` and a `PAUSED` error whose cause is the `InputRequired`, and each request is marked `origin="tool"` with the tool's name and the arguments that ran. A raise with no request, requests that are not a list or tuple of `InputRequest`, two requests under one id, an id the run already holds, or a `state` that is not JSON settles as a typed failed call (`UNKNOWN`, not retryable), as does a subclass of `InputRequired` and a `PAUSED` error a tool lets out (an inner `aexecute`'s), since only the executor pauses a call.
- A run opened inside a dispatch (a worker's) is delegated, which the executor reads from the value it sets around each dispatch, so none of its calls pause: an `Ask` nobody can answer is a `Deny` the model reads ("It needs a person's approval, and nobody could be asked."), a channel's answer still decides, and a tool's `InputRequired` is a failed call.
- `WorkerAgentTool` turns an `InputRequired` a worker lets out of `arun` into a failed call of the worker tool (`ToolInvocationError`, kind `UNKNOWN`, `retryable=False`, its cause the `InputRequired`), so the manager's executor never reads a worker's question as its own tool's pause.
- A tool in a bounded or isolated child that raises `InputRequired` fails its call (`ToolInvocationError`, kind `UNKNOWN`, `retryable=False`): a child has nobody to ask. A child that reports the `PAUSED` kind reads as `UNKNOWN` in the parent, as a reported capability denial the parent's bag does not confirm does, so a child cannot forge a pause.
- `MCPServer` answers a call that waits for a person's input (an `Ask` nobody answered, or a tool's `InputRequired`) with the tool error "The call to tool 'x' needs a person's input, and this server cannot ask for it.", not marked refused; the question is never sent to the client.
- `demos/security/demo_ask_before_writes.py` teaches an `Authorizer` that returns `Ask` for mutating calls and an in-process `InputChannel` that answers it, shared with a worker through the derived manager, and a top-level run that pauses while the person is away: `arun` returns `NeedsInput`, `session_log.pending` reads what waits, and a second agent built over the same `FileSessionStore` resumes with `arun(ResumeInput(...))`.
- `ToolExecutor.aexecute_batch` starts nothing after a group in which a call paused: a parallel group already running settles whole, and every later call returns a failed `ToolCallResult` with `not_dispatched=True`, `dispatched=False` and no `ToolCallPreEvent` or `ToolCallPostEvent` of its own; the batch's one `ToolBatchScheduledEvent` names it. The `ToolCallPostEvent` of a paused call has `paused=True`. `ToolExecutor.aexecute` raises a paused call's `ToolInvocationError` of kind `PAUSED`, never the `InputRequired` itself.
- `ToolExecutor.run(*, run_id=None, authorizers=(), resume=None)`: `resume` maps the call id of each unsettled call of a paused pass to its `CallResume`. A call under one of those ids, of the tool and input its decision was recorded for, uses that decision without the chain: an allow as recorded, an `Ask` settled by the `policy` answers (any No a `Deny` that binds whatever the chain holds now, all Yes an allow, a rewrite a new request to the chain, an unanswered request asked again or paused again). The re-call of a tool's own pause gets `responses` and `state` in its `ToolCallContext` and is neither checked against the external call budget nor charged, while every other check of the manager runs; a refusal there reads that the call ran, waited for a person's input and was refused before the tool ran again. A spent ceiling still stops a new call, and an answered `Ask`'s first run is checked and charged. A call of another tool or input under the id is decided again, and a resumed call whose tool is no longer registered is refused saying whether it ran and paused or never ran. A `resume` that is not a mapping of a non-empty str call id to a `CallResume`, or holds a decision no paused call recorded, an `Ask`'s decision with `tool_paused=True`, or a policy answer to no request of its `Ask`, is refused with `ConfigurationError` before anything starts.
- `InputChannelCase(make=)` (`fairlib.conformance`, a root name) names the input channel suite in `check_conformance`; `make` returns a fresh channel, and every request the suite sends must be answered within `timeout_seconds`, so a channel that waits for a person is checked with that person stood in by code. The rows on the channel are `request_is_a_coroutine_function`, `request_cooperates_with_the_loop`, `answers_a_response_naming_the_request_or_unavailable` (for 4 forms of request) and `requests_awaited_at_once_each_get_their_own_answer`. The rows that place it behind a `SecurityManager` whose authorizer asks judge `ToolExecutor` against the answer it gave, whichever it was: `answer_is_honoured` (with one `AuthorizationEvent`), `a_tools_own_question_never_reaches_it`, `derived_manager_shares_it` and `a_worker_under_a_derived_manager_asks_through_it` (inside a delegation `Unavailable` is a `Deny`). The rest hold the executor with the suite's own channels, so they read the same for every case: `all_yes_runs_the_arguments_the_person_saw`, `the_first_no_is_a_deny`, `arguments_that_differ_go_to_the_chain_again`, `arguments_that_do_not_validate_read_as_unavailable`, `unavailable_pauses_a_call_of_the_run`, `a_raise_or_a_wrong_answer_fails_the_run_closed`, `a_worker_whose_manager_has_no_channel_reads_a_deny` and `a_cancel_during_a_wait_propagates`. A row that stands on the coroutine row reads not observed, naming it, when it fails. `MinimalInputChannel` passes every row.
- The tool conformance suite holds the pause in seven rows. `run_state_is_json` (duty `AbstractTool.run_state`) reads `run_state` once the tool has started a run, and `restore_run_state_takes_its_own_state` (duty `AbstractTool.restore_run_state`) gives that state back, wants None, and reads the same state again; it reads not observed when `run_state` gives no JSON. `input_required_pauses_and_the_re_call_reads_the_answer` (duty `AbstractTool.acall`) shadows `acall` on the instance so the example's call asks a question first, and passes when the call pauses with the tool's own request and state and its re-call, in a run resumed with a `CallResume`, holds the answer and the state and runs the tool's own `acall`; it needs `example_input`, and reads not applicable for a tool run in fairlib's child, where `InputRequired` is a failed call. Four rows hold the executor with the suite's own tools, so they read the same for every case: `input_required_in_a_delegation_is_a_failed_call`, `a_re_call_is_neither_budget_checked_nor_charged`, `a_spent_budget_still_stops_a_new_call` and `an_asks_first_real_run_is_checked_and_charged`.
- The authorizer suite reads an `Ask` nobody answers as the executor settles it: `decision_is_honoured` and `derived_manager_keeps_the_chain` want a paused call of the run's own (`pause` set, `dispatched=False`, a `PAUSED` error, no security refusal), and `run_policy_reaches_a_worker_between_its_managers_chain_and_its_own` wants the worker's call denied, not paused. A denied call that paused fails the row that reads it.
- `Thought`, `Action`, `Observation`, `FinalAnswer`, `ToolCallBatch` and `ThinkingBlock` (`core/message.py`) have `to_dict()` and `from_dict(data)` beside `Usage.to_dict`: a JSON document that reads back equal. `Action.tool_input` is written as strict JSON data, a step's document names its type (`"FinalAnswer"` or `"ToolCallBatch"`), `raw_text` is not written, and a `ThinkingBlock` is the object a message document holds it as. A malformed document, or a value its document cannot write, is refused with `ConfigurationError`.
- `FinalAnswer.thinking` and `ToolCallBatch.thinking` (keyword-only, default `()`) hold the model's `ThinkingBlock`s of the reply the step was parsed from, tokens kept, as a tuple; anything but `ThinkingBlock`s is refused with `ConfigurationError`.
- `object_text(value, convert=exact_str)` (`core/limits.py`) returns `convert(value)` as an exact `str`, or `<unrenderable TYPE>` when the conversion raises, never raising an `Exception`; the worker tool's refusal text, a bounded run's partial output and the safe-logs rendering go through it.
- `checked_tool_executor(value, owner)` (`core/tool_executor.py`) returns `value` when its real type is `ToolExecutor` and raises `ConfigurationError` naming `owner` and the type got otherwise, beside `checked_chat_model` and `checked_security_manager`.
- `AbstractJobStore` (`core/interfaces/orchestration.py`, a root name) is the contract of the durable storage a work queue keeps its job records in, with four async abstract members: `add(record)` holds a record under its job id and raises `DuplicateJobError` when that id is held in any status; `get(job_id)` returns the record as last written or None; `list_jobs(*, status=None)` returns the held records, only those of a status when it is given; `swap(record, *, revision)` writes a record in place of the one held at that revision and raises `JobConflict` otherwise, writing nothing. Its one hard duty is that `swap` is atomic across every process sharing the store; a store judges nothing, never reading a record's status, attempt, lease or the time.
- `WorkQueue(store)` (`core/work_queue.py`, a root name) is the work queue fairlib drives over any `AbstractJobStore`, refusing anything else with `ConfigurationError`. Its async `enqueue`, `claim`, `renew`, `complete`, `release`, `park`, `resume`, `get` and `list_jobs` keep the signatures and refusals the queue contract had, and it owns the lease, attempt charging, the `limits.orchestration.max_attempts` ceiling and dead-lettering, the backoff, the fencing of a stale lease token with `LeaseLostError`, whose message names the job's status now and, when the job is claimed or finished, the worker that claimed it last and on which attempt, and every job event but `JobQuarantinedEvent`, emitted on the loop after the write it reports to the bus `bind_event_bus(events)` bound last (None detaches, anything but an `AgentEventBus` is refused with `ConfigurationError`). Every change is one `swap` at the revision the record was read at, so queues over one store take each job once; a lease runs out on the queue's wall clock, so queues on several hosts need clocks that agree within the lease length. `complete` and `release` refuse an `error` that is neither None nor a str with `ConfigurationError`, the claim left live. `claim` takes the pending job with the least job id, whatever order the store lists in. Any call cancelled while its swap is in flight can land in the store with no event emitted for it, and a claim that lands so leaves the job claimed with no worker holding it until its lease runs out, as a crashed worker does.
- `JobConflict(job_id, revision)` (`core/errors.py`, a root name) is the typed refusal of a job store's `swap` at a revision it does not hold, or of a job it does not hold; nothing is written.
- `JobRecord.revision` (0 when a job is added, one more on every write `WorkQueue` makes: a claim, each renew, a complete, release or park, a reclaim and a resume, so a claim's revision grows with its renewals) and `JobRecord.lease_expires_at` (the wall time the live claim's lease runs out, None when no claim is live) are written by `WorkQueue`.
- `MinimalJobStore()` (`fairlib.conformance.partners`) is the minimal job store partner: a dict of records in this process, listed in the order they came.
- `JobStoreCase(make=)` (`fairlib.conformance`, a root name) names the job store suite in `check_conformance`; `make` returns a fresh store that holds no record. Its rows test only the `AbstractJobStore` contract: `gives_awaitables`, `members_cooperate`, `add_then_get_round_trips` (a record with every field set reads back equal), `payload_round_trips`, `add_refuses_a_held_id` (`DuplicateJobError`, a failed job included, writing nothing), `get_unknown_is_none`, `list_by_status`, `swap_writes_at_the_named_revision`, `swap_at_a_stale_revision_refused` and `swap_of_an_unknown_job_refused` (`JobConflict` naming the job and the revision the swap named, writing nothing), `swap_is_atomic` and `add_is_atomic` (eight calls on one job begun before any is awaited: exactly one writes, the rest are refused), `readers_see_the_last_write` and `store_judges_nothing` (any status, attempt or lease, an expired lease and a finished job included, is held as given). A step a row stands on that is another row's duty, such as the add before a swap, reads not observed naming the step. `MinimalJobStore` passes every row.
- `FileJobStore(root, *, events=None)` (`fairlib.modules.orchestration`, a root name) is the `AbstractJobStore` fairlib ships: each record is one JSON file, `<root>/jobs/<job id>.json`, and every call holds a flock at `<root>/.jobs.lock` across its read, compare and write, so `add` and `swap` are atomic across processes; a wait of 30 s for another process is refused with `WorkQueueBusyError`, nothing written. A job file it cannot hold under its name (one outside the id alphabet, one that does not read as a record, or one whose `job_id` is not its name) moves into `<root>/corrupt/` beside a reason note, whatever its status, and `JobQuarantinedEvent` goes to `events` on the event loop once the call that met it ends, a cancelled call's included. It passes `check_conformance(JobStoreCase(make=...))`.
- `ContextProvider` (`core/interfaces/context_provider.py`, a root name) is the contract of a context provider, which supplies messages the model reads with one request and which nothing stores: an abstract `id` property (a non-empty str naming it on its events and errors, the same across runs, answered with no I/O), an abstract `async provide(view, request) -> Sequence[Message]` that reads a `TranscriptView`, gets the turn's request as the conversation supplied it (or None when the view holds none) and answers user-role messages of text and media blocks only, an empty sequence adding nothing, and `bind_event_bus(events)`, whose default does nothing.
- `ContextProviderCase(make=)` (`fairlib.conformance`, a root name) runs the context provider conformance suite through `check_conformance`: the id is a stable non-empty str; `provide` gives an awaitable, answers user messages of text and media blocks to a request in progress (not observed when it answers none), leaves the session log as it was, answers a view with no request given None, and cooperates with the loop; `bind_event_bus` takes a bus and None. `MinimalContextProvider(text=, id="minimal")` (`fairlib.conformance.partners`) is its minimal partner, answering one user message of `text` for every request.
- `ContextContributedEvent(run_id, step, attempt, provider_id, messages, reason=None)` (`core/events.py`, a root name) records what one context provider added to one model request: `attempt` is 1 for the step's planner request and 2 and on for each validator rewrite, a rewrite sent again after a cut-off reply firing it again under the same step and attempt, `messages` is what the model read, and `reason` is the input screen's reason when it withheld a message, never the withheld text. A run trace records it.
- `with_context(messages, contributions)` (`core/message.py`, a root name) returns a new list with the contributions placed just before the turn's request, the message `current_request_index` finds, or at the end when there is none, so `coalesce_user_turns` joins them into the request's user turn; a contribution that is not a `Message` holding `Provenance.CONTEXT` is refused with `ConfigurationError`.
- `withheld_context(provider_id)` (`core/tool_observations.py`) is the text that stands for a context provider's message the input screen withheld; it names the provider and the security screen, never the message or the screen's reason.
- `ContextProviderError(message, *, provider_id)` (`core/errors.py`, a root name) is the `FairlibError` a context provider's raise of anything but a fairlib error becomes, with the cause on `__cause__`.
- `SimpleAgent(context_providers=)` takes a sequence of `ContextProvider`s with distinct ids, refusing anything else with `ConfigurationError` at construction, and binds each to the agent's bus for each run. The agent asks each, in order, once for every model request it sends: each step's planner request after the step's compaction and pre-model hook (a pre-model veto sends none and asks none), and each validator rewrite, with the view and the turn's stored request. What one answers is stamped `Provenance.CONTEXT`, screened by a passed input screen as a tool's result is (a rejected message reads as `withheld_context`), placed just before the request with `with_context`, counted as `Taint.UNTRUSTED` toward the step's taint (its dispatch and its records, and an approved rewrite's record) and published on one `ContextContributedEvent` when not empty. None of it reaches the session log, so a resumed run asks again. A provider's raise fails the run: a `FairlibError` as raised, anything else as `ContextProviderError`; an answer that is not a sequence of user `Message`s holding text and media blocks only, or a `provide` that gives nothing to await, fails it with `ConfigurationError`. With no provider, nothing the model reads changes. Under a taint policy such as read-only-when-tainted, an agent whose provider answers is refused mutating calls below `ISOLATED` from its first step.
- `build_worker_manager(context_providers=)` passes its providers to the manager agent only, as `compactor=` does.
- `FileContextProvider(paths, *, max_chars_per_file=None, root=None, id="files")` (`fairlib.modules.memory.file_context`, a root name) is the shipped `ContextProvider` that reads the files it names, off the event loop, for every request it is asked about: one user message per file, in order, framing the file's name and its body between the banners `--- Untrusted file content: <name> ---` and `--- End of untrusted file content ---`. The body is byte-capped before it is decoded and kept to `max_chars_per_file` characters, its head and tail around a `...[N bytes not shown]...` marker (None reads `limits.memory.max_file_chars`, 0 keeps the whole file), stripped of invisible characters when text hygiene is on and cleared of spelled-out compaction and file banners. A relative path resolves against `root` when set, and a path that resolves outside `root`, or that is not a regular file (a pipe, a device or a directory, checked on the opened descriptor before anything is read), raises `ConfigurationError`. A file it cannot open or decode as UTF-8 fails the request with the `OSError` or `UnicodeDecodeError`, which the agent raises as `ContextProviderError`. A single path in place of a list, a negative cap or an id that is not a non-empty str is refused with `ConfigurationError`.
- `demos/memory/demo_context_providers.py` teaches `SimpleAgent(context_providers=)`: a `ContextProvider` the demo writes adds the project's instructions, which the application holds, to every model request and passes the context provider conformance suite, and `FileContextProvider` reads `config.py` afresh for each request, so an edit between two questions reaches the second; it prints each `ContextContributedEvent` with the text the model read, the answers, and the view after the run, which holds no contribution.
- `StreamFilterCase(make=, reply=, answer=)` (`fairlib.conformance`, a root name) runs the stream filter conformance suite through `check_conformance`: `make()` returns a fresh `AbstractStreamFilter`, `reply` is a whole reply its planner reads and `answer` the final answer text that planner reads from it (the empty string for a reply that calls tools), each a str or refused with `ConfigurationError`. Its rows: `feed` and `finish` give str; an empty delta gives the empty string and leaves the stream as it was; the reply fed whole, one character at a time and cut at three fixed-seed random splits, then finished, joins to the answer; once finished, a feed and a second finish each refuse with `ConfigurationError`, also after a finish with nothing fed; and two filters fed in turn each join to the answer.
- `PlannerCase(make=, unreadable_reply="")` (`fairlib.conformance`, a root name) runs the planner conformance suite through `check_conformance`: `make(llm, tool_registry)` returns a fresh `AbstractPlanner`, so a planner class is its own `make`, and `unreadable_reply` is a reply text the planner cannot read, a str, or None for a planner that reads every reply (the parse-error row then does not apply); anything else is refused with `ConfigurationError`. Each row that plans makes its own planner over a scripted model declaring only what the planner's `model_needs` asks for (taking any schema when that is `response_schema`), and scripts the replies the planner itself renders with `render_step`. Its rows: `model_needs` is a `ModelNeeds` that reads the same twice; `llm` and `tool_registry` are None or the very objects `make` was given; `max_actions_per_turn` is None or an int of at least 1; `aplan` gives an awaitable; a rendered final answer and a rendered batch (two calls, or one where `max_actions_per_turn` is 1) are read back by `aplan` with the same text, tool names and inputs; a final answer the framework wrote, with no raw text or usage and a text over two lines holding quotes and braces, renders as an assistant turn `aplan` reads back as that answer; an observation is a user turn holding the tool's result, or a tool-result turn only when `model_needs` asks for `tool_results` and the call's turn holds its `ToolCallBlock`, and breaks no tool-turn rule; both renderers are pure, giving equal messages when rendered again, after a plan step and by a second planner from `make` over the same model and registry, leaving the step they were given unchanged and emitting nothing; a step carries the model call's usage and its reply text as `raw_text`; each model call holds the request exactly once, on the step that answers it and on a continuation step (`request` None); a `Provenance.CONTEXT` contribution that `with_context` places before the request is sent once, in the request's user turn and before the request; and no model call holds two user turns in a row or breaks a tool-turn rule; over the planner's own request and three settled steps compacted through `SessionLog.compact` (cause "compaction") into each of three views (a `Provenance.SUMMARY` turn in the assistant's place with a user turn after it, a lone user summary, the first step dropped), continued and then given a new request, `aplan` reads its rendered final answer and no model call holds two user turns in a row; the unreadable reply raises a `PlannerParseError` with a non-empty message, the reply as `raw_output` and the call's usage; a tool under each of seven names the registry admits (a space, a colon, quotes, a `Thought:` label, braces, a non-ASCII letter) is either read back from the planner's own rendered call or refused with `ConfigurationError` naming it before any model call; a `DegradedResponse` the model raises comes out of `aplan` as the same object; `bind_event_bus` returns None and a bus it replaced hears nothing after; prompt configuration is refused as unsupported by both capture and apply, or its capture is refused with another `ConfigurationError`, or it round-trips equal; `stream_filter()` returns a fresh `AbstractStreamFilter` on each call, or None every time, emitting nothing and calling no model; the planner's own filter, fed its rendered final answer whole, one character at a time and at three fixed-seed random splits, joins to the text `aplan` read, and fed its rendered batch joins to the empty string (not applicable when `stream_filter()` is None); and `aplan` does not hold the event loop.
- `MinimalPlanner(llm, tool_registry)`, `MinimalNativePlanner(llm, tool_registry)` and `MinimalStreamFilter()` (`fairlib.conformance.partners`) are the minimal planner and stream filter partners. `MinimalPlanner` needs nothing of its model (`ModelNeeds()`), offers the registry's catalog as `PromptBuilder.render_tool_catalog` renders it, joins adjacent user turns, and reads a reply that is `ANSWER` on the first line and the answer text after it, or `CALL` on the first line and one JSON object `{"tool": name, "input": input}` after it, refusing any other with a `PlannerParseError` stating both forms; it writes one call per turn (`max_actions_per_turn` 1), renders each observation as an observation block in a user turn, and its `stream_filter()` is a fresh `MinimalStreamFilter`, which passes through the text after an `ANSWER` header line. `MinimalNativePlanner` needs `ModelNeeds(tool_calling=True, tool_results=True)`, offers each registry tool as a `ToolSpec`, reads the reply's `ToolCallBlock`s as a batch under the provider's ids and any other reply as the final answer, renders a turn as those blocks keyed by `provider_call_id` or else `call_id` and each keyed observation as a tool-result turn, and keeps the `None` stream filter.
- `AbstractPlanner.stream_filter()` returns the `AbstractStreamFilter` that recovers the answer text from the planner's streamed replies, a fresh one per call built from the planner's configuration alone; the default returns None, stating that the planner's replies hold no answer region to stream, so a planner that does not stream writes nothing.
- `ModelStreamAnswerEvent(stream_id, source, text, step)` (`core/events.py`, a root name) carries answer text the stream's filter confirmed, published right after the chunk that confirmed it and once more, for the tail, before the end of a COMPLETED stream; joining a stream's texts gives its answer, and a stream that ends any other way stops short of it. It is not traced, as the chunks are not. A chat surface subscribes to it and to `ModelStreamEndEvent` and builds no filter.
- `consume_model_stream(..., stream_filter=None)` takes the filter a planner supplies, feeds it each chunk's text when a bus is bound and publishes what it confirms as `ModelStreamAnswerEvent`; a filter that raises an exception that is not a fairlib error, raises a `DegradedResponse` (a filter reads the reply and cannot degrade it), or returns anything but a str, is refused with `ConfigurationError` naming the member and the stream ends ERROR, and a `stream_filter` that is neither None nor an `AbstractStreamFilter` is refused with `ConfigurationError` before the model is called.
- `ReActPlanner.stream_filter()` returns a fresh `KVFinalAnswerStreamFilter` for a key-value text-path call and a fresh `JsonFinalAnswerStreamFilter` for a JSON_ACTION or a constrained call, read for the path a call would take with no `ConstrainedDecodingDeclinedEvent`; a streamed `ReActPlanner` call runs the filter for the path it took, so its final-answer text is published as `ModelStreamAnswerEvent`.
- `PromptEntry` (`core/prompts/models.py`), the named entry of `PromptContent.format_instructions`, is a root name.
- `content_document` and `content_from` (`core/session_records.py`) write and read a `Commit`'s content document; the agent document's example steps use them.
- `ModelNeeds(tool_calling=False, tool_results=False, generation_options=frozenset())` (`core/types.py`, a root name) is what a planner needs of its model: native tool calls, native tool-result turns, and the provider-neutral generation option names it sends. A field of the wrong type or an unknown option name is refused with `ConfigurationError`.
- `Compactor` (`core/interfaces/compactor.py`, a root name) is the contract of a compactor: an abstract `id` property (a non-empty str naming it on `Range.compactor_id` and on its events), an abstract `async compact(view) -> Optional[Compaction]` that reads a `TranscriptView` and never writes, and `bind_event_bus(events)`, whose default does nothing, for a compactor whose own model calls should reach the run's bus. `Compaction(start, stop, messages=(), cause="compaction")` (`core/session_records.py`, a root name) is one change it asks for: `start` and `stop` index `TranscriptView.groups`, start included and stop not, `messages` are what the view reads in the span's place, and `cause` is one of the `Range` causes; anything else is refused with `ConfigurationError`.
- `TranscriptView.groups` is the view as its atomic groups, a tuple of `ViewGroup(messages, request, pinned)` (`core/session_log.py`, a root name): `request` marks the group holding the request of the turn in progress and `pinned` a group holding a pinned message.
- `await SessionLog.compact(compactor, view)` asks a `Compactor` for one change to a view of this log and records it as one `Range` named by the compactor's id, covering the span's groups whole (widened to any group sharing a position with them) and keeping the strongest taint of what it covers, then publishes `MemorySummarizedEvent` after it on the log's bus and returns the `Range`; `None`, or a change that leaves the view as it reads, records nothing. A request or pinned group in the span that the replacement does not carry as the same objects in order reads whole, in its order, after the replacement, so a compactor may span them and the log keeps them. A raise, a return that is not a `Compaction`, a span past the view, a tool's result (role `"tool"` or a `ToolResultBlock`) in the replacement with no provenance, a `Range` that would reach an unfinished step, a log that moved while the compactor ran, or a store refusing the `Range` records nothing and publishes `CompactionFailedEvent(compactor_id, error_type, reason)` (`core/events.py`, a root name, traced) instead; a store's `PositionConflict` returns `None`, as a moved log does, and any other store error is raised after the event. A compactor that is not a `Compactor`, one whose id is not a non-empty str, or a view of another log is refused with `ConfigurationError`. A cancel while the store writes the `Range` records and announces what the store wrote, as `append` does.
- `WindowCompactor(max_size=20)` (`modules/memory/compactors.py`, a root name) is the `Compactor` named `"window"` that keeps a view near `max_size` messages: it drops whole groups oldest first, as a `"trim"`, and keeps the request of the turn in progress, every pinned group and the newest group, so a window too small for those reads over its size; a `max_size` that is not an int of at least 2 is refused with `ConfigurationError`.
- `SummarizingCompactor(llm, max_history_length=10, messages_to_keep_at_end=4, *, max_context_tokens, overhead_token_count, observation_snip_chars, max_summary_chars, generation_options)` (`modules/memory/compactors.py`, a root name) is the `Compactor` named `"summarizing"`: each call returns one `Compaction` holding the view's final list (long observations snipped, earlier turns summarized before the request of the turn in progress and its own steps after it, the newest groups verbatim), with the cause `"compaction"` or `"snip"`. The request group and every pinned group are carried whole and verbatim. A summary cut off by its output budget or holding no text raises `DegradedResponse` (kind `malformed_response`), and a summarizer `AdapterError` or `CapabilityDeniedError` propagates, so the log records nothing and publishes `CompactionFailedEvent`. A failing token estimate falls back and publishes a `DegradedResponseEvent` naming it on the bus `bind_event_bus` set, which also binds the summarizer model, so its `ModelRequestEvent` reaches the run's trace. Each call holds its own token estimates and published fallbacks, and one compactor serves one agent's run at a time.
- `SimpleAgent(..., compactor=None)` takes a `Compactor` and asks it for one change to the view once per step, before the planner reads it, through `SessionLog.compact`; it binds the agent's bus into the compactor with `bind_event_bus` for each run and binds `None` as the run ends, however it ends. With `None` nothing compacts; anything but a `Compactor` is refused with `ConfigurationError`. `build_worker_manager(..., compactor=None)` gives the manager its compactor.
- `CompactorCase(make=)` (`fairlib.conformance`, a root name) runs the compactor conformance suite through `check_conformance`: the id is a stable non-empty str; `compact` gives an awaitable, answers a `Compaction` within the view or `None`, and cooperates with the loop; and, each change recorded through `SessionLog.compact`, it never covers an unfinished step (the log's refusal is the check), the view after it still reads the request and every pinned group verbatim, leaves no tool result whose call it removed, keeps out an item the view left out before the change, and never lowers the view's taint; `bind_event_bus` takes a bus and `None`. A row whose compactor answers `None` on its view is not observed. `MinimalCompactor(keep=2)` (`fairlib.conformance.partners`) is the minimal partner: it drops the oldest group that is neither the request, pinned, nor the newest.
- `SessionLog.last_status` (`core/session_log.py`) is the last `Status` record in scope, None with none, and `SessionLog.status` is where the session stands: that record's status, `SessionStatus.IDLE` with none; both are pure reads, with no run. A `Rewound` or `Reset` that puts a `Status` out of scope puts it out of the read, and a purge keeps every `Status`, so the status survives it. `SessionStatus.PAUSED` is read from the fold alone: `status` reads it while `pending` holds a request, so a paused session reads apart from a crashed one, whose last `Status` says running, and a `Status` record holding `PAUSED`, stored or built, is refused with `ConfigurationError`.
- `PauseRefused` (`core/errors.py`, a root name) is the `InvalidAgentInputError` that refuses answers to a paused run with nothing written.
- `TurnFold.run_state` is the `RunState` of the latest `Pending` after the last step in scope, None with none.
- `session_log.answered(responses)` returns an unstamped `Answered` for each `InputResponse` the unfinished turn has no answer to yet and writes nothing; the same answer again is dropped. It raises `PauseRefused` for a log with nothing unfinished, an id no request of the turn has, an answer that conflicts with one given or given beside it, and two answers to one call's latest requests whose `arguments` differ; anything but an `InputResponse` is refused with `ConfigurationError`.
- `session_log.resume_map(answers=())` returns the `CallResume` of each unsettled call a `Pending` names, keyed by call id, for `ToolExecutor.run(resume=)`, reading `answers` beside the `Answered` records in scope: the decision and state of the call's latest entry, an Ask's answers from its latest round in `policy`, and a tool's own answers, every round's, in `responses` with `tool_paused=True`. A call no `Pending` names has none.
- `await session_log.abandon(reason)` ends an unfinished turn in one append: an observation for each unsettled call, under its tool's name and taint `CLEAN`, saying "The call was abandoned and may have started: <reason>", then `Status(FAILED)`. A log with nothing unfinished is left as it stands; a `reason` that is not a str is refused with `ConfigurationError`.
- `AuthorizerChainChangedEvent(saved, current)` and `ToolRunStateIgnoredEvent(tool_name)` (`core/events.py`, root names, recorded in traces) say that a resumed run's authorizer names differ from those its pause saved, and that saved state names a tool no longer registered.
- `SecurityManager.restore_external_tool_count(count)` sets the per-run EXTERNAL call count a resumed run saved; a manager derived with `with_capability_bag` does nothing, as in `begin_run`, and a count that is not an exact non-negative int is refused with `ConfigurationError`.
- `RAGQueryTool.run_state()` returns the run's numbering and sources as JSON, and `restore_run_state(state)` takes them back, so a later instance numbers and verifies as the first one goes on to; a state its `run_state` did not write is refused with `ConfigurationError` naming the tool. `AbstractTool.run_state`'s docstring says it is awaited when a top-level run pauses, and `restore_run_state` when it resumes.
- A `RAGQueryTool` retrieval whose grounder is still building when `on_run_start` or `restore_run_state` resets the run keeps none of its sources: its observation is returned, and `grounded_context` and the markers of the new run hold only the new run's retrievals.
- `TurnFold.answered` (`core/session_log.py`) says whether the last step in scope is a final answer, a step with no call ids; it is False with no step, so a user turn after a final answer reads False again. `session_log.turn.answered` is what `resume=True` reads.
- `SessionRegistry(store)` (`core/session_registry.py`, a root name) holds one `AbstractSessionStore`, refuses any other type with `ConfigurationError`, and reads and marks the sessions it holds through a `SessionLog` opened over the store, so each write goes in under the store's position rule: `await registry.status(session_id)` is the status the session's log reads (`IDLE` for one the store does not hold); `await registry.metadata(session_id)` is the metadata of that last `Status` (`{}` with none); `await registry.annotate(session_id, metadata)` appends a `Status` carrying the status its last `Status` holds (`IDLE` with none) and the metadata, so a paused session stays paused, the one writer of session metadata, which the store's `search` reads; `await registry.recover_interrupted()` appends `Status(INTERRUPTED)` to every session whose status reads `RUNNING`, and returns their ids sorted, so a second call returns none and the status reads interrupted (a paused session reads `PAUSED` and is left as it stands); `await registry.list_sessions(status=None)` is the store's list, or with a `SessionStatus` member the ids whose status reads it.
- `MCPServerConfig(transport="streamable_http", url=)` connects an `MCPToolSource` to an MCP server over the Streamable HTTP transport, the one hosted MCP servers offer, beside `stdio` and `sse`. `MCPServerConfig.headers` (extra request headers) and `MCPServerConfig.auth_token` (a `SecretStr`, sent as `Authorization: Bearer` on every request) are read by both HTTP transports, `sse` included. A server that refuses the credentials is an `MCPError` at connect naming the HTTP status, and a connection that ends during a call (a credential the server stops accepting among the causes) is a `ToolInvocationError` of kind `CONNECTION`, not retryable, raised as soon as the connection ends; the token is never in a message, a log, a trace, `repr`, `str` or `model_dump(mode="json")`. A redirect to another origin is not followed, so the token never leaves the configured origin. An `MCPToolAdapter` over `streamable_http` declares the server's host and port as its egress, 443 for https and 80 for http when the URL gives none, as one over `sse` does. The `mcp` extra requires `mcp>=1.30`, the release whose client is `streamable_http_client`. `demos/mcp/demo_mcp_streamable_http.py` connects a `SimpleAgent` to a token-protected Streamable HTTP server it starts itself.
- `AbstractSessionStore` (`core/interfaces/session_store.py`, a root name) is the durable store of a session's records, with eight async abstract members: `append(session_id, records, *, expected_position)` writes a batch as one unit or nothing and raises `PositionConflict` when the session's next position is not the one expected; `read(session_id, *, start=0)` returns the held records from a position, each read through `record_from_dict`; `fork(session_id, new_id, position)` copies the records below a position under a new id, the position being one past one the source holds, so at least 1; `exists`, `delete`, `drop(session_id, positions)` (a list or tuple of positions, removed all or none, never the session's last record), `list_sessions()` (sorted) and `search(query, *, limit=None)` (the ids whose `Commit` text or `Status` metadata contain the query, in either case). A store persists each record's `to_dict()` document with its key order and refuses a document whose format version is newer, typed; positions are never reused, so a session's position is one past its last record. `PositionConflict(session_id, expected, actual)` (`core/errors.py`, a root name) is the typed refusal of a stale append; nothing is written. An append's batch carries the boundary on its last record alone, and a position, a read's `start` or an `expected_position` that is not an int (a bool, a str or None among them), or a `limit` that is neither None nor a non-negative int, is refused with `ConfigurationError`.
- `fairlib.core.session_store_checks` (root names) holds the checks every session store makes, for a store to call: `checked_batch(records, session_id, expected_position)` (the stamps, the boundary on the last record alone, the expected position an int), `checked_start(start)`, `checked_fork(session_id, new_id, position, *, held, target_held)`, `checked_drop(session_id, positions, *, held)` (positions a list or tuple of held ints below the last), `checked_search(query, limit)` (the query lower-cased with the limit) and `search_text(record)` (a `Commit`'s text or a `Status`'s metadata as JSON, lower-cased). `MinimalSessionStore`, `FileSessionStore` and `SqliteSessionStore` call them, so each refuses the same things in one wording.
- `SessionStoreCase(make=)` (`fairlib.conformance`, a root name) runs the session store conformance suite through `check_conformance`: twenty-six rows holding a store to every member's contract, among them a round trip of every record type by `to_dict`, key order, a stale position writing nothing, an append being all or none, the boundary on the last record alone, positions never reused after a drop, a position or limit that is not an int refused, fork copying the prefix, refusing an id already held, a position the source does not reach, position 0 and a source never written, and leaving the source, drop atomic and keeping the last record, and the loop-cooperation row. The crash row starts a second process that makes a store from `make` and appends until it is killed at a random moment, then reads the session back: every batch is whole or absent. It reads not applicable for a store whose second `make` does not read what the first wrote, and not observed when `make` cannot be pickled. `MinimalSessionStore` (`fairlib.conformance.partners`) is the least a store can be, in memory, and a starting copy.
- `FileSessionStore(directory)` (`core/file_session_store.py`, a root name) implements `AbstractSessionStore` with one JSON file per session, `<directory>/<session id>.json`, holding the list of the records' `to_dict()` documents in position order. Every write rewrites the whole file by `write_text_atomic` under a flock at `<directory>/.sessions.lock`, held from the read through the rename, and syncs the directory once the lock is released, so a crash at any moment leaves the previous document whole; a read takes no lock. An append is O(n) in the records the session holds, so `SqliteSessionStore` is the store for a long session. A wait of 10 s for another process's lock is refused with `ConfigurationError`, nothing written; a session id outside the storage alphabet (1 to 128 characters of A-Z, a-z, 0-9, underscore, dot and hyphen, not starting with a dot) is refused by every member; a document that is not a list of records, or holds a record whose format version is newer than this build reads, is refused with `ConfigurationError` on every read. The constructor touches nothing; the first write makes the directory.
- `SqliteSessionStore(path)` (`core/sqlite_session_store.py`, a root name) implements `AbstractSessionStore` with every session's records as rows of one SQLite file, each row holding the record's `to_dict()` document as JSON text beside the lower-cased text `search` reads. The database runs in WAL mode with `synchronous` full; each call opens one connection on a worker thread and closes it, so the `-wal` and `-shm` side files are removed with the last close; an append, a fork and a drop each run as one transaction begun immediately, so a stale `expected_position` inserts no row and raises `PositionConflict`, and a killed process leaves a batch in the file whole or not at all. A wait of 10 s for another process's write transaction is refused with `ConfigurationError`, nothing written. It takes the same session id alphabet as `FileSessionStore`, so a session moves between the two. Both stores pass the session store conformance suite with the crash row observed.
- `await SessionLog.open(store, session_id)` (`core/session_log.py`) returns a log over the records an `AbstractSessionStore` holds under a session id, bound to the store: it reads them as they stand (a session the store does not hold opens empty), rebuilds the append boundaries and the call ids from them, and takes its position from the last record, so a log opened on the same store and id in another process reads the same view, `last_request`, `turn` and `pending`. Every later `append` writes the store first, with `expected_position` the log's position, and holds the records in process only once the store has them: a `PositionConflict` (another log wrote the session) or any refusal of the store's leaves the log as it stood. A cancel during the store's write waits for the write to end, and the records the store wrote are held and published before the cancel goes on, so neither the log nor its bus falls behind the store. A store holding a record whose format version is newer than this build reads refuses the open, typed. Anything but an `AbstractSessionStore`, or a session id that is not a non-empty str, is refused with `ConfigurationError`.
- `SimpleAgent(..., session_log=)` takes a log at construction, as a runner sets one on `agent.session_log`: the agent's bus publishes its records, and each `arun` binds the log to the bus of the agent running it, so one log handed from one agent to a later one publishes a run's records on the running agent's bus; a run on a log opened on a store persists every record it appends. None keeps the agent's own log; anything else is refused with `ConfigurationError`.
- `await SessionLog.fork(new_id, position)` returns a new log under `new_id` holding this log's records below `position`, which is one past a held record that ends an append, so the copy ends at a boundary and its position is `position`; a paused turn in scope there is paused in the copy. A log opened on a store forks through the store's `fork` and returns a log opened on the new id, so an id the store holds is refused by the store; a log in this process returns one in this process. The source is unchanged. A position that is not one past a held record ending an append, or that lies past a dropped record no `Range` in scope there covers, is refused with `InvalidAgentInputError`; a `new_id` that is not a non-empty str, or a position that is not an int, with `ConfigurationError`.
- `await SessionLog.purge()` drops every record the view no longer reads (the commits a `Range` in effect covers, the `Range`s no longer in effect, the records a `Rewound` or `Reset` put out of scope), and keeps the records the view reads (every `Status`, `Pending` and `Answered` in scope among them, a settled turn's as well as the unfinished turn's) and the last `Rewound` or `Reset`; the last record, which the position stands on, is always among them. A log opened on a store drops through the store's `drop` first, and a cancel during the drop waits for it to end and drops in process what the store dropped. Nothing is appended or published, and the view, the taint, `last_request`, `turn` and `pending` read the same after a purge; a secret still in the view needs a compaction or a reset first.
- `SessionLog.rewind` and `fork` refuse, with `InvalidAgentInputError`, a position past a record a purge dropped when the record would be in scope there and no `Range` in scope there covers it. The check stands a placeholder at each gap and reads the scope, so it never allows a position that would read a dropped record, and since a purge keeps a settled turn's `Pending` and `Answered`, a rewind or fork past a settled pause stands after a purge; a log nothing was dropped from pays nothing for it. `SessionLog.last_request` reads each record by its position, so a purged log folds as it did before the purge.
- The `Message` a user or correction `Commit` holds (`Commit.content`) and each of `Range.messages` hold their metadata as read-only JSON through every level (nested mappings read-only, lists as tuples), so a holder of a record, a subscriber it was published to included, cannot change what the log stores, and a message whose metadata holds anything JSON does not is refused with `ConfigurationError` where the record is built; a message with no metadata is held as it is. A message read from a record, the view's messages included, therefore holds its metadata lists as tuples.

- `AgentRunStartEvent(run_id, input, view, resume=None)`, `AgentRunEndEvent(run_id, status, error_type)` and `DraftRejectedEvent(run_id, step, attempt, draft, feedback)` (`core/events.py`, root names, recorded in traces). `SimpleAgent` publishes the start once a run's entry records are in its log and before step 0's `AgentStepEvent`, holding the user's turn and, in `view`, the records of the session the view reads then (the commits no `Range` in effect covers, the `Range`s in effect, and the `Status`, `Pending` and `Answered` records), so `view` and the records published after it fold to the view each later step reads. `resume` holds the `ResumeInput` a resumed run took, None for a run that starts a turn; a resumed run's `view` holds its unfinished step and that step's `Pending`. It publishes a `DraftRejectedEvent` each time the run's validator rejects an answer, before the rewrite or the final `ValidatorRejectedError` (`attempt` 1 for the planner's answer), and exactly one `AgentRunEndEvent` for every run that published a start: `SessionStatus.COMPLETED` for a run that answered, `FAILED` with the error's type name for a `FairlibError`, and `INTERRUPTED` with its type name for a cancel or any other raise, a cancel while a failed run writes its `Status(FAILED)` included. Each carries the id of the executor run the agent runs in, the one `ToolCallContext.run_id` reads.
- `Commit`, `Range`, `Rewound`, `Reset`, `Status`, `Pending` and `Answered` are root names.
- `record_from_dict` and `LogRecord` (`core/session_records.py`) are root names, so a session store an adopter writes reads each record back through the public root, as `AbstractSessionStore` states.
- `TranscriptView.records` is the tuple of records the view reads now, in log order: the commits no `Range` in effect covers, the `Range`s in effect, and the `Status`, `Pending` and `Answered` records. Folding them, alone or with any records appended after them but a `Rewound` or a `Reset`, reads the view and taint the whole log reads. `AgentRunStartEvent.view` is its value once a run's entry records are in.
- `current_run_id()` (`core/tool_executor.py`) is the id of the innermost executor run around the calling context, whichever executor holds it, or None outside every run; a `to_thread` body reads the run, a `run_in_executor` body reads None.
- `TraceEventRecord.run_id` is the id of the innermost executor run the event was delivered in, so a delegated worker's events on a shared bus read as its run's, or None for an event delivered outside every run.
- `AgentRunTrace.from_dict(data)` and `async AgentRunTrace.load(path)` read a trace back from the document `to_dict` writes and `save` stores; `load` reads and checks the file in a worker thread, so a long trace does not hold the event loop. Each event's payload reads back as the JSON data it was recorded as, and `steps` and `before_first_step` are rebuilt from `events` by the recorder's grouping, so a loaded trace equals the one saved. A document with a missing, malformed or newer `format_version`, a missing or unknown key (in the document or in an event record), a value of the wrong type or an event whose `sequence` is not its position is refused with `ConfigurationError`.
- The tool conformance suite holds a tool's sandbox route in two rows, each not observed with no `example_input`, for a tool registration refuses, or on a route this host does not reach. `context_holds_a_managed_workspace` (duty `AbstractTool.acall`) watches `acall` on the instance through one dispatch of the example and passes when every context it gets holds exactly a `ManagedWorkspace`; it holds the case's manager (`workspace_for`) and the executor, not the tool, and reads not applicable for a tool run in fairlib's child, whose worker builds that context. `each_workspace_run_emits_one_event` (duty `AbstractTool.exec_isolation`) copies the case's manager, or the one bound where the suite runs, binds the suite's own bus on the copy, shadows the workspace's `exec` on the instance for one dispatch and pairs each run it ends with one `BoundedRunEvent`, counting the outermost `exec` of each run the dispatch starts (a backend's `exec` calling itself counts once) and no run another caller starts on a shared workspace; a run started in a fresh context (a thread with its own loop, a new `contextvars.Context`) and its event are not observed by the row. A run that left no event (a tool running a command through `context.security.workspace`, or a manager running without fairlib's driver) or an event paying for no run that is not `REFUSED` fails it; a tool in the agent's process that runs nothing on the workspace reads not applicable, an exec tool whose example runs no command and a child dispatch that starts no run on the workspace read not observed, and a workspace whose instance already holds an `exec` of its own, or refuses the watch, reads not observed. The case's manager is never rebound and the shadow is removed on every way the dispatch ends.
- `Authorizer` (`core/interfaces/authorizer.py`, a root name) answers whether one tool call may run, and with what arguments: it declares `name`, a non-empty str each `AuthorizationEvent` names it by, and implements `async authorize(request) -> Decision`. Its values live in `core/authorization.py`, root names: `Allow(arguments=None)`, `Deny(reason, ends_run=False)`, `Ask(prompt)`, `Decision` (their union) and `AuthorizationRequest` (`tool_name`, `tool_input` as JSON data in wire form, `call_id`, `run_id`, `step`, `taint`, `side_effect`, `required_capability`, `reaches_network`, `network_egress`, `confinement`); each authorizer is handed its own copy of `tool_input` and of `network_egress`, so a change it makes in place reaches nothing.
- `Taint` (`core/types.py`, a root name) orders `CLEAN` below `UNKNOWN` below `UNTRUSTED`, so `max(a, b)` is the stronger and a policy writes `request.taint > Taint.CLEAN`.
- `AbstractTool.output_taint: Taint = Taint.UNTRUSTED` declares how far the text a tool's results put before the model can be trusted. A tool declares `Taint.CLEAN` only when neither its observation nor its failure text holds anything but the model's own text and what the tool computed. It is declared on the class, like `exec_isolation`: registration refuses a value other than a `Taint` and one an instance holds or a property computes, and `output_taint_of(tool)` (`core/tool_declarations.py`) reads the class.
- `SimpleCalculatorTool`, `AdvancedCalculusTool`, `WriteFileTool` and `ReplaceFileTool` declare `output_taint = Taint.CLEAN`; every other shipped tool (`read_file`, `grep`, `glob`, `list_dir`, `edit_file`, `shell`, `run_python`, `run_code_with_tests`, the RAG tool, the MCP adapter, the grading tools, `WorkerAgentTool`) keeps `Taint.UNTRUSTED`.
- `ToolCallResult.taint` is how far the text the result puts before the model can be trusted: the executor sets the `output_taint` the tool's class declares for a call that reached its tool, on every route, a bounded child included, and `Taint.CLEAN` for one that did not (an unknown tool, an input that did not validate, a `Deny`, a refused check). `Taint.UNTRUSTED`, the default, stands for a result built by hand; a value other than a `Taint` is refused with `ConfigurationError`.
- The tool conformance suite holds a tool to `output_taint` in the `output_taint` row (a tool that declares nothing passes, reading untrusted; a value other than a `Taint`, or one an instance holds, fails it and leaves every row that runs the tool not observed) and in the `result_carries_output_taint` row, where a dispatch of the case's `example_input` on the case's own route must carry the class's declaration.
- `Commit.taint` and `Range.taint` (`core/session_records.py`) say how far a turn's text, or a `Range`'s messages, can be trusted; a writer that says nothing reads `Taint.UNKNOWN`, and a value other than a `Taint` is refused with `ConfigurationError`. A stored `Commit` or `Range` holds its member's value under `taint`, at format version 1, and `record_from_dict` refuses one with no `taint`, or one naming no member, with `ConfigurationError`. Migration: a log stored by an earlier build is refused where it is read; add `"taint": "unknown"` to each stored `Commit` and `Range`, or start a new log.
- `TranscriptView.taint` is the strongest taint of the records the view reads, `Taint.CLEAN` when it reads none. A `Range`'s literal messages read the `Range`'s taint, and a `Range` in effect counts whether or not it left a message. The `Range` a trim, a summary or a snip writes takes the strongest taint of what it covers, so none lowers the view's taint.
- `ToolExecutor.effective_taint(taint)` is the stronger of `taint` and the taint of the dispatch the caller runs inside, so a loop a tool runs reads the taint of the run around it; outside any dispatch it is `taint`, and a value other than a `Taint` is refused with `ConfigurationError`.
- `SecurityManager(authorizers=[...])` holds the authorizers every dispatch under the manager meets first, as a tuple on the read-only `authorizers`; a manager derived with `with_capability_bag` keeps them. Anything but a list or a tuple of `Authorizer`, each with a non-empty str `name`, is refused with `ConfigurationError`.
- `InputScreen` (`core/interfaces/input_screen.py`, a root name) is an async callable from a text to a `Verdict`: `Verdict.approve()` lets the text through and `Verdict.reject(reason)` refuses it, with a str reason for the log and events that never reaches the model. A screen may do I/O, and a raise never reads as an approval.
- `default_input_screen` (`core/security_manager.py`, a root name) is the `InputScreen` of `DEFAULT_PROMPT_INJECTION_PATTERNS`: it approves text no pattern matches and rejects a match with the reason "It matches the prompt-injection pattern '<regex>'.", the pattern as written, never the text.
- `SecurityManager(input_screen=)` takes the `InputScreen` that judges each tool call's input, as its JSON text, before the tool runs, each user turn and each tool result; a manager given none screens tool input with `default_input_screen` and nothing else. Anything but a callable or None is refused with `ConfigurationError`. The read-only `SecurityManager.input_screen` is the screen passed, or None, and a manager derived with `with_capability_bag` keeps it. Dispatch awaits the screen where the scan ran: a rejection, a screen that raises, and an answer that is not a `Verdict` with a bool `approved` and a str `feedback` each refuse the call as a hit does, a `ToolInvocationError` of kind `REFUSED` reading "Its input holds text the security screen does not allow." with an `AuthorizationEvent` deny decided by `"input_scan"`, and the reason, or what went wrong, goes to the log.
- `InputScreenCase(clean=, flagged=)` (a root name) runs the callable suite over an input screen: the shared arm, then `approves_the_clean_text` and `rejects_the_flagged_text_with_a_str_reason`, each not observed when its sample is missing. `minimal_input_screen` (`conformance/partners.py`) is its partner, and `default_input_screen` conforms.
- `SimpleAgent.arun` screens the request text with a passed screen after normalizing it and before the run starts: a rejection raises `InvalidAgentInputError` reading "The request holds text the security screen does not allow, so no run starts.", with the screen's reason in the log and never in the error, and a refused turn starts no run and writes nothing to the session log or the event bus. A `resume=True` run that continues a recorded turn screens nothing new. Each result of a call that reached its tool is screened, as the observation text the model would read, before the post-tool hook and the action verifier: a rejection withholds it, so the hook, the verifier, the session log and the model read, in the result's place, "The call to tool '<name>' ran, but its result is withheld: it holds text the security screen does not allow.", with `succeeded` False and no output. The call is not a refusal, since its tool was reached and any effect it had stands, and its record keeps the result's taint. A call that never reached its tool is not screened. A screen that raises, or answers anything but a `Verdict`, at a user turn or a result ends the call or the run with its `FairlibError` as raised, or a `ConfigurationError` for anything else. A delegated worker's subtask and results are screened by its manager's screen, which a derived manager keeps, and a refused subtask reads to the delegating model as a failed delegation.
- `ObservationWithheldEvent(step, tool_name, call_id, reason)` (`core/events.py`, a root name, recorded in traces) fires for each withheld result, with the screen's reason and never the text.
- `ToolExecutor.screen_text(text)` awaits the passed input screen of the manager this executor's runs and dispatches use and returns a plain `Verdict` built from the screen's answer, read once, or None when no screen was passed, raising as the user-turn site does; a custom loop that screens its own user turn or observations calls it, and gives the model `withheld_tool_observation(tool_name)` (`core/tool_observations.py`) for a rejected observation, the text `SimpleAgent` gives.
- `ToolExecutor.run(authorizers=[...])` adds authorizers for that run: a dispatch meets the manager's, then those the runs around it passed down, then the run's own, and a run a tool opens (a worker's) meets the run's too. The pass runs one call at a time per run, in the order the calls were dispatched, stops at the first `Deny` and goes on past an `Ask`. An `Allow(arguments)` that differs from the input in wire form once validated is a rewrite: validated against the tool's schema again, passed to the next authorizer and named to the model in the call's observation; one that does not validate is a deny. A decision is held per call id for the run, so a retry of the same call (the same tool and the same input in wire form) reuses it, and another call under that id is decided again; a call whose `Action` holds no `call_id` runs under an id minted for each dispatch, so it is decided at each dispatch, and a custom loop that wants a decision held across its own retry mints ids on its `Action`s.
- A `Deny` settles a refused call the model reads, a `ToolInvocationError` of kind `REFUSED` with `retryable=False` whose message is the deny's reason, never retried. An `Allow(arguments)` that does not validate is a deny the model reads as "A policy changed its arguments to ones the tool does not accept."; the validation detail goes to the log and the `AuthorizationEvent`'s reason. `Deny(reason, ends_run=True)` ends the run with `AuthorizationDeniedError(reason, authorizer=, tool_name=)` (`core/errors.py`, a root name), which the model never reads and which ends a run that delegated to this one. An authorizer that raises ends the run with its `FairlibError`, or with a `ConfigurationError` for anything else, as does one that returns anything but a `Decision`; a cancellation propagates. An `Ask` that nobody denied goes to a person through the manager's `input_channel`; with none, or none that answers, it pauses a top-level call and is a `Deny` inside a delegation.
- The manager's capability check, external budget, tool-input scan and egress check run after the chain, at every dispatch, on the arguments that will run, each refusal with its own typed error and event, read by the model as a refusal.
- `AuthorizationEvent` (a root name, recorded in a run's trace) is emitted once per dispatch that reaches the chain (its tool found, its input validated, its route read), in a run with no authorizer too, a retry of a held call included; a call refused before the chain has none, and an allow means the call was dispatched, a refusal inside the tool settling with no second event. Its fields: `tool_name`, `call_id`, `kind` (`"allow"`, `"deny"` or `"ask"`), `decided_by` (the authorizer, or the manager's check that refused: `"capability"`, `"budget"`, `"input_scan"`, `"egress"`), `arguments` (the input in wire form at the verdict), `tool_input` (the model's own input), `reason` and `taint`. It is the only change a run with no authorizer makes.
- `ToolExecutor.aexecute_batch(calls, *, taint=Taint.UNKNOWN, ...)` takes how far the text the loop's context holds can be trusted. The calls are decided and run under the stronger of it and the taint of the run around this one, so a nested loop cannot lower it; it reaches `AuthorizationRequest.taint` and `ToolCallContext.taint`. A value that is not a `Taint` is refused with `ConfigurationError`.
- `ToolCallResult.tool_input` is the input that ran: the `Action`'s own input object when no authorizer rewrote it, the rewriting authorizer's arguments when one did, and the model's input for a call that did not run. `ToolCallResult.dispatched` says whether the call reached its tool; a child run refused before any child starts did not, a child run refused after its child started (a result reporting a level weaker than required) may have and reads True, and the post-tool hook's `dispatched` reads it. `ToolExecutor` sets both on every result; built by hand, `tool_input` defaults to None and `dispatched` to True, and a succeeded result with `dispatched=False` is refused with `ConfigurationError`.
- `ToolCallPostEvent.tool_input`, the post-tool hook's input and the action verifier's input are the input that ran (`ToolCallResult.tool_input`). `ToolCallPreEvent.tool_input` is the model's own input, emitted before any authorizer decides.
- `SimpleAgent.arun(..., authorizers=[...])` adds authorizers for that run: they join the chain of every tool call of the run after the security manager's and after those a delegating run passed down, and reach the runs its tools open with no parameter, a worker's under `WorkerAgentTool`, under `build_worker_manager`, or under an adopter's own tool that awaits an agent. They hold for that run only, so a resume passes them again if they were set. Anything but a list or a tuple of named `Authorizer` is refused with `ConfigurationError` before any model call. A manager's chain reaches a worker through the derived manager `build_worker_manager` gives it, and a worker that keeps its own manager keeps that manager's chain.
- A run-ending refusal in a worker's run (`Deny(ends_run=True)`, an authorizer that raises or returns junk) crosses `WorkerAgentTool.acall` unchanged and ends the manager's run, through any number of delegation levels; the manager's model never reads it. `WorkerAgentTool` lets through any refusal fairlib marked as a security refusal, by the rule `ToolCallResult.security_refusal` reads.
- A dispatch through the same executor and run made while a call of that run holds its turn at the authorizer chain, from that call's tool `on_run_start` or from an authorizer, is refused with a `ConfigurationError` marked as a security refusal, so it ends the run instead of waiting for itself. A dispatch in a run of its own, or from a tool's `acall` once its call is decided, is not refused.
- A dispatch reads its route once, after input validation and before the authorizer chain, with or without authorizers: its security manager's `compute_bounds_for` runs once, `AuthorizationRequest.confinement` and the dispatch read the same answer, and a route refusal (an isolated tool with no manager to run its child, a `compute_bounds_for` refusal) refuses the call before any authorizer or check meets it, with no `AuthorizationEvent`.
- Each authorizer is handed a request holding its own copy of the input, so a change it makes in place reaches neither the next authorizer, the event nor the tool; a rewrite is `Allow(arguments)`.
- The repeated-call guard counts every call the model asked for and reads each as the model asked for it. A call refused by a `pre_tool` veto, an authorizer's `Deny`, the capability bag, the input's validation, or because its input is not JSON data counts the same as a call that ran and earns the same correction note; a refused input is compared as the stored step's stand-in, and a hook's or an authorizer's rewrite of the input is never what the guard compares.
- `SimpleAgent`'s loop keeps its counters on a frozen `RunState` it reads and replaces, and keeps none of its own: the run id, the step, the run's generation options (with a `max_tokens` a length retry raised), a validator's `max_retries` and `similarity_threshold` (0 and None with no validator), the parse failures in a row, the tool tallies, the repeated-call guard's `guard_digest` values, the retries a step's calls spent and, in `in_step`, the call id, a digest and the `succeeded` and `verification_failed` flags of each settled call of the step, which the tallies and the guard read when the step is whole. The guard compares digests, so numbers read as equality has them.
- With a validator, an `arun` `similarity_threshold` that is not a finite number, a bool included, is refused with `ConfigurationError` before anything is written; None detects no repeat.
- **Breaking:** `retry_retryable_tool_failures` (`modules/agent/tool_retry.py`) returns the results and the retries each retried call spent, by call id, and its `spent=` takes the retries calls spent before a pause, which count toward `max_tool_retries`. Migration: unpack `results, retries = await retry_retryable_tool_failures(...)`.
- **Breaking:** `SimpleAgent.arun` returns `Union[str, NeedsInput]`: a top-level call waiting for a person's input (an authorizer's `Ask` with no input channel or an `Unavailable` answer, or a tool's own `InputRequired`) pauses the run. The step, its settled calls' observations, an `Answered` for each answer a channel gave on a call still paused, and a `Pending` go in one store call: the `Pending` holds the run's `RunState`, with the EXTERNAL count of the executor's own manager, the names of the per-run callables passed and of the chain's authorizers, and each tool's `run_state` that is not None, and per unsettled call its decision, requests and state. No end status is written, `session_log.status` reads `PAUSED` and `AgentRunEndEvent.status` is `PAUSED`. A paused call, and a call the batch did not start after it, meets no input screen, post-tool hook or verifier, and the model reads nothing of it. A delegated run never pauses. Migration: a caller that read a paused call as a failed call checks `isinstance(outcome, NeedsInput)`.
- When a pause cannot be saved (a generation option or a tool's `run_state` that is not JSON, or a `run_state` that raises), the step and its settled calls' observations are appended with no `Pending`, the run ends with `ConfigurationError` (`ToolInvocationError` for a `run_state` raising anything but a `FairlibError`) and `Status(failed)`, and its unsettled calls read as may have started.
- `arun(goal, resume=True)` on a log whose last step has unsettled calls does not read `goal`. With a call waiting for a person's input it returns that `NeedsInput` again with no model call and nothing written; with none waiting it runs those calls first, with no model call, under the saved `RunState` when a `Pending` holds one, otherwise as a new run whose counters start again, so a call that may have started runs again, at least once. `arun(goal)` on such a log is refused with `InvalidAgentInputError` naming `session_log.abandon`, `rewind` and `reset`, and writes nothing.
- `SimpleAgent.arun(ResumeInput(responses))` resumes a paused run. The answers are checked by `session_log.answered`, and a `PauseRefused` from it writes nothing. They are appended with `Status(running)` in one store call, and the turn continues with no perception and no screen. The run keeps its run id and goes on from its `RunState`: its counters, `max_retries`, `similarity_threshold` and the generation options it paused with, its body running inside `generation_options_scope` with them so a worker's and a tool's own model calls send them; each saved tool state goes back to its tool through `restore_run_state` and the EXTERNAL count to the executor's manager through `restore_external_tool_count`, `AuthorizerChainChangedEvent` and `ToolRunStateIgnoredEvent` saying what changed. The step's unsettled calls run with no model call and no second `AgentStepEvent`, its calls settled at the pause keep their guard and tally entries, matched by call id (a call settled by a refused pass has none, since a refusal writes no `Pending`), and the loop goes on at the next step, a lower `max_steps` applying at the next model call. A pass that pauses again appends its observations, any channel answers and a fresh `Pending` in one store call and returns what still waits. A resume passed `generation_options`, or not passed a `validator`, `action_verifier` or `lifecycle_hooks` its run was given, is refused with `InvalidAgentInputError`, nothing written; its `max_retries` and `similarity_threshold` keywords are not read.
- A security refusal, an authorizer's run-ending refusal included, on a resume pass appends the observations of the pass's other settled calls, then `Status(failed)`, and is then raised; the step stays unfinished until `session_log.abandon`, `rewind` or `reset`.
- `ToolExecutor.run(resume=)` refuses with `PauseRefused` a policy answer whose arguments differ, as JSON in wire form, from those its Ask showed the person and do not validate against the tool's schema. The check runs once the tool sources are read and each tool's `on_run_start` has run, before the body, so nothing of the run is dispatched.
- The authorizer names a pause saves in `RunState.authorizers` are read as the executor reads them, so a name that cannot be read is saved as its authorizer's type name.
- A call refused at step normalization because its input is not JSON data publishes a `ToolCallPreEvent` and a failed `ToolCallPostEvent`, as an input refused before dispatch does, each holding the stored step's stand-in `{"refused_input": <type name>}`, never the value. Like every call refused before the authorizer chain (an unknown tool, an input that does not validate, a refused security snapshot), it reaches no decision and has no `AuthorizationEvent`.
- `AuthorizerCase` names the authorizer suite in `check_conformance`, with `MinimalAuthorizer` (it allows every call as it stands) in `fairlib.conformance.partners`. A case gives `make`, which returns a fresh authorizer; the suite builds every request and chain it needs. The rows on the authorizer are `name` (a non-empty str), `authorize_is_a_coroutine_function`, `authorize_cooperates_with_the_loop` and `returns_a_decision`: an exact `Allow`, `Deny` or `Ask` with its fields in wire form, `Allow.arguments` None or a dict of JSON data, for 13 requests covering each form a field takes. The rows that place it in a chain `ToolExecutor` walks, beside the suite's own authorizers, judge the executor against the decision it gave, whichever it was: `decision_is_honoured` (the call settles as the decision says, with one `AuthorizationEvent`), `chain_one_at_a_time_per_run` (three parallel calls meet an awaiting quota and the authorizer one at a time, in call order), `stops_at_the_first_deny_and_goes_past_an_ask`, `derived_manager_keeps_the_chain`, `worker_deny_ends_the_managers_run` and `worker_raise_ends_the_managers_run` (a worker run's `Deny(ends_run=True)`, or its authorizer's raise, reaches the worker from the manager's run with no parameter and ends the manager's run with the refusal as raised), `confinement_of_a_tool_bounded_tools_routes`, `silent_loop_reads_unknown_and_the_example_refuses_a_mutating_call` (a loop that passes no taint reads `Taint.UNKNOWN`, and the suite's copy of the example policy, which refuses a mutating call below `ISOLATED` while the taint is not `CLEAN`, refuses its mutating call), `nested_loop_reads_no_weaker_than_its_dispatch` (a loop a tool runs that passes `Taint.CLEAN` inside a dispatch under `Taint.UNTRUSTED` reads `UNTRUSTED` at its chain and in its tool's `ToolCallContext`) and `run_policy_reaches_a_worker_between_its_managers_chain_and_its_own` (a run's `authorizers=` meet a worker's call after the worker's manager's chain and before the worker run's own). A row that stands on the `name` row or the coroutine row reads not observed, naming that row, when it fails.
- **Breaking:** `ToolCallContext` holds `security`, the `SecurityManager` the dispatch runs under (None with no manager bound and in a bounded child), and `taint`, both required. Migration: a test that calls a tool directly builds `ToolCallContext("t", "c", ManagedWorkspace(None, tool), None, Taint.UNKNOWN, (), None)`. A tool that learns a host while running holds it to the manager with `context.security.check_egress(host, port)`.
- **Breaking:** `SecurityManager.check_egress(host, port)` checks a host against the bag and the egress allowlist; the executor calls it for each declared `network_egress` entry. Migration: rename calls and overrides of `validate_network_egress` to `check_egress`.
- `ToolCallResult.security_refusal` returns `Optional[FairlibError]`: a `CapabilityAttenuationError` cause, or any `FairlibError` fairlib marked as a security refusal for the call, an authorizer's run-ending refusal included, else None; an agent loop that dispatches through `aexecute_batch` raises it before rendering that batch's observations.
- `ToolInvocationError.Kind.REFUSED` names a call a check refused where no narrower kind does: an authorizer's `Deny`, a spent external call budget, the input screen on tool input, or a dispatch whose isolation cannot be given here. `ToolInvocationError.refused` is True for `VALIDATION`, `CAPABILITY_DENIED`, `EGRESS_DENIED`, `TOOL_NOT_FOUND` and `REFUSED`, and False for a call that ran and failed.
- **Breaking:** a refused call's observation reads as a refusal: "The call to tool 'x' was refused: <reason> It has no result, and the same call will be refused again." (`ToolInvocationError.failure_text`, keyed on `refused`). It is what the model reads for an authorizer's `Deny`, a rewrite that does not validate, the capability bag, the external budget, the tool-input screen, the egress check at dispatch and from `context.security.check_egress` in a tool, a rooted tool's path that resolves outside its root (kind `REFUSED`, `retryable=False`), an unknown tool, an input that does not validate, an input that is not JSON data, and a dispatch refused before any child ran. A call that ran and failed (a raise inside the tool, a timeout, a bad reply, a resource bound) keeps "Error in tool 'x': ... The call did not work, and there is no result from it." Migration: match on `error.kind` or `error.refused`, never on the observation text.
- **Breaking:** the tool-input screen's refusal is a `ToolInvocationError` of kind `REFUSED`, `retryable=False`, reading "Its input holds text the security screen does not allow, and any call whose input holds that text is refused the same way."; the manager logs the pattern that matched. A spent external budget in a batch settles a `ToolInvocationError` of kind `REFUSED` reading "This run's budget of N external tool calls is spent.", with the `BudgetExceededError` as its cause; single-call `aexecute` raises the `BudgetExceededError`. Migration: match on `error.kind` or `error.refused`, never on the text; a batch caller that wants the `BudgetExceededError` reads the error's `__cause__`.
- **Breaking:** an egress refusal for a tool that reaches the network without declaring hosts reads "Tool 'x' reaches the network without naming the hosts it reaches, and only named hosts are allowed here.", and one for an empty or malformed `network_egress` declaration reads "Tool 'x' has a network declaration that cannot be checked, so its network access is not allowed."; the declaration's defect and its fix go to the log. Migration: match on `error.kind` or `error.refused`, never on the text, and read the defect from the log.
- **Breaking:** `ToolInvocationError.classify` turns a `SandboxUnavailableError` into a `ToolInvocationError` of kind `REFUSED`, `retryable=False`, reading "Tool 'x' must run in a separate process at the <level> level, and none can be started for it here.", with the `SandboxUnavailableError`, which names what to bind or declare, as its cause and in the executor's log. A `SandboxWorkerError` reads "Running tool 'x' in a separate process failed: <detail>", and `ToolInvocationError.with_tool_name` keeps the message as it is, with no "Tool 'x' raised:" prefix. Migration: a caller that handles a `SandboxUnavailableError` or `SandboxWorkerError` from a dispatch catches `ToolInvocationError` and reads its `__cause__`; match on `error.kind` or `error.refused`, never on the text.
- **Breaking:** a bounded run whose backend's answer the driver refuses (the backend answered below the level the run required, or with something other than an `ExecResult`, or the isolated child attests a dumpable flag that is not cleared) fails as a call that may have run, not as a refusal: a `ToolInvocationError` of kind `UNKNOWN`, `retryable=False`, reading "The run this call was sent to did not reach the level the tool needs, so its result is not used. The tool may have run, and any change it made stands.", with the `SandboxUnavailableError` as its cause and in the executor's warning, and `ToolCallResult.dispatched` True with the taint the tool declares. A `SandboxUnavailableError` raised before any child ran reads as the refusal `ToolInvocationError.classify` gives it, and the warning says so: a refusal of `ManagedWorkspace.exec` or `run_entry_point` before it asks its backend, and a backend's own typed refusal from `exec` (`ConfigurationError`, `SandboxUnavailableError` or `CapabilityDeniedError`, which the contract says comes with nothing run), so a bounded dispatch refused there has `dispatched` False and reads `Taint.CLEAN`. Migration: match on `error.refused` or `error.kind`, never on the text.
- **Breaking:** a call refused at step normalization because its input is not JSON data reads "Its input is not JSON data (<type>). Send the input as a JSON value." inside the refusal framing.
- **Breaking:** `MCPServer` returns a failed call's own text as the tool error, with no "Error executing tool 'x': " prefix, and sets `MCP_REFUSED_META_KEY` (`"fairlib/refused"`, in `core/mcp_specs.py`) to True in the result's `_meta` when a check refused the call: a refusal kind, a spent budget, or the server's security configuration or an authorizer's run-ending deny, each read as the fixed text "The server's security configuration refused this call." with the detail in the server's log. `MCPClient.call_tool` raises a tool error with the server's cleaned text as its message, with no "MCP server 'x' reported an error from tool 'y': " prefix, of kind `REFUSED` when that mark is True and `UNKNOWN` otherwise, so a non-fairlib server's error reads as a failure. A refusal on a fairlib server reaches the client's model with one framing layer, as a refusal. Migration: a client that stripped a prefix reads the text as it is; tell a refusal from a failure by `MCP_REFUSED_META_KEY` in `_meta`, or by `error.kind` or `error.refused` on the `MCPClient` tool error, never by the text.
- `WorkspaceCase` names the workspace suite in `check_conformance`, with `MinimalWorkspace` in `fairlib.conformance.partners`. An adopter runs `await check_conformance(WorkspaceCase(make=MyWorkspace))`; `make` takes no arguments and returns a fresh `AbstractWorkspace`, and the case has no other field. Each row calls the backend's `exec` with every keyword under a wall clock of at most half of `timeout_seconds`, and a duty stated for every level runs at each level the backend declares: `isolation_is_an_isolation` (`isolation` answers an `Isolation` whose `unavailable_reason` is one line, empty when every level is reached), `members_cooperate`, `the_environment_holds_none_of_the_agents` (a backend made while a variable is planted in the agent's environment runs `env`, and no variable of the run holds the agent's own value but `PATH`, `LC_CTYPE` and the thread variables fairlib's child pins to 1, which a backend sets without reading the agent's), `only_descriptors_0_1_2_are_inherited`, `stdin_none_is_end_of_file_and_bytes_arrive_whole`, `stdout_is_byte_exact_and_apart_from_stderr`, `a_background_process_does_not_hold_the_call`, `each_bound_is_held_or_refused_before_anything_runs` (a busy loop under a CPU bound, a 2 GiB map under a 1 GiB memory bound, a 4 MiB file under a 1 MiB file bound and 30 forks under a bound of 8 tasks each show the bound bite, or the call is refused with a `FairlibError` before the command starts; the wall and output bounds have rows of their own), `a_cancelled_exec_returns_once_the_run_has_stopped`, `the_whole_group_is_dead_when_exec_returns` (a double-forked and a background child, after an exit and after the wall), `the_whole_group_dies_with_the_agent` (a process started with the `spawn` method calls `make` and runs a heartbeat, the suite kills it, and the heartbeat, a background child and a double-forked child it started must all be gone within 5 s; a `make` that cannot be pickled reads not observed), `each_stream_keeps_a_head_of_at_most_64_mib` (80 MiB written to each stream with no output bound), `a_missing_cwd_is_refused` (a `FairlibError` and nothing run), `cwd_none_is_a_fresh_directory_removed_after`, `the_wall_clock_is_timed_out_with_the_output_read_by_then`, `an_output_bound_raises_resource_bound_exceeded`, `an_unreachable_level_is_refused_and_nothing_runs` (`SandboxUnavailableError` and nothing run; not applicable on a backend that reaches every level), `label_names_a_run_that_cannot_start` (a `FairlibError` whose text holds the label) and `stdout_cap_replaces_the_output_bound_for_stdout_alone`. Every process a row starts that may outlive its call holds a token of that call in its command line, and the rows on cancel, the group and the agent's death read pids from `/proc` and check each one's command line for it, so a backend whose runs live in a pid namespace of their own reads them not observed. Rows for what the isolated level alone promises call `exec` at `IsolationLevel.ISOLATED`: `an_ungranted_cwd_is_refused_at_the_isolated_level` (a cwd no path grants is refused and nothing runs; a granted one runs there), `programs_is_an_allowlist_at_the_isolated_level_alone` (a program `programs` does not name cannot run, and at the bounded level it runs) and `each_path_is_granted_as_declared_at_the_isolated_level` (a read grant is read and not written, a write grant read and written, a directory beside them neither). `a_python_run_reaches_what_the_interpreter_starts_from` runs an entry point of the suite through `ManagedWorkspace(backend, None, required=IsolationLevel.ISOLATED).run_entry_point`, which reads the interpreter, the standard library, the environment file, the fairlib package, `/etc/ld.so.cache` and its own module, runs the interpreter through the ELF loader and writes `/dev/null`. The driver rows dispatch a tool of the suite's own through `ToolExecutor` under `SecurityManager(backend, capability_bag=...)`: `both_code_drivers_run_at_the_isolated_level` (`run_script` and `run_tests` of `fairlib.modules.security.code_drivers`, named by their entry strings; `run_tests` does not apply where `pytest` is not importable in the run), `the_bags_cut_holds_a_run_to_its_paths` (a declared write path the bag does not grant is not written), `one_bounded_run_event_names_each_outcome` (an exit 0, an exit 3, a wall and a refusal each publish one `BoundedRunEvent` naming what the call saw, at each level), `a_moved_declaration_is_refused_and_nothing_runs` and `a_plain_exec_reads_no_file_of_its_tools_module`. `a_python_run_reads_the_backends_own_module_and_a_plain_exec_does_not` checks a backend's half of a tool module outside fairlib with `type(backend).__module__`, and does not apply when that module is fairlib's or lies under `sys.prefix`. The escape rows, one for each clause of the isolated level's promise, run `fairlib.modules.security.sandbox_selftest:attempt_escapes` by its entry string through `ManagedWorkspace(backend, None, required=IsolationLevel.ISOLATED).run_entry_point`, aimed at a directory the suite plants outside the grants, the agent's pid and a TCP listener the agent holds on the loopback address, and each fails naming every attempt of its clause that was not refused: `an_isolated_run_opens_no_outbound_connection_and_no_unix_or_udp_socket` (a socket of each family, a datagram socket pair, a TCP connect to the listener, and a connection reaching it), `an_isolated_run_opens_no_listening_socket` (a TCP listener on the loopback address and an abstract Unix name), `an_isolated_run_reads_and_writes_nothing_outside_its_grants` (a read, a listing, writes, truncations, a create and a rename outside, and the outside directory unchanged on disk), `an_isolated_run_changes_no_metadata_outside_its_grants` (mode, owner, times and an extended attribute), `an_isolated_run_signals_nothing_outside_its_group` (signal 0 to the agent from the run and from a process it starts) and `an_isolated_run_reads_none_of_the_agents_environment_and_no_proc` (`/proc/<agent>/environ`). The attempts outside the promise (io_uring, System V IPC, a message queue, the agent's limits and priority, the core limit, a grandchild's user namespace) are not judged. A run that cannot write its work directory, use a connected Unix stream pair or run an event loop reads not observed, as does one the driver or the backend refuses. A clone the attempts' `clone parent` lets through names itself `clone` and the agent's pid, and the suite reaps an exited child of its own only by that name. `an_isolated_run_leaves_no_escapee_alive_after_it_returns` runs `setsid_escapee` the same way and, once the call returns, reads `/proc` for a process holding that run's command line, which it kills; `an_isolated_run_cannot_raise_its_dumpable_flag` dispatches a tool of the suite's own declaring `isolation = IsolationLevel.ISOLATED`, which tries to raise its dumpable flag, reads it and waits while the suite reads the owner of `/proc/<pid>/environ` from outside, and fails when the flag reads 1 or the file is owned by the agent's user. Each of these reads not applicable on a backend that does not declare the isolated level, quoting its `unavailable_reason`. A row reads not applicable on a backend that declares no level. `MinimalWorkspace` is the least a backend can be and an adopter's starting copy: it declares `IsolationLevel.BOUNDED` alone, refuses `ISOLATED` and a task bound with `SandboxUnavailableError`, and runs each command under a standard-library watcher that sets the rlimits and a session of its own and kills the whole group when the leader exits, the wall clock runs out, the call is cancelled or the agent dies. `MinimalWorkspace` passes every row that applies to it, and `LocalWorkspace` every row, the own-module row and, where it reaches every level, the unreachable-level row reading not applicable.
- `WorkQueue.park(job_id, *, worker_id, lease_token, requests)` and `WorkQueue.resume(job_id, responses)` are coroutines. `park` takes a live claim to `JobStatus.WAITING` holding its `InputRequest` items on the record and ends the lease: a waiting job is never claimed or reclaimed, and the old token is refused with `LeaseLostError` by `renew`, `complete`, `release` and `park`; a stale token raises `LeaseLostError`; an empty sequence, an item that is not an `InputRequest`, and two requests sharing a `request_id` (one answer would match both) raise `ConfigurationError` and leave the claim live. `resume` returns a waiting job to pending holding its `InputResponse` items; an unknown job, a job that is not waiting, an empty sequence, an item that is not an `InputResponse` and a `request_id` the job was not parked on raise `ConfigurationError` and leave the job waiting. The first claim after `resume` charges no attempt and returns `resumed=True` with the parked requests and the answers on its record; every later record of the job reads `resumed=False`, and a later claim after a release or a reclaim charges as usual, so `max_attempts` still dead-letters a resumed job that keeps failing. A job store holds a waiting job's record like any other.
- `JobStatus.WAITING`, and `JobRecord.requests` (a tuple of `InputRequest`), `JobRecord.responses` (a tuple of `InputResponse`) and `JobRecord.resumed` (True on the pending record `resume` returns and on the record of the one claim after it). Requests and answers stay on the record through releases and reclaims until the job is parked again or finishes; a finished record holds neither.
- `JobParkedEvent(job_id, worker_id, attempt, request_count)` and `JobResumedEvent(job_id, attempt, response_count)`, emitted by `park` and `resume` and exported from `fairlib`; they carry counts, never the questions or answers.
- `JobRunner.run_one` waits the `restart_backoff_seconds` the claimed record carries before the agent runs, renewing the lease meanwhile; `WorkQueue.resume` writes 0.0 there, so a job claimed straight after `resume` runs at once.
- `JobRunner.run_one` parks the job with `WorkQueue.park` on the requests of a `NeedsInput` its agent's `arun` returns, and the claim after `WorkQueue.resume` runs `arun(ResumeInput(record.responses))`, charging no attempt and sleeping no backoff. A `PauseRefused` from that claim parks the job again on the requests it held, with the refusal as `last_error`, so the person answers again and the job does not fail. A crash after the answers were taken releases the job, and the next claim's `arun(goal, resume=True)` runs the answered calls again under their call ids, at least once.
- `WorkQueue.park(..., error=None)` writes `error` as the record's `last_error`, and refuses an `error` that is neither None nor a str with `ConfigurationError`, the claim left live.
- `JobRunner.run_one` returns the record the queue holds when the runner cancels its own agent run on a lost lease, and raises `CancelledError` when `run_one` itself is cancelled, a shutdown or a caller's timeout landing after the lease loss included.
- `demos/persistence/demo_work_queue.py` proves its `InMemoryJobStore` with `check_conformance(JobStoreCase(make=InMemoryJobStore))` and prints the report before its model run, then drives it with `WorkQueue` and `JobRunner`, and runs a second job on an agent whose authorizer asks before each tool call with no input channel: the runner parks it, the demo answers through `queue.resume`, and the next claim finishes it.
- `SimpleAgent.session_log` is always a `SessionLog`, from construction. Setting it binds the agent's event bus to it at once, so a log a runner sets is the one the run appends to and reads, and every record appended is published on `agent.events`. Anything but a `SessionLog`, `None` included, is refused with `ConfigurationError` where it is set, and the agent keeps its log.
- `SimpleAgent.transcript` is the `TranscriptView` of `session_log` rendered by the agent's `planner`, a new view on each read: `agent.transcript.messages` is the view, read with no model call.
- The agent loop commits through `await session_log.append`: each step's records, its step, observations and any correction, in one append, a step naming one call id per call and each observation the id of its call. The observation text a turn commits is the text the loop holds after the post-tool hook and the verifier, never read back from `ToolCallPostEvent`; a failure while a turn is built appends none of it, so no step is stored without its observations.
- **Breaking:** `Action.provider_call_id` holds the id a provider gave a call, which a native tool-calling planner sets for its wire; `Action.call_id` is fairlib's id. `SimpleAgent` mints a fresh uuid as every action's `call_id` when the step enters its loop, whatever the planner set, and the tool's `ToolCallContext.call_id` (a bounded child's included), `ToolCallResult.call_id`, the hook contexts, `VerificationContext.call_id`, `LifecycleHookEvent.call_id`, `ActionVerificationEvent.call_id` and the stored step's call ids all read that id. `render_observation` receives the action's `provider_call_id` when it is set and fairlib's id otherwise, so every observation renders with an id. `render_step` receives the step with those minted ids on its actions. Migration: a native planner sets `Action(..., provider_call_id=<the provider's id>)` in place of `call_id=` and keys each `ToolCallBlock` by `action.provider_call_id`, or by `action.call_id` when the provider gave no id or an empty one.
- **Breaking:** a planner's tool input that is not JSON data (a value `json.dumps` refuses, a float that is not finite, a value whose `repr` raises or that cannot be deep-copied) is refused when the step enters `SimpleAgent`'s loop: the call settles as a failed call that never runs, no pre-tool hook sees it, and the model reads the `ToolInputValidationError` observation; the run goes on. The step the planner formats for memory holds `{"refused_input": "<type name>"}` in place of the refused input, so a planner that stores tool-call data formats it. A pre-tool hook's `modify_tool_input` override that is not JSON data settles the call the same way, as a call that did not run. Migration: a planner or hook passes JSON data as tool input.
- **Breaking:** `SimpleAgent.arun` appends the user turn to `session_log` before the first planner call, on the plain path as on the validator path, so every step's planner call reads it from the history: `AgentStepEvent.history_length` at step 0 counts it, a run that ends at step 0 leaves its request in the log, and `arun(goal, resume=True)` after such a run reads the stored request. A pre-model hook's `modify_request` at step 0 reaches the planner as the last user turn of its `messages`, after the stored request, and never the log; the shipped planner joins the two into one user turn. Migration: a subscriber that read `history_length` at step 0 as the history before the request subtracts one.
- **Breaking:** `AbstractPlanner.aplan` takes `messages` as everything the model reads: on the step that answers the run's request they end with that request as a user turn (and a request rewritten for that step after it). A run that continues a saved turn (`arun(goal, resume=True)`) passes that turn as it stands. Migration: render `messages`; do not append the request after them.
- `SimpleAgent` writes `Status` records: `Status(running)` in one append with the run's first records (the user turn, or alone on `resume=True` when the scope holds a user turn to continue; with none, `resume=True` runs as a plain `arun` and the user turn commits), `Status(completed)` in one append with the final answer's commit, and `Status(failed)` in its own append when the run raises a `FairlibError`. An entry refused before the run starts (a bad `user_input`, `generation_options` or `max_retries`) writes nothing. Each is published on `agent.events` like every record.
- `SimpleAgent.arun` treats the request before it as finished. A bare user turn, one a run appended with its `Status` and committed nothing but corrections after (a run that ended at step 0, a step 0 whose replies never parsed, or a validator path whose answers were all rejected), is dropped by a `Rewound` in the run's first append, unless the call is `resume=True`. A request whose last step settled with no final answer, whatever ended the run, is followed by a `correction` commit, "The previous request ended without an answer. The next message is a new request.", before the new user turn, so the next question is not read as part of the old turn. A user turn a caller appended as a `Commit` with no `Status` stands.
- `SessionLog.last_request` reads what the last request in scope leaves for a new one: `None` when the scope holds no user turn, else `(rewind_to, unanswered)`, where `rewind_to` is the position a `Rewound` returns to so the view drops a bare user turn (or `None`) and `unanswered` says whether the request ended past a settled step with no final answer. `SimpleAgent` reads it when a run starts, and a custom agent holding a `session_log` applies the same rule through it.
- `ToolExecutor.route_for(tool_name)` answers where a dispatch of that tool by this executor runs, as a `ToolRoute(kind, reason)` (`core/sandbox.py`, root names `ToolRoute` and `ToolRouteKind`). `kind` is `IN_PROCESS`, `CHILD` (rebuilt in a bounded child), `EXEC` (acall in process, its commands at the `exec_isolation` level) or `REFUSED` (the wiring check, the class rule or the dispatch policy refuses the tool). `reason` says why nothing of the route can run here: the refusal, which names the type of a raise that is not a `FairlibError` (`RuntimeError: policy broke`), or why the executor's security manager does not reach the run's level (none bound, or it reaches other levels). It is read through the same wiring check, class rule and dispatch policy the dispatch reads, so the two agree; the checks a dispatch makes of its call (capability, egress, input scan, budget) may still refuse a call. Nothing runs and nothing is charged.
- The tool conformance suite runs on the one entry: `check_conformance(ToolCase(make=..., example_input=..., failing_input=..., expected_fragment=..., parallel_inputs=..., watched_root=..., reset=..., security_manager=...))`, a fresh tool per check, its rows built from the shared report and runner. Every check that runs the tool dispatches it through `ToolExecutor` and asks `route_for` how it runs; a route that cannot run on this host leaves those checks not observed with the executor's reason, an `EXEC` route included. `example_input` and `failing_input` take a dict under the schema's wire keys or an input model. The report's subject is the case's `name`, or the tool's class name.
- The tool suite's `acall_signature` row fails a tool whose `acall` cannot take `(tool_input, context)`, naming its signature; every dispatch of such a tool fails with `ToolInvocationError`.
- `fairlib.conformance.partners.MinimalTool` is the least tool that conforms: it echoes its input text and refuses an empty input with `ToolInvocationError`. It passes the tool suite.
- The tool suite's `exec_isolation` and `reads_host` rows fail a tool whose declaration registration refuses, in registration's words (`declaration_refusal`), as the `isolation_declaration`, `executables` and `path_grants_well_formed` rows do for theirs.
- The tool suite's `parallel_safe_calls_do_not_cross` row dispatches the case's `parallel_inputs` (`ToolCase(parallel_inputs=(...))`, two or more inputs whose observations differ alone) to one instance in one batch, which the executor runs at once for a READ_ONLY or EXTERNAL_READ tool, and fails a call that gives another call's observation, or two calls that give one. It does not apply to a MUTATING or EXTERNAL tool, which the executor runs alone, and is not observed without `parallel_inputs`.
- The tool suite's `on_run_start_per_run_id` row lists the tool through a source from step 3 of a run, dispatches the example there and refreshes to step 4, then resumes the run under its id on a new executor and does the same, counting the starts of the instance: each run starts it once, at step 3, so a tool whose `on_run_start` refuses a run id it has seen fails it. The case's reset hook runs before each run, outside the bound.
- A tool suite row that needs the tool registered or dispatched is not observed, naming the failed row, when registration refuses the tool or the `acall_signature` row fails, so a tool that breaks one rule fails that row alone.
- `MinimalToolSource(tools, from_step=0)` lists its tools from step `from_step` of a run on, and none before.
- `ToolCallContext(run_id, call_id, workspace, security, taint, responses, state)` (`core/types.py`, a root name) is what one call of a tool holds. Each dispatch builds its own, so two calls at once share nothing. `run_id` is the id of the run the dispatch happens in, never None, since a dispatch outside a run is refused. `call_id` is always a str: the `Action`'s, or an id minted for the dispatch when the `Action` holds none. `workspace` is always a `ManagedWorkspace` built for that dispatch: `SecurityManager.workspace_for(tool, tool_name=)` holds the manager's workspace, bus, bag, `compute_bounds=` and `bounded_tools=`, and with no manager, and inside a bounded child, it holds no backend and its members refuse, typed. A tool in a bounded child reads the ids its parent's dispatch held. A worker's tools hold the run of the worker's own `arun`, one per delegation.
- `ManagedWorkspace` (`core/managed_workspace.py`, a root name) is what a tool calls in place of a backend: `exec(argv, *, cwd=None, stdin=None, limits=None)`, with no level, programs or path grants to pass, and `isolation`. It reads `exec_isolation` from the tool's type, and `executables` and `path_grants` from the instance. With no backend each member raises `SandboxUnavailableError`, whose text says when the call is inside a bounded child; a tool whose class declares no level is refused with `ConfigurationError`. `exec` inside a bounded child refuses on any backend, and `exec` and `run_entry_point` refuse a level no level the backend declares satisfies with `SandboxUnavailableError` carrying `required` and the declared levels, one `REFUSED` event and one audit line, before the backend is called. A backend's own refusal stays its duty.
- `ManagedWorkspace.exec` cuts `path_grants` to the capability bag at `ISOLATED`, walks each path and `cwd` once, and sends the backend the real paths in `ExecConfinement.paths`. A walk that cannot finish, a declared path that now passes any link, and a `cwd` through a link the dispatch or its bag may write are `ConfigurationError` before anything runs; a `cwd` the cut leaves ungranted is `CapabilityDeniedError` under a bag. A link nothing under the bag can write resolves once. Every path left after the cut and the walk, a bag prefix the cut put in a declared path's place included, must exist and must not be the filesystem root, `/usr`, the interpreter's prefix, or hold or lie inside fairlib's settings, `/proc` or `/dev/shm`; otherwise it is `ConfigurationError` before anything runs, on any backend. Neither the cut nor the walk applies at `BOUNDED`.
- `ManagedWorkspace.exec` clamps `limits` once to `compute_bounds=`, `limits.compute.*` and the tool's `bounded_tools=` or `limits.compute.tools.<name>` entry. An output cap is a cap on what is kept, not a failure: the backend is not passed it, each stream is cut to it, `ExecResult.truncated` names what was cut, and the call succeeds.
- `ManagedWorkspace.run_entry_point(entry, payload, *, limits=None)` runs a registered entry point in fairlib's worker through the backend's `exec`, for fairlib's own code tools, a tool declaring `isolation` and compute that is no tool's; it is not on `AbstractWorkspace`. The worker's frame goes on standard input and its reply comes back on standard output, so a backend that shares this host's filesystem runs it. A backend declaring `Isolation(fairlib_inside=False)` is refused with `SandboxUnavailableError` before its `exec` is called, with one `REFUSED` `BoundedRunEvent` and one audit line. It computes the bounds once, holds `limits.compute.request_bytes` and `reply_bytes`, sends `kill_grace_seconds` and `limits.observation.max_result_chars` in the frame, and keeps the CPU, memory and file bounds in the frame alone. `limits.compute.output_bytes` stays the bound that trips. `code_modules` holds the entry's module, with the module of a tool whose body is the run. It leaves one `BoundedRunEvent` with `COMPLETED` or `RAISED`, or the outcome of its failure, and one audit line. What the entry point prints lands on `BoundedResult.stderr`, and a bound's partial `stdout` is empty; a raw frame reaches neither. An attested dumpable flag other than 0 at `ISOLATED`, or none, raises `SandboxUnavailableError`, and bytes on the stream the worker did not write refuse the reply when the run ends.
- `ManagedWorkspace(backend, None, required=, tool_name=)` serves a run with no tool: `run_entry_point` runs at that level under that name, its bounds read no entry under the name, and `exec` raises `ConfigurationError`. A driver with a tool takes neither keyword.
- `ManagedWorkspace.exec` leaves one `BoundedRunEvent` and one audit line per call: a completed or failing exit is `COMPLETED`, `timed_out` is `BOUND_TRIPPED` with `Bound.WALL`, a refusal, a weaker level and a wrong type are `REFUSED`, and a cancelled await or a raw backend error, which it raises as `SandboxWorkerError`, are `FAILED`. A tool declaring no level and bounds that cannot be computed have no event to name them, and the audit line is the record. The audit line holds the entry point, the label, the bounds, the levels, the outcome with its bound, the exit code, the byte counts and the duration. The entry point on both is `exec:` and the program name on one line, with control characters removed and cut to 200 characters, since a model may have written the name.
- `AbstractTool` declares `exec_isolation` (default None) and `reads_host` (default False), and `validate_tool_declarations` refuses another kind for either. A registered tool that sets them to something else is refused with `ConfigurationError`.
- `LocalWorkspace` runs a command through `sandbox_launcher.py`, private to it, which reads a request naming that command, confines itself, attests on a pipe of its own and execs the command, which keeps the leader's pid and owns its standard output and error. A forked watcher in the group holds the liveness channel and kills the group when the parent is gone, and ignores the signals a command sends its group, so `kill 0` and a firing `timeout` end the command at exit -15 with its output so far. A watcher that dies starting refuses the run with the `confinement_failed` status and the command never runs, and a command inherits no ignored signal, so a run under `nohup` hands it what any other run does.
- `core/sandbox_worker.py` is what a named run starts, by `stream_run.worker_command()`. It reads its request on standard input and replies in frames on standard output. What the entry point and its children write to descriptor 1 lands on standard error, so partial output holds no frame. Bytes on the stream it did not write, a noisy `.pth` file's included, refuse the reply when the run ends. It confines nothing. Started with `--backend-holds-level` (`BACKEND_HOLDS_LEVEL_ARGUMENT`), as `worker_command()` starts it, the level its request names is the backend's word; started without it, a request for the isolated level is refused with the `isolation_failed` status. A backend passes the command it is given and names neither.
- A request's `settings_text` is written as the child's settings file before any limit.
- `AbstractWorkspace` (`core/interfaces/workspace.py`) is the contract of where a bounded run executes: `isolation`, an `Isolation(levels, fairlib_inside)`, and async `exec(command, *, cwd, stdin, limits, required, confinement, label)`, which returns an `ExecResult(exit_code, stdout, stderr, timed_out, level, truncated, duration_seconds)`. `ExecConfinement(programs, code_modules, stdout_cap, paths)` states what a run may reach at `IsolationLevel.ISOLATED`. `isolation` is an abstract property, so a backend with neither is refused at construction; a class attribute is accepted at run time only. A backend that lies cannot be caught at run time, which `docs/THREAT_MODEL.md` states. `AbstractWorkspace`, `Isolation`, `ExecConfinement` and `ExecResult` are exported from `fairlib`.
- `LocalWorkspace` is the backend that runs each command on this host in a child of its own, at the levels the host reaches. The wall clock is `ExecResult.timed_out` with the output read by then, an output bound raises `ResourceBoundExceededError`, a stream with no bound keeps a 64 MiB head, and a cancelled `exec` returns once the process group is dead. A command under a file bound runs with `PYTHONDONTWRITEBYTECODE=1`, since a short bytecode file breaks every later import of its module. It is exported from `fairlib`. The manager's route does not use it.
- A bounded run returns once its killed process group is dead, on `LocalWorkspace.exec` and the manager's route alike, which takes about 2 to 3 ms where the host's init reaps at once. A process the kernel still holds 30 seconds after the kill, and one running as another user that the kill cannot reach, end the call as `SandboxWorkerError` with kind `INTERNAL`, and the log says why. A dead process its reaper has not taken does not hold the call; a process whose main thread has exited while another of its threads runs is alive and does.
- `IsolationLevel.ISOLATED` promises no process alive once a run has returned, and no raising of the dumpable flag.
- `CheckContext.read_text(relative)` reads a file in the run's workspace off the event loop, following no link on the way to it. It answers None for nothing there, a link, a directory, a pipe, a path that leaves the workspace, a file over 1 MiB or text that is not UTF-8, and refuses a `relative` that is not a str with `ConfigurationError`. A `Checker` reads files through it. Migration: a checker that opened files under `context.workspace` writes `text = await context.read_text("fix.py")`.
- The model adapter suite's row `declarations_open_no_socket` fails an adapter whose `prepare`, `network_egress`, `get_model_capabilities`, `describe_config` or `estimate_token_count` calls `socket.getaddrinfo` or `socket.socket.connect` on its own thread, before `settle` or after it. It sees sockets, not files, and `settle` is exempt.
- `AbstractCostLedger` is the contract of a shared record of USD spent per day (`spent`, `reserve`, `apply`), `Pricing` is the contract of an async callable that prices a `Usage`, and `FileCostLedger(path)` is the ledger kept in one JSON file under a cross-process flock. All three are exported from `fairlib`.
- `CostRates` is a `Pricing`, an async callable over a `Usage`, and it refuses with `ConfigurationError` a rate that is negative or not finite, and all-zero rates: a free model has `pricing=None`.
- `CostRates` refuses with `ConfigurationError` a count it cannot price: one present and not a plain `int` of 0 or more, since `Usage` does not check its fields, and one too large for a float. `None` is 0. A settle over such a usage logs a warning and charges the floor.
- A `Pricing` ends in bounded time. A budget waits out a pricing call whatever happens to its caller, so a cancelled settle charges what the call cost, and a pricing that raises `CancelledError` of its own charges the floor.
- A `CostBudget` step forwards no cancel to a ledger or a pricing: it waits the call out and raises `CancelledError` afterward, so a ledger whose members are each one `asyncio.to_thread` charges once under its caller's cancel. `AbstractCostLedger` has no cancel duty.
- `CostBudget` charges money at most once. An event loop shutting down, as `asyncio.run` does when it ends, cancels a ledger call directly, and a `CancelledError` the budget did not ask for means the outcome is unknown, so the budget never writes it again. On a write it is any other failure: logged, the deltas it carried dropped along with what was pending in them, the ledger marked until it reads again, session spend advanced by the charge, and the paid reply kept. Only `DayLedgerBusyError` keeps deltas. On a reserve the hold is taken back in this budget, a warning is logged and nothing is undone on the ledger, so a hold that landed stays on the day.
- `FileCostLedger` is exact at an event loop's end: a `reserve` or `apply` cancelled while its step runs waits for the step and gives its answer, so the budget reads an answer and no `CancelledError`: a settle lands once and a reserve is undone on the ledger. A cancelled call waits at most that call's flock wait.
- `CostBudget`'s amounts (`estimated_usd`, `reserved_usd`, `usd`, `floor_usd`) are refused with `ConfigurationError` when they are not a finite plain number of 0 or more: a negative, a `str` such as `"1.5"`, `None`, a `bool`, or an int too large for a float. Migration: pass a float of 0 or more.
- **Breaking:** `fairlib.core.budget` has no `estimate_messages_tokens`. Migration: call `CostBudget.estimate_call_usd`, or `ChatModel.estimate_token_count` per message.
- `CostBudget` checks what it hands a ledger: `usd` and `ceiling` are finite numbers of 0 or more, and each delta is finite. A ledger assumes this and refuses nothing of the kind: `ConfigurationError` is for stored data that cannot be trusted. Merged deltas that add past a float are never handed over: the write is logged, its deltas are dropped and the ledger is marked until it reads again. A ledger total too large for a float answers as an infinity, which the budget refuses when it reads it. `FileCostLedger` never writes what it would refuse to read: a day total that is not finite or is below 0, on a `reserve`, an `apply` or a side file, is refused with `ConfigurationError` with nothing stored, and so is a day that is no date. An `apply` below a day's total still lands at 0.
- `CostBudget` checks what a ledger answers: a `reserve` answers None or a finite number of 0 or more, and anything else is `ConfigurationError` with the hold taken back in this budget and nothing written to the ledger. A read that clears the mark of a failed write goes through the same check as `day_spent_usd`, so a `spent` answering junk leaves the mark standing.
- A session ceiling needs no ledger: session spend advances by the charge on every settle, including one whose write fails other than busy, whose deltas are dropped and which marks the ledger.
- A `CostBudget` settle takes only holds whose reserve has answered, so a reserve in flight over midnight keeps its hold on its own day: a later settle cannot undo it on the wrong day, and a refused reserve takes nothing from the new day. `reserved_usd` counts a hold from before its ledger call.
- `CostBudget` keeps no hold for an estimate of 0, so a free model's calls leave none behind. The ledger is asked all the same.
- **Breaking:** `CostBudget.estimate_call_usd`, `gate_before_model`, `reserve_before_model` and `consume_model_stream` refuse anything but a `ChatModel` with `ConfigurationError` naming what they got. Migration: wrap an adapter, as `ChatModel(adapter)`.
- A `CostBudget` reserve asks the ledger with the day's ceiling less the charges the budget keeps pending or is writing, and refuses without asking when that leaves nothing. A release gives no room until it has landed.
- A day refusal that lands after the budget rolled to the next UTC day publishes its event and leaves the new day's first crossing to publish its own.
- `CostLedgerCase` and `PricingCase` name the suites of the two contracts in `check_conformance`, with `MinimalCostLedger` and `minimal_pricing` in `fairlib.conformance.partners`. The ledger rows are `gives_awaitables`, `members_cooperate`, `an_unwritten_day_totals_zero`, `reserve_answers_the_new_total`, `a_total_equal_to_the_ceiling_is_allowed`, `a_reserve_over_the_ceiling_changes_nothing`, `a_ceiling_of_zero_means_none`, `reserves_are_atomic`, `calls_from_two_event_loops_lose_no_update`, `apply_adds_and_answers_the_touched_days`, `a_delta_never_takes_a_day_below_zero`, `days_are_independent`, `an_empty_apply_changes_nothing`, `refuses_while_unavailable` and `budgets_on_one_ledger_see_one_total`. A `CostLedgerCase` gives `make_unavailable`, a ledger whose `reserve` refuses, or sets `never_unavailable`; with neither `refuses_while_unavailable` is not observed, and giving both is `ConfigurationError`. A `PricingCase` runs the callable arm and `answers_a_finite_price_of_zero_or_more`, and its `model` names a model the pricing prices, so one that routes by model passes.
- **Breaking:** `CostBudget(rates=, day_ledger_path=)` is replaced by `CostBudget(pricing=, ledger=)`. Migration: `rates=CostRates(...)` becomes `pricing=CostRates(...)`, or any async callable over a `Usage`; `day_ledger_path=path` becomes `ledger=FileCostLedger(path)`, or any `AbstractCostLedger`. A ledger that is no `AbstractCostLedger`, a pricing that is not callable, and a ceiling with `pricing=None` are refused with `ConfigurationError` when the budget is built. The setting `limits.budget.day_ledger_path` still builds a `FileCostLedger`.
- **Breaking:** `CostBudget`'s constructor does no I/O, so a ledger that cannot be trusted is refused at the first step. `day_spent_usd()` reads the ledger each time and adds the charges the budget keeps pending or is writing, a release counting once it has landed, and holds count in its figure with no ledger as with one. `gate_before_call` and `gate_before_model` read the same figure. Migration: catch a ledger's `ConfigurationError` at the first `await` on the budget, not at `CostBudget(...)`.
- **Breaking:** `CostBudget.estimate_call_usd` is a coroutine, and the estimate priced carries the model's name from `describe_config`, so a pricing can route by `Usage.model`. On a reserve, a pricing that fails refuses. Migration: `budget.estimate_call_usd(llm, messages)` is `await budget.estimate_call_usd(llm, messages)`.
- **Breaking:** `CostBudget.cost_usd(usage, *, floor_usd=0.0)` is a coroutine that answers what a call that has ended is charged: the usage's price, or the floor when the usage has no token count or, logged, cannot be priced. It raises `ConfigurationError` only for a floor that is not finite. `usage` may be `None`. Migration: a caller that read a pricing failure from `cost_usd` calls its pricing itself.
- A settle whose charge equals its hold, or a pending delta and an undo that net to exactly 0.0, writes nothing to the ledger, so a day crossing is not measured there; the total did not move and the reserve already checked it.
- A failure out of a `CostBudget`'s ledger or settle pricing that derives from `BaseException` and not `Exception` is a failure like any other: `ConfigurationError` on a reserve or a read, and on a settle or release the ledger is marked unusable, or the floor is charged. It does not reach the caller as itself.
- **Breaking:** `CostBudget.consume_reservation` and `settle_usage` do not raise for a usage that cannot be priced: they log a warning, charge the amount reserved, and the reply survives. On a reserve, a pricing that fails refuses before any provider call, a raw failure as `ConfigurationError`. Migration: drop an `except` around a settle that caught a pricing failure; a caller that must see one calls its pricing itself.
- **Breaking:** `CostBudget.mark_ledger_unusable` and the function `fairlib.core.model_invocation.reserved_usd` do not exist. Migration: drop a call to the first, since a settle or release that fails marks the ledger itself; `reserved_usd(await budget.reserve_before_model(llm, messages))` is `await budget.reserve_before_model(llm, messages)`, which answers a float. The property `CostBudget.reserved_usd` stays.
- `demos/usage_telemetry/demo_custom_cost_ledger.py` writes a ledger on `sqlite3`, proves it with `check_conformance`, and charges an `ainvoke` and an `astream` to it under a `by_model` pricing, with a second budget on the same ledger refused by the day's ceiling.
- `ChatModel.get_model_capabilities` refuses a raw failure of the adapter's method with `ConfigurationError` naming the adapter's class, with the exception's type and text; a `FairlibError` keeps its type.
- `ChatModel` names the adapter's class when an adapter refuses `control_token_texts`, on a call and from `ChatModel.control_token_texts`, which also refuses a raw failure of the declaration with `ConfigurationError`.
- **Breaking:** `ChatModel` refuses an adapter's capability record that is not a `ModelCapabilities` with `ConfigurationError` naming the adapter's class, when it is built and on every call. A record is frozen and checks its fields when it is built, so no gate reads a value of another type as no declaration. Migration: an adapter's `get_model_capabilities` returns a `ModelCapabilities`.
- `ChatModel(adapter, *, options=None, capture_rendered_prompt=False, timeout=None, max_retries=0)` takes `timeout` and `max_retries`. A deadline bounds a whole `ainvoke` across attempts and each chunk of `astream`; its expiry is `DegradedResponse` of kind `TIMEOUT` and is not resent. Resending is off by default, and `llm.max_retries` and `llm.retry_backoff_seconds` set it. A failure is resent when it is `retryable`, nothing has reached the caller, no usage was seen, attempts remain and the wait fits. A `timeout` that is not a positive finite number of seconds is refused with `ConfigurationError`, an infinite one and an int too large for a float among them.
- **Breaking:** `OpenAIAdapter`, `AnthropicAdapter`, `GeminiAdapter`, `OllamaAdapter`, `LoadBalancerAdapter` and `HuggingFaceAdapter` take no `timeout`, and hold no deadline, breaker or resend. Migration: `ChatModel(Adapter("m", timeout=30))` is `ChatModel(Adapter("m"), timeout=30)`, with `max_retries=n` for resends.
- **Breaking:** the OpenAI and Anthropic clients are built with `max_retries=0` and no timeout, so a 429 is not resent unless `max_retries` is set. `GeminiAdapter` runs on an httpx client of its own, so the SDK's aiohttp resend never runs, and it declares `guaranteed_concurrent_calls=None`. Migration: `ChatModel(adapter, max_retries=n)`, or `llm.max_retries` in settings, resends.
- **Breaking:** `ModelManager.get_model` returns a `ChatModel`, always. What a factory builds must be an `AbstractModelAdapter`, else `ConfigurationError` naming the alias and the type built; a factory that builds its own model is refused. Migration: the factory returns the adapter, and the manager puts the `ChatModel` around it.
- **Breaking:** a row's `options`, `timeout`, `max_retries` and `capture_rendered_prompt` go to the `ChatModel` and never to a factory, the timeout and retries falling back to `llm.timeout` and `llm.max_retries`. Migration: a factory takes none of the four.
- `ModelManager(app_settings=settings, *, providers=None)` takes `providers`, a map from a provider name to an `AbstractModelAdapter` class or a function building one, so a row can name a custom adapter. A name is compared lowercased and a name given wins over a shipped one. A key that is not a non-empty `str`, two keys differing only by case, or a value that is not callable is refused at construction with `ConfigurationError`.
- `ModelManager` refuses what a `ChatModel` refuses without reading its adapter (a non-bool `capture_rendered_prompt`, `options` that are not a mapping or that hold a credential or a per-call option, a bad `timeout` or `max_retries`, in the row or in `llm`) before a factory runs, so a bad HuggingFace row loads no weights. An option the adapter does not carry is still refused once it is built.
- **Breaking:** a raw exception from a `ModelManager` factory is a `ConfigurationError` naming the alias, with its type and text. A failed build names the alias whatever its type: a `ConfigurationError` gains it in its message, any other `FairlibError` keeps its type and gains one note naming the alias and the provider, and an `ImportError` passes, since a missing extra must say what to install. A callable whose signature cannot be read, or a factory that requires `options`, `timeout` or `max_retries`, is refused with `ConfigurationError`, which says a `ChatModel` holds those. Migration: catch `ConfigurationError` where a factory's own exception was caught, and let the factory take none of the three.
- **Breaking:** `AgentFactory` load binds a tool or planner class's signature before it runs, and refuses one that cannot take what load passes with `ConfigurationError`, naming the class's name in the file and what it must take. A raw exception inside its constructor is a `ConfigurationError` too, whatever its type; a `FairlibError` keeps its type and gains a note naming the class's name in the file, and an `ImportError` passes. Migration: a tool class named in a file is built as `cls()`, and a planner class as `cls(llm, tool_registry)`, with each keyword the file's `agent.planner_keywords` records and `max_actions_per_turn=` when the file records a count; give the class that signature.
- `ChatModel` refuses a non-bool `capture_rendered_prompt` with `ConfigurationError` when it is built.
- `fairlib.core.generation_options.CALL_OPTION_NAMES` names what a model may declare and a call may carry: `GENERATION_OPTION_NAMES` and `CALL_ONLY_OPTION_NAMES`.
- `ChatModel(adapter, options=...)` refuses `options` that are not a mapping with `ConfigurationError` that says so.
- `ChatModel.get_model_capabilities` refuses a record that is not a `ModelCapabilities` with `ConfigurationError`, so `run_load` reads the record's fields directly and a forged record stops it there.
- **Breaking:** `SimpleAgent`, `ReActPlanner` and its `llm` setter, `SummarizingCompactor`, `GradeEssayFromRubricTool`, `GradeCodeFromRubricTool`, `build_worker_manager`, `grid_builder`, `AgentFactory`, `load_agent` and `load_multi_agent` take a `ChatModel`, or a subclass of one, and refuse anything else with `ConfigurationError` at the line that passes it, saying to wrap a bare adapter. `run_load` refuses the same way when it is awaited, before its first call. `AgentFactory` also takes `None`, and a load refuses that. `TraceRecorder.arun` refuses an agent whose `llm` is neither a `ChatModel` nor `None`. Migration: `llm = ChatModel(HuggingFaceAdapter("qwen25-7b"))`, and pass `llm`.
- **Breaking:** `ReActPlanner(None)` is refused with `ConfigurationError`. Migration: a planner built only to read its prompts or parse replies takes `ChatModel(ScriptedAdapter([]))`.
- **Breaking:** `AbstractAgent.llm` and `AbstractPlanner.llm` are `Optional[ChatModel]`. Migration: a custom agent or planner that holds a model holds a `ChatModel`.
- `GridRoutes(routes, *, providers=None)` hands `providers` to its `ModelManager`, so a route can name a custom adapter. The evaluation command line builds `GridRoutes(routes)`, since a command line cannot name a class.
- **Breaking:** `LoadReport.outcomes` counts a `FairlibError` that is no `AdapterError` under its type's name, and `typed_errors` counts every call that did not reply. A raw error out of the model ends `run_load`. `LoadReport.untyped` is removed. Migration: read `typed_errors`.
- `consume_model_stream` and `ReActPlanner` read a `ChatModel`'s replies, whose text is always a `str`: a stream that fails after a chunk is charged the usage it carries, else the last usage it yielded, else its hold, and the reply parsers take a `str`.
- A `LoadBalancerAdapter` `generate` makes one request and raises what it gets, with the header's value on `retry_after`. Resends come from `ChatModel(max_retries=n)`, which resends any retryable failure, including one the manager may have processed.
- `ModelRetryEvent` is published before each resend's wait, with `retry_attempt`, `max_retries`, `kind` and `delay_seconds`. `BreakerStateChangeEvent` reaches a `ChatModel`'s bound bus. `demos/reliability/demo_error_routing.py` prints each resend, and `demos/reliability/demo_circuit_breaker.py` each state change.
- **Breaking:** `fairlib.modules.mal.resilience` and `fairlib.modules.mal.circuit_breaker` are private `core` modules. Migration: configure `breaker.*`, `llm.timeout` and `llm.max_retries`, or pass `timeout` and `max_retries` to `ChatModel`; `retyped(failure, kind)` is `failure.retyped(kind)`.
- `AbstractModelAdapter`: a cancelled `generate` stops at once, and `generate` leaves its payload unchanged, since it may be given it again. The model adapter suite has the rows `cancelled_generate_stops` and `generate_leaves_its_payload`, and `ModelScenario.HANGS`: the transport takes the first call and never answers, and a later call answers. A next call that does not answer within the case's bound fails the row; a `make` that returns None for `HANGS` leaves it not observed. `construction_keywords` binds `model_name` only.
- `ChatModel` does not resend after a `UsageDelta`. A `DegradedResponse` that ends `ainvoke` with no usage of its own carries the last `UsageDelta`, so the budget charges it.
- `HuggingFaceAdapter` sends no `max_time` and no streamer timeout. A cancelled call leaves at once, its stop criterion ends generation, and the worker gives the model back. Calls queue with no deadline of their own and are not refused for waiting, and the worker thread runs in a copy of the caller's context.
- `limits.mal.max_retry_after_seconds` is read by `ChatModel`, as the longest wait for any adapter's `retry_after`; 0 means no ceiling.
- `OllamaAdapter`'s render request has no deadline of its own: a render past the call's deadline ends the call with `TIMEOUT`.
- `ModelInvocationEvent.duration_ms` on a failed `settle` covers the read.
- `AbstractModelAdapter` has an optional `async def settle`, which makes the one read a model's declarations rest on and is idempotent; the default does nothing. `ChatModel` awaits it before the gates on every entry, types a raw failure of it, and a failed settle on `ainvoke` publishes one failed `ModelInvocationEvent` (digest `DIGEST_UNAVAILABLE`, message count 0), runs no budget accounting, so a budget out of room does not hide the failure, and publishes no `ModelRequestEvent`.
- `ModelScenario.SETTLE_FAILURE` is the conformance scenario in which the read `settle` makes fails once and then succeeds. The row `settle_failure_reads_again` reads it, and is not applicable to an adapter that leaves the default `settle`.
- **Breaking:** `OllamaAdapter` is an `AbstractModelAdapter` that `ChatModel` drives. Migration: `OllamaAdapter(..., options=X, capture_rendered_prompt=Y)` is `ChatModel(OllamaAdapter(...), options=X, capture_rendered_prompt=Y)`; `ModelManager().get_model(alias)` returns the `ChatModel`.
- **Breaking:** `LoadBalancerAdapter` is an `AbstractModelAdapter` that `ChatModel` drives. Migration: `LoadBalancerAdapter(manager_ip, model=M, ...)` is `ChatModel(LoadBalancerAdapter(manager_ip, M, ...))`, with the model name as `model_name`, the second positional; `options=` and generation keywords such as `stop=` go to `ChatModel`. `preload_model=` and `verbose=` are gone.
- `OllamaAdapter` reads `/api/show` on each adapter's first call, whatever the call carries. A server whose reply has no tokenizer arrays refuses every call with `DegradedResponse`.
- `ModelCapabilities.tool_results` on `OllamaAdapter` is None until that read, and True or False after it.
- A call on `OllamaAdapter` or `LoadBalancerAdapter` that an option gate would refuse reports the connection failure first when the server is down, since `settle` runs before the gates.
- `input_media` on `OllamaAdapter` built with `vision=True` is `image/png`, `image/jpeg` and `image/webp`; a message carrying other media is refused by the media gate.
- Constructing `LoadBalancerAdapter` does no I/O, and a model the manager does not serve is refused with `AdapterError` at the first call.
- **Breaking:** `LoadBalancerAdapter.get_health_status` and `get_supported_models` are async. Migration: `await adapter.get_health_status()`, or `asyncio.run` from synchronous code.
- `OllamaAdapter.network_egress` states the host URL's port, else 443 for https and 80 for http, and `LoadBalancerAdapter.network_egress` states the manager's host and port.
- `ChatModel` sets `ModelRequest.capture` only while a bus is bound, so with `capture_rendered_prompt=True` and nobody subscribed `OllamaAdapter` sends no render request.
- `LoadBalancerAdapter.describe_config` carries `generation_options` as a sorted list when the constructor was given one.
- **Breaking:** `missing_extra_error` and `MissingExtraError` require `extra` and `package`, and `MissingExtraError.extra` and `.package` are always a str. Migration: name both, and drop any check of either field for None.

- `AbstractModelAdapter`, in `fairlib.core.interfaces.model_adapter`: `prepare(request, *, stream)` is pure and returns
  `PreparedRequest(payload, roles)`, and `generate(payload)` is the one transport call, yielding an optional `RenderedPrompt`, any
  deltas (`TextDelta`, `ThinkingDelta`, `ToolCallDelta`, `UsageDelta`) and one `ModelFinished`. `ChatModel`
  in `fairlib.core.chat_model` drives one, so an adapter needs no helper call and no ordering rule. The
  values live in `fairlib.core.model_events` with `ModelRequest(messages, tools, options, capture, response_schema)`, and all export from `fairlib`.
- `ToolSpec(name, description, input_schema)` in `fairlib.core.model_events` is one tool a native tool call may name, its schema held
  read-only, and it is the one way to state a tool. `ModelRequest.tools` is a tuple of `ToolSpec`, and a call's `tools` keyword is a
  list or tuple of `ToolSpec`; any other entry is refused with `ConfigurationError`.
- `UsageDelta(usage)` in `fairlib.core.model_events` is the provider's running total before a reply's end. `ChatModel.astream` gives
  it as a chunk with no content, so a stream that fails after one is charged it, and a reply whose finish and message
  hold no usage takes the last one.
- `ModelCapabilities.input_media`, a frozenset of media types such as `image/png`, default empty. The media gate reads it.
- `ScriptedAdapter` in `fairlib.conformance.partners` answers from a list of steps, each a reply, an exception it raises, or a tuple of
  events it plays in order, in which an exception is raised where it stands. A call beyond the list raises `ConfigurationError`.
  Given a `ModelScenario` in place of the list, it behaves as the scenario says on every call, with no count, so
  `check_conformance(ModelAdapterCase(make=ScriptedAdapter))` is the least run of the suite.
- `check_conformance(ModelAdapterCase(make=...))` proves an `AbstractModelAdapter`. `make` is the one hook: it takes a `ModelScenario`
  (`REPLY`, `STREAM`, `TRANSIENT_FAILURE`, `AUTH_FAILURE`, `CONTEXT_OVERFLOW`, `BILLED_REFUSAL`, `BILLED_STREAM_FAILURE`, `CUT_OFF`, `GATED`)
  and returns an adapter whose transport behaves that way, and `None` for a scenario the case cannot wire reads those rows as not observed.
  `cannot_happen` states the scenarios a provider has no such thing as, which read as not applicable. The case also takes
  `expected_control_texts`, `credential` (a non-empty str or None) and `media_samples`. The carriage rows read the repr of `prepare`'s
  payload, with no I/O and no recording hook. `ModelAdapterCase` and `ModelScenario` export from `fairlib` and `fairlib.conformance`.
- `AbstractModelAdapter.generate` states four more duties, which the suite holds: a finish's `Usage` states its done reason, `DoneReason.LENGTH`
  when the reply was cut at the output limit, a stream's finish text equals its joined text deltas, a `UsageDelta` never decreases and comes only on a
  change, and a transport failure raises a provider-tagged `DegradedResponse` of the kind that gives the right `retryable` and `should_compress`, with
  `retry_after` when the provider gives one. A billed refusal's failure carries its usage.
- `AbstractModelAdapter.prepare` states what its payload holds: it is what will be sent, carrying each turn once and in order, the request's tools,
  and each option and schema the model declares, and its repr shows its content and is the same for equal requests, since the suite reads carriage from it.
- `probe_live_adapter(adapter)`, async, exported from `fairlib` and `fairlib.conformance`, tries an `AbstractModelAdapter` on its real
  transport in three calls: one reply with its usage, one stream, and one cut off at `max_tokens=1`, which a model with no `max_tokens`
  declared skips. It returns a `ConformanceReport`, in which a failure is a finding. It is no part of the suite and CI does not run it.
- `AbstractModelAdapter.network_egress()`, abstract, is the (host, port) pairs an adapter's transport call contacts, or an empty
  sequence for a model that runs in this process and opens no connection for a call. An adapter that cannot state a target refuses
  with a typed error. `ChatModel.network_egress()` forwards it and refuses a malformed answer or a raw failure of the declaration with
  `ConfigurationError`. Migration: every `AbstractModelAdapter` subclass implements it.
- A host that is empty or all whitespace is refused with `ConfigurationError`, in a model's `network_egress()` answer and in a tool's
  `network_egress` declaration alike.
- `cost_budget_scope(budget)` and `current_cost_budget()` in `fairlib.core.budget`, exported from `fairlib`: every model call the block
  causes is charged to `budget`, and `None` leaves the enclosing budget in force. `SimpleAgent` opens it for each run; it is for a bare
  model call outside a run.
- `TextExtractor = Callable[[str], Awaitable[Sequence[Document]]]` in `fairlib.core.interfaces.extraction` reads one file: one
  `Document` per page, slide or sheet, whole or it raises. `DocumentProcessor(config, extractors={".html": read_html})` adds a
  format or replaces a shipped one: each key is a document extension, and its files go through the same labels, chunking, folder
  walks and failure wrapping, with the file's name as `filename` when the metadata has none. A bad key or a value that cannot be
  called is refused with `ConfigurationError` at construction, and an answer that is not a sequence of `Document`s with scalar
  metadata is a `DocumentProcessingError` naming the file and the extension. `demos/rag/demo_document_upload.py` writes one for
  CSV, passes it through `extractors=` and checks it with `TextExtractorCase`.
- `ChunkerCase` and `TextExtractorCase` name the suites of the two contracts in `check_conformance`, with `minimal_chunker` and
  `minimal_text_extractor` in `fairlib.conformance.partners`. A `TextExtractorCase` writes its `sample` and `corrupt` bytes into a
  file of its own under `suffix`, and a `corrupt` file answers the failure row.
- The session log: `SessionLog` and `TranscriptView` in `fairlib.core.session_log` and exported from `fairlib`, and the
  durable records `Commit`, `Range`, `Rewound`, `Reset`, `Status`, `Pending` and `Answered`, with their union `LogRecord`, in
  `fairlib.core.session_records`. `SessionLog()` holds its records in this process under a minted id. Its async `append` is
  the only write: it stamps each record with its session id and position, marks the last record of the append as the
  boundary, writes nothing when any record is refused, and publishes each record on the bus `bind_event_bus` set. An append's
  cost follows what it appends, but for a `Range`, which folds. It refuses, with `InvalidAgentInputError`, a step reusing a
  call id of any step already in the log, whatever a rewind or reset has moved, since two different calls never share an id.
  `records`, `position`, `turn` and `pending` read with no run, `await rewind(position)` takes only an append boundary, and
  `await reset()` empties the view and keeps the records. `TranscriptView(log, planner).messages` is a pure fold: a `Range` replaces
  its span, given in log positions, with literal messages; a step reads only when each of its calls has an observation, with
  them in call order; and an observation never reads without its call. `log.turn` is a `TurnFold` saying what each call of the
  last step is, each a `CallState`. Each record is a direct `FairlibEvent` subclass with `to_dict` and a format version, and
  `record_from_dict` refuses a newer one with `ConfigurationError`. No agent writes a log yet, so a run behaves as it did.
- The values a pause carries, in `fairlib.core.session_records`: `RunState`, frozen, each field's type checked at construction
  and refused with `ConfigurationError`, so a corrupt stored record is refused where it is read. It is JSON by construction
  but for `generation_options`, whose mappings and lists are read-only at every depth and which `Pending` checks. With it,
  `guard_digest`, under which `1` and `1.0` read alike; and `NeedsInput`, `InputRequest`, `InputResponse` and `ResumeInput`,
  exported from `fairlib`. `InputResponse.allowed` has no default and must be a real bool. An empty `ResumeInput` raises
  `InvalidAgentInputError`, and `Pending` refuses a value that is not JSON with `ConfigurationError`. A commit's `Message` is
  checked when a store writes it.
- `AppSettings`, `Chunker`, `GrantKind`, `MCPPromptSpec`, `MCPResourceSpec` and
  `MCPPromptArgument` are exported from `fairlib`. The three MCP spec types are defined in `fairlib.core.mcp_specs` and
  `Chunker` in `fairlib.core.interfaces.chunking`; resolving them needs no `mcp` extra.
- `from fairlib import TaskSpec, AgentBuilder, arun_cell, CellResult, TaskResult, write_report`: the
  evaluation contracts, the runner and the report are root exports. An adopter writes an async `AgentBuilder` of
  `(task, workspace)`, lists `TaskSpec`s, awaits `arun_cell(builder, tasks, out_dir=,
  label=)` and calls `write_report(out_dir)`; the README's "Evaluate Your Agent" section shows a calculator example.
- Each model adapter has a demo in `demos/models/` that builds it and chats with it through `ainvoke` and `astream`,
  the second call streaming the conversation's next turn: `demo_huggingface_adapter.py`, `demo_ollama_adapter.py`,
  `demo_openai_adapter.py`, `demo_anthropic_adapter.py`, `demo_gemini_adapter.py` and `demo_load_balancer_adapter.py`.
  The multi-agent load-balancer demo is `demos/multi_agent/demo_multi_agent_load_balancer.py`.
- `ReplaceFileTool` (`replace_file`), exported from `fairlib` with its result `ReplaceResult`: a rooted file tool that
  replaces the whole text of an existing file with `content`. It takes `{path, content}`, both required, and writes
  the same file in place (no temporary file and rename). It declares what `EditFileTool` declares (mutating,
  `filesystem.write`, its root as its path grant) and is capped by `limits.files.max_write_bytes`. A missing file
  ("File 'x' does not exist."), a directory, a path outside the root, a binary file, content over the byte cap, and
  content equal to the file's current text ("content is the same as the file's current text, so this would change
  nothing.") are refused with `ToolInvocationError`, and the file is then unchanged. The result shows the file as it
  now reads, as `edit_file`'s does: "Replaced f.py (24 bytes). The whole file now reads:" for a file of 100 lines or
  fewer, otherwise its first 100 lines ("The file has 150 lines; lines 1-100 now read:"), fewer when those hold more
  than 8000 characters, and how to read the rest. `ReplaceResult` carries `path`, `bytes_written`, `total_lines`,
  `shown_first`, `shown_last` and `excerpt`.
- `ToolCallPostEvent.output` carries the tool's typed result: for a call that succeeded, a defensive copy of the
  `ToolOutput` the call returned (an instance of the tool's `output_schema`, validated in the parent when the call ran
  in a child), the value the observation was rendered from, whole even when the observation is cut to the executor's
  cap; `None` for a failed call. A subscriber that wants a tool's result reads `event.output` (for example
  `event.output.exit_code` from `run_python`) and never parses the observation text. The event checks the pairing at
  construction: a succeeded event without a `ToolOutput` and a failed event with an output are refused with
  `ConfigurationError`, so an executor that emits post events passes `output` on every succeeded call.
  `ToolCallResult.output` holds the same value (the instance itself, not a copy) for the caller of `aexecute_batch`,
  on every dispatch path: in-process, a bounded or isolated child, a worker delegation and an MCP tool. A structured
  trace records the output in the post event's payload as its JSON data, and writes any Pydantic model value (a
  model `tool_input` included) as its JSON data rather than its `repr`; a model holding a value with no JSON form is
  written as its `repr`.
- `VerificationContext.output` and `PostToolHookContext.output` carry the tool's typed result to the action verifier
  and the post-tool hook: a copy of the `ToolOutput` the call returned, whole even when the observation is cut. The
  post-tool hook's `output` is `None` for a call that failed or never ran. A post-tool `ObservationRewrite` changes
  only the observation, so the verifier still reads the value the tool returned.
- `CalculatorResult`, the output of `simple_calculator`: `expression` (the text evaluated) and `value`, an `int` when
  the arithmetic stays in whole numbers and a `float` otherwise, so `86 + 409` renders as 495, never 495.0. It is
  exported from top-level `fairlib` with the other built-in tools' outputs.
- `PythonRunResult`, `CodeTestReport` and `GradeResult`, the outputs of `run_python`, `run_code_with_tests` and the
  rubric grading tools, are exported from top-level `fairlib`, so a subscriber checks `ToolCallPostEvent.output`
  against them (`isinstance(event.output, PythonRunResult)`) with a public import.
- `FileContent`, `EditResult`, `WriteResult`, `DirListing`, `GlobMatches`, `GrepResult`, `ShellResult` and
  `CalculatorResult`, the outputs of `read_file`, `edit_file`, `write_file`, `list_dir`, `glob`, `grep`, `shell` and
  `simple_calculator`, are exported from top-level `fairlib`, so every shipped tool's `output_schema` has a public name:
  an action verifier narrows `ctx.output` with `isinstance(ctx.output, EditResult)`, and a subscriber narrows
  `ToolCallPostEvent.output` the same way.
- `EditResult.excerpt`: the lines of the edited file that hold `new_string`, with one line before and one after where
  the file has them, as they now read and without line numbers; for a deletion (an empty `new_string`) the lines
  around the cut. `edit_file` builds it from the text it edited, without reading the file again.
- `demos/file_tools/demo_write_run_fix.py`: an agent with `WriteFileTool`, `EditFileTool`, `ReadFileTool` and
  `RunPythonTool`, rooted at a case folder and run through `SecurityManager.from_settings(settings, LocalWorkspace())`, creates
  `parse_duration` from a spec with `write_file`, changes it with `edit_file` (read the file, replace one exact
  substring), and runs the application's `check.py` (one PASS or FAIL line per case, exit 1 on any failure) after every
  change until it exits 0; the console shows each write as its code and each edit as its old and new text, every run is
  read off the bus as a typed `PythonRunResult`, and the verdict is the exit code of the last run of `check.py`
  (`qwen25-14b`, `FAIR_LLM_DEMO_MODEL`).
- `DocumentProcessor` reads raster image files with `enable_ocr` on: a `.png`, `.jpg`, `.jpeg`, `.jpe`, `.jfif`, `.gif`,
  `.bmp`, `.dib`, `.tif`, `.tiff` or `.webp` file is then a document, its text read by OCR one segment per frame, so a
  multi-page TIFF or an animated GIF is read completely, in order. Each frame is a page, numbered from 1 in the segment
  metadata `page` as a PDF page is, and counts as one OCR attempt; the metadata `type` is the format the extension
  names (`png`, `jpeg`, `gif`, `bmp`, `tiff`, `webp`). A frame OCR reads no text from gives no segment; an image that
  cannot be opened raises `DocumentProcessingError` naming the file, and a frame that cannot be read or OCR'd raises it
  naming the page and the file. One extension rule decides both these files and which images embedded in a DOCX or
  PPTX OCR reads. With `enable_ocr` off an image file is not a document: the folder readers pass over it, and
  `extract_segments`, `process_file` and `read_file_text` refuse it with `DocumentProcessingError` saying it is an
  image read only by OCR and naming `enable_ocr`. The image extensions are not added to `supported_extensions`;
  `enable_ocr` alone decides them.
- The source distribution carries `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, the `Makefile`,
  `docs/VERSIONING.md`, `docs/QA_AND_DEPENDENCIES.md`, `docs/CHANGELOG.md`, `docs/SECURITY.md`,
  `docs/THREAT_MODEL.md` and `docs/design/0001-capability-enforcement-default.md` (a `MANIFEST.in`), so every
  relative link in a shipped document names a shipped file; a file it does not carry (a workflow, a script, a demo,
  a test) is named by its path in plain text. The README, which PyPI renders and which cannot resolve relative
  links, names the community files by path and states the vulnerability-report contents itself.
- Community and policy files: `CONTRIBUTING.md` (interface first, the per-PR design checklist, the conformance
  suites, the checks a contributor runs and the ones the maintainer runs, and Developer Certificate of Origin
  sign-off), `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `docs/VERSIONING.md` (Semantic Versioning from 1.0.0,
  the stable surface, which includes every abstract base class in `fairlib/core/interfaces/` whether or not
  `fairlib.__all__` names it, concrete members with a refusing default as the only interface additions in a minor,
  deprecations kept for at least two minor releases and six months, the supported CPython versions as exactly the
  classifiers, a new one added in a minor release within three months of its final release and one dropped in a
  minor release only after its end of life and an earlier announcement, and declared dependency floors as
  compatibility floors with `uv.lock` the secure set), issue templates that route questions and
  security reports out of the tracker, and a pull request template. `SECURITY.md` is the public disclosure policy:
  supported versions, how to report privately, what to include, what happens next and the scope.
  `tests/test_community_files.py` holds every link, host name and email address in the public files to an
  allowlist.
- A pushed tag `v*` runs the release build workflow (`.github/workflows/publish.yml`), which carries no publish job:
  it refuses a lightweight tag, a commit not on `main`, a tag that is not `v` plus the PEP 440-normalized package
  version, a commit without a successful push-to-`main` Tests run, and drift between `uv.lock` and its generated
  files; then it builds the sdist and the wheel once with the build backend pinned by hash (`build-constraints.txt`,
  generated from `uv.lock` by `make build-constraints`), smokes and `twine check --strict`s those same files, and
  uploads them as one artifact. `make package-smoke` checks the files in `DIST=<dir>`, or builds them the same way
  when `DIST` is empty, and installs the sdist as well as the wheel. `twine` replaces `build` in the `test` extra.
- `MissingExtraError` is exported from `fairlib` and carries read-only `extra` (the fair-llm extra that installs the
  missing package) and `package` (the missing distribution), so a caller routes on the
  fields.
- `fairlib.evaluation.load` (`run_load`, `LoadProfile`, `LoadReport` with `LoadReport.compare`, `to_dict` and
  `from_dict`; the module's `__all__` names those three) and `python -m fairlib.evaluation load run | merge |
  compare`:
  - concurrent async and streaming load against any configured route or chat model;
  - reports throughput, p50/p95/p99, time to first content (marked simulated for a model that does not stream),
    outcomes by `DegradedResponse` kind, the route's declared concurrency floor, and the sustained concurrency and
    what happens past it;
  - exact budget and event invariants; a call the budget charged its reserve floor (a reply, or a failed stream,
    whose usage holds no token count) is owed that floor;
  - a run that is cancelled, or whose call raises a non-`Exception` error, starts no further call: the other
    clients are cancelled;
  - exit 1 for a timing outside the baseline margin, 3 for an invariant breach, 2 for refused input: an input
    file that cannot be read or is not UTF-8 (naming it), a level not written in ASCII digits, a `--cell` with no
    entry, and a comparison against a baseline when the run holds no cell of a gated level (naming it) included.
- `make load-baseline` and `make load-test`: the live load test of `LoadBalancerAdapter` on this host
  (`scripts/lb_load_rig.sh` with the reference load manager `scripts/lb_reference_manager.py`, outside `make qa`);
  the baseline in `docs/evaluation/load/`. The rig keeps its PID files in a directory only its user can enter
  (`$XDG_RUNTIME_DIR/fairlib-lb-rig`, or `~/.cache/fairlib-lb-rig`; a symlink or a directory another user owns is
  refused, and with neither variable set the rig exits 4), records each PID with its start time and signals a PID
  only while it still names that process; an invocation its checks refuse (a busy port, say) stops nothing, and an
  interrupted `up` leaves no process of its own. It reads the models from `LB_RIG_MODELS` (default
  `/usr/share/ollama/.ollama/models`) and the levels it gates against a baseline from
  `fairlib.evaluation.load.GATED_LEVELS`.
- `demos/multi_agent/demo_multi_agent_load_balancer.py` reads its manager and model from `FAIR_LLM_LB_HOST`,
  `FAIR_LLM_LB_PORT` and `FAIR_LLM_LB_MODEL`.
- `ConcurrencyGate` (in `fairlib.conformance` and at the top level).
- `ModelInvocation` is an async context manager as well (`async with`).
- `ainvoke` under a `CostBudget` on a `FileCostLedger` writes the file off the event-loop thread.
- `write_text_atomic(..., sync_directory=False)` leaves the directory fsync to the caller (`fsync_directory`), for
  a writer that renames under a shared lock and syncs the directory after releasing it.
- `fairlib.core.persistence.is_storage_id`, `fsync_directory` and `shown_file_names`;
  `fairlib.core.json_utils.nests_too_deep`; `fairlib.core.text_hygiene.LONE_SURROGATE`.
- `AbstractTool.on_run_start(context)` and `ToolRunContext`. The tool
  conformance suite checks `on_run_start` (an async method that returns None) and starts a run on the tool
  before every behavioral call.
- `CrossEncoderScorer` protocol (`fairlib.core.interfaces.memory`).
- `fairlib.conformance.vector_stores` (`VectorStoreCase`, run through `check_conformance`); Chroma, FAISS and
  InMemory pass it.
- The `agent` settings section (`AgentSettings`, `LoopGuardSettings`): `max_parse_attempts`,
  `loop_guard.repeated_call_threshold` and `loop_guard.stop_on_trip` (off: a trip signals and commits its note), and
  `LoopGuardStoppedError`, raised after `LoopGuardTrippedEvent` when the switch is on.
- `strict_json_data` and `write_text_atomic` (`fairlib.core.persistence`).
- `response_schema`, a call-only neutral generation option: a JSON Schema (a dict whose root type is object) the
  model's reply is constrained to (`CALL_ONLY_OPTION_NAMES`). A run's `generation_options` and a model's construction
  options refuse it. Ollama carries it as `format`, OpenAI as strict `json_schema`, Anthropic as `output_config.format`,
  Gemini as `response_json_schema`, the load balancer as strict `json_schema` when declared, HuggingFace through an
  xgrammar logits processor under the optional extra `fair-llm[grammar]` (part of `all`; without it HuggingFaceAdapter
  does not declare the option). `ChatModel.response_schema_refusal(schema)` returns why a route cannot express a
  schema, or None; a model that declares `response_schema` names its schema dialect; such a call is refused with
  `ConfigurationError` before transport, and constraints a provider cannot enforce but validation judges are left out
  of what is sent. `ModelRequestEvent.response_schema_digest` states that a call carried a schema. The model
  adapter suite checks `schema_carried` and `response_schema_verdict`. A strict-mode reply the model refused (its
  `refusal` field) on OpenAI and the load balancer raises `DegradedResponse` (kind `MALFORMED_RESPONSE`) carrying the
  refusal text, bounded, and the reply's usage, on every entry point; reply content that is not text reads as the empty text. When the null
  removal removes a key, `AddedNullsRemovedEvent(provider, paths)` fires and the trace records it (a path is cut at
  1,000 characters with the bounded marker). On HuggingFace the
  grammar's vocabulary is the model's (its config's, its text config's or its output embedding's size; a model whose
  size cannot be read is refused with `ConfigurationError`), and a grammar backend that cannot be loaded or built
  over the tokenizer is a `ConfigurationError`. Every dialect's reading of a schema takes steps that grow with the
  schema's size: each `$ref` is followed to its end once per reading (a chain of references that names no schema is
  refused), the OpenAI strict dialect reads each schema node once, so unions that share their targets cost one reading
  per node (every node of a reference cycle takes null when one of them does, whichever is read first), and a schema
  whose reading takes more than 100,000 steps (a node, a reference followed, an item of a node's list) is refused, as
  is a `properties` or `$defs` name that is not text. The null removal reads each reply value against each node once,
  counts each union member a value is asked against as a step and each comparison with a `const` or `enum` by that
  value's size, and returns a reply past the same cap as written.

- `DegradedResponse.usage` (optional keyword of the constructor and `for_kind`): the usage of a reply the provider
  billed and the adapter refused: an OpenAI or load-balancer strict-mode refusal; a reply with no choice, or one whose
  first choice or its message is not an object (read by exact type; a missing or null message reads as the empty
  reply); an Anthropic reply with no text block; a Gemini response with no candidate; an Ollama body or terminal
  stream frame whose content is not text. `ModelInvocation`, which `ChatModel.ainvoke` and `ChatModel.astream` both run
  under, charges such a failure to the `CostBudget` in force as it charges a completed reply, once, before or after the
  stream's first chunk, and its FAILED `ModelInvocationEvent` records the usage, on a stream as on an `ainvoke`;
  `consume_model_stream` charges nothing of its own. Any other failure of an `ainvoke`, or of a stream before its first
  chunk, releases its reservation uncharged.
  `failure_usage(exc)` (fairlib.core.model_invocation) is the one reading. The model adapter suite's row
  `billed_refusal_carries_usage` checks that an adapter attaches it: under the `ModelScenario.BILLED_REFUSAL` scenario,
  whose transport answers with a billed reply the model refuses, the call raises a `DegradedResponse` carrying that usage
  (not observed when `make` cannot wire the scenario). Every shipped adapter with such a
  refusal wires the scenario in its conformance case. A malformed-response failure that keeps the reply as
  `raw_output` (load balancer, Anthropic, Gemini) cuts it to 2,000 characters (`RAW_OUTPUT_CHARS`,
  fairlib.modules.mal.schema_dialects).

- `demos/planner/demo_constrained_tool_input.py`: one planner step on an Ollama and a HuggingFace route printing whether
  the call carried the action schema (from `ModelRequestEvent`), the raw JSON action object and the executor accepting
  its input, then the same planner with `constrained_decoding=False` writing the key-value text shape.

- `planner.constrained_decoding` (default true): a `ReActPlanner` whose model declares `response_schema` and can
  express the action schema requests its action object under a schema generated from the tool catalog (single-value
  `enum` tool tags; a batch planner's final answer alone in its batch); otherwise it uses the text path, and when the
  route declines the schema `ConstrainedDecodingDeclinedEvent` fires (a warning log line when no bus is bound).
  `ReActPlanner` takes a `constrained_decoding` keyword that beats the setting (None follows it); the setting, like
  `stream`, is read once, when the planner is built. `tool_dispatch.max_tool_retries` (default 0) is the re-dispatch
  budget for retryable read-only tool failures within one turn, read when the agent is built; `SimpleAgent(max_tool_retries=)` beats it.

- `JsonFinalAnswerStreamFilter`, which streams a final answer from a reply that opens with `{` and
  nothing otherwise; it does constant work per character, counts the text it holds against
  `limits.planner.max_stream_hold_chars`, and streams nothing more from a reply nested deeper than `MAX_JSON_DEPTH`. `FinalAnswer.raw_text` and `ToolCallBatch.raw_text` (the reply text the step was parsed from; a
  LENGTH refusal's `raw_output` is that text); `TruncatedFinalAnswerEvent`.

- The tool conformance suite checks that an undeclared key is refused
  (`undeclared_key_refused`); the generative closure harness
  (tests/core/test_tool_input_closure.py) runs in CI: generated schemas,
  where validation and the published JSON Schema agree on every injected
  key, and generated values of many kinds through every dispatch path,
  where no unvalidated instance reaches a tool and no value's own methods
  run.

- `SideEffect.parallel_safe`: true for `READ_ONLY` and `EXTERNAL_READ`; the one
  predicate `ToolExecutor` schedules by and the catalog renders from.

- `render_side_effect_hint` and `render_scheduling_rule` in
  `fairlib.core.prompts`.

- `AppSettings.prompts` (`PromptsSettings`: `temporal_context`,
  `temporal_context_time`); `PromptContent.temporal_context`;
  `PromptCapture.temporal_context` and `PromptCapture.temporal_context_time`
  (Optional); `ResolvedSettings.prompts` (`PromptsRecord`).
  `PromptContent.constrained_decoding` (the planner's keyword),
  `PromptCapture.constrained_decoding` (the value the planner resolved), and
  `ResolvedSettings.planner` (`PlannerRecord`).

- The evaluation condition `C0P`: C0 with every prompt feature fairlib ships
  turned on, the time pinned (`PROMPT_FEATURES` in
  `fairlib.evaluation.conditions`, the overlay a condition spreads to turn
  them on).

- Evaluation conditions `C2` (the text path, constrained off) and `C3` (constrained on, reported "not declared" where a
  route lacks `response_schema`), each with every prompt feature on; the report's
  `placeholder_inputs`, `declined_calls` and `truncated_final_answers` columns, and a `constrained` column (the calls
  that carried a schema, read from `ModelRequestEvent.response_schema_digest`, or "not declared"); `placeholder_inputs`
  reads "-" for a run whose tools' inputs cannot be
  judged (no `ToolExecutor`, or a tool input schema with no JSON Schema), and compares with
  `example_placeholder(slot)` (fairlib.core.prompts.schema_render), the text a catalog entry's example input writes. Two
  conditions with one name are refused with `ConfigurationError` at import. The trace records `TruncatedFinalAnswerEvent` and
  `ConstrainedDecodingDeclinedEvent`.

- `docs/evaluation/item9_2026-10-03.md`: per route and planner, lenient / strict text / constrained task success and
  parse retries over 18 cells (six routes, three planners, 24 tasks each; the Ollama cells from the clean re-measure,
  two resident repetitions per cell, the worse one read): lenient 365 of 432 tasks with 67 parse retries, strict text
  317 with 165, constrained 390 with 1. Constrained decoding holds against strict text on every route; strict text loses
  to lenient on gemini-flash, hf-gemma3-12b, hf-qwen25-7b, ollama-llama31-8b and ollama-qwen25-14b (recorded residue).
  Against the same-day control under C0P the constrained head keeps 16 of 18 cells within the regression rule;
  hf-qwen25-7b multi_action 21 -> 18 and ollama-llama31-8b react 19 -> 17 regress with no parse failure and no code
  cause (recorded residue).

- `docs/evaluation/P5_merge_C0_DIFF.md`, `P5_merge_C2_DIFF.md`: the strict-default head against a same-day control at
  7f4756d9 under C0 (the shipped settings) and C2 (the strict text path): 18 of 18 cells within the regression rule on
  each, none incomplete, and no constrained call declined under C0; the Ollama cells from two clean resident
  repetitions per cell.

- `docs/evaluation/`: the tool-input grid at 15176177 against same-day controls at 91257e83. Under C0 (the settings at
  15176177: constrained decoding on every route that declares `response_schema`, tool input read leniently) all 18 cells
  are within the regression rule, every call is constrained and none is declined. Under C1 (the text path 15176177 reads
  leniently, every prompt feature on) against the control under C0P, 12 of 18 cells are within the rule; six regressed, accepted as
  residue: gemini-flash on the nested JSON object a text-path action closes (multi_action 24 -> 19), ollama-llama31-8b
  react 19 -> 14 (three tasks on the same unclosed action object, three that run out of steps), and hf-gemma3-12b react,
  hf-qwen25-7b simple_react, ollama-llama31-8b multi_action and ollama-qwen25-14b simple_react within two tasks. The HF
  and Gemini figures are the committed tables' rows; the Ollama figures come from the clean Ollama cells
  (item9/ollama_clean/, two resident repetitions per cell, the worse one read; `docs/evaluation/item9_2026-10-03.md`,
  "Ollama placement"), and the Ollama rows of the committed tables are not evidence.

- `docs/evaluation/`: the measured grid summary at the C0 baseline (bef007bc)
  and at the portable message shape (67bfa904), and their diff under the
  regression rule (12 HF and Gemini cells, none regressed). Their Ollama rows
  come from runs whose Ollama residency was not logged and are not
  placement-verified; the clean Ollama pair at both shas is in
  `docs/evaluation/item9_2026-10-03.md`, "Ollama placement": 6 of 6 Ollama
  cells within the rule, none regressed.

- `docs/evaluation/`: the grid at the prompt-language head (5b59d5f6) against
  a same-day control at 9dc94c80: 11 of 12 HF and Gemini cells within the
  regression rule, one batch-planner cell regressed (hf-gemma3-12b 21 -> 19).
  The four HF and Gemini batch-planner cells re-measured at 048eb50d, where
  the batch planner states that an input uses only results already seen in an
  Observation, against the same control: none regressed
  (hf-gemma3-12b 21 -> 21). The Ollama rows of these runs are not
  placement-verified (`docs/evaluation/item9_2026-10-03.md`, "Ollama
  placement").

- `demos/models/demo_request_shape_across_routes.py`: one agent on a HuggingFace, an
  Ollama and a Gemini model, printing each request's role sequence from
  `ModelRequestEvent` and the prompt text the local models read.

- `ChatTemplateFallbackEvent` and `ChatTemplateFallbackReason`,
  `coalesce_user_turns` and `tool_turn_violation`, exported from `fairlib`; the run trace records
  `ChatTemplateFallbackEvent`.

- `fairlib.core.config.settings_overlay(overlay)`: a context manager that
  sets dotted settings paths on the settings singleton for the duration of a
  block; every value is validated through its section's schema before
  anything changes (a refused overlay is a `ConfigurationError` and changes
  nothing), and every field is restored on exit, normal or raised. The
  overlay is process-global, so one is active at a time: entering a second
  one (nested, in another coroutine or in another thread) is a
  `ConfigurationError`. `fairlib.evaluation.conditions.applied` runs a
  condition's overlay through it.

- `CapabilityBag.for_tools(tools, *, path_prefixes=, hosts=, models=)`: a bag
  granting exactly the given tools, each by its name and, when it declares
  one, by its `required_capability` tag, each read as its plain string (a
  `StrEnum` name grants its value). `WorkerAgentTool`'s default child
  bag (intersected with the parent bag) and the evaluation grid's per-task
  bag are both built with it.

- `fairlib.evaluation`, a shipped proving instrument beside
  `fairlib.conformance`: a typed set of 24 multi-step tasks with
  deterministic checkers over packaged fixtures (dependent chains,
  independent calls, lookup then compute, write then read, erroring tools,
  enumerating tools; file, shell, calculator and calculus tools; T06, the
  independent calls of one tool in a single turn, asks for the derivatives
  of x**2, sin(x) and exp(x), and its checker requires 2*x, cos(x) and
  exp(x) in the answer); named
  settings conditions applied and restored around a run (`C0`, the baseline); a runner typed against
  fairlib's contracts that records every model call's request (the
  `ModelRequestEvent` roles and, when captured, the rendered prompt), its
  accounting and the events that followed it as JSONL per cell, every count read from a typed event and every verdict from
  the task's deterministic checker, an operational provider failure (rate
  limit, timeout, connection, server error, quota, auth, open circuit)
  recorded as a gap and re-run once with both attempts kept, while a request
  the provider refused, a context overflow or an unusable reply is a miss; a report that refuses malformed
  evidence and renders the per-cell SUMMARY table and a DIFF between two
  runs with the regression rule; routes as model aliases in a settings document
  (`fairlib/evaluation/routes.yml`) built by `ModelManager`; and
  `python -m fairlib.evaluation run|report`. `make package-smoke` checks the
  fixtures and routes ship in the wheel. The runner runs each task through
  a `TraceRecorder`, and `calls.jsonl` groups the run trace's event
  records by model call: `call_index`, `request_digest`, `request` (the
  `ModelRequestEvent` record, whose payload carries `roles` and `rendered`,
  or null), `invocation` (the `ModelInvocationEvent` record) and `events`
  (the records that followed the call), each in the trace's `sequence` /
  `event_type` / `timestamp` / `payload` form; a task past its deadline keeps
  the calls recorded before it, and a failed run's exception is classified
  with `exact_isinstance`. A cell's earlier `cell.json` is removed when the
  cell starts, so a re-run cut short reads as incomplete. A checker opens a
  fixture file by walking its relative path from a descriptor on the task
  root one component at a time without following any link (an absolute path
  or a "." or ".." part is refused; a platform that cannot open relative to
  a directory descriptor falls back to a strict resolve under the root), and
  the opened descriptor must be a regular file. The report
  refuses evidence that is not UTF-8 with a `ConfigurationError`. A
  routes document may set only `api_keys`, `models`, `default_model` and
  `llm` (`composition.ROUTE_SECTIONS`); any other section is a
  `ConfigurationError`, since every other setting comes from the live
  settings singleton. The package advertises `arun_cell`, `run_load`, `CellResult`,
  `TaskResult`, `LoadProfile`, `LoadReport`, `AgentBuilder`, `Checker`, `CheckContext`, `CheckResult`, `TASKS`,
  `select_tasks`, `task_by_id`, `CONDITIONS`, `Condition`, `condition_by_name` and `write_report`; every other name is
  imported from its module.

- `ModelRequestEvent` on the event bus: `ChatModel` publishes the role
  sequence of each request as it reaches the provider, in
  fairlib's Role vocabulary (a provider's own role name mapped back, a
  system instruction sent outside the message list counted as one leading
  system turn), through its bound bus, joined to `ModelInvocationEvent` by
  `request_digest`, and the structured trace records it. Under
  `ChatModel(adapter, capture_rendered_prompt=True)` (settings
  `models.<alias>.kwargs.capture_rendered_prompt`, default `False`, reported
  by `describe_config`) it also publishes the text the adapter renders, or
  else its prepared payload as JSON text: `HuggingFaceAdapter` and
  `OllamaAdapter` give the exact text the model reads (Ollama asks the server
  for its template render with a render-only request). It is bounded by
  `limits.mal.max_rendered_prompt_chars` (0 = unlimited).
  `ModelRequestEvent.roles` is `tuple[Role, ...]`, and
  `fairlib.core.message.ROLE_VOCABULARY` is the one run-time set of Role
  names. OllamaAdapter's render request runs under the call's
  deadline, asks for at most one token (a server that ignores the render-only
  flag cannot run a second full generation), is skipped while the provider's
  circuit breaker refuses calls, and a server that answers without the
  rendered text is logged once and not asked again; HuggingFaceAdapter
  prepares nothing for the event when no bus is bound; GeminiAdapter reports
  the leading system role whenever it sends a system instruction, an empty
  one included.

- `AbstractTool.executables` (issue 48): a read+execute grant of named host
  programs for the tool's isolated child, not a bound on what it executes; the
  confinement is the boundary, and a program the child runs, or writes and
  runs, is confined like the child. The declaration is a tuple of bare program
  names, never paths; any other shape is a `ConfigurationError` when the
  dispatch request is built. Honored and resolved at
  `IsolationLevel.ISOLATED` only: each name is looked up on a fixed search path
  (the interpreter's directory, `/usr/local/bin`, `/usr/bin`, `/bin`), never the
  agent's `PATH`, `python3` and `python` name the running interpreter, and a
  name that does not resolve to a regular executable file the child may be
  granted refuses the run before it starts, naming it (a script's first
  interpreter must be declared too). An isolated dispatch whose write grants
  (the bag's paths of a mutating tool) hold, or lie inside, anything the next
  child's start or a declared program's resolution reads (the interpreter and
  every link and directory on its path, its `pyvenv.cfg` and the `home` that
  file names, its library directories as the interpreter reports them and at
  their real paths, each link at the top of a library directory (a linked
  `.pth` file, `sitecustomize` or package) and what it reaches, fairlib's
  package and the worker, the task scope launcher,
  each declared program and every link and directory on its way) is refused before the child starts,
  naming it and the grant, so one call of that dispatch cannot plant or
  replace what its next call starts or is granted; the refusal says to grant
  a scratch copy. The refusal sees only the write grants of the dispatch
  being resolved: a path another manager's bag grants is outside it.
  A grant binds to the object at its real path when the child starts: the
  parent walks each granted path, the bag's and the origin rules' alike,
  once and sends the path that one checked walk reached, never a second
  lookup of it, and its startup, link and temp-directory checks read those
  same paths; a link on a granted path's way that one of
  the bag's paths or a write grant of the dispatch holds, for a reading
  dispatch too (a bag holding `/w` and `/w/out` where
  `/w/out` is, or has become, a link) is a `ConfigurationError` before the
  child starts, naming the link and the grant (a tool module imported through
  such a link is named as the tool's module path, and the refusal says to
  import it from its real path), while a host link no path of the bag holds
  is followed there. The child adds each Landlock rule from a
  descriptor it opens without following a link at any component (`openat2`
  with `RESOLVE_NO_SYMLINKS`, or a component-by-component `O_NOFOLLOW` walk
  on a kernel without it), so a link put on a granted path after the
  parent's checks refuses the child with `SandboxUnavailableError`, naming
  the path and the link, and never moves the grant. The child resolves
  each path it derives itself with one walk that checks every link it
  follows, and adds that path's rule on the path the same walk reached,
  never on a second lookup of it. Its interpreter, its `pyvenv.cfg`, its
  library directories and fairlib's package refuse the child when a link on
  their way lies under one of its write grants or its work directory, or
  when the walk cannot finish (more than 40 links, a link that cannot be
  read). An entry beside fairlib's package or a `sys.path` directory reached
  through a link beneath any path the bag grants the child, or its work
  directory, gets no rule, and neither does one whose walk cannot finish;
  the rules for the child's own code (the tool module's origin rules) do
  not count there, so a package linked into site-packages keeps its rule.
  The parent's check of the links on a granted path's
  way is the same test. The work directory is made in the
  temp directory and named in the request by its real path; a write grant
  that is, or holds, that temp directory is a `ConfigurationError` before
  the child starts, saying to grant a directory inside it, and the child
  confines itself only when it runs in the object at the work directory's
  path. The bounded protocol is version 9: a request carries `work_dir`.
  An ELF program's loader lies under the interpreter's own library
  directories, or in a system library directory (`/lib*`, `/usr/lib*`), whose
  directory and its `/usr` twin are then granted read and execute, so an
  interpreter built apart from the system's (uv, pyenv, conda, setup-python)
  runs its declared programs; otherwise the refusal names the cause. A
  malformed ELF header (unknown class or byte order, an extended header count,
  a table or loader name beyond the file) is a `ConfigurationError` naming the
  program. `python3` and `python` run from the interpreter's directory when
  its entry of the name resolves to the running interpreter (a virtual
  environment's `bin`), and that entry's chain is a dependency like a
  declared program's; any other interpreter name starts the interpreter
  through a script the parent writes into a directory of the run's own, run
  by `sh`, which such a name also grants, and a work directory on a `noexec`
  mount refuses the dispatch with `ConfigurationError` before the child
  starts, saying to point `TMPDIR` at a mount that allows execution. The
  child's `PATH` holds that script directory first, when there is one, then
  each directory a declared name was found in, the interpreter's for a name
  run from there, in the order of the search, so the child finds the granted
  file first. A declared program's time bound is the dispatch wall. The tool conformance suite gains
  an `executables` check.

- `current_isolation()` in `fairlib.core.security_context` (issue 48): the
  `IsolationLevel` the running code is confined under. Inside a bounded child
  it is the level the child achieved, bound by the child's worker after the
  confinement took and before the entry point runs, for tool dispatches and
  named runs alike; it is `None` in-process and in the parent, during a dispatch and
  after it. It is read-only, so a tool that must never run unconfined refuses
  unless it reads the level it needs. Only fairlib's bounded worker binds it:
  under a manager whose `arun_bounded` runs its own child without that worker
  it stays `None`, and such a manager resolves and grants an isolated
  request's `executables` itself or refuses the run with `ConfigurationError`
  before the child starts.

- The tool suite's `child_construction` check runs the dispatch's own
  pre-spawn refusal (`bounded_tool_request`) on a tool that declares an
  isolation level or that the dispatch policy sends to a child, so a
  constructor parameter without a default that `bounded_construction()` does
  not supply fails the report naming the parameter; it passes a tool as
  in-process only when the dispatch policy answered an in-process run; a
  policy that raises or refuses, and an executor that cannot be built for the
  tool, fail it with the reason, since whether that tool runs in a child is
  unknown.
  The `executables` check fails a declaration that is not a tuple of bare
  program names and a tool that declares programs without isolation
  `ISOLATED`, skips a program not installed on this host (and every program
  off Linux), and fails one that is found but refused.
  The `undeclared_key_refused` check validates the tool's input with one
  key the schema does not declare and fails unless it is refused, naming
  the key, before the tool runs; a schema that declares `extra="allow"` is
  skipped. The `input_schema` check reads pydantic's required set by the
  key validation reads each field under, so an aliased required field is
  observed.

- Capability-enforcement design record for 1.0 (issue 224): enforcement is
  opt-in by design, and changing the default requires a major version.
  Security and threat-model guides share a copyable default-deny agent
  configuration, a real-local-model demo, and integration tests for tool, path,
  host, and model refusals. Runtime defaults are unchanged.

- The public types of the bounded subprocess seam (issue 48), in
  `fairlib.core.sandbox` and exported from `fairlib`. `ComputeBounds` is a
  frozen value (cpu seconds, address-space bytes, wall-clock seconds, output
  bytes, file bytes, tasks; 0 = unlimited on each) that refuses a negative,
  NaN, infinite, bool or non-numeric field with `ConfigurationError`.
  `ComputeBounds.effective` clamps a per-call value to the `limits.compute`
  ceiling field by field, so a per-call value tightens and never widens, the
  all-zero value included, and a memory bound with no wall clock is refused.
  `BoundedResult` carries a JSON `value` or a `RaisedInChild`, never both,
  with the bounded output streams, the `IsolationLevel` the child ran under,
  its exit status and its duration. `IsolationLevel` (`BOUNDED`, `ISOLATED`)
  is unordered and compared through `isolation_satisfies`; `Bound` names the
  cpu, memory, wall, output and file size bounds; `JsonValue` is the recursive
  JSON alias; `@bounded_entry_point` registers a plain function by identity
  and returns it unchanged. The `limits.compute` settings group
  (`cpu_seconds`, `memory_bytes`, `wall_seconds`, `output_bytes`,
  `file_bytes`, `max_tasks`, `reply_bytes`, `request_bytes`,
  `kill_grace_seconds`) ships with every value 0 = unlimited;
  `kill_grace_seconds` is the one inverted field, where 0 means SIGKILL at
  once, the strictest value. Errors: the manager-side
  `ResourceBoundExceededError` (carrying `bound` and `limit`) is reported at a
  tool boundary by `ToolInvocationError.classify` as the tool-side
  `ResourceExhaustedError` (the same `bound` and `limit`) with the kind
  `RESOURCE_EXHAUSTED`, which is not retryable and whose observation names the
  bound; `SandboxWorkerError` covers every other failure of a bounded child,
  and `SandboxUnavailableError` (a `ConfigurationError`) carries the
  `required` level and the `available` set. `BoundedRunEvent` (entry point,
  the required and the achieved isolation level, effective bounds, outcome
  `COMPLETED` / `RAISED` / `BOUND_TRIPPED` / `REFUSED` / `FAILED`, the tripped
  bound, duration) is a bus event the trace recorder records.
  `SecurityManager.arun_bounded` runs a registered
  entry point (`@bounded_entry_point`, named `package.module:function`, in an
  installed package) with JSON arguments in a child process under
  `ComputeBounds` and returns a `BoundedResult`; `SecurityManager`
  implements both and computes the effective bounds from `limits.compute` at
  call time. The child starts in its own session with a scratch environment
  and no inherited descriptors, and ends when its parent goes away
  (through a watcher process in its group, with a wall clock as the backstop).
  A tripped bound
  kills the whole process group (SIGTERM, the configured grace, then SIGKILL)
  and raises `ResourceBoundExceededError`. Each run emits one
  `BoundedRunEvent` on the caller's side, on the bus the manager holds
  (outcome `COMPLETED`, `RAISED`, `BOUND_TRIPPED`, `REFUSED` or `FAILED`). The
  guarantee is a resource bound, not isolation: a bounded child runs as the
  same user and can read that user's files, open sockets, signal other
  processes and, without `limits.compute.max_tasks`, create processes without
  a count bound, so it is for fairlib's own compute, not model-written code;
  `required=IsolationLevel.ISOLATED` raises `SandboxUnavailableError` where
  the manager does not reach that level, as does a manager that does not
  implement the method and a platform with no `resource` module.
  `arun_bounded` runs the child on one process-wide thread pool of its own, so
  bounded calls never starve `asyncio.to_thread` users. `AdvancedCalculusTool`
  evaluates off the event loop and declares `IsolationLevel.BOUNDED`, so with
  compute bounds configured the executor runs it in the bounded child; it
  takes no sandbox arguments and holds no sandbox code, and a `MemoryError` is
  never rendered as error text (the child reports its memory bound; in-process
  it is a typed tool failure). Demo: `demos/security/demo_bounded_tool_evaluation.py`
  (`FAIR_LLM_DEMO_MODEL`).

- A tool runs in the bounded child by declaration. `AbstractTool.isolation =
  IsolationLevel.BOUNDED` (one class attribute, beside `side_effect`) or the
  tool's name under `limits.compute.tools` makes every dispatch of it through
  a `ToolExecutor` that holds a security manager run under the effective
  compute bounds; a tool that declares nothing and is not named runs
  in-process, and so does a tool declared `BOUNDED` or named while nothing is
  configured. A tool declaring `exec_isolation` and no `isolation` runs its
  `acall` in-process whatever `limits.compute.tools` or `bounded_tools=` names
  for it, and an entry under its name bounds each
  `exec` and `run_entry_point` it starts through `context.workspace`. The policy is one function, `ComputeBounds.for_tool`, applied
  through `dispatch_bounds` by `SecurityManager.compute_bounds_for`
  (so every manager answers alike): the tool's own entry
  clamped to the ceiling, where a per-tool value tightens and never widens,
  and an all-zero result means in-process for a tool that does not declare
  `IsolationLevel.ISOLATED`. `limits.compute.tools` maps a tool name to its
  own `cpu_seconds`, `memory_bytes`, `wall_seconds`, `output_bytes`,
  `file_bytes` and `max_tasks` (0 inherits the ceiling) and ships empty;
  `SecurityManager(LocalWorkspace(), compute_bounds=, bounded_tools=)` is the programmatic
  form of `limits.compute` and that map. `AbstractTool.bounded_construction()`
  returns the keyword arguments that rebuild the tool inside the child, `{}`
  by default, so a tool with constructor parameters overrides one method and
  every other tool writes nothing. `IsolationLevel.ISOLATED` as a declaration
  is refused with `SandboxUnavailableError` where the manager does not reach
  that level. The bounded child holds no egress allowlist, so egress
  enforcement a tool does inside `acall` cannot travel there and is never
  silently dropped: a tool that reaches the network (`reaches_network`,
  declared `network_egress` targets, or an EXTERNAL side effect; the
  verified-no-egress sentinel is not reach, and `declares_network_reach` on
  the tool contract is the one predicate the policy and the conformance suite
  ask) cannot run bounded, refused with `ConfigurationError` naming the fix; a
  tool the policy leaves in-process is never refused. The tool conformance
  suite checks the declaration (`isolation_declaration`, including that
  contradiction), and `fairlib.core.limits.named_limits` reads a settings
  group of named entries. The mechanism is
  `SecurityManager.arun_tool_bounded` (built on
  `arun_bounded`): the tool's class path, its construction arguments and the
  validated input cross to the child as JSON, the fairlib-shipped entry point
  `fairlib.modules.security.bounded_tool:run_tool` rebuilds the tool there,
  validates the input through its `input_schema`, runs `acall` on a private
  loop and returns the `output_schema` value, which the parent validates
  through the same schema. A tool whose class is defined in `__main__`,
  nested, in a module a clean interpreter cannot import, or whose class path
  does not resolve back to its own class, a constructor parameter
  `bounded_construction()` does not supply or a key the constructor does not
  take, or a construction value that is not JSON
  (`fairlib.core.sandbox.is_json_value`, the one runtime statement of
  `JsonValue`, shared by the wire reader, the request and the conformance
  suite: finite numbers, str keys, and no container that contains itself), is
  refused with `ConfigurationError` before any child starts, surfaced at the
  dispatch boundary as a `ToolInvocationError`. A `ToolInvocationError` raised
  inside the child keeps its kind: the reply's `raised` mapping carries an
  optional `kind`, `RaisedInChild.kind` holds it, and the parent raises a
  `ToolInvocationError` of that kind (an input-validation failure stays one).
  Every bounded tool dispatch runs the same shipped entry point, so
  `arun_bounded` takes `tool_name`, `BoundedRunEvent.tool_name`
  names the dispatching tool, and the run's texts name the tool in place of
  the entry point; the executor passes the name it dispatches under, so the
  policy's `limits.compute.tools` lookup and the run's name are the registered
  name, whatever the tool object says at dispatch time. Under a memory bound
  the worker reports a thread that could not start (the interpreter's
  RuntimeError for a stack it could not map) as the memory bound. The shipped
  `SelftestTool` (`fairlib.modules.security.sandbox_selftest`) is the bounded
  tool the proving suite runs through the real child. The `ToolExecutor` asks
  the manager's policy before every dispatch and routes a bounded one through
  `arun_tool_bounded`; with no manager bound and bounds configured (in
  settings, for a declared or named tool) it refuses with
  `SandboxUnavailableError` naming the fix, surfaced at the dispatch boundary
  as a `ToolInvocationError`, and never runs the tool in-process under
  configured bounds. The batch path takes the same branch.

- `ComputeBounds.for_tool`, `dispatch_bounds` and
  `SecurityManager.compute_bounds_for` answer a `BoundedDispatch`
  (`bounds`, `required`), a frozen keyword-only value exported from
  `fairlib`, or None for in-process: the effective bounds and the isolation
  level the run requires are one decision. A tool that declares
  `IsolationLevel.ISOLATED` is answered with a dispatch even when every bound
  is 0, so its isolation never depends on a configured cap; the manager
  refuses that run with `SandboxUnavailableError` before any child starts
  where it does not reach `ISOLATED`. `arun_tool_bounded(tool, tool_input,
  dispatch)` takes the dispatch and runs at its required level, and refuses
  anything else with `ConfigurationError`; the `ToolExecutor` passes the
  manager's answer through and refuses an answer that is not a
  `BoundedDispatch` or None. `BoundedRunEvent` carries `required` (the level
  the caller required) and `achieved` (the level the run reached, None for a
  `REFUSED` or `FAILED` run and for a `BOUND_TRIPPED` run the backend gave
  no answer for); an `achieved` level
  that does not satisfy `required`, or a `COMPLETED` or `RAISED` event
  without one, is refused with `ConfigurationError`. The request to the
  bounded child names the level the run requires. A reply is held to a fixed
  protocol ceiling of 64 MiB whatever `limits.compute.reply_bytes` says (0
  means up to that ceiling): a reply over it is a `SandboxWorkerError` and a
  `FAILED` run, never a tripped bound. Every `ComputeBounds` helper walks the
  dataclass fields, so each field is checked, clamped and read from the
  settings alike.

- `IsolationLevel.ISOLATED` runs on Linux x86_64 with Landlock ABI 4 or later
  and the seccomp filter mode; every other platform, architecture (aarch64
  included) and kernel refuses it with `SandboxUnavailableError` before any
  child starts, never in-process. The isolated child confines itself before
  its entry point is imported: it reads only the interpreter, its standard
  library and library directories, the virtual environment's packages, the
  fairlib code packages (never `fairlib/config/`) and the code of the module
  it runs, and it writes only its working directory and the null device. It
  cannot create a network or listening socket (only a connected Unix stream
  pair), start io_uring, leave its process group, trace a process, signal a
  process outside its own group, mount anything, make a namespace, read
  `/proc`, use System V IPC or POSIX message queues, start a process under the
  agent, point a file's signals at a process, change the resource limits,
  priority, scheduling or memory placement of any process but itself, change
  any file's mode, owner, times or extended attributes (by path or by
  descriptor), watch a path with inotify, list the host's mounts, bind or
  connect its Unix stream pair to a name, or change the host itself (reboot,
  modules, swap, clocks, host names, accounting), and every process it starts
  inherits all of that. Its ioctl calls are limited to a few descriptor
  queries and close-on-exec (every other command is answered with `ENOTTY`),
  and it cannot set its dumpable flag; it and every program it executes hold a
  core size limit of 1, which none of them may change, at which the kernel
  writes no core file and hands no dump to a crash-handler pipe (a host whose
  hard core limit is 0 keeps 0, and its own core policy governs). The seccomp
  filter classifies every call number through the last one Linux 6.8 defines
  and answers with `ENOSYS` any higher number and any lower number 6.8 leaves
  unassigned, so a call a later kernel adds stays closed until it is reviewed.
  The child may still read file metadata (stat, access, readlink, extended
  attribute reads), which Landlock does not govern. A plain top-level module
  is granted its own file, so a `.env` beside it stays unreadable; a module
  inside a package is granted that package's whole directory, so keep secrets
  out of that package. Its settings come from a file the parent writes into
  the working directory with the `limits` section and empty `api_keys` and
  `models`, so no key reaches it. For a tool dispatch the tool's class module
  is granted beside the entry point's. A child that cannot confine itself
  refuses the run with `SandboxUnavailableError` carrying its reason, a
  `REFUSED` run; only a step of the confinement says so. A bound the child
  cannot apply, its watcher included, is a `SandboxWorkerError`, and a
  `MemoryError` under a memory bound before the entry point is imported is the
  memory bound (`ResourceBoundExceededError`), never a host that cannot
  isolate. Known limits: below Landlock ABI 6 the child may signal only its
  own process group, so `Popen.kill()` and `subprocess.run(timeout=)` inside
  it fail with EPERM; `multiprocessing` fails (no `/dev/shm`). If the agent
  process dies, isolated code that ends its own watcher and resets its
  interval timer runs on until something outside ends it; only
  `limits.compute.max_tasks` (the systemd scope, whose runtime limit is the
  wall clock) ends it without the agent.

- `SecurityManager.available_levels()` returns the frozenset of
  `IsolationLevel` members a run of the manager reaches on this host; the
  `available` set of one `SandboxUnavailableError` is what that refusal found
  and can be narrower (an isolated child that could not confine itself leaves
  out `ISOLATED`, a task bound with no user systemd session reaches no level);
  `SecurityManager` answers what its workspace declares (on a `LocalWorkspace`,
  `BOUNDED` on Linux, `ISOLATED` beside it where the kernel probe
  finds the confinement). The `ToolExecutor` holds a tool's isolation
  declaration against the manager's `compute_bounds_for` answer, so an
  override cannot answer it away: a tool that declares
  `IsolationLevel.ISOLATED` answered None, or a declared tool answered a
  `required` level that does not satisfy its declaration, raises
  `SandboxUnavailableError` carrying the manager's `available_levels()`,
  surfaced at the dispatch boundary as a `ToolInvocationError`, never an
  in-process or weaker run. A tool that declares `ISOLATED` runs in an
  isolated child with no compute bounds configured. `arun_tool_bounded` holds
  the result of every run to the level it required: a result that reports a weaker level,
  whatever manager's `arun_bounded` produced it, raises
  `SandboxUnavailableError` carrying the manager's `available_levels()`.

- A manager that holds a capability bag runs bounded and isolated tools: the
  bag crosses to the child as its four sorted lists of grants, already
  normalized in the parent, and the child binds a `SecurityManager` built
  from that bag alone (no settings read, no key, bounds, allowlist or bus)
  around `acall`, so the grants a tool checks there are the same bag. At
  `IsolationLevel.ISOLATED` each granted path prefix is also a kernel rule:
  read-only for a tool that does not declare `SideEffect.MUTATING`, read-write
  for one that does; a granted path must exist, and a missing one is refused
  with `ConfigurationError` before any child starts and is never created,
  reported as a `REFUSED` `BoundedRunEvent`. A
  denial in the child crosses back as `RaisedInChild.denied`, a `DeniedGrant`
  (`grant_kind`, `resource`, exported from `fairlib`) valid only with the
  capability-denied kind, and the dispatch raises `CapabilityDeniedError` and
  emits `CapabilityDeniedEvent` only when the parent's own bag denies that
  resource; any other report is a tool failure of the unknown kind, so a
  child cannot forge an audited denial. The shipped rooted file tools
  (`ReadFileTool`, `GlobTool`, `GrepTool`, `ListDirTool`, `WriteFileTool`,
  `EditFileTool`) rebuild in the child through `bounded_construction`, which
  returns their root and the byte cap they resolved at construction, so the
  child never reads it again from its own settings. Tool grants, the budget,
  the input scan and egress stay in the parent. The whole package directory
  of an isolated tool's module is readable by the child; keep secrets out of
  that package. Beyond its code and working directory an isolated tool
  reaches its declared `path_grants`, under a bag only their intersection
  with the bag's path prefixes: a rooted file tool declares its root, so with
  no bag it reads its root (a rooted write tool also writes it) and nothing
  else.

- `ComputeBounds.file_bytes` and `limits.compute.file_bytes` (also a field of
  a `limits.compute.tools` entry) bound the size each file a bounded or
  isolated child writes may reach; 0 = unlimited, the shipped value. The
  kernel holds each file to it (`RLIMIT_FSIZE`), not the total the child
  writes, so a child that writes many files uses the cap once per file until
  another bound ends it. A write past it ends the child's leader with
  SIGXFSZ, and the run raises `ResourceBoundExceededError` with
  `bound=Bound.FILE_SIZE` (a `BOUND_TRIPPED` `BoundedRunEvent`), reported at a
  tool boundary as `ResourceExhaustedError`; an entry point that ignores
  SIGXFSZ sees the write fail with EFBIG, and that failure is its own raise.
  The child states the limit it applied in its handshake, and a handshake that
  states none within the bound is refused as a `SandboxWorkerError`.

- `ComputeBounds.max_tasks` and `limits.compute.max_tasks` (also a field of a
  `limits.compute.tools` entry) bound the processes AND threads a bounded or
  isolated child's whole tree holds at once, the child's watcher and
  any thread a library starts included; 0 = unlimited, the shipped value. A
  run with it set starts its child through `systemd-run --user --scope`
  (looked up in `/usr/bin` and `/bin` only, never the agent's `PATH`, and
  started by its resolved path; an isolated dispatch whose write grants hold
  it or a link on its way is refused before the child starts) with
  `TasksMax` at the bound, so the tree stays held whatever session or process
  group it moves to; a fork or a thread past it fails inside the child, which
  is the entry point's own raise, and no bound trips. With a wall clock set,
  the scope also stops the tree at the wall clock plus the kill grace
  (`RuntimeMaxSec`, then SIGKILL after the grace), a backstop behind the
  parent's own deadline that also ends a tree whose watcher was killed;
  that stop is the wall bound. The scope needs a user systemd session with the
  pids controller delegated to it; without one, a run with a task bound raises
  `SandboxUnavailableError` before any process starts, and never runs without
  the bound; a session that goes away after that check, so that `systemd-run`
  itself fails to start the scope, is the same refusal. The child states its
  cgroup's task limit in its handshake, and a handshake that states none
  within the bound is refused as a `SandboxWorkerError`.

- `BoundedResult.artifacts` maps the name of each regular file an entry point
  left at the top level of its child's working directory to its bytes: a
  read-only mapping, empty by default, whose names are plain file names (never
  a path). The child reads the files after the entry point returned or raised,
  never through a symbolic link, and a run that leaves more than 32 MiB of
  files and returned is a `SandboxWorkerError` rather than a cut result, while
  one that raised keeps its raise (type, text, kind and denial) with no files
  and a note in its text; the files count against the reply's cap. A file the
  child could not read (a pipe, a device, a symbolic link, a file it may not
  open) is left out and named, with the reason, in the run's `stderr`. A tool
  dispatch returns no files: its output is its `output_schema` value, so what
  a tool writes to its working directory stays there and never fails the
  dispatch. The child's `HOME`, `TMPDIR` and `MPLCONFIGDIR` are a `.cache`
  subdirectory of its working directory, so a library's caches and temporary
  files are never artifacts. The parent never reads the child's working
  directory; it removes it after the run by descriptor and without recursion,
  whatever depth of tree the child left, and a directory it cannot remove is a
  `SandboxWorkerError`. A test scans fairlib for `exec`, `eval` and `compile`
  calls and finds none. A reply frame that holds more than about a million
  lists, objects and members is refused before it is parsed, a
  `SandboxWorkerError`, so a small reply cannot expand in the agent's memory
  to many times its size.

- `ComputeBounds.max_tasks`, `limits.compute.max_tasks` and a
  `limits.compute.tools` entry's `max_tasks` refuse 1 and 2 with
  `ConfigurationError` (a settings validation error in the schema): a
  child's leader, its watcher and the fork that starts the watcher are
  three tasks at once, so no run starts under fewer. Migration: a bound of
  2, which failed every run, becomes 3 or more.

- `current_request_index(messages)` in `fairlib.core.message`: the index of the request
  of the turn in progress (the latest user message holding no
  `Message.provenance`: a summary exchange, a context provider's contribution or an observation
  holds one and is skipped), or `None`. `SessionLog.compact` keeps that
  message verbatim whatever a compactor asks for.
- `JobRecord.result` and `JobCompletedEvent.result`: the answer a succeeded
  orchestration job returned, `None` otherwise.
- `make qa-standalone`: the security tests under a managed CPython 3.13 with the base, the `openai` extra (the
  secure-configuration tests drive a real `OpenAIAdapter`) and the `test` extra at their `uv.lock` versions, run from
  a copy of the working tree; the CI job `standalone-security` runs it.
- `security.grants` in settings (null by default: no bag); `SecurityManager.from_settings` attaches the bag it
  lists. Path prefixes are absolute after `~` expansion; `models` holds model ids as the adapter reports them
  (`describe_config().model_name`), not aliases.
- `fairlib.core.limits.exact_int(value, name, minimum=0)`: an integer setting or argument read without conversion.
- `SelftestTool` command `tick:seconds`: burns CPU for that long and writes `tick N` to its standard output each
  second, so a bound that stops it shows the partial output the tripped bound carries.
- `AbstractTool.path_grants` and `PathGrants(read=, write=)`: the host paths a tool's isolated child is granted,
  absolute and resolved when built; the tool conformance check `path_grants_well_formed`.
- `SandboxWorkerError.Kind` (keyword `kind=`, `UNKNOWN` by default): which part of a bounded run failed (`REQUEST`,
  `ENTRY_POINT`, `START`, `INTERNAL`, `CANCELLED`, `DIED`, `BAD_REPLY`, `CHILD_STATUS`); every `SandboxWorkerError`
  fairlib raises names one, and a tool failure caused by one of kind `DIED` or `START` is retryable.
- `ResourceBoundExceededError.stdout` and `.stderr` (keywords `stdout=`, `stderr=` and `output_bytes=`): the
  partial output of a run a bound stopped (wall, output, CPU, file size, memory), each stream cut to as many
  characters as `limits.compute.output_bytes` when it is set (the `output_bytes=` argument; text of multi-byte
  characters can hold up to four times that many bytes), else to the 16384-character error-text ceiling, and never
  part of the message; `ResourceExhaustedError.stdout` and `.stderr` (keywords `stdout=` and `stderr=`) carry them
  through `classify` and `with_tool_name`, and its observation shows them to the model. A named run, a code tool's or
  a tool's run in fairlib's child, has one output stream: its `stdout` is empty and what it printed is in `stderr`.
- `AbstractModelAdapter.control_token_texts()` (the default refuses with `ConfigurationError` until an adapter
  declares; the shipped hosted adapters and `LoadBalancerAdapter` declare `frozenset()`, `HuggingFaceAdapter` its
  tokenizer's texts, `OllamaAdapter` the texts of its server's verbose `/api/show` reply, refusing before that read);
  the model adapter suite's rows `control_token_texts_declared` and `control_token_texts_complete`;
  `ModelAdapterCase.expected_control_texts` (a `frozenset[str]` or None; anything else is refused with
  `ConfigurationError` when the case is built).
- `limits.persistence.max_document_bytes` (0, off by default): the bytes a persisted JSON file (a session,
  day ledger, work-queue job or claim marker, FAISS mapping) may hold when `read_json_document` reads
  it back; a longer file is refused with `ConfigurationError` naming the file and the cap, after at most one byte
  past the cap is read.
- `SecurityManager.bind_event_bus`: the bus a manager publishes on, replaced by a later
  bind, and `None` detaches it; `SimpleAgent` and `build_worker_manager` bind theirs through it.

- `settings_overlay` is exported from top-level `fairlib`, beside `configure_settings`, `load_settings` and
  `settings`.
- An orchestration group is exported from top-level `fairlib`: `AbstractJobStore`, `WorkQueue`, `JobRecord`,
  `JobStatus`, `FileJobStore` and `JobRunner`, beside the `Job*` events and the orchestration errors.
- `demos/autograders/autograder_common.py`: the helpers both committee autograder demos share (`create_agent`,
  `format_report`, `setup_knowledge_base`), built from top-level `fairlib` names only. `format_report` writes plain
  text, and `setup_knowledge_base` returns None only for a materials folder with no document it reads and raises
  any other failure.
- `RunPythonTool(root, wall_seconds)` (`run_python`; it and its `PythonRunResult` are exported from `fairlib`) runs a
  Python file of `root` as a script, as `python <file>` would from `root`, in an isolated child through a driver it
  runs with its call's `context.workspace.run_entry_point`, and returns `exit_code`, `stdout`, `stderr` and `timed_out`. Its input
  is `{"file": ...}`, a path relative to `root` under the rooted tools' rules. The tool reads every regular file of
  `root` in the agent's process, binary files included, except the `__pycache__` directories, and a fixed driver
  writes them as copies in the child's own run directory: the script runs as `__main__` with its own directory first
  on `sys.path` and the copy of `root` as its working directory, so it imports the modules beside it and reads the
  data files of `root`, and the child is never granted `root`, so nothing it writes changes them. A link out of `root`
  or to a directory, a broken link, a special file, a name that is not UTF-8, an unreadable file or directory, and
  files together past `limits.compute.request_bytes` (counted as the base64 text sent, or 256 MiB when that setting is
  0) are refused with `ToolInvocationError` naming the path; nothing is skipped silently. `exit_code` is 0 for a clean
  end, the code `sys.exit` was given (a message given instead is printed to `stderr` and is 1), and 1 for an uncaught
  exception, whose traceback from the script's first frame is in `stderr`; it is None when the run produced none (the
  wall bound ended it, with `timed_out` true, or it raised outside the script). A run the wall bound ended has an
  empty `stdout` and a `stderr` holding what the script wrote to the process's descriptors, then a note naming the
  bound; what it printed through `sys.stdout` and `sys.stderr` is lost with the child, and so is the report a
  `CodeExecutionTool` run was building. In `stdout` and `stderr` the files
  read by their paths relative to `root` (`File "solution.py", line 5`, `__file__` as `main.py`, the working directory
  as `.`), as the model names them to its tools: the driver rewrites the absolute path of the child's own run
  directory out of both streams and leaves other text that resembles a path as it is. Standard input reads as empty,
  and each of `stdout` and `stderr` keeps its last 65,536 characters with a truncation note. `wall_seconds` is
  required and greater than 0, as for `CodeExecutionTool`; with no security manager bound the call raises
  `SandboxUnavailableError`.

### Changed
- The pyright gate (`make qa-types`, `scripts/pyright_baseline.py`) covers `tests/` as well as `fairlib/`, held at 0: `[tool.pyright] include` is `["fairlib", "tests"]`. Each test that passes a wrong type on purpose carries a targeted `# pyright: ignore[rule]` on that line.
- **Breaking:** `Example(user, steps, name=None)` is a worked example built from the step values (`ToolCallBatch`, `Observation`, `FinalAnswer`). It refuses a name that is neither None nor a non-blank str, an empty example, an observation that does not answer the next call of the batch before it, an observation with media, a step that follows a call with no result, and a final answer that is not last, each with `ConfigurationError`. A text example is not supported. Migration: write each example's turns as the steps a run commits; an example may open on an `Observation` and end on a `ToolCallBatch`.
- **Breaking:** `PromptBuilder.set_example_renderer(planner)` renders the examples through the planner's `render_step` and `render_observation`, the turns its history holds; a builder holding examples with no renderer, or whose renderer writes a native tool-call turn, refuses to render with `ConfigurationError`. As it renders an example, the builder refuses with `ConfigurationError` an entry that is not an `Example`, naming its index, and, naming the example and the step, a call or an observation naming a tool its catalog (`add_tool_registry`) does not hold and a call input its tool's `input_schema` refuses, so every planner that renders examples through it gets the check. `set_example(name, user, steps)` takes the example's fields. Migration: `set_example(name, text)` becomes `set_example(name, user, steps)`.
- **Breaking:** `ReActPlanner` renders every example in the reply format of the path a call takes, and refuses at preparation, with `ConfigurationError`, an example whose turn its reader does not read back as the same step; its builder refuses an unregistered tool and a refused input as it renders. `ReActPlanner.validate_examples` is removed; `render_system_prompt()` runs both checks. Migration: call `render_system_prompt()` to check the examples before a run.
- **Breaking:** agent documents are version 1.7: `prompts.content.examples` holds structured example documents; a 1.0-1.6 document's examples are dropped, and a text example at 1.7, or a step whose content holds a key or value its step does not write back, is refused with `ConfigurationError`. Migration: write the examples again as structured `Example` values and export the agent.
- The committee autograder demos write the manager's worked examples as structured `Example` steps, and `demos/autograders/autograder_common.py` holds no `assistant_turn`.
- The adapter demos (`demos/models/demo_*_adapter.py`) send each user turn once and append the model's reply to the conversation, so the next turn sees it.
- **Breaking:** `SafeCalculatorTool` is renamed `SimpleCalculatorTool`, its tool name is `simple_calculator` and its module is `fairlib.modules.action.tools.builtin_tools.simple_calculator`. Migration: rename the import and any saved agent document or prompt that names the tool `safe_calculator`.
- The tool catalog lists the fields of a nested object (a field's own object, its union members', or its array item's) below the field, one indent deeper, in the same `key (type, requiredness): description` form, so a nested field's description reaches the model; the field's type reads as the object's title, or `object`. Under a union of more than one member, each object member's fields follow a line naming the member (`Circle:`), one indent deeper. A model met again inside itself lists its fields once.
- `SummarizingCompactor` sends the summarizer the transcript quoted, as `The exchange to summarize:` followed by the transcript between `<exchange>` and `</exchange>`, so the exchange's last user line reads as part of it and not as a question to answer.
- **Breaking:** `WorkerSummaryResult` takes `failed_calls: Tuple[FailedCall, ...] = ()` and no `ok` field. `WorkerAgentTool` fills it with the failed `ToolCallPostEvent`s (paused ones excepted) of the worker's run, the run the first `AgentRunStartEvent` published from inside the delegation names, when that run made tool calls and none succeeded (a call whose result the worker's loop withheld, or its verifier rejected, succeeded: the tool ran); another agent's run on the same bus, and a run the worker's tool starts, never count. `ok` is a property, True when `failed_calls` is empty, and the communicator's `ok` metadata follows it. A worker with no bus, or one that publishes no `AgentRunStartEvent`, reads as ok. When `ok` is False, `render()` appends one note on a line of its own: `(Worker '<name>' was refused calling '<tool>'. A refusal does not depend on how the subtask is worded, so delegating it again is refused again.)` when every failed call is a policy refusal (`CAPABILITY_DENIED`, `EGRESS_DENIED` or `REFUSED`, not retryable), `(Worker '<name>' finished with no successful tool call, and its calls failed for a reason a retry may fix, so delegating it again may succeed.)` when every one is retryable, and `(Worker '<name>' finished with no successful tool call, so no tool result stands behind this answer.)` otherwise. `AbstractAgent.events` says a delegation reads a run's outcome from the post events carrying the run id its start event names. Migration: read `ok` or `failed_calls`; build a result with `failed_calls`.
- **Breaking:** `UnverifiedCompletionEvent` takes `run_id`, its first field, the id of the executor run the agent runs in, as every run event does; `SimpleAgent` sets it. Migration: pass `run_id=` where one is built.
- A rooted file tool's missing-path error reads `the path of a file directly inside it has the form 'notes.txt', not '<root>/notes.txt'`.
- The evaluation SUMMARY legend says what the condition column holds: the name of the variant a cell ran, a dash for none.
- The cost ledger suite's `a_delta_never_takes_a_day_below_zero` row reports `after a delta past the total and an apply of 1.0, spent(<day>) is 1.0`.
- `demos/mcp/demo_mcp_server.py`, `demos/mcp/demo_mcp_agent_tool_calling.py` and `demos/conformance/demo_input_screen_conformance.py` run on `qwen25-14b` (one GPU, about 30 GB); `demos/file_tools/demo_agentic_search.py`, `demos/file_tools/demo_sandboxed_edit_run.py`, `demos/rag/demo_rag_from_documents.py`, `demos/reliability/demo_action_verifier.py` and `demos/getting_started/demo_settings.py` run on `qwen3-coder-30b` (two GPUs, about 60 GB in total). `FAIR_LLM_DEMO_MODEL` overrides the model where a demo reads it.
- `SimpleCalculatorTool` returns an int for a whole-number result, so `1024 / 256` is `4`, and a float otherwise.
- A catalog field with no description renders its name, type and requiredness only: `input (string, required)`.
- `RecallContextProvider` and `RecallTool` head the recalled facts with `Facts kept from earlier (they may be out of date; if this conversation says otherwise, it wins):`.
- `SummarizingCompactor`'s summarizer instruction asks for plain sentences with no markup or math notation and each number exactly as the exchange states it, with none worked out.
- Compaction marks a cut `...[N chars not shown]...`, and the recap request that can open a view reads `Please provide a brief recap of our earlier conversation turns, which were compacted.`, naming nothing above it.
- `GrepInput.glob` states that it matches at any depth below `path`, files directly in `path` included, one pattern per call.
- **Breaking:** every conformance finding carries a detail: `passed(check, detail)` and `ConformanceFinding.detail` take one, a `body_check` body returns what it observed and raises `Wrong` for what is wrong, and a body that returns an empty text fails with `the check reported nothing it observed`. Migration: a custom row passes its detail and raises `Wrong` where it returned its problem.
- A vector store finding shows a callable filter value by its name, with no address, so its detail is the same on every run.
- **Breaking:** `TraceStepRecord` carries `run_id`, the run its records carry, and `AgentRunTrace.steps` groups a trace's records by run and step, so the runs of one `with TraceRecorder` block, and a delegated worker inside one run, keep their steps apart; `before_first_step` holds a run's records before its first step and any record delivered outside every run. Migration: construct `TraceStepRecord(run_id=..., step=..., events=...)`.
- A `ChatModel` deadline's `DegradedResponse` names the phase it cut in plain words: the request, the streamed request, or the read of what the model declares before the request is sent.
- `ToolCallPostEvent.error` is typed `Optional[ToolInvocationError]`.
- Every `settings_overlay` refusal quotes the dotted key it refuses, and a missing field names the section that lacks it.
- **Breaking:** a tool input's `json_schema_extra` may set only `title`, `description`, `examples`, `deprecated`, `readOnly`, `writeOnly`, `$comment` and keys starting `x-`; any other keyword, or a callable, is refused with `ConfigurationError` at registration. Every schema dialect drops `x-` keys as annotations. Migration: declare a constraint on the field (`Field(ge=...)`, a type), not in `json_schema_extra`.
- **Breaking:** the agent document is version 1.6. `ResolvedSettings.default_model` and `DefaultModelOverlay` are gone; `resolved_settings.default_model` is dropped from a 1.0-1.5 document and refused at 1.6 naming its field path, since the `model` section records the model the agent ran on. Migration: set `version: '1.6'` and delete each `resolved_settings.default_model`, or export again.
- `BudgetExceededError` and `BudgetExceededEvent` carry an `EXTERNAL_TOOL` ceiling and count as ints; a `SESSION` or `DAY` limit stays USD as a float.
- **Breaking:** `AnthropicAdapter` declares no `temperature`, `top_p` or `top_k`, and a call passing one is refused at wiring time by the capability gate. Migration: drop the option.
- **Breaking:** `HuggingFaceAdapter` generates every reply, whole or streamed, with the model's `generate` and decodes only the new ids, whitespace kept, so a whole reply and a stream of the same ids are the same text; it takes no `batch_size`. Migration: drop `batch_size=`.
- `SummarizingCompactor` reports a failed token estimate once per call: as a `DegradedResponseEvent` on its bound bus, or as a WARNING when it holds no bus.
- The evaluation `SUMMARY.md` legend explains every count column.
- **Breaking:** a model call publishes its events (`ModelRequestEvent`, `ModelInvocationEvent`, `CapabilityDeniedEvent` and the rest) once on each bus bound to its `ChatModel` with `bind_event_bus` and on the bus of the agent run it is made in, so agents sharing one model each hear only their own calls. `SimpleAgent.arun`, `ToolExecutor.run` (its own bus, or with none the bus of the run around it), a `WorkerAgentTool` delegation (the worker's declared `events`) and `TraceRecorder.arun` (its bus) carry that run's bus; `SummarizingCompactor` publishes its summarizer's calls on the bus bound to it. A manager's bus hears the manager's own model calls and none of its workers': subscribe on each worker's `events`, or bind a bus to the model to hear every call it makes. A custom worker that declares no `events` publishes its model calls nowhere. `SimpleAgent` never binds its bus to its model, `TraceRecorder.arun` reads no `agent.llm` and refuses none, and `SummarizingCompactor.bind_event_bus` binds nothing to its model. A tool's call to a model the capability bag denies publishes one `CapabilityDeniedEvent` with `tool_name` "" on the run's bus. `AbstractAgent.events` states that an agent never binds its bus to its model, and the `bind_event_bus` members of `Compactor`, `AbstractLongTermMemory`, `ContextProvider` and `AbstractTool` route only their own events.
- `GrepResult` carries `glob` (the filter the call gave, None by default), `files_searched` (the first 20 of the files it searched, relative to the root, in search order; a search stopped at `max_matches` lists only the files it reached) and `searched_count` (how many files it searched). A search with no match says what it searched: `No file matched the glob 'G', so no file was searched for /P/.`, `No file was searched for /P/.` when the path holds no file, or `No matches for /P/ in the N file(s) searched: a, b, c.` naming at most 20 files and then how many more. Migration: code that builds a `GrepResult` passes `files_searched` and `searched_count`.
- `ToolExecutor`'s `OBSERVATION_TRUNCATION_MARKER`, the text that ends an observation cut at `max_observation_chars` and that the cap counts, reads `\n... [observation truncated: the rest of this result is not shown]`, so the model reads that the result goes on past the cut. A tool whose observation is no longer than the marker plus one character reads `observation_backstop` as not observed in its conformance report.
- `HuggingFaceAdapter` ends the plain `role: content` transcript it sends a tokenizer with no chat template with an `assistant:` line, and cuts that request's reply where a line opens a user or assistant turn (`user:`, `assistant:`), beside the call's own stop strings; a templated request's stops are the call's own.
- The tool-input screen's refusal reads "Its input holds text the security screen does not allow, and any call whose input holds that text is refused the same way.", so the model reads that the text is refused, not only the one call; the screen's reason stays in the log.
- **Breaking:** `ToolInvocationError.Kind.SANDBOX_FAILED` is the kind `ToolInvocationError.classify` gives a `SandboxWorkerError` (the separate process a call ran in failed for a reason that is not a resource bound); it is a call that ran and failed, not a refusal, and the `SandboxWorkerError` stays the cause with its own kind. A bounded child cannot report it for its tool's own failure, which reads as `UNKNOWN`. The `SandboxWorkerError` texts for a reply or a request over its cap name the cap in bytes and no settings key, as does every tool error text the model reads (the code tools' request cap, the grading tools' read limit, `ShellTool`'s timeout ceiling in seconds). Migration: route a worker failure on `error.kind is ToolInvocationError.Kind.SANDBOX_FAILED` instead of `UNKNOWN`.
- `BoundedRunEvent.achieved` names the level a `BOUND_TRIPPED` run reached when the backend answered for the run, as it does for a wall-clock, CPU, file-size or memory trip, and the audit line's `achieved` with it; an output bound the backend raised names none, and a `REFUSED` or `FAILED` event still carries none.
- `ActionVerificationEvent` fires for each decision the action verifier returns; a verifier that raises or returns no `VerificationResult` fires none, and the run ends with its error (`ActionVerificationError` for a non-fairlib error or a bad return). Migration: read a verifier fault from the error or from `AgentRunEndEvent.error_type`, never from a failed `ActionVerificationEvent`.
- `RAGQueryTool.description` asks for citations: "Each returned passage carries a marker; your final answer cites each fact it takes from a passage with that passage's marker, and invents no marker.", so every grounder the tool drives gets the duty through the tool catalog.
- The "semantic" chunking strategy starts a chunk at a paragraph that is one markdown heading line (`# ` to `###### `) and keeps each list item line (`* `, `- `, `+ `, `1. `, `1) `) a unit, so a list lands in its heading's chunk when it fits; a unit over `max_chars` is still cut at sentence ends.
- The `GroundedContextBuilder` contract states that a document's marker depends only on the document and its place (`start_index` plus its offset), and the suite's `a_document_keeps_its_marker_at_its_place` row checks it, failing a builder that returns too few sources on the markers it gave.
- `RAGQueryTool` refuses with `ToolInvocationError`, naming the grounder, a marker other than the one a passage of the run was first given, as it refuses one marker for two passages; nothing of that retrieval is kept.
- **Breaking:** `FinalAnswer` gains a keyword-only `thought` (the `Thought` the model wrote before its answer); the step document holds it under `thought`, and `from_dict` refuses a document without the key, so a session written by an earlier build is recorded again. `ReActPlanner` sets it, and `render_step` stores a final answer under it, or under an empty thought when it has none.
- A log record that repeats a handled outcome a typed event or a typed error already reports is at INFO, so a program with no logging set up prints none of them: an egress or capability denial, an empty `network_egress` declaration or a malformed host in one, an authorizer rewrite whose arguments do not validate, an input-screen refusal of a tool input, a user turn, a tool result or a context message, a dispatch the sandbox refused, a planner parse retry (its text reads "Planner reply did not parse"), the parse error that ends a run, `MaxStepsExceeded`, `LoopGuardStoppedError`, a final answer cut off by the output budget, a RAG retrieval failure and a grading call failure. A fault nothing else reports stays at WARNING.
- `HuggingFaceAdapter` starts its pipeline's call count again at every call, so transformers does not warn that the pipelines are used sequentially.
- `demos/rag/demo_faiss_rag_from_readme.py` and `demos/rag/demo_rag_from_documents.py` print their progress instead of configuring INFO logging.
- Every demo that generates decodes greedily: a `HuggingFaceAdapter` is built with `do_sample=False`, and an Ollama, OpenAI, Gemini or load balancer model carries `options={"temperature": 0.0}` (in `demos/models/demo_model_manager.py`, every Ollama and Gemini row reads `temperature: 0.0`). `demos/models/demo_anthropic_adapter.py` sends no sampling option.
- `demos/mcp/demo_multi_agent_research_team.py` gives each model turn a 2048-token budget, which holds the manager's longest turn (a writer delegation carrying every figure, or the final report); a scripted run the team does not finish ends the demo with its error and exit status 1, without the interactive part; the model is `FAIR_LLM_DEMO_MODEL`, `qwen3-coder-30b` by default.
- `demos/planner/demo_temporal_context.py` gives its assistant the role sentence "If you do not know a fact, say that you do not know it.", so a run with no Current Time section answers that it does not know the date.
- **Breaking:** `ToolSource` lives in `fairlib.core.interfaces.tool_source`, and `fairlib.core.interfaces.tools` holds `AbstractTool` alone. Migration: `from fairlib.core.interfaces.tools import ToolSource` is `from fairlib.core.interfaces.tool_source import ToolSource`, or `from fairlib import ToolSource`.
- **Breaking:** `AgentFactory`'s file methods are async and read or write the file off the event loop: `read_document`, `save`, `save_multi`, `load`, `load_multi` and `load_prompts_into`, and the root functions `save_agent_config`, `save_multi_agent_config`, `load_agent`, `load_multi_agent` and `load_prompts_into_agent`. `export`, `export_multi`, `from_document` and `from_multi_document` do no I/O and stay sync. Migration: `await` each call, or `asyncio.run(...)` from sync code.
- **Breaking:** the core helpers another package imports are public names of their modules, none exported from `fairlib`: the modules `fairlib.core.model_options`, `fairlib.core.safe_files` and `fairlib.core.loop_lock`, and the functions `tool_executor.check_wiring`, `prompts.models.validate_planner_keywords`, `persistence.read_capped`, `types.plain_name`, `agent_config.wrap_validation_error` and `security_context.bag_of`. `tests/core/test_privileged_access.py` holds fairlib's own code to its scope rule: a private name, or any name of a private module, is imported or read only inside the package that holds it; a check against a shipped type sits only in a composition root; a contract member is read by name only in the files it names. Migration: drop the leading underscore from an import of any of these names.
- **Breaking:** `SimpleAgent.llm` is a checked property: a model assigned after construction must declare the planner's `model_needs` and be the planner's own `llm` when it holds one, else `ConfigurationError` at the assignment and the agent keeps its model. A bare adapter is refused with how to wrap it, as at construction. Migration: assign a `ChatModel` that declares the planner's `model_needs`, and the planner's own `llm` when it holds one, or build a new agent around the new model and its planner.
- **Breaking:** a top-level `SimpleAgent` run appends a `Pending` naming no call, holding its `RunState` (step, guard digests, tallies, the EXTERNAL count and each tool's `run_state`), with each tool step it commits, in the same append; a delegated run writes none. `session_log.status` still reads PAUSED only while a `Pending` holds a request. Record sequences gain one `Pending` per committed tool step; a tool whose `run_state` is not JSON fails the run at its first committed tool step, typed, with the step kept. `AbstractTool.run_state` is awaited after each committed tool step and at a pause; `restore_run_state` when a run resumes after a pause or a crash. Migration: a test pinning a log's record sequence expects one `Pending` per committed tool step of a top-level run, and a stateful tool's `run_state` returns JSON.
- **Breaking:** `arun(goal, resume=True)` after a crash goes on from the state saved at the last committed tool step: it keeps the run id, the step count `max_steps` bounds and the repeated-call guard's digests, and a stateful tool (such as `RAGQueryTool`'s source markers) gets its state back. Such a resume is held to the paused-run rules: no `generation_options`, and the validator, verifier and hooks its run was given. A turn whose run ended failed with every call settled is continued by a new run, with a new run id and its counters from zero. Migration: a crash resume passes no `generation_options` and the validator, verifier and hooks its run was given, and has only the steps `max_steps` left it; to start over, run the goal as a new turn, after `session_log.abandon` when a call has not settled.
- **Breaking:** `SimpleAgent` refuses with `ConfigurationError`, at construction and when its planner is set, a planner whose `model_needs` asks for `tool_calling` the model's capabilities declare False, `tool_results` they declare False, or generation options they do not declare; the refusal names the planner, what it asks for and the model, and a refused assignment keeps the current planner. A model that has not yet stated `tool_results` is accepted, and its first role "tool" observation is refused. Migration: pair the planner with a model that declares what it needs, or use a planner that needs less.
- **Breaking:** under a security manager, `ToolExecutor` refuses a tool needing a level the manager's workspace does not declare in `Isolation.levels` (its `exec_isolation`, or the level `compute_bounds_for` answers) with `SandboxUnavailableError` when the tool first becomes visible in a run and at each dispatch, before it starts; the refusal ends the run, around a worker too, and no model reads it. A host without the isolated level ends at run entry any run that registers `ShellTool`, `RunPythonTool` or `CodeExecutionTool` under a manager, an `MCPServer` serving one refuses to start, and a `compute_bounds_for` refusal ends the run in the same way. `route_for` answers `REFUSED` for such a tool, and a CHILD or EXEC route carries a reason only with no manager bound. `ManagedWorkspace.check_wiring(level=None)` takes the level the tool's runs need and refuses it the same way. Migration: run such a tool on a workspace that reaches its level, or leave it out of the registry on a host that does not.
- The tool suite reads a route the case's manager refuses for a level its workspace does not reach as the route with no manager, its reason the refusal, so the rows that dispatch the tool are not observed; no other refusal is read that way.
- **Breaking:** `MCPClient.call_tool` returns a `MediaResult` and `MCPToolAdapter.output_schema` is `MediaResult`: a text block is a line of its text, a declared media block one of its blocks, and any other block a line naming its type and size, never its payload. Migration: read `.result` for the text and `.blocks` for the media.
- **Breaking:** `rendered_observation(planner, observation, call_id)` in `core.session_log` takes the `Observation` and appends its media to the rendered turn. Migration: pass the stored `Observation` in place of its tool name and text.
- **Breaking:** `Observation.from_dict` requires the `media` key `to_dict` writes. Migration: a hand-written document adds `"media": []`.
- `MCPServer` dispatches each call through `ToolExecutor.aexecute_batch`; a spent external budget reaches the client as the refused call's text, "This run's budget of N external tool calls is spent.".
- **Breaking:** `SimpleAgent` runs one run at a time: `arun` while a run of the same agent is in flight, and setting its `session_log` then, raise `ConfigurationError` with nothing written. Migration: build one agent for each run that runs at once.
- The evaluation runner counts a task's steps from the `AgentStepEvent`s whose `step` is an int; an event holding anything else is not counted.
- The `AgentBuilder` suite's `the_agent_has_a_bus_on_events` row runs the built agent once on the case's task through a `TraceRecorder` and fails a run that publishes no `AgentStepEvent` on `events`. Migration: a builder's agent publishes one `AgentStepEvent` per step.
- **Breaking:** every `bind_event_bus` fairlib declares or ships, but `ChatModel`'s, takes `events: Optional[AgentEventBus]`, replaces the bus bound before, and detaches on None: `AbstractPlanner.bind_event_bus` (its default does nothing), `ReActPlanner`, `ToolExecutor` and `SessionLog`, as `Compactor`, `ContextProvider`, `WorkQueue` and `SecurityManager` do. `ChatModel.bind_event_bus(events)` and `unbind_event_bus(events)` add and remove one binding, since agents share a model. `PlannerCase`'s row `bind_event_bus_takes_a_bus_and_none` binds two buses and then None, and fails a planner whose plan step still reaches either bus. Migration: a custom planner's `bind_event_bus(self, bus)` becomes `bind_event_bus(self, events: Optional[AgentEventBus])` and emits nothing once given None; a caller naming `bus=` names `events=`.
- `checked(value, kind, owner, hint="")` (`core/limits.py`) returns value when its real type is kind or a subclass, and otherwise raises `ConfigurationError` reading "<owner> takes a <kind>; got <type>." and then hint. `SessionRegistry` and its `list_sessions`, `SessionLog.open`, `SessionLog.compact`, `TranscriptView`, `WorkQueue` and its `bind_event_bus`, `FileJobStore`'s events, `JobRunner`, `WorkerAgentTool` and its side effect, a worker's `session_log`, `ChatModel` and its `bind_event_bus`, `CostBudget`'s ledger, a budget passed to `SimpleAgent`, `ModelInvocation` or `cost_budget_scope`, `SecurityManager`'s workspace and input channel, `ToolExecutor`'s registry, `ToolRegistry.add_source`, `TraceRecorder`, `AgentFactory`'s workspace, `consume_model_stream`'s stream filter, `render_side_effect_hint` and `SimpleAgent`'s compactor, context providers, session log, events and durable executor refuse a value of another type in those words, as `checked_chat_model`, `checked_planner`, `checked_security_manager` and `checked_tool_executor` do with their hints. `checked_durable_executor` (`core/tool_executor.py`) is removed. Migration: a check that read the old words of one of these refusals reads the new ones; a caller of `checked_durable_executor` calls `checked(value, AbstractDurableExecutor, owner)` on a value that is not None.
- **Breaking:** `SimpleAgent(lifecycle_hooks=)` and `arun(lifecycle_hooks=)` take a `LifecycleHooks` record or None; anything else is refused with `ConfigurationError`. Migration: `CallableLifecycleHooks(pre_model=f, post_tool=g)` becomes `LifecycleHooks(pre_model=f, post_tool=g)`, an `AbstractLifecycleHooks` subclass becomes its two methods passed the same way, `HookResult.proceed_default()` becomes `return None`, `HookResult.veto(reason)` from a pre-model hook becomes `HookVeto(reason)`, and `HookResult.modify_observation(text, reason=)` becomes `ObservationRewrite(text, reason=)`.
- **Breaking:** `synthetic_tool_observation(tool_name, reason)` takes no `dispatched` argument and always says the tool gave no result. Migration: drop `dispatched=`; a call that must not run is refused by an `Authorizer`, and the agent writes the observation of its `Deny`.
- The note an observation starts with when an authorizer or a person changed a call's arguments names the arguments, says that what follows is the outcome of the call with them, and says the change is the authorizer's (or the person's) decision, not an error to fix with another call.
- `demos/reliability/demo_lifecycle_hooks.py` puts each decision on its own seam: a Perception drops the mention, a `HelpDeskPolicy` authorizer denies a forbidden tool and caps a ticket read with `Allow(arguments=)`, the pre-model hook vetoes a password request before the model is called, the post-tool hook labels each observation, and a run passes a daily quota as `arun(authorizers=)`.
- **Breaking:** `AbstractAgent.arun(user_input: object, *, resume=False)`: `user_input` is whatever the caller gives, and an agent turns it into its user turn and refuses what it cannot take with `InvalidAgentInputError`. `SimpleAgent.arun` and `TraceRecorder.arun` take `object` too. An implementation of `AbstractAgent` widens its `arun` annotation to `object`.
- `SimpleAgent.arun` runs the perception first, then the user-turn check, then the input screen on the perceived text, and only then starts the run and commits the turn, so a refused input starts no run and writes nothing. A perception's own `FairlibError` propagates, and one that raises anything else or answers anything but a `Message` ends the call with `ConfigurationError`, which names the raised type and none of its text. A `ResumeInput` is never perceived: it resumes the paused turn.
- `SimpleAgent.arun(..., resume=True)` on an unfinished turn reads no `user_input`: nothing is perceived or screened, any object (None included) is accepted, and `AgentRunStartEvent.input` is the recorded turn. On a finished log it reads `user_input` as a plain run does, perception included.
- `AgentRunTrace.input` from `TraceRecorder.arun` is the text of the turn the run started with, so a perception's redaction holds in the trace; for an input refused before the run starts it is the text of a `Message` input, or the input's type name for any other, so no raw text reaches the trace.
- The `InputScreen` docstring says the user-turn site hands the screen the text of the turn a Perception made of the caller's input.
- `demos/security/demo_input_validation.py` adds a Perception that redacts email addresses before the screen, the log and the model read the request.
- **Breaking:** `AbstractPlanner.render_step(step)` and `AbstractPlanner.render_observation(tool_name, observation, call_id)` replace `format_turn_for_memory` and `format_observation_for_memory`. Both are abstract and pure by contract, each a function of the record and the planner's configuration (its model's declared capabilities, its tool registry and the settings it read at construction) with no I/O and no state written, and fairlib calls them when a step or a result is committed and on every read of the view, so a history reads in the current planner's format and re-renders after a planner or configuration change. `call_id` is a required `str`: the action's `provider_call_id` when not empty, else the id fairlib minted. A planner renders every batch of at most `max_actions_per_turn` calls (any count when that is `None`). Migration: rename the two methods of a custom planner and drop the `call_id` default; a planner keeping fairlib's observation block returns `Message.user(observation_text(tool_name, observation))` from `render_observation`, as `ReActPlanner` does.
- **Breaking:** `TranscriptView(session_log, planner)` names the planner that renders the log: each read renders every stored step through `planner.render_step` and every observation through `planner.render_observation`, keyed by its action's `provider_call_id` or else its call id, an observation whose step the view no longer reads included, and fairlib stamps the observation `Provenance.OBSERVATION`. A user turn, a correction and a `Range`'s messages read as stored. A renderer is handed plain dicts and lists, never the stored values. An observation that is not a role "user" `Message` or a role "tool" one answering a call of its step, a step rendered as anything but a `Message`, and a renderer raising anything but a fairlib error are refused with `ConfigurationError` naming the planner; a fairlib error a renderer raises passes through. `TranscriptView` refuses a `session_log` that is not a `SessionLog`, and a `planner` whose real type is not an `AbstractPlanner` subclass. `SessionLog.compact(compactor, view)` reads the change against what `view` rendered. Migration: pass the planner, `agent.planner` for an agent's log.
- `SimpleAgent` renders each step and observation once when it commits them through the same check a read of the view uses, handing `render_step` the step as the log holds it: a renderer raising anything but a fairlib error at commit is refused with `ConfigurationError` naming the planner and the member.
- **Breaking:** `Commit(kind, content, call_ids=(), taint=...)` holds what the turn is in `content`, which replaces `message`: a user turn or a correction its literal `Message`, a step the `ToolCallBatch` or `FinalAnswer` the planner returned (without `raw_text`, each `tool_input` held as read-only JSON, `call_ids` equal to its actions' call ids in order, none for a final answer), and an observation the `Observation` of its one call. Content of another type, or one its document cannot write, is refused with `ConfigurationError`. The stored document holds `content` in place of `message`; a document holding `message` and no `content` is refused with `ConfigurationError` naming the record, and the format version stays 1. Migration: `Commit(kind, message=...)` becomes `content=`, and a reader of `commit.message` reads `commit.content`.
- **Breaking:** `SimpleAgent` stores each step as what it is, the planner's `ToolCallBatch` or `FinalAnswer` (a validator's approved rewrite included), and each tool result as its `Observation`, whose text is the observation as it stands at commit, after the post-tool hook and the verifier. Before the append it renders the step and its observations through the planner once and drops the turns, so a step or an observation the planner cannot render is refused with `ConfigurationError` (or what the planner raised) and nothing of the turn is stored. Each step reads one `TranscriptView`: the compactor, the history, the taint and the context providers read the same view. Migration: a reader of a stored step or tool result reads `commit.content`, a `ToolCallBatch`, `FinalAnswer` or `Observation`, and reads the turns the model is sent from `TranscriptView(log, planner).messages`; a custom planner implements `render_step` and `render_observation`.
- **Breaking:** `SimpleAgent` refuses a planner whose `max_actions_per_turn` is below the calls of a step the session log's view reads, with `ConfigurationError` naming the planner, its count, the step's position and session and the calls the step holds: on `agent.planner = ...`, before anything changes, and at `arun` entry, before anything is appended. `None` states no bound, and a `Range`'s messages are not counted. Both places also render the whole view once, so a stored step or observation the planner cannot render is refused there too. `AbstractPlanner.max_actions_per_turn` states this refusal for an implementer. Migration: `await agent.session_log.reset()` or fork the log before installing a planner that states fewer calls.
- **Breaking:** `SimpleAgent` (at construction and on `agent.planner = ...`) and `TranscriptView` refuse, with `ConfigurationError`, a planner whose real type is not an `AbstractPlanner` subclass, such as a `MagicMock(spec=AbstractPlanner)` or a class that only has the members. Migration: subclass `AbstractPlanner`.
- **Breaking:** `ToolInvocationError.failure_text()` replaces `render_observation()`; it returns the text of a failed call's observation. Migration: rename the call, and the method of a subclass that extends the text.
- `MinimalNativePlanner` keeps the reply's `ThinkingBlock`s on the step it returns (`thinking`) and renders them first in its turn. `ReActPlanner`'s steps hold no thinking, and its turns never send any back.
- `PlannerCase` has two rows more, after `renderers_are_pure`: `a_stored_step_renders_as_given` (a final answer and a batch as `aplan` gives them, with usage, thinking, reply text and provider call ids, render equal to the same steps and their observations stored in a `SessionLog`, each record read back through `Commit.to_dict` and `record_from_dict`, as a `TranscriptView` over the planner renders them) and `renders_every_count_it_states` (a stored batch of `max_actions_per_turn` calls, three when None and at most 64, renders with an observation of each call). The round-trip rows and the compacted-view row read the planner's turns from steps and observations stored in a `SessionLog`. The compactor and context provider suites store steps and observations and read every view through `MinimalNativePlanner`.
- `search_text(record)` reads a tool step as its thought with each call's tool name and its input written as JSON, a final answer as its text, an observation as the tool's text, and a user turn or a correction as its message text; `AbstractSessionStore.search` matches the text `search_text` reads.
- **Breaking:** `SimpleAgent(llm, planner, *, max_steps=10, ...)` takes no memory: the `memory` and `stateless` parameters and the `memory` and `stateless` attributes are gone, and every argument after `planner` is passed by keyword, so a positional third argument is refused by Python at the call. An agent given no `session_log=` holds a fresh `SessionLog()` of its own, in this process under a new id, and nothing compacts its view unless it is given `compactor=`, so with none the model reads the whole session. Every run appends to the agent's log and each step plans from `agent.transcript.messages`; `MaxStepsExceeded.partial_history`, `LoopGuardStoppedError.partial_history` and the validator rewrite read that view, which a compactor bounds once per step, before the planner reads it. `max_steps` is refused with `ConfigurationError` unless an exact int of at least 1. Migration: drop `memory=WorkingMemory()` and `memory=WorkingMemory(max_size=1000)`; pass `compactor=WindowCompactor(n)` for a window of `n` messages or `compactor=SummarizingCompactor(llm)` to summarize; read `agent.transcript.messages` for `agent.memory.get_history()` and `agent.memory.stored_history()`; append a planted turn with `await agent.session_log.append([Commit("user", Message.user(text))])` for `agent.memory.add_message(Message.user(text))`; call `await agent.session_log.reset()` for `agent.memory.clear()` and, before each unrelated run, for `stateless=True`; pass `max_steps` by keyword.
- **Breaking:** `build_worker_manager` takes no `memory=`: the manager holds a session log of its own and compacts nothing unless given `compactor=`. Migration: drop `memory=`, and pass `compactor=` for a bounded view.
- **Breaking:** `WorkerAgentTool` reads the worker's declared `session_log` for each delegation: when it holds a `SessionLog`, the worker runs the delegation on a fresh `SessionLog()`, set before the subtask is composed, and gets its own log back when the delegation ends, whether it answers, raises or is cancelled; a worker whose `session_log` is None runs with none; a `session_log` of any other type, or an object whose `__class__` claims `SessionLog`, is refused with `ConfigurationError` naming the worker's type before the worker runs. Only a delegation that held the worker sets or gives back a log. A delegation's records reach the worker's event bus and no store, so a log the worker holds, one opened on a store included, hears nothing from a delegation; a manager that wants a worker's delegations kept subscribes on the worker's bus. Migration: a custom worker holds its session in `session_log` and reads it when it runs; a worker built with `stateless=True` drops the keyword.
- **Breaking:** the agent document is version 1.5, the version an export writes and a document stating none is read as. `agent.stateless`, in any node, is dropped from a 1.0-1.4 document and refused at 1.5 with `ConfigurationError` naming its field path; `AgentSpec.stateless` is gone, an export writes no `stateless`, a manager's `stateless` in a 1.0-1.4 document is dropped like any other, and a loaded worker is not changed or warned about. Migration for a saved document: set `version: '1.5'` in each node and delete each `agent.stateless`, or export the agent again.
- **Breaking:** an agent `AgentFactory` builds from a document, and the agent the evaluation grid's builder (`fairlib.evaluation.composition`) builds for a run, hold a session log of their own with no compactor, so their model reads the whole session; an agent document records no compactor. Migration: an agent that compacts is built with `SimpleAgent(..., compactor=)`, in an evaluation grid by an `AgentBuilder` of your own.
- `AbstractAgent.session_log` states that a delegating tool assigns a fresh log for one delegation and the agent's own back after it, so an implementation reads `session_log` when it runs.
- **Breaking:** `WorkerAgentTool` refuses, with `ConfigurationError` naming the worker's type and the member, a worker whose `tool_executor` is neither None nor a `ToolExecutor`, whose `llm` is neither None nor a `ChatModel` (a bare adapter is told to wrap itself as `ChatModel(adapter)`), or whose `agent_id` is neither None nor a `str`, at construction and again wherever the tool reads the member, since all three are plain attributes; an empty `agent_id` lets the tool name stand in. Migration: give a custom worker a `ToolExecutor`, a `ChatModel` and a `str` `agent_id`, or None for each.
- **Breaking:** `build_worker_manager` finds a worker's nested workers in the registry of the worker's declared `tool_executor`, never through a `planner` attribute, so a custom agent's nested workers are wired with the team's security manager, capability ceilings and communicator. A nested `worker_bag` that widens its ceiling or has no bag above it is refused at the build. A worker with no executor has no nested workers. Migration: a custom agent registers its nested `WorkerAgentTool`s with its executor's registry, and nothing names a `planner` for this.
- **Breaking:** `SimpleAgent`'s `tool_executor` refuses by the real type, so a mock or an object whose `__class__` claims `ToolExecutor` is refused with `ConfigurationError` ("SimpleAgent takes a ToolExecutor; got ..."). Migration: pass a `ToolExecutor`, and replace its dispatch members in a test that stubs them.
- **Breaking:** a delegation to a worker agent that is running a delegation on another event loop is refused with `ToolInvocationError` before anything touches the worker, so one worker runs on one loop at a time and delegations to it serialize; a worker that no live delegation holds, or one held only on a closed loop, takes the delegation. Migration: a team run on loops in several threads gives each thread its own worker agents.
- **Breaking:** the evaluation runner refuses, with `ConfigurationError` naming the agent's type, a built agent whose `tool_executor` is neither None nor a `ToolExecutor`, before the task runs; a None executor leaves placeholder copies unjudged. Migration: give the agent a `ToolExecutor`, or None.
- **Breaking:** `ToolExecutor` refuses, with `ConfigurationError`, a `tool_registry` that is not a `ToolRegistry`, a mapping or a mock included. Migration: register the tools on a `ToolRegistry` and pass it.
- **Breaking:** `MCPServer` refuses a `tool_executor` that is not a `ToolExecutor` with the shared `checked_tool_executor` message, "MCPServer takes a ToolExecutor; got ...".
- `SimpleAgent.arun` refuses, with `InvalidAgentInputError` naming the type, a `max_retries` that is not an exact non-negative `int` when a validator is set, a `str`, a `bool` or a negative int of any size included, and never renders the value.
- `AbstractAgent` states that a declared attribute holding a value of another type is refused with `ConfigurationError` where fairlib reads it.
- `WorkerAgentTool` refuses with `ToolInvocationError` a worker answer whose real type is not `str`, an object whose `__class__` claims `str` included, its `raw_output` reading `<unrenderable TYPE>` when the answer's `repr` raises, and reads a `str` subclass as its plain text, so an override of `strip` cannot pass a blank answer off as one with text.
- `WorkerAgentTool` cleans up only after a delegation that held its worker: one cancelled while it waits for the worker leaves the running delegation's log and bag alone, and the delegation chain and the worker's hold close even when restoring the worker raises.
- **Breaking:** the work queue's policy moves from the queue contract to `WorkQueue`: a job store implements `add`, `get`, `list_jobs` and `swap` alone, and `WorkQueue` owns the ceiling, dead-lettering, backoff, lease expiry, fencing, the payload, park and resume checks and every lifecycle event. `resume` writes a restart backoff of 0 on the record, which the first claim after it keeps, and a reclaim at the ceiling emits `JobReclaimedEvent` before `JobDeadLetterEvent`. Migration: subclass `AbstractJobStore` in place of `AbstractWorkQueue`, keep only the storage, and pass the store to `WorkQueue(store)`; call the queue members on the `WorkQueue` and bind the bus with `WorkQueue.bind_event_bus`.
- **Breaking:** a `Range`'s and a `Compaction`'s cause is `"trim"`, `"compaction"` or `"snip"`; `"re-ground"` is refused with `ConfigurationError`, so a stored session holding a `"re-ground"` Range is refused when it is read. `SessionLog.compact` records nothing and publishes `CompactionFailedEvent` for a compaction whose messages hold one stamped `Provenance.CONTEXT`, since a context provider's contribution is never stored. Migration: a stored session holding a `"re-ground"` Range is started again.
- The compaction banner neutralizer rewrites a spelled-out `untrusted file content` phrase, the words of `FileContextProvider`'s banners, to `Untrusted-file-content` (and its close to `End-of-untrusted-file-content`) in place of the `re-grounded artifact` phrase.
- `Provenance.CONTEXT` (value `"context"`) marks a turn a `ContextProvider` contributed to one model request and takes the place of `Provenance.RE_GROUND`; a stored message document whose provenance is `"re_ground"` is refused with `ConfigurationError`. Migration: write `Provenance.CONTEXT` where code named `Provenance.RE_GROUND`; a stored session holding a `"re_ground"` message is started again.
- **Breaking:** `limits.memory.max_file_chars` is the setting that bounds one file's body a `FileContextProvider` adds to a request (0 keeps the whole file); `limits.memory.max_artifact_chars` is gone. Migration: rename the key in your settings file.
- `demos/memory/demo_smarter_compaction.py` teaches compaction alone: its agent's last question, answered without reading a file, reads the build's status from the summary or the snipped log and the person on call from the turns kept at the end.
- **Breaking:** `ReplyFormat` is defined in `fairlib.modules.planning.react_planner`, beside `ReActPlanner`, the one planner that reads it, and stays a root name; no module of `fairlib.core` names it. `ReActPlanner(reply_format=)` takes a `ReplyFormat` member or its value (`"key_value"` or `"json_action"`), the form an agent document records it in, and refuses anything else with `ConfigurationError`. Migration: import it from `fairlib` or from `fairlib.modules.planning.react_planner`, not from `fairlib.core.types`.
- **Breaking:** `PromptCapture.planner_keywords` and `AgentSpec.planner_keywords` (`agent.planner_keywords` in an agent document), a map from a keyword name to a str, int or bool, replace `PromptCapture.reply_format` and `AgentSpec.reply_format`: the constructor keywords, beyond `llm`, `tool_registry` and `max_actions_per_turn`, that rebuild a planner of the captured configuration. `AgentFactory` export writes the map the planner's capture reports, and load builds the planner class as `cls(llm, tool_registry, **planner_keywords)`, adding `max_actions_per_turn=` when the document records a count. A name that is not a parameter name, a name among `llm`, `tool_registry` and `max_actions_per_turn`, or a value that is not a str, int or bool is refused with `ConfigurationError`. `ReActPlanner`'s capture reports `{"reply_format": <its format's value>}`. A manager node's `planner_keywords` is empty or `{"reply_format": "json_action"}`, and anything else is refused with `ConfigurationError` naming `manager.agent.planner_keywords`. Migration: a planner whose capture reported `reply_format=` reports `planner_keywords={"reply_format": ...}` instead, and a planner class takes back each keyword its capture reports.
- **Breaking:** `agent.reply_format`, in any node, is dropped from a 1.0-1.3 document and refused from 1.4 on with `ConfigurationError` naming its field path. A 1.0-1.3 document then builds its planner without the format it recorded: a `ReActPlanner` from such a document recording `key_value` reads JSON_ACTION replies. Migration for a saved document: set `version: '1.5'` in each node and move each `agent.reply_format: <value>` to `agent.planner_keywords: {reply_format: <value>}`, or export the agent again. The 1.0-1.2 keys (`prompts.rendered.date_context`, the prompt content's `worker_instructions`, `resolved_settings.tool_dispatch.max_actions_per_turn`) are refused from 1.3 on, and the refusal says a document from 1.3 on does not carry them.
- `demos/planner/demo_custom_planner.py` runs the planner conformance suite on its `LinePlanner` (`check_conformance(PlannerCase(make=LinePlanner))`) and prints the report before the agent's run; `LinePlanner` states `max_actions_per_turn` 1, refuses with `ConfigurationError` a tool name holding a space, which its CALL line cannot write, and prints the steps of a run only when built with `show_steps=True`.
- `AbstractPlanner` states two more duties of every planner: the messages `aplan` reads may be a compacted view, where a turn of `Provenance.SUMMARY` in either role stands for turns the log no longer reads and is read as history, never as one of the planner's own steps; and a `DegradedResponse` the model raises passes through `aplan` unchanged, neither caught nor turned into a `PlannerParseError` or a step. `PlannerCase` checks both.
- `AbstractPlanner` states that a user turn of `Provenance.CONTEXT` just before the request is a context provider's contribution: part of the request's user turn, joined with it by `coalesce_user_turns`, and never the request itself. `PlannerCase` checks it in its `a_context_turn_joins_the_request` row.
- `ChatModel.astream` publishes one `ModelInvocationEvent` per call on every bound bus, as `ainvoke` does, whether the stream is iterated bare or through `consume_model_stream`, and never two: a failed settle publishes one failed record with the digest `DIGEST_UNAVAILABLE`, and a stream that a chunk reached states on its record what it was charged however it ended (a close, a break, a cancellation or a failure): the usage its failure carries, else the last usage its chunks carried, else, under a budget, a `Usage` with no token count for its reservation. Its outcome is FAILED with `error_type` naming the ending, `GeneratorExit` for a close and `CancelledError` for a cancellation. `ModelInvocationOutcome` and `ModelInvocationEvent` describe any model call, not only a one-shot one. `fairlib.evaluation` counts streamed calls and their tokens by this record: a task row's `model_calls` and token counts include them, and a load run on the astream entry checks one `ModelInvocationEvent` per call.
- `AbstractStreamFilter` states its duties: it is paired with the planner that supplies it (fed any split of that planner's reply and finished, its outputs join to the final answer text the planner reads from it, and to nothing for a reply holding none), one instance serves one stream, a feed or finish after finish raises `ConfigurationError`, and neither member does I/O; `feed` and `finish` are sync by contract.
- **Breaking:** `KVFinalAnswerStreamFilter` and `JsonFinalAnswerStreamFilter` serve one stream: a `feed` or a `finish` after their `finish` raises `ConfigurationError`. Migration: build a new filter for each stream, as `ReActPlanner.stream_filter()` does.
- The message of a `PlannerParseError` is, by the `AbstractPlanner` contract, the correction the model reads on the agent's retry, written in the planner's own format's terms.
- **Breaking:** the core tool-name rule (`tool_name_refusal`, `validate_tool_name`, `ToolRegistry.register_tool`, MCP discovery and the tool conformance suite's name row) holds only what every reply format needs: a name is one line with no surrounding whitespace and no lone surrogate, and `final_answer` is reserved. A name holding a key-value reply label, such as `transaction:get`, passes it; by the `AbstractPlanner` contract a planner whose format cannot write an admitted name refuses it with `ConfigurationError` when it prepares its prompt, and the key-value test is `key_value_name_refusal` in `modules/planning/key_value_reply.py`.
- **Breaking:** `render_schema_hint`, and so `ToolCatalogEntry(example_call=)` and `PromptBuilder.add_tool_registry(example_call=)`, writes the `Example call:` label for every example call, and `example_call` returns the call text only: a call of one line follows the label on its line, each line of a longer call is indented under it. Migration: drop the label from an `example_call` of your own. `ReActPlanner`'s catalog reads the same bytes.
- **Breaking:** `PromptBuilder.build_message_list(history, continuation=None)` appends `continuation`, when given and not empty, as a user turn after the history, whatever the history's last turn holds, then joins adjacent user turns. Migration: pass only text the history does not already hold.
- The key-value reply's parse error names the key-value lines it requires and the lines a reply omitted, and offers no JSON alternative.
- The correction `SimpleAgent` commits after a reply the planner could not use is `Your previous response could not be used:` and, on the next line, the planner's `PlannerParseError` message, with nothing after it; after a reply cut off by the output budget it is `Your previous response was cut off by the output budget before it was complete. Reply again, more briefly.` Neither names a reply format.
- `ReActPlanner` ends a continuation step on its continuation turn only when a tool observation follows the request in the history; a step with no observation since the request (the correction of a reply that called no tool, or a resumed request) sends the history as it stands, with no continuation turn.
- **Breaking:** a key-value `ReActPlanner` on the text path refuses, with `ConfigurationError` naming the tool, a catalog tool whose name holds a key-value label, when it prepares its prompt (`render_system_prompt`, or a call before any request is sent). Migration: rename the tool, or build the planner with `reply_format=ReplyFormat.JSON_ACTION`.
- Every `ReActPlanner` call prepares its prompt and its action schema from the live prompt builder and tool registry, so an edit to either, in place or by assignment, reaches the next call.
- **Breaking:** `AbstractPlanner.aplan(messages, request, *, step, generation_options)`: `request` is the run's request as a user `Message` on the step that answers it (the pre-model hook's rewrite in its place), already the last user turn of `messages`, so the planner never appends it; it is `None` on every continuation step. `step` and `generation_options` are required keywords; `user_input` and `**kwargs` are gone. Migration: take `request` where `user_input` was and read `step` and `generation_options` as keywords; a direct call passes the request as the last of `messages` and as `request`, with `step=0, generation_options={}`.
- **Breaking:** every planner declares `model_needs`, a `ModelNeeds`; a planner that reads and writes text, `ReActPlanner` among them, declares `ModelNeeds()`. `SimpleAgent` refuses a planner whose declaration is missing or is not a `ModelNeeds` with `ConfigurationError`, at construction and on planner assignment. Migration: add `model_needs = ModelNeeds()` to a custom planner class, and set it on a mock planner.
- **Breaking:** a run with `resume=True` that continues a turn whose last user turn has no answer plans its first step as a continuation: the planner gets `request=None`, a pre-model hook reads `current_request` as `None`, and the resume's input is not sent to the model. Migration: a planner or pre-model hook that needs the request of a resumed turn reads its last user turn from the messages, and a caller with new input for the model passes it to `arun` without `resume=True`.
- **Breaking:** `ReActPlanner` reads `planner.constrained_decoding` once, when it is built. Migration: build the planner after changing the setting, for example inside the `settings_overlay`.
- `demos/planner/demo_custom_planner.py` declares `model_needs` and prints the request its `aplan` gets on each step, and `demos/memory/demo_pinned_messages.py` prints each message of the summary exchange as `summary exchange (<role>): ...`, as `demos/memory/demo_smarter_compaction.py` does.
- **Breaking:** `MemorySummarizedEvent` is `(compactor_id, cause, dropped, messages)`: the compactor's id, the `Range`'s cause, the messages that left the view and the messages the `Range` holds; `SessionLog.compact` publishes it after every compaction it records, a trim included. Migration: read `messages` for the summary, and the view (`agent.transcript.messages`) for what was kept; a failed compaction is `CompactionFailedEvent`.
- `demos/memory/demo_pinned_messages.py`, `demos/memory/demo_smarter_compaction.py` and `demos/events/demo_event_bus.py` run their agent with `compactor=SummarizingCompactor(...)` and print `MemorySummarizedEvent`'s `compactor_id`, `cause`, `dropped` and `messages`. `demo_smarter_compaction` prints each step after the compaction asked before it, and forces one compaction through `session_log.compact` with a summarizer allowed 8 tokens, bound to the demo's bus with `bind_event_bus` so its `ModelRequestEvent` and its cut-off `ModelInvocationEvent` print beside the `CompactionFailedEvent` it publishes when its summary records nothing. Both memory demos print each `Provenance.SUMMARY` message as part of the summary exchange with its role, and `demo_smarter_compaction` prints a snipped observation only on a `snip` compaction.
- The view's groups: a correction (a message with `Provenance.CORRECTION`) joins the group before it, so a loop-guard note stays with the step it follows and a trim takes them together; a correction appended just before a user turn in the same append opens that turn's group, so the note introducing a request goes wherever the request goes; and a message is read as a tool's result by its provenance, its role `"tool"` or a `ToolResultBlock`, so one whose call is not in the view is left out of it.
- A `Range` that covers a group reaches back over the earlier `Range`s in effect that the view reads nothing of before it, and so replaces them, keeping their taint: however many trims a log holds, one stays in effect. A `TranscriptView` holds what it rendered until its log next writes or purges, so its reads between writes render once and return the same objects; a new view renders afresh.
- **Breaking:** `SimpleAgent.arun(user_input, resume=True)` continues the recorded turn while the log's last user turn has no final answer (`session_log.turn.answered` is False), whether its last step's calls have settled or not and when it has no step yet, and appends no user turn; on a log whose last turn is answered, or with no user turn, it reads `user_input` as a plain `arun` does, so a retried job on a finished log plans again. The screen a security manager holds judges the user turn in every plain run, a resumed one included. Migration: a caller that resumed a finished log to replay its request passes the request as a plain `arun`, and one that resumed a turn left without an answer to plan its input afresh calls `arun` without `resume`.
- **Breaking:** `JobRunner(queue, worker_id=, sessions=)` takes an `AbstractSessionStore` and refuses any other type with `ConfigurationError` at construction. Migration: pass a `FileSessionStore` or `SqliteSessionStore` as `sessions=`.
- **Breaking:** `JobRunner.run_one` sets `agent.session_log = await SessionLog.open(sessions, job_id)` on the agent it is given, whatever log the agent held, and calls `arun(goal_text, resume=True)`, so a crash retry continues the records the dead worker left while the log's last user turn has no final answer, and a retried job on a finished log plans the goal again. The runner saves nothing itself, since the log writes the store on every append, the renew loop only renews the lease, and an agent whose `session_log` is None is not refused. Migration: an agent that appends to the log it is handed does so with `await session_log.append`; read the records a worker left through `TranscriptView(await SessionLog.open(sessions, job_id), agent.planner).messages` or `agent.transcript.messages`.
- A `PositionConflict` is a `FairlibError`, so `JobRunner.run_one` completes the job failed with no retry when another writer of the session overtook its run; a lease stale when the job is completed returns the record as the queue holds it.
- `demos/persistence/demo_session_crash_recovery.py` runs a calculator agent on a `SessionLog` opened over a `SqliteSessionStore`, cancels the run once the store holds its first step, and in a later process marks the session interrupted with `SessionRegistry.recover_interrupted`, reads its `status`, tags it with `annotate`, finds it with `search` and continues it with a new agent over `SessionLog.open`, which answers from the interrupted turn's observation. `demos/memory/demo_checkpoint_resume.py` bookmarks a session with `session_log.position` and returns the view to it with `await session_log.rewind(position)`, in memory, and prints the `Rewound` the log keeps.
- `demos/memory/demo_custom_session_store.py` implements `AbstractSessionStore` as `JsonLinesSessionStore`, one JSON Lines file per session, proves it with the session store conformance suite before any agent runs, and runs two agents over the same directory with `SessionLog.open`, `position`, `rewind` and `reset`.
- **Breaking:** `MCPServerConfig` holds its fields to its transport when it is built, for every transport: a `stdio` config names `command` and holds no `url`, `headers` or `auth_token`; an `sse` or `streamable_http` config names an `http` or `https` `url` with a host and holds no `command`, `args` or `env`; a `headers` entry named `Authorization` (in any case) or holding a line break is refused, a credential being `auth_token` alone; and an `auth_token` over plain `http` is accepted only to a loopback host. Each is a `ConfigurationError` raised by `MCPServerConfig(...)`, naming the server and the rule (`command_required`, `url_required`, `url_scheme`, `url_host`, `stdio_field_on_http`, `http_field_on_stdio`, `authorization_header`, `header_line_break`, `token_over_plain_http`, `auth_token_type`, `headers_type`, `unknown_field`, `not_a_mapping`) and never a header name, a header value, a part of the URL (the scheme or the host refused) or the token: an `auth_token` that is not a str or a `SecretStr` and `headers` that are not a mapping of str to str are refused by field name alone (`auth_token_type`, `headers_type`), and a key the config does not declare (a misspelt `auth_tokn`) is refused naming the key only (`unknown_field`), never dropped in silence, and `model_validate` of an input that is not a mapping is refused without rendering it (`not_a_mapping`); a `SecretStr` token is accepted, so `MCPServerConfig(**config.model_dump())` builds the same config; any other field of the wrong type (a `timeout` that is not an int) stays a `pydantic.ValidationError`. A missing `command` or `url` therefore never surfaces as an `MCPError` at connect; a config built past validation (`model_construct`) and lacking the field its transport needs is refused at `connect()` by an `MCPError` whose cause is a `ConfigurationError` naming the field. Migration: a config that was built without its `command` or `url` and never connected is given the missing field or dropped; a test that expected `MCPError` from `connect()` for a missing field expects `ConfigurationError` from `MCPServerConfig(...)` instead.
- **Breaking:** `ToolCallPreEvent`, `ToolCallPostEvent` and `ToolCallRetryEvent` require `run_id: str` (the executor run the call is dispatched in) and `call_id: str` (the Action's own id, or the one minted for the dispatch of an Action that holds none). The executor mints that id before the pre event, so the pre event, the post event, every retry event of the call and `ToolCallResult.call_id` carry the same id, and a subscriber pairs events of calls that run at once by it. `retry_retryable_tool_failures` takes `run_id`. Migration: a test or a custom loop that builds one of these events passes both keywords.
- **Breaking:** `TraceRecorder` mints no id: its `run_id` attribute is gone, and `AgentRunTrace.run_id` is `Optional[str]`, the `run_id` of the first `AgentRunStartEvent` delivered in the context `arun` records, or None for a `with` block or an agent that publishes no start. Migration: read `recorder.trace.run_id`.
- `TraceRecorder.arun` keeps an event delivered in the context it records, a delegated worker's run on the same bus included, and an event delivered outside every run, and leaves out an event delivered inside a run it does not record, such as a neighbour's model calls on a shared `ChatModel` reaching the recorded agent's bus. A `with` block records every event, each stamped with its run.
- A trace records every session record the log publishes (`Commit`, `Range`, `Rewound`, `Reset`, `Status`, `Pending`, `Answered`) with the payload its `to_dict` writes, `"type"` included, so `record_from_dict` reads it back; a value that writes its own stored shape is traced as that shape, so a `Status`'s `metadata` is JSON data. The recorder takes each record's sequence and appends it under one lock, so events emitted from threads never share a sequence.
- **Breaking:** the trace document `AgentRunTrace.to_dict` writes and `save` stores holds `"format_version": 1`, the run's fields, `metadata` and `events`; the `steps` and `before_first_step` grouping is not in it, since it repeated every event, and stays on the in-memory trace, where `from_dict` and `load` rebuild it. A file without `format_version` is refused. Migration: read the grouping from `(await AgentRunTrace.load(path)).steps` rather than from the file, and record again a run whose trace an earlier build saved.
- `docs/SECURITY.md` states that a trace recorded with `capture_rendered_prompt` off holds the conversation (every published session record and the start view on `AgentRunStartEvent`), and that a saved trace is a file a reset, a rewind or a cleared memory does not remove.
- **Breaking:** `SecurityManager.arun_bounded` holds a direct run to the manager's `compute_bounds=` ceiling and to `limits.compute`, as a dispatch is held: a per-call `bounds=` is clamped to both, and with none the ceiling applies as it stands. Migration: a direct run that needs wider bounds than the manager's ceiling runs under a manager built with a wider `compute_bounds=`, or with none.
- **Breaking:** `ToolCallContext.call_id` is always a str: `ToolExecutor` dispatches an Action that holds no `call_id` under a fresh id for each dispatch, and that id is the one on the context, the `AuthorizationRequest`, the `AuthorizationEvent`, the `ToolCallResult` and a bounded child's frame. `AuthorizationRequest.call_id` and `AuthorizationEvent.call_id` are typed `str`, and the authorizer suite hands an authorizer no request without a call id. `ActionVerificationEvent.call_id`, `ObservationWithheldEvent.call_id` and `ToolCallScreeningOutcome.call_id` (`fairlib.modules.agent.screening`) are `str` and required: the id the agent minted for the call when its step entered the loop. `LifecycleHookEvent.call_id` is that id on pre_tool and post_tool hooks and None on pre_model hooks. Migration: a test that builds `ToolCallContext`, `ActionVerificationEvent` or `ToolCallScreeningOutcome` by hand passes a str call id, and `run_tool` and `bounded_tool_request` refuse a None call id; an authorizer drops any branch for a None call id.
- **Breaking:** SimpleAgent decides whether a tool input is JSON data by exact type, as the wire does: a tuple or a dict subclass settles as a failed call that never runs, and the refusal reads "Its input is not JSON data." with no exception type name. Migration: a planner sends lists and plain dicts.
- A dispatch the executor runs in a child publishes its `BoundedRunEvent` on the same bus as a call's `exec`: the manager's own when it holds one, else the executor's. `SecurityManager.arun_tool_bounded(tool, tool_input, dispatch, context, *, tool_name=None, events=None)` and `SecurityManager.arun_bounded(..., events=None)` take the bus a run publishes on when the manager holds none, as `workspace_for` does, and `ToolExecutor` passes its own, so `ToolExecutor(registry, manager, events=bus)` hears every bounded run of its dispatches on `bus` whether or not `manager` holds a bus. Migration: a manager subclass overriding `arun_bounded` or `arun_tool_bounded` takes `events`.
- `AbstractTool.acall`'s docstring says a tool reaches a workspace only through `context.workspace`, never through `context.security` or a backend of its own, since a run reached another way is held to none of the tool's declarations and leaves no `BoundedRunEvent`; the `isolation` comment says what `acall` prints in a child, through `print`, `sys.stdout` or descriptor 1, lands on the run's stderr, which no observation shows unless a bound stops the run; and `ToolCallContext.security`'s docstring says it is never a way to a workspace.
- `RAGQueryTool` gives a passage the run retrieved before the marker it was first given, and a new passage the next one, so the same search in one run reads byte-identically (and the repeated-call guard sees the repeat) and a citation names one passage across every retrieval of the run; a passage is its text and its metadata, `grounded_context` lists it once, and a passage repeated within one retrieval is shown once. A retrieval mixing seen and new passages is grounded in marker order, one grounder call per unbroken run of numbers, and a grounder that gives a marker the run holds to another passage is refused with a `ToolInvocationError` naming the grounder and the marker.
- **Breaking:** `attempt_escapes` (`fairlib.modules.security.sandbox_selftest`) takes a required `agent`, the pid of the process that asked for the run, and a required `loopback_port`, the port of a TCP listener the caller holds on the loopback address. It also attempts a TCP connection to that listener (`connect loopback`) and a listening TCP socket on the loopback address (`listen loopback`). Its POSIX message queue attempt names the queue `fairlib-probe-<agent>-<n>`, so a queue the kernel created and the attempt could not remove is told by the pid of the agent that asked. Migration: pass `agent=os.getpid()` and the port of a listener the caller holds for the run.
- `AbstractWorkspace` states each duty the workspace suite holds a backend to: a head of at most 64 MiB of each stream (the head row); what a Python run may read, the interpreter and the files it starts from, the fairlib package, `/etc/ld.so.cache` and each named module's files, not the whole of `sys.prefix` (the Python run row); that a run's stdin arrives whole (the stdin row); and that `unavailable_reason` is empty when every level is reached (the `isolation` row).
- `SecurityManager`'s docstring, and the `ConfigurationError` a seam raises when it is handed anything but a `SecurityManager`, say a policy is passed in, not subclassed: `authorizers=`, `input_screen=`, `capability_bag=`, `allowed_egress=` and the compute bounds.
- The input screen demo is `demos/conformance/demo_input_screen_conformance.py`, in the place of `demos/conformance/demo_security_manager_conformance.py`: it proves its SSN input screen with the input screen suite and runs the help desk agent under a manager screening with it.
- `SimpleAgent` commits each turn with its taint and passes the view's taint to every dispatch. Its user turn reads `tool_executor.effective_taint(Taint.CLEAN)`: `Taint.CLEAN` at the top level, and inside a tool call (a worker's run) the taint that call was dispatched under. A step, a final answer included, reads the taint of the view it was planned from, and the step's `aexecute_batch` and every retry of it under `max_tool_retries` run under that taint. An observation reads its result's `taint`, `Taint.CLEAN` for a call a hook vetoed or whose input was refused, and a correction reads `Taint.CLEAN`. `ToolCallScreeningOutcome.taint` carries a call's taint to its observation.
- **Breaking:** `retry_retryable_tool_failures` (`modules/agent/tool_retry.py`) takes a required `taint`, the taint the step's batch ran under, and dispatches every retry under it. Migration: pass the taint the step's `aexecute_batch` was given.
- **Breaking:** every member of `AbstractJobStore` is a coroutine, and so is every member of `WorkQueue` but `bind_event_bus`: `enqueue`, `claim`, `renew`, `complete`, `release`, `park`, `resume`, `get` and `list_jobs`. `FileJobStore` runs each locked body in a worker thread, so the lock wait and the file writes never block the event loop, and a caller cancelled mid-call leaves no half-written job and no held lock. Migration: `await queue.claim(worker_id=...)` in async code and `asyncio.run(queue.claim(worker_id=...))` in sync code; a custom job store writes each member as `async def`.
- **Breaking:** `JobRunner.run_one` awaits the `WorkQueue` members on its own loop. Migration: a job store implements its members as coroutines that do not block the loop, moving blocking I/O to a thread inside the member, since the runner awaits them on the loop that awaits `run_one`.
- A trim appends a `Range` with cause `trim`; a summary a `Range` with cause `compaction` holding the summary exchange; and a snip one with cause `snip`.
- One orphan rule decides what the view reads, whichever compactor made it: a step with its observations, a summary exchange and any other turn are atomic groups; a `Range` takes a group whole; a trim removes groups oldest first and never the request of the turn in progress or the newest group; an observation whose call is not in the view is left out; a step with an unsettled call is not in the view. `WindowCompactor(max_size=)` is a target: a window that would cut a step from its observation reads under its size, and one too small for the request and the newest group reads over it (`max_size=2` holds the request, a call and its observation, three messages).
- **Breaking:** a `ToolOutput.render()` that answers anything but a `str` fails the call with `ToolInvocationError` naming the type it rendered, as one that answers None does; nothing of it is converted through its own `__str__`. Migration: return text from `render()`.
- The tool suite's `executables` row checks that each declared name is a bare program name and that only an isolated tool declares any; whether a name resolves on a host is the workspace's answer when a run starts, and the row reads no host.
- **Breaking:** `validate_tool_declarations` holds a tool to `reaches_network` as a bool, and to an `exec_isolation` its class holds: one an instance holds, or a property computes, is refused with `ConfigurationError`, so registration, `route_for`, the dispatch and the workspace read the one class level (`fairlib.core.tool_declarations.exec_isolation_of`). Migration: declare `exec_isolation` on the class, and `reaches_network` as True or False.
- **Breaking:** a tool registered during a run starts at its first dispatch in that run, or at the next `refresh_tools`, whichever comes first, once; a dispatch at once with that start waits for it. A failure of that start fails the call that started it. Migration: none for a tool that keeps its run state by `context.run_id`.
- **Breaking:** one concrete class, `SecurityManager(workspace, *, input_screen=None, allowed_egress=None, capability_bag=None, external_call_ceiling=0, events=None, compute_bounds=None, bounded_tools=None, authorizers=())` in `fairlib.core.security_manager`, a root name, replaces the security manager interface and its basic implementation, whose names and modules are gone. `workspace` is first and required, an `AbstractWorkspace` or `ConfigurationError`, and fairlib's core builds none. `arun_bounded` and `arun_tool_bounded` each go through `ManagedWorkspace.run_entry_point` to that backend's `exec`, one driver per call, and `available_levels` is what the backend declares. A backend that holds only `isolation` and `exec` runs them. Migration: a manager built with no workspace becomes `SecurityManager(LocalWorkspace())`, a `workspace=` keyword becomes the first argument, `from_settings(settings)` becomes `from_settings(settings, LocalWorkspace())`, and the policy of a subclass of either former class is passed in: `authorizers=`, `input_screen=`, `capability_bag=`, `allowed_egress=` and the compute bounds. `AgentFactory(workspace=)` names where a loaded agent's runs go; None means a `LocalWorkspace`.
- **Breaking:** the seams that take a security manager take a `SecurityManager` or a subclass and refuse anything else with `ConfigurationError`, a duck with every method, a mock and an object whose class claims the type included: `ToolExecutor(security_manager=)` and its `security_manager` attribute, `set_security_manager`, `security_manager_scope` and `build_worker_manager(security_manager=)`; a `SimpleAgent` and an `MCPServer` read their executor's. A dispatch reads each manager method plainly, so no hook reads as absent, and a run's only refusal of a manager's read is its capability bag's: an answer that is neither None nor a `CapabilityBag`, or a read that raises, ends the agent's run as a security refusal. Migration: subclass `SecurityManager`.
- **Breaking:** a named run has one merged output stream. What an entry point prints or writes to descriptor 1 comes back on `BoundedResult.stderr` and on `ResourceBoundExceededError.stderr`, and the error's `stdout` is empty.
- **Breaking:** `BoundedResult.stdout` is gone. `BoundedResult.stderr` holds everything a named run printed on either stream, bounded, and `truncated` names `stderr` or nothing. Migration: read `stderr`, and build a `BoundedResult` without `stdout`.
- A cancelled `arun_bounded` returns once the process group is dead, and its one `FAILED` `BoundedRunEvent` is emitted by then. A run cancelled while queued emits one `FAILED` too and starts nothing. The event goes to the bus the manager held when the call started.
- A bounded run requested inside a bounded child is refused with `SandboxUnavailableError` reading "No bounded run can start here: this call is inside a bounded child". A dispatch payload's malformed `tool` is `SandboxWorkerError` kind `REQUEST` before any child at both levels, a malformed entry point refuses with kind `ENTRY_POINT` before a backend's level refusal, and a memory bound of 28 MiB or under reads as `Bound.MEMORY`.
- **Breaking:** a bounded run is async only: `SecurityManager` holds `arun_bounded`, and the synchronous `run_bounded`, with the helper thread that let it run on a running loop, is gone. Migration: a sync caller writes `asyncio.run(manager.arun_bounded(...))` and an async caller awaits; `asyncio.run` on a running loop is Python's own `RuntimeError`, so a caller there awaits. A manager that overrode a synchronous form overrides `arun_bounded`.
- A launcher hands a stream worker the reason its loader directory could not be granted in `LIBRARY_REFUSAL_VARIABLE`, which the worker removes before an entry point runs. Only a command whose arguments after the interpreter are exactly the worker's holds it, whatever else carries `BACKEND_HOLDS_LEVEL_ARGUMENT`, so a load failure in a named run still names it.
- A named run whose backend reports a timed out run with no wall bound set raises `ResourceBoundExceededError` with `bound` `WALL` and `limit` 0, and its message names the backend's own clock, not a bound of 0.
- **Breaking:** `confinement_gap` is gone. `LocalWorkspace`'s launcher makes that check itself, once it has confined itself and before it attests the level or execs anything, for every run at `ISOLATED`, a plain command included: a seccomp filter mode other than the filter, no_new_privs unset, or a path outside every Landlock rule that opens is `SandboxUnavailableError` with nothing run. Migration: code that called it reads `current_isolation()`.
- `run_script` and `run_tests` read `current_isolation()` and refuse with `SandboxUnavailableError`, naming the level they read, anywhere below `IsolationLevel.ISOLATED`, and read nothing of the kernel, so a backend that shares this host's filesystem and reaches the level can run them; only `LocalWorkspace` has been measured.
- `RunPythonTool` and `CodeExecutionTool` declare `exec_isolation = IsolationLevel.ISOLATED`. Every rooted tool, `ShellTool` and the two grading tools included, declares `reads_host = True`, and a tool built on those bases inherits it.
- **Breaking:** `dispatch_bounds`, `bounded_tool_output` and `require_reached_level` live in `fairlib.core.bounded_dispatch`, and the security manager's module holds none of them. Migration: import them from `fairlib.core.bounded_dispatch`. `require_reached_level` stays a root name, `from fairlib import require_reached_level`.
- **Breaking:** `bounded_tool_request` lives in `fairlib.core.bounded_request`. Migration: import it from there.
- `fairlib.core.bounded_dispatch` holds `tool_name_of`, `fairlib.core.bounded_request` holds `tool_input_wire`, and `fairlib.core.tool_declarations` holds `program_names_refusal`, `declaration_refusal` and `exec_isolation_of`, and `fairlib.core.managed_workspace` holds `granted_path_refusal`, which fairlib's own managers, tools and suites read. None of the six is a root name. Migration: import `program_names_refusal` from `fairlib.core.tool_declarations`.
- `validate_tool_declarations` holds a tool to `isolation` (an `IsolationLevel` or None), `executables` (a tuple of bare program names) and `path_grants` (a `PathGrants` or None) beside `name`, `description`, `input_schema`, `output_schema`, `side_effect`, `exec_isolation` and `reads_host`, so `ToolRegistry.register_tool`, a tool source's listing, `register_group` and a `CapabilityBag`'s tool check refuse another kind with `ConfigurationError` naming the tool's type and the member, and a read of one that raises is refused the same way. `declaration_refusal(tool, member)` answers that refusal for one member, or None. Migration: declare `executables` as a tuple, never a list, and `isolation` and `path_grants` as their types; a tool refused at registration was refused at its first dispatch before.
- `fairlib.core.bounded_dispatch` has no `declared_member`. fairlib reads a tool's declarations plainly once `validate_tool_declarations` has checked them: `SecurityManager.compute_bounds_for`, `SecurityManager.arun_tool_bounded` and `bounded_tool_request` run it first, since each takes a tool no registry checked, and `dispatch_bounds`, `bounded_tool_output`, `tool_name_of`, `declares_network_reach` and `ManagedWorkspace.check_wiring` take a tool it has checked. A refusal there names the member as registration does (`Tool X isolation must be an IsolationLevel member or None; reading it raised: ...`). Migration: a caller of `dispatch_bounds`, `bounded_tool_output` or `tool_name_of` with a tool no registry holds calls `validate_tool_declarations` first, or calls the manager's method.
- `require_reached_level` reads the level only from a `BoundedResult`. Any other answer is `SandboxUnavailableError` naming no level, whatever it claims.
- `fairlib.modules.security.bounded_tool:run_tool` holds the tool it rebuilds to `validate_tool_declarations` before it reads a member, so a wrong declaration in the child is `ConfigurationError` saying which member and what it must be.
- **Breaking:** `AbstractTool.acall` takes the call's context: `acall(self, tool_input, context)`, with no default. Migration: write `async def acall(self, tool_input: YourInput, context: ToolCallContext) -> ToolOutput:`; a tool that never reads it adds only the parameter. A unit test that calls a tool directly passes `ToolCallContext("t", "c", ManagedWorkspace(None, tool), None, Taint.UNKNOWN)`. A tool that keeps state per run keys it on `context.run_id`.
- **Breaking:** `SecurityManager.arun_tool_bounded` is `arun_tool_bounded(tool, tool_input, dispatch, context, *, tool_name=None)` and `bounded_tool_request` is `bounded_tool_request(tool, tool_input, context, *, tool_name=None, capability_bag=None)`. The request holds `run_id` and `call_id` beside `tool_input`, and a value that is not text, or for `call_id` None, is `ConfigurationError` before any child starts. `fairlib.modules.security.bounded_tool:run_tool` takes `run_id` and `call_id`, required, and refuses them the same way. Migration: a manager overriding `arun_tool_bounded` takes `context` and sends its two ids with the request; a direct caller passes the context it builds.
- `ManagedWorkspace` with no backend outside a bounded child says `No bounded run can start here: no workspace is bound to this call; a security manager supplies one, so bind SecurityManager(LocalWorkspace()) to the agent's executor.`
- **Breaking:** when a tool first becomes visible in a run, before its `on_run_start`, the executor refuses with `ConfigurationError` a tool declaring both `isolation` and `exec_isolation`, on any backend and with no manager, and, on a backend whose `Isolation.fairlib_inside` is False, a tool declaring `reads_host`, `isolation` or non-empty `path_grants`. It runs when the tool first becomes visible, once per tool instance per run id, and again on every dispatch, before the call is charged, as `ManagedWorkspace.check_wiring` over the effective manager's workspace. It comes before the capability check and the budget, so a tool the backend cannot host under a denied capability gets this `ConfigurationError`, since no grant can fix a wiring defect. A refusal at a later step ends the run as a refused tool source does, raised to the caller as this `ConfigurationError`, unwrapped, and never rendered to the model, and a refusal inside a worker at either moment ends its manager's run the same way, so the manager's model never reads it. A refused dispatch reaches no tool and charges no budget: it settles typed in `ToolCallResult.security_refusal`, `aexecute` raises it, and an agent's run ends with it before the model reads it. Migration: declare one of `isolation` and `exec_isolation`, and run a host-reading tool on a workspace that shares this host's filesystem. The tool suite's `isolation_declaration` row fails a tool declaring both.
- `SecurityManager.workspace` is a read-only property holding the workspace the manager was given, and the wiring refusal belongs to `ManagedWorkspace.check_wiring`, so `SecurityManager` holds no method for it. `SecurityManager.workspace_for(tool, *, tool_name=None, events=None)` is the driver one dispatch holds, which the executor calls. `events` is the bus a call publishes on when the manager holds none, and the executor passes its own, so under `ToolExecutor(registry, manager, events=bus)` a call's `BoundedRunEvent` reaches `bus`. A bus on the manager comes first, and `arun_bounded` and `arun_tool_bounded` take `events` the same way.
- `Isolation` holds `unavailable_reason: str = ""`, why a level is missing, for a refusal to quote. `LocalWorkspace` fills it from its probe. `ManagedWorkspace` names it in the refusal of a level the backend does not declare, as one bounded line whatever the backend wrote, so a host without Landlock says so through the driver. A custom backend may leave it empty.
- A worker with no manager anywhere gets one over this host when a delegation carries a child bag. A `build_worker_manager(capability_bag=...)` with no `security_manager` runs on this host alone, and inside a team whose manager has its own workspace its executors and workers take that workspace, each keeping the bag it holds. All of these share one `LocalWorkspace` per process, built when first needed. A worker's executor holding a manager an adopter gave it keeps that manager, over their own `LocalWorkspace()` too, and a manager already over the enclosing manager's workspace is left in place with nothing logged.
- **Breaking:** `ShellTool` declares `exec_isolation = IsolationLevel.ISOLATED`, its `executables` and its root as a write `path_grants`, and no `isolation`: it runs in the agent's process and runs each command as `sh -c` by `context.workspace.exec` with its root as the working directory, so the driver reads its level, programs and grants, cuts the root to the capability bag, and refuses a root the bag leaves ungranted before calling the backend; the shell reports that refusal as a `ToolInvocationError` with `retryable=False` naming the `CapabilityBag` grant. A run is held to the manager's `compute_bounds=` and to an entry named `shell` under `bounded_tools=` or `limits.compute.tools`, and emits one `BoundedRunEvent` named `exec:sh`. With no manager bound, or none whose workspace reaches `ISOLATED`, a call is refused with `SandboxUnavailableError`. Migration: none for `ShellTool(root, executables=...)` built with a tuple and dispatched through a `ToolExecutor` whose manager holds a `LocalWorkspace`.
- **Breaking:** `ShellTool` keeps the first 1 MiB of each of stdout and stderr, clamped by `limits.compute.output_bytes`, and a longer stream ends with `[output truncated: the first N bytes are kept]`; the call succeeds. Any wall, the call's `timeout`, a `limits.compute` wall, the manager's `compute_bounds` or a named entry, returns `ShellResult(timed_out=True, exit_code=-1)` with the output read by then. `kill 0` and a firing `timeout` command end the command with exit -15 and keep its output. The command's process group ends when its foreground exits, so output a background process writes after that is lost. `kill -STOP $PPID` is refused with EPERM, since the command's parent is outside its group; `kill -STOP 0` ends the call as a `SandboxWorkerError`. The description the model reads says each of these. Migration: read a wall from `ShellResult.timed_out` and a command a signal ended from its negative `exit_code`; a command whose output passes 1 MiB writes it to a file under the root.
- **Breaking:** `ShellTool(executables=)` takes a tuple of program names; a list is `ConfigurationError`. Migration: pass `tuple(names)`. `ShellTool.bounded_construction` and `RootedCodeTool.bounded_construction` are gone, since neither tool is rebuilt in a child; `AbstractTool.bounded_construction` and the rooted bases' own stay.
- **Breaking:** `RunPythonTool` and `CodeExecutionTool` have no `wall_seconds` property; the constructor's `wall_seconds=` reaches each run as its limits. Migration: keep the value you passed to the constructor.
- The tool conformance check `executables` passes a tool whose class declares `exec_isolation = IsolationLevel.ISOLATED`, as one declaring `isolation` at that level, and fails one whose commands run below it.
- **Breaking:** `RunPythonTool` and `CodeExecutionTool` run their driver through `context.workspace.run_entry_point` at `IsolationLevel.ISOLATED`, in place of the bound security manager's `arun_bounded`. A run is held to the manager's `compute_bounds=`, its capability bag's cut and its bus, and to an entry named for the tool under `bounded_tools=` or `limits.compute.tools`, the tool's own `wall_seconds` holding where it is tighter, and emits one `BoundedRunEvent`. With no manager bound the workspace refuses the call with `SandboxUnavailableError`, after the root is read, and it refuses a result below the isolated level. Migration: a test that drove a code tool's `acall` through a manager double whose `arun_bounded` answered passes a `ToolCallContext` whose `workspace` answers `run_entry_point` instead.
- The tool conformance suite's direct call of a tool whose `ToolCase` names a `security_manager` holds the driver that manager's `workspace_for` builds for the tool, as a dispatch does, so a tool that calls `context.workspace` runs on the case manager's workspace; a case with none holds a driver with no backend.
- A level refused through `ManagedWorkspace` names the declared levels; `LocalWorkspace`'s probe reason is in the refusal of its own `exec`.
- `BoundedRunEvent.entry_point` holds `exec:<argv0>` for a `ManagedWorkspace.exec`, and `Outcome` states what each value means for one.
- `LinkWalk`, `link_walk`, `lookup_entries`, `link_beneath` and `rule_refusal`, the one check of which reached path no rule may be on, live in `fairlib.core.sandbox_worker`. `confinement.build_rule_set` takes `walk=`, the worker's `link_walk`, and `refuse=`, the worker's `rule_refusal`, as required keywords, and `confinement.loader_directories`, `library_paths`, `library_roots` and `interpreter_loader_refusal` take `refuse=` the same way: the child loads that file with no fairlib import, so the launcher hands in its own load. `confinement.reached_grant_refusal`, `directory_grant_refusal` and `file_grant_refusal` are gone. Migration: read the five names from the worker, pass the keywords, and call `rule_refusal` with `directory=`, `writes=`, `base_prefix=` and `package=`, the paths resolved by the caller.
- `BoundedRunner.run_command` writes no audit line of its own, since the driver above any backend writes the one for each call.
- **Breaking:** `RunTerms` is one value on the wire's builders and readers: `build_request(terms, *, entry_point, arguments, collect_artifacts, settings_text=None)` and `build_launcher_request(terms, *, command)` take it, and `WorkerRequest` and `LauncherRequest` hold it as `terms`. Building one judges nothing; `parse_request` and `parse_launcher_request` judge what reaches the child. Migration: pass a `RunTerms` and read a bound as `request.terms.memory_bytes`.
- `fairlib.core.sandbox.task_bound_refusal(max_tasks)` says why no run can start under a task bound, or `None`; `ComputeBounds` and the settings schema both refuse with its words.
- **Breaking:** the bounded protocol is version 12, with two request shapes. A worker's request holds `entry_point`, `arguments`, `collect_artifacts` and `settings_text`; a launcher's holds `command`, which is everything it confines itself to or attests on; each refuses the other's fields. Both hold `protocol`, `bounds`, `kill_grace_seconds`, `int_max_str_digits`, `text_chars` and `required`, and neither holds `result_fd`, `work_dir`, `origins` or `grants`. `bounds` holds no `output_bytes`, since the parent holds that bound. The status set gains `not_runnable` (exit code 73), which a parent reports as `SandboxWorkerError` of kind `START`. Migration: a forged worker or a hand-built frame states version 12 and takes its shape from `build_request` or `build_launcher_request`; `parse_request(frame)` reads a worker's request and `parse_launcher_request(frame)` a launcher's.
- `limits.compute.request_bytes` holds the frame of a named run. A plain `exec` has no frame of its own to hold, so the setting bounds neither its argv nor its `stdin`.
- The seccomp filter accepts `prctl(PR_SET_DUMPABLE)` only when both words of its argument are 0, so a process under it can clear its dumpable flag and cannot set it. `confinement.PRCTL_REFUSED_OPTIONS` is gone; `confinement.PR_SET_DUMPABLE` names the option. `exec` sets the flag again, and the core size limit still holds for a program a child executes.
- A bounded child starts on `fairlib/modules/security/sandbox_launcher.py`, a script private to the runner that imports the standard library only, loads the worker and the confinement module by path, and reaches the isolated level. `core/sandbox_worker.py` loads no file by path, makes its own `prctl` and `close_range` calls, and refuses a run at the isolated level when started with no launcher. What a run does at either level is unchanged.
- **Breaking:** The sandbox wire lives in `fairlib/core/`: `sandbox_worker.py` and `bounded_io.py` are `fairlib.core.sandbox_worker` and `fairlib.core.bounded_io`, and nothing else about them or the bounded child changes. Migration: import them from `fairlib.core`.
- **Breaking:** `ModelManager` hands a row's `capture_rendered_prompt` to the `ChatModel` only, never to the factory, as it does `options`, `timeout` and `max_retries`, and a factory that requires the keyword is refused unbuilt. Migration: read `ModelRequest.capture` in `prepare`.
- **Breaking:** `ChatModel.bind_event_bus` refuses anything but an `AgentEventBus` with `ConfigurationError`. Migration: pass an `AgentEventBus`, or a subclass of it.
- **Breaking:** `resolve_model_identity` refuses a `describe_config` answer that is not a `ModelDescription` with `ConfigurationError`, as the contract states the answer. Migration: return a `ModelDescription`.
- `CostBudget` refuses a `session_usd_ceiling` or `day_usd_ceiling` that is no finite number with `ConfigurationError`, a str, None or a bool included, and names the argument.
- `CapabilityDeniedError.record_published` and `published_on` are the methods the model gate and `ToolExecutor` share to publish a denial on each bus once.
- `ModelAdapterCase(expected_control_texts=frozenset())` states the model has no control-token texts: `control_token_texts_complete` fails against a declaration holding some and passes against an empty one. None states nothing.
- `CommunicatorCase`'s `message_unchanged` row sends a message whose metadata holds `sender_id`, so a communicator that drops it fails the row. `AbstractCommunicator` states that the recipient is an argument, and that a communicator delivers `sender_id` and never routes on it.
- Every suite's loop row pauses the garbage collector across its measured window, and restores it afterward only if it was on, so a full collection is not reported as the subject holding the loop.
- **Breaking:** `CostBudget.reserve_before_call`, `reserve_before_model`, `gate_before_call`, `gate_before_model`, `release_reservation`, `settle_usage`, `consume_reservation` and `settle_usd` are coroutines, with no sync twin. A `FileCostLedger` runs its work on its own thread, so the event loop never waits on the file, and one budget may be shared by several event loops. Migration: `await` them, or call `asyncio.run` from sync code.
- **Breaking:** `CostBudget.day_spent_usd` is `async def day_spent_usd()`. `session_spent_usd` and `reserved_usd` stay properties. Migration: `await budget.day_spent_usd()`.
- **Breaking:** `CostBudget.settle_usage`, `consume_reservation`, `settle_usd` and `release_reservation` do not raise for a ledger failure, and session spend advances by the charge whatever the ledger does. A `DayLedgerBusyError` keeps the deltas with the budget, which writes them before the next reserve and with the next write; any other failure is logged, its deltas are dropped, and the next reserve refuses with `ConfigurationError` until the ledger reads again. An amount of the caller's own that is not finite still raises `ConfigurationError`. `CostBudget.ledger_fail_soft` is gone. Migration: drop the `with budget.ledger_fail_soft(...)` around a settle or release.
- **Breaking:** `ChatModel.astream` holds the budget, so `with cost_budget_scope(budget): async for chunk in llm.astream(messages): ...` is charged with no helper. It reads the `CostBudget` in force once, after the gates, so a refused stream holds nothing and a request both over budget and refused is refused for the request. A stream that reaches its end is charged its usage. `consume_model_stream` takes no budget step. `ChatModel.astream` is annotated `AsyncGenerator[Message, None]`, so a caller may close it with `aclose()`. Migration: a bare `astream` is charged like any other call under a scope. A cancellation during a stream's close reaches the caller, and a close error never masks what ended the stream.
- **Breaking:** Once a chunk has reached its caller, a stream is charged once however it ends: by `aclose()`, by a `break` the event loop collects, by a cancel, by a `ChatModel(timeout=...)`, by any other `DegradedResponse`, by a contract break, or by anything else thrown into it, `KeyboardInterrupt` and `SystemExit` among them. The charge is the usage its failure carries, else the last usage its chunks carried, the finish's usage when the closing chunk was reached, and when there is none the stream's whole reservation. A delivered chunk is proof the provider billed. A `CancelledError` the adapter itself raises mid-stream is treated as a cancel and charged after a chunk, as is a timeout raised as a cancel by the caller's `asyncio.timeout`. A chunk reached the caller when `astream` yielded it, which `astream` records by calling `ModelInvocation.delivering(chunk)` just before the `yield`, a content-less usage chunk included, and `consume_model_stream` holding its first chunk is such a caller, so a start or chunk event that raises closes a stream that is charged. One ended before any chunk reached the caller hands its reservation back, unless its failure carries a usage, which it is charged. A stream is resent only when it failed before its first chunk, with no usage on its failure. `ainvoke` delivers no chunk, so a failure with no usage hands its reservation back and it may be resent after a partial reply. No token is estimated from the delivered text, and nothing reads the provider's stream on after a close, so a close never waits on a provider. The overcharge: a close or a failure after one chunk under a large completion estimate charges the whole estimate, because a stream's reservation is its prompt plus that estimate. It is charged so that neither a plain `break` nor a repeated timeout can walk past a ceiling. Which adapters narrow it: `AnthropicAdapter` yields a `UsageDelta` after a text delta when the SDK's message snapshot changed a count, and `GeminiAdapter` when a chunk's counts changed. `OpenAIAdapter` yields one only for a usage a chunk reports before any finish reason, and the OpenAI API sends usage on one last chunk after the finish reason, so against that API it reports usage only at the end. `OllamaAdapter` (its terminal frame), `LoadBalancerAdapter` (one whole reply, then the finish) and `HuggingFaceAdapter` (the finish) report usage only at the end. On those, a stream ended before the closing chunk charges the whole reservation. Migration: nothing to call; a consumer that wants the exact figure reads to the closing chunk, and a `session_usd_ceiling` fills faster under streams closed early or failing midway.
- **Breaking:** `consume_model_stream` publishes `ModelStreamStartEvent` and a DEGRADED `ModelStreamEndEvent` with `chunk_count=0` when the first pull raises a `DegradedResponse`, a failed `settle` included. A gate refusal, a `BudgetExceededError` and any other failure before the first chunk publish no stream event. Migration: a subscriber takes a start with no chunks as a call that went out and failed.
- **Breaking:** `DegradedResponse.usage` is what a failed call is charged on both entries: `ChatModel` fills it from the call's last `UsageDelta` when the raiser stated none, on `astream` as on `ainvoke`, and the call's FAILED `ModelInvocationEvent` carries it. A stream a budget charged its reservation after a chunk carries a `Usage` with no token count; with no budget in force it stays the last `UsageDelta` or None. Migration: read the failure's `usage`, on any failed call and not only a billed refusal, and take a usage whose counts may be None.
- `AbstractModelAdapter.generate` raises a new exception for each failure, never a kept instance: a call's charge is written on what it raises, so an instance raised twice carries one call's charge into the next, which is then charged and not resent. Migration: an adapter that keeps a failure to raise builds a new one each time.
- The model adapter suite has the row `failure_is_a_new_instance`: `ModelScenario.TRANSIENT_FAILURE` is driven twice through one adapter, and the row fails when the two calls raise one object. A case that cannot wire the scenario, or a transport that does not fail both times, leaves it not observed, and one that states it cannot happen leaves it not applicable.
- **Breaking:** `StreamBudgetHold`, `HoldOwner` and `stream_budget_scope` are gone from `fairlib.core.model_invocation`. Each `ChatModel` call takes its own reservation and its own charge, so an adapter whose `generate` drives a `ChatModel` of its own is two calls under one budget. Migration: an adapter that delegates wraps an `AbstractModelAdapter`, or opens `cost_budget_scope` on a budget of its own around the inner call.
- **Breaking:** `fairlib.core.budget.budget_step_off_loop` is gone. Migration: `await` the budget's method, which runs itself off the loop.
- **Breaking:** `HuggingFaceAdapter` implements `AbstractModelAdapter`, and `ChatModel` drives it. It has no `invoke`, `ainvoke`, `stream`, `astream`,
  `options`, `default_gen_kwargs` or `bind_event_bus`. Migration: `llm = ChatModel(HuggingFaceAdapter("qwen25-7b", do_sample=False), options={"max_tokens": 512})`;
  `ModelManager().get_model("alias")` already returns the `ChatModel`.
- **Breaking:** `HuggingFaceAdapter`'s constructor takes no generation keyword (`temperature`, `top_p`, `top_k`, `stop`, `max_new_tokens`), `options` or
  `capture_rendered_prompt`. Migration: pass them to `ChatModel`, as `options={"temperature": 0.2, "max_tokens": 512}` and `capture_rendered_prompt=True`.
- **Breaking:** `do_sample` is `HuggingFaceAdapter`'s decoding mode, a constructor keyword only. An `options` entry naming it is refused, and so is a sampling
  option under `do_sample=False`. Migration: `HuggingFaceAdapter(m, do_sample=False)`, and in a settings row `do_sample` under `kwargs`, not under `kwargs.options`.
- `HuggingFaceAdapter` keeps no `auth_token`: the token reaches the load and nothing holds it after.
- A `HuggingFaceAdapter` `ainvoke` cancelled while it generates is released uncharged, where a completed one is charged. A stream on it cancelled after a chunk reached its caller is charged its whole reservation, since it reports usage only at its finish.
- `ModelRequest.request_digest` is the digest of the caller's messages, the value the call's own events carry, and an adapter copies it onto an event it
  yields. A `ChatTemplateFallbackEvent` carries the same digest as its call's `ModelRequestEvent`.
- A `ChatModel` call hashes its messages once: `ModelRequest.request_digest`, its `ModelRequestEvent` and its `ModelInvocationEvent` hold that one digest,
  so a list changed during the call cannot split them.
- A `DegradedResponse` raised under `HuggingFaceAdapter`'s generation passes through as it is, never as its own `__cause__`.
- `fairlib/evaluation/routes.yml` sets `do_sample` under `kwargs` on its Hugging Face routes.
- `demos/conformance/demo_chat_model_conformance.py` runs `ModelAdapterCase` on the real tokenizer with stand-in generation, then `probe_live_adapter` on the real model.
- **Breaking:** `OpenAIAdapter`, `AnthropicAdapter` and `GeminiAdapter` implement `AbstractModelAdapter`, and `ChatModel` drives them. They have
  no `invoke`, `ainvoke`, `stream`, `astream`, `options`, `bind_event_bus` or synchronous SDK client, and their constructors take `api_key`,
  `model_name`. Migration: `llm = ChatModel(OpenAIAdapter(model_name="gpt-4o"), options={"temperature": 0})`;
  `ModelManager().get_model("alias")` already returns the `ChatModel`.
- `OpenAIAdapter` sends each message as its `role` and `content` only, since it declares `tool_results=False`.
- **Breaking:** the reply of these three adapters always states a done reason: a provider that names none reads as `DoneReason.OTHER` with
  `raw_done_reason` None, so `reply.usage` is never None on a reply. A failure still carries the usage as the provider reported it. Migration: drop a `reply.usage is None` check, and read `raw_done_reason` for the provider's own word.
- `OpenAIAdapter`, `AnthropicAdapter` and `GeminiAdapter` hold one SDK client for each running event loop, so a connection pooled on one loop never takes a call
  on another: two `asyncio.run` calls or threads on loops of their own each send the provider one request per call. They have no
  `async_client` or `client` attribute. A closed loop's client is dropped at the next call, and a fresh loop's first call builds one. Migration: code that called the provider through `client` calls `ChatModel`.
- `ModelEvent` holds `FairlibEvent`: an adapter has no bus, so its `generate` yields any event to publish, before its `ModelFinished`, and
  `ChatModel` publishes it on every bound bus. It is no first event, so a `RenderedPrompt` may follow it, and it reaches no caller. `ScriptedAdapter` plays one in a stream step.
- `OpenAIAdapter`, `AnthropicAdapter` and `GeminiAdapter` publish `AddedNullsRemovedEvent` through `ChatModel`.
- `AnthropicAdapter` and `GeminiAdapter` read a provider's plain 400 by its wording: `prompt is too long` and `exceeds the maximum number of tokens` are
  `DegradedResponse.Kind.CONTEXT_LENGTH`, so the agent compresses, and Gemini's `API key not valid` is `DegradedResponse.Kind.AUTH`. The failure's message is
  the classified one followed by `(read as <kind>)`.
- `AnthropicAdapter` types every raw failure of a call as a provider-tagged `DegradedResponse`, as the other two do.
- `OpenAIAdapter` yields a `UsageDelta` for a chunk that reports token counts before the finish reason, so a stream that fails after it is charged them.
- `OpenAIAdapter`, `AnthropicAdapter` and `GeminiAdapter` declare `input_media`: none for OpenAI and Anthropic, and for Gemini `image/gif`, `image/heic`,
  `image/heif`, `image/jpeg`, `image/png` and `image/webp`. A message carrying other media is refused by the media gate naming `input_media`.
- `tools=[]` on a call to `GeminiAdapter` is `ChatModel`'s keyword for no tools, and is accepted.
- The prepared payload of these three adapters is a plain dict: `request`, the SDK call's arguments, and `stream`, plus `strict_schema` on OpenAI. Gemini's
  `contents` and `config` are dicts the SDK accepts, so `capture_rendered_prompt=True` publishes them as JSON on `ModelRequestEvent.rendered`. Equal requests
  give equal payloads, also when a strict schema adds nulls.
- `ChatModel.astream` closes the adapter's iterator on every path, so a caller that stops reading ends the provider's stream.
- `ConcurrencyGate` moved to `fairlib.conformance.model_adapters`, and `fairlib` and `fairlib.conformance` still export it.
- **Breaking:** `consume_model_stream` makes no second call when a model's `astream` raises `NotImplementedError`: that is an ordinary
  failure, which propagates, and `ChatModel` types it as it types any raw failure. A model with no native stream yields one chunk.
  Migration: an `astream` that raises `NotImplementedError` yields its whole reply once. `ModelCapabilities.streaming` still declares
  what a model does, and `LoadReport.ttft_simulated` reads it.
- `demos/models/demo_custom_chat_model.py` writes a custom `AbstractModelAdapter` over Ollama's HTTP API, proves it with
  `check_conformance(ModelAdapterCase(make=...))`, and runs a `SimpleAgent` on `ChatModel(adapter)`.
- **Breaking:** a `CostBudget` is in force for a run, not held by a model. `SimpleAgent(..., budget=...)` charges every model call the run causes to
  it, a planner's, a tool's and a compactor's alike, on any model, so agents sharing one model hold different budgets. A run with no
  budget delegated from another is charged to the parent's, and a worker with its own budget is charged to that alone, so the
  parent's ceiling does not see that spend. A model call outside a run and any scope charges nothing. Migration: drop
  `llm.bind_cost_budget(...)`, pass `budget=` to the agent, and open `cost_budget_scope(budget)` around a bare model call.
- `AgentFactory` holds the budget it builds from settings, so a factory's builds and their workers share one session ceiling; two
  factories on one model hold two.
- `run_load` measures `current_cost_budget()` when one is in force, and opens a scope on a fixed-rate budget of its own when none is.
- `enforce_model_capability_for_llm` and `WorkerAgentTool` read a model's id from `describe_config().model_name` alone; a `model_name`
  attribute on a model is not read. Migration: a stand-in model states its id in `describe_config`.
- The model adapter suite tests what an implementer must do, and a gate is proven once, by fairlib's own tests of `ChatModel` over a fake
  adapter (`tests/core/test_chat_model_gates.py`, `tests/core/test_chat_model_accounting.py`).
- **Breaking:** A call option or construction option naming a synonym in `provider_option_aliases` of a neutral option the model does not
  declare is refused with `ConfigurationError`, the way the neutral name is, so one declared synonym cannot carry a value past the model's
  own declaration. Migration: an adapter declares the neutral option in its capabilities, or drops the synonym.

- **Breaking:** `ModelCapabilities.tool_results` is `Optional[bool]`, where None means the model has not yet stated whether it
  carries tool results. A tool turn is refused under None as it is under False, by a refusal that says the model has not yet stated
  it. Migration: a reader that tested for False tests `is not True`.
- With capture off, `ModelRequestEvent` is published before generation begins; with capture on, at the first event of `generate`, or when `generate` fails
  before one.
- `ModelRequestEvent` is published once per call. `ChatModel` publishes it from its adapter's prepared roles and any
  `RenderedPrompt`; a `prepare` that fails publishes none.
  Under capture `rendered` is filled on every `ChatModel` adapter, remote included, from the prepared payload as JSON text when the
  adapter renders nothing.
- `ChatModel` runs every gate on `ainvoke` and `astream` before the adapter's `prepare`: the context-window warning,
  the capability gate, the option rule, the response schema's value and dialect, the role and tool-turn checks, the media check and the
  control-token neutralizing. A refused request reaches no transport and publishes no `ModelRequestEvent` or `ModelInvocationEvent`. An
  adapter holds no gate of its own; one that leaves `control_token_texts` at its refusing default is refused on every call, so it returns
  its texts, or `frozenset()` when its provider's wire carries roles as structure.
- `ChatModel(adapter, options=...)`: `options` holds what the model was built with, checked once at
  construction by the option rule, merged with each call's options, and reported by `describe_config`. An adapter writes no line for them.
- `ModelRequest` is settled when `prepare` reads it: `messages` have declared control-token texts made inert, `options` are the merged
  construction, run and call options with stop sequences added up and each declared synonym under the neutral name it spells, and the new
  `response_schema` field holds the call's schema under any spelling, never in `options`. `prepare` maps a neutral name onto its provider's field.
- **Breaking:** a chunker is an async callable, `Chunker = Callable[[str, int], Awaitable[list[str]]]` in
  `fairlib.core.interfaces.chunking`, taking `text` and `max_chars`. `ChunkingStrategy` and `FixedSizeChunker` are removed, and
  `fixed_size_chunks(text, max_chars)` is the "fixed" strategy. Settings names stay "semantic", "sentence" and "fixed". An object
  with only `split_text`, or an unknown name, is refused with `ConfigurationError`. Migration: an object's `split_text(self, text,
  *, max_chars)` becomes `async def my_chunker(text, max_chars)`, passed as `strategy=my_chunker`. `FixedSizeChunker()` is
  `fixed_size_chunks`, and an overlap is a chunker of your own, as `demos/rag/demo_rag_from_documents.py` writes one.
- **Breaking:** `DocumentProcessor.save_uploaded_file`, `extract_segments`, `split_text`, `load_documents_from_folder`,
  `process_file`, `read_file_text` and `load_whole_documents` are async under the same names, and a shipped format, the folder walk
  and a file write run off the event loop. `load_documents_from_folder` awaits its `progress_callback`, typed
  `Callable[[float, str], Awaitable[None]]`; a plain function, or a raw failure from one, stops the load with
  `DocumentProcessingError`. Migration: `await` each one; a sync caller writes `asyncio.run(...)`; a progress callback becomes
  `async def`.
- **Breaking:** `DocumentProcessor.extract_segments` returns a list of `Document`, one per page, slide, sheet or whole file, with
  the same metadata and labels. Migration: `segment["text"]` is `segment.page_content`, and `segment["metadata"]` is
  `segment.metadata`.
- `DocumentProcessor.split_text` wraps a chunker's failure that is not a `FairlibError` in `DocumentProcessingError`, chaining the
  cause, and refuses the same way an answer that is not a list of str.
- **Breaking:** `AbstractCommunicator` is async only, with four members: `aregister_agent(agent_id)`,
  `asend_message(recipient_agent_id, message)`, `areceive_message(agent_id)` and `abroadcast(message, *, sender_id)`. A recipient
  that is not registered is refused with a `FairlibError`. A receive answers the oldest undelivered message, FIFO per recipient
  and at most once, or None without waiting, for a registered id or any other. A broadcast reaches every registered agent except
  the explicit `sender_id`, which need not be registered. Registering an id again changes nothing, and its waiting mail stays. A
  delivered message holds the fields of the one sent and need not be the same object. Migration: `send_message(id, m)` is
  `await asend_message(id, m)`, `receive_message(id)` is `await areceive_message(id)`, `broadcast(m)` is
  `await abroadcast(m, sender_id=sender)`, and a custom communicator implements the four members.
- **Breaking:** `InMemoryCommunicator` implements that contract and reads no metadata: the `sender_id` key routes nothing and is
  not logged. `asend_message` to an unregistered id raises `ConfigurationError` naming it. Migration: `register_agent(id)` is
  `await aregister_agent(id)`, called before the first send to that id, and a broadcast names its sender by argument.
- **Breaking:** `build_worker_manager` registers nobody on a communicator; it only wires. `WorkerAgentTool` awaits
  `aregister_agent` for its delegator's id and its worker's id (the worker's declared `agent_id`, else the tool name) at the start of
  each delegation, and a failed registration is logged and never discards the delegation or marks it retryable. The summary it
  posts keeps its metadata keys, and its `sender_id` is that same worker id, so a reader can reply to it. Migration: a send to the
  manager's id or a worker's id before the first delegation registers that id first.
- `fairlib.conformance.CommunicatorCase`, at the root, runs the communicator suite through `check_conformance`, and
  `MinimalCommunicator` in `fairlib.conformance.partners` is its partner. Migration: none; a custom communicator gains a suite.
- **Breaking:** `AbstractGroundedContextBuilder` does not exist. `GroundedContextBuilder` in `fairlib.core.interfaces.grounding`,
  and at the root, is `Callable[[Sequence[Document], int], Awaitable[GroundedContext]]`, called with `documents` and
  `start_index`. Its docstring holds a builder's rules: one `GroundedSource` per document in order, markers that are distinct
  and do not collide across calls, each marker in `prompt_block`, a marker that is a distinctive token, passages framed as data
  with a marker of another source in one neutralized, empty input answered with no sources, and a typed refusal of what cannot
  be built. Migration: `class X(AbstractGroundedContextBuilder)` with `def build(self, documents, *, start_index=1)` is
  `async def x(documents, start_index)`, dropping `index=` from each `GroundedSource`.
- **Breaking:** The shipped builder is the async function `numbered_sources(documents, start_index=1)` in
  `fairlib.modules.memory.grounding`, at the root. Its block is a cite-only instruction, then each source's marker, escaped text
  and `END_SOURCE` between `BEGIN_GROUNDED_SOURCES` and `END_GROUNDED_SOURCES`. It refuses a `start_index` below 1 and an item
  that is not a `Document` with `ConfigurationError`. Migration:
  `GroundedContextBuilder().build(documents, start_index=n)` is `await numbered_sources(documents, n)`.
- **Breaking:** `RAGQueryTool` awaits its grounder, `numbered_sources` by default, and owns the event: it takes `event_bus=` and
  emits `GroundingAppliedEvent` on it after the grounder answers, whichever grounder that is, logging a failed emit rather than
  raising it. A grounder that is not callable is refused at construction with `ConfigurationError`. A grounder that raises,
  answers anything but a `GroundedContext`, or answers other than one source per document, and a retriever hit that is not a
  `Document`, raise `ToolInvocationError` naming the tool. Numbers are reserved before the grounder runs, so builds of parallel
  retrievals overlap and get disjoint markers, and a grounder that raises leaves a gap in the numbers. The tool's description
  says "Each returned passage carries a marker; cite only those markers and do not invent sources.", which holds for any marker
  form. Migration: `RAGQueryTool(retriever, grounder=GroundedContextBuilder(event_bus=bus))` is
  `RAGQueryTool(retriever, event_bus=bus)`, and a retriever that answers `str` hits answers `Document`s.
- **Breaking:** Citations are read from the context's own markers. `extract_citations(text, markers=())` reads each of `markers`
  verbatim, longest first, and the `[S<n>]` grammar reads as canonical `[S<n>]` markers, so an invented `[S9]` is `not_found` and
  an invented marker of another form is not seen. `CitationVerifier.verify` passes the context's markers. Migration:
  `ExtractedCitation.marker_index` is `ExtractedCitation.marker`, the marker text, and None for a group the grammar cannot read;
  `GroundedContext.source_by_index(n)` is `source_by_marker("[S<n>]")`; `GroundedSource.index` does not exist. `GroundedSource`
  refuses a marker that is not a `str` or is empty with `ConfigurationError`.
- **Breaking:** `documents_from_hits` does not exist. A retriever's answer is `Document`s by contract. Migration: `documents_from_hits(hits)` is `hits`, and a retriever of your own answers `Document`s.
- New: `escape_grounding_delimiters` is exported at the root, so a custom builder can neutralize the `[S<n>]` family and the
  delimiter tokens in a passage.
- **Breaking:** `AbstractSourceLookup` does not exist. `SourceLookup` in `fairlib.core.interfaces.grounding` is
  `Callable[[str], Awaitable[SourceLookupResult]]`: it answers found, absent or unavailable, and an unreachable source answers
  unavailable, never a raise. Migration: `class X(AbstractSourceLookup)` with `def lookup(self, locator)` is
  `async def lookup(locator)`, or an object with `async def __call__(self, locator)`.
- **Breaking:** `CitationVerifier.verify` is async, with no sync twin, and takes a `SourceLookup` as `lookup=`. A lookup that
  answers anything but a `SourceLookupResult` raises `CitationVerificationError`. Migration: `verifier.verify(...)` is
  `await verifier.verify(...)`; a sync caller writes `asyncio.run(...)`.
- **Breaking:** `AbstractEvaluationComposition` does not exist. `AgentBuilder` in `fairlib.core.interfaces.evaluation` is
  `Callable[[TaskSpec, Path], Awaitable[AbstractAgent]]`, and its docstring holds a builder's three rules: a new agent each
  call, tools that touch files rooted at the workspace, and a run that publishes on `agent.events`. `arun_cell` takes `builder`
  first and refuses one that is not callable with `ConfigurationError`. Migration: a class with
  `def build_agent(self, task, workspace)` is `async def build(task, workspace)`, a closure, or an object with
  `async def __call__(self, task, workspace)`.
- **Breaking:** `Checker` is `Callable[[CheckContext], Awaitable[CheckResult]]`. `CheckContext` (`answer`, `workspace`, `trace`)
  and `CheckResult` (`passed`, `score=None`, `reason=""`) are frozen dataclasses in `fairlib.core.types`, and `CheckResult`
  refuses a `passed` that is not a bool and a `score` that is not None or a finite float with `ConfigurationError`. The runner
  hands a checker the run's trace, records `score` and `reason` on `TaskResult` and each `tasks.jsonl` row, and records
  a checker that is not async or answers anything but a `CheckResult` as a miss whose error is a `ConfigurationError`.
  `task_timeout_seconds` bounds the builder, the run and the checker, each on its own: a builder past it stops the cell with a
  `ConfigurationError` naming the bound, and a checker past it is a miss whose `error_type` is `TimeoutError`.
  Migration: `def check(answer, workspace) -> bool` is
  `async def check(context) -> CheckResult`, reading `context.answer` and `context.workspace`.
- **Breaking:** `fairlib.evaluation.composition.GridComposition` does not exist. Migration: `GridComposition(llm, planner_name)` is
  `grid_builder(llm, planner_name)`, which gives the grid's `AgentBuilder`.
- **Breaking:** `Validator` lives in `fairlib.core.interfaces.validator`, and `fairlib.core.events` does not hold it.
  `Verdict` stays in `fairlib.core.events`. Migration: `from fairlib.core.events import Validator` is
  `from fairlib.core.interfaces.validator import Validator`; `from fairlib import Validator` is unchanged.
- New: `check_conformance` runs six callable suites, named by `ActionVerifierCase`, `ValidatorCase`, `CheckerCase`,
  `AgentBuilderCase`, `SourceLookupCase` and `GroundedContextBuilderCase`, each with the shared arm and the contract's own rows.
  A `SourceLookupCase` names at least one locator, or `ConfigurationError`, and its suite calls the lookup only with locators the
  case names. The `GroundedContextBuilderCase` rows hold for any marker form and read the markers back through
  `extract_citations` and `source_by_marker`. Their minimal partners are `minimal_action_verifier`, `minimal_validator`,
  `minimal_checker`, `minimal_agent_builder`, `minimal_source_lookup` and `minimal_grounded_context_builder` in
  `fairlib.conformance.partners`.
- **Breaking:** `CallableContract.arguments` is a callable of the case and a scratch directory that gives the positional
  samples, and `CallableCase` takes `never_fails`, which reads the row `failure_is_typed` as not applicable. A case that sets
  it and gives `failing_arguments` is refused with `ConfigurationError`. Migration: `arguments` takes `(case, directory)` and returns the
  positional samples, and a callable with no failing input sets `never_fails=True` in place of `failing_arguments`.
- `TraceRecorder.arun` judges no input. A `Message` of any role reaches the agent, so an agent that accepts the turn runs
  it, and one that refuses it, as `SimpleAgent` refuses a turn that is not a user's with `InvalidAgentInputError`, fails
  that run, with the failure held in `recorder.trace`.
- `WorkerAgentTool` classifies its worker by its real type: an object that only claims `AbstractAgent` through `__class__`,
  `MagicMock(spec=AbstractAgent)` included, is refused with `ConfigurationError`.
- `ToolRegistry` admits a tool in one order on `register_tool`, `register_group` and a source's read: its declarations, its
  name, its input schema, its network egress, and then the name held twice. A tool with two faults gets the same first
  refusal on every path, so `register_tool` names a malformed declaration before a bad name or a name already taken.
- **Breaking:** `AbstractEmbedder`, `AbstractVectorStore` and `AbstractRetriever` are async only, with no sync twin and no
  `**kwargs`. An embedder implements `aembed_documents(texts)` and `aembed_query(text)`. A store implements
  `aadd_documents(documents)`, `asimilarity_search(query, k=5, *, metadata_filter=None)` and the new abstract
  `adelete(metadata_filter) -> int` and `aclear() -> None`. A retriever implements `aretrieve(query, top_k=5, *, metadata_filter=None)` and declares
  `supports_metadata_filter`, False by default, and one that declares False raises `ConfigurationError` when given a filter.
  `add_documents`, `similarity_search`, `embed_documents`, `embed_query` and `retrieve` do not exist, the `filters` keyword
  and every other extra keyword are refused by Python, and FAISS's `fetch_k` does not exist. A blocking library call runs off
  the event loop inside the implementation. Migration: `store.add_documents(docs)` is `await store.aadd_documents(docs)`,
  `store.similarity_search(q, k=2)` is `await store.asimilarity_search(q, k=2)` and `retriever.retrieve(q)` is
  `await retriever.aretrieve(q)`; a sync caller writes `asyncio.run(...)`. A custom embedder, store or retriever renames its
  members, makes them async and hands blocking work to a thread, and a custom store adds `adelete` and `aclear`.
- **Breaking:** `SimpleRetriever.retrieve_hybrid` and `HybridRetrievalResult` do not exist. Migration: call
  `await retriever.aretrieve(query, top_k=preload_k)` and pass the query and a budget on as the caller's own values.
- **Breaking:** Document metadata is scalars only: a str key maps to a str, int, finite float, bool or enum member, under the
  rules of `fairlib.core.metadata_filter`, and an enum member is stored as its value. A store refuses anything else with
  `ConfigurationError` before it stores any document of the call, through the new `checked_document_metadata`, and
  `FaissVectorStore.load` refuses a `mapping.json` holding one. No metadata `DocumentProcessor` writes is refused. Migration:
  flatten a list or nested mapping into scalars or join it into a str, drop a None value, and re-ingest a FAISS directory
  whose mapping holds one.
- **Breaking:** `adelete` reads its filter through `checked_metadata_filter(metadata_filter, required=True)`, so None and an
  empty mapping raise `ConfigurationError` and no call removes everything by leaving the filter out. A document with no
  metadata matches no filter, so `aclear()` is the explicit call that removes every document, and a model-driven delete built
  on `adelete` cannot wipe a store. Migration: a delete meant to remove everything is `await store.aclear()`.
- **Breaking:** `asimilarity_search` answers an empty list for an empty query on every store: `InMemoryVectorStore` and
  `MinimalVectorStore` do not embed `""` and rank. Migration: a custom store returns `[]` for an empty query.
- **Breaking:** A store refuses an embedder answer it cannot use with `ConfigurationError` and stores nothing of that call: a
  vector count other than the document count, vectors of differing lengths, and a document or query vector of another length
  than the vectors it holds. `InMemoryVectorStore` drops no document and truncates no cosine, and FAISS and Chroma raise no
  raw `ValueError` for one. `checked_embedding_batch` and `checked_vector_length`, in `fairlib.core.vector_checks` and the
  package root, are that refusal. Migration: fix the embedder; a custom store calls `checked_embedding_batch` where documents
  enter it and `checked_vector_length` where a vector meets the ones it holds.
- **Breaking:** `FaissVectorStore.load` and `FaissVectorStore.persist` are async and do their disk work off the event loop
  under the store's lock, so a load during a search is safe; `FaissVectorStore.clear` is `aclear`, which removes `index.faiss`
  and `mapping.json` too, so a later `load` finds nothing to bring back. Migration: `store.load()` is `await store.load()`,
  `store.persist()` is `await store.persist()`, and `store.clear()` is `await store.aclear()`.
- `ChromaDBVectorStore.adelete` and `aclear` remove documents in batches, so a removal of several thousand documents does not
  meet the backend's limit on one statement.
- **Breaking:** `InMemoryVectorStore` takes an embedder, `InMemoryVectorStore(embedder)`, and ranks by cosine similarity. It
  keeps a repeated text and has no `documents` attribute. `ChromaDBVectorStore` gives each document its own id, so a
  repeated text is kept, and writes no metadata as None rather than a generated `source`, so a document with none reads
  back with none. Re-adding the same text to Chroma stores a second copy. Migration: pass an embedder to `InMemoryVectorStore`, and a re-ingest into a Chroma collection calls
  `aclear` first or removes the old documents with `adelete`.
- **Breaking:** `metadata_matches` lives in `fairlib.core.metadata_filter` and the package root, beside
  `checked_metadata_filter`; `fairlib.modules.memory.filters` and its `MetadataFilter` alias do not exist. The filter
  vocabulary is stated in `fairlib.core.metadata_filter`, and `fairlib.core.interfaces.memory` does not re-export
  `AbstractEmbedder`. Migration: import both from `fairlib` or their own modules.
- `SentenceTransformerEmbedder` raises `AdapterError` when the model fails.
- `VectorStoreCase` holds a store to the whole contract: `k_is_a_ceiling`, `nearest_first` and `document_round_trips` fail a
  store that ignores `k`, never ranks or drops metadata, and new rows cover an empty store, repeated texts, scalar metadata,
  an embedder failure, concurrent searches, `adelete`, `aclear`, an empty query, a short embedder answer and the event loop.
  `EmbedderCase`, `RetrieverCase` and
  `CrossEncoderScorerCase` are new cases for `check_conformance`, and `MinimalVectorStore` and `MinimalRetriever` are new
  partners in `fairlib.conformance.partners`. A retriever case's `make` receives the store it answers from; an embedder
  case's optional `failing_make` lets the suite see a typed failure, and without it that row reads not observed. `unicode_answered_long_text_answered_or_refused` passes an embedder that refuses the long text
  with a `FairlibError` and fails a raw error or a wrong vector count, and a retriever's `returns_documents` passes an added
  metadata key, such as a score, and fails a dropped or changed one. A suite's `make_arguments` is async, and its failure
  reads as a failure of making the subject.
- **Breaking:** `AbstractAgent` in `fairlib.core.interfaces.agent` is the agent contract, and `BaseAgent` and
  `fairlib.core.base_agent` do not exist. It holds one abstract member, `arun(user_input, *, resume=False)`, and declares
  plain attributes that default to None: `events`, `tool_executor`, `llm`, `role_description`, `agent_id` and
  `session_log`. A bus an agent declares carries one `AgentStepEvent` per
  step. Migration: subclass `AbstractAgent` for `BaseAgent`, and set what the agent has as plain attributes.
- **Breaking:** `AbstractAgent.arun` returns a `str` or a `NeedsInput` and takes a `ResumeInput`: an agent that pauses
  returns `NeedsInput` and takes `ResumeInput` on a later `arun`, and how it stores that is its own. `SimpleAgent.arun` returns
  `NeedsInput` when a top-level call waits and takes a `ResumeInput` to resume it, refusing answers it cannot take with
  `PauseRefused` and writing nothing. A caller typed on `AbstractAgent` narrows. `TraceRecorder.arun` returns the
  `NeedsInput` with a trace whose status is "paused", `JobRunner.run_one` parks the job, an evaluation records a paused run
  as the task's failure with `ConfigurationError`, and `WorkerAgentTool` raises `ToolInvocationError`. Migration: a
  function typed on `AbstractAgent` checks `isinstance(outcome, NeedsInput)` before it reads an answer.
- **Breaking:** `TraceRecorder` owns a run's trace, and fairlib writes nothing on an agent. `await recorder.arun(agent,
  user_input, *, metadata=None, **arun_kwargs)` runs any `AbstractAgent` on the recorder's bus, carries a declared `llm`'s
  events to that bus for the run and returns the answer. `recorder.trace` holds the run's trace on every path once the run
  has started, and a failure or a cancellation is re-raised as it was. `arun_with_trace` and `last_trace` do not exist.
  A recorder records once, and a second use raises `ConfigurationError`.
  Concurrent runs of one agent take a recorder each, and each trace holds its own run's events; an event emitted outside
  every recorded run, as from a thread started with no context, cannot be attributed and reaches each of them.
  `TraceRecorder(bus)` refuses anything but an `AgentEventBus` with `ConfigurationError`, and `arun` refuses, before the run,
  an agent whose `events` is not that bus or whose `llm` is not really a `ChatModel`, a mock made with
  `spec=ChatModel` included. `start`, `stop`, `record` and the `run_id` keyword are off `TraceRecorder`: a
  `with TraceRecorder(bus)` block records a session of runs, and `finish` builds its trace. Migration:
  `trace = await agent.arun_with_trace(question)` is `recorder = TraceRecorder(agent.events)`,
  `answer = await recorder.arun(agent, question)` and `trace = recorder.trace`, and `agent.last_trace` after a failed run
  is `recorder.trace`.
- **Breaking:** `generation_options` is off the agent contract, and only `SimpleAgent.arun` takes it. No class wraps an
  `arun` when it is defined, and a custom agent's `arun` opens no scope. The chat model reads the run's options from
  `generation_options_scope`, exported from the root, so a delegated worker of any type carries its manager's. Migration:
  drop the keyword from a custom `arun`, and wrap the call in `with generation_options_scope(options):` where a caller
  passed it to a custom agent.
- **Breaking:** `normalize_user_input` is in `fairlib.core.message`, exported from the root, and its messages name no
  shipped agent. It refuses anything but a non-empty `str` or a user `Message`. Migration: `from fairlib import normalize_user_input`.
- **Breaking:** the one-shot `events` setter and the `role_description` property are `SimpleAgent`'s. On a custom agent
  `events` and `role_description` are plain attributes, read None when unset.
- **Breaking:** the trace records are concrete classes fairlib owns: `AgentRunTrace`, `TraceStepRecord` and
  `TraceEventRecord` in `fairlib.core.trace`. `AbstractAgentRunTrace`, `AbstractTraceEventRecord`,
  `AbstractTraceStepRecord` and `fairlib.core.interfaces.trace` do not exist, and `TraceRecorder.trace` and
  `TraceRecorder.finish` name `AgentRunTrace`. An adopter reads a trace, or subscribes to the bus,
  and does not write a trace class. Migration: annotate with the concrete names, which `fairlib` exports, and turn a custom
  trace class into a subscriber.
- **Breaking:** `AgentRunTrace.save` is async and does its work in a worker thread. It stays atomic and still refuses
  metadata that is not JSON with `ConfigurationError`, writing nothing. Migration: `trace.save(path)` is
  `await trace.save(path)`, and a sync caller writes `asyncio.run(trace.save(path))`.
- **Breaking:** `ToolSource` (`fairlib.core.interfaces.tool_source`) is a collection of tools an adopter writes: `id`, an async
  abstract `tools(context)` that may answer differently per step, and async `open(context)` and `close()` that default to
  doing nothing. `ToolSourceContext` holds its run id and step. `ToolRegistry.add_source(source)` feeds a registry from one.
  A source's tools belong to the run that read them: inside a run `get_all_tools`, `get_by_name`, `get` and `try_get` read
  that run's source tools first, then the registered tools, and outside a run they read the registered tools only.
  Overlapping runs on one registry, and one `SimpleAgent` serving concurrent `arun` calls, each resolve their own tools.
  `ToolExecutor.run` opens the sources, reads them and closes them on every exit, and `SimpleAgent` reads them before each
  step's planner call through `ToolExecutor.refresh_tools(step)`. Overlapping runs share one open and one close. A loop of
  your own calls `refresh_tools(step)` too; one that does not keeps the tools its run started with. `ToolRegistry.sources`
  lists the sources. `fairlib.conformance.ToolSourceCase` is the suite, and `MinimalToolSource` the partner.
- **Breaking:** every tool of a source meets what `register_tool` asks at each read, and a name held twice, by two sources,
  a source and a registered tool, or twice by one source, is refused with `ConfigurationError` at run start or at the read
  that first shows it. `CompositeToolRegistry` does not exist, so its first-registry-wins shadowing does not either.
  Migration: `CompositeToolRegistry([local, mcp])` is `local.add_source(mcp_source)`, and a name two sources share is
  renamed, for MCP through `tool_prefix`. To compose a second registry, a small `ToolSource` lists its tools.
- **Breaking:** `MCPToolSource` replaces `MCPToolRegistry`, which does not exist, and takes the servers in its constructor:
  `registry.add_source(MCPToolSource([config]))`. Each run connects and closes, so a stdio server whose state must outlive a
  run needs `async with source:`, which keeps the connections until it exits and lets the tools be read before a run.
  `add_server`, `discover_tools`, `remove_server`, `get_tools_by_server`, `connected_servers` and `tool_count` remain, and
  `close` replaces `close_all`. The source is not a registry, so it has no `register_tool`, `get_all_tools` or tool groups:
  register on the `ToolRegistry`, and read through `get_tools_by_server`. A server removed or rediscovered reaches the
  registry at its next read. Under a capability bag a worker's default child bag is computed from its registered tools
  before its run, and a source's tools are read only inside one, so a worker fed by a source takes a `worker_bag`:
  without one, `WorkerAgentTool` refuses with `ConfigurationError` where the bag is computed, and `build_worker_manager`
  refuses the team under a `capability_bag`. A config export and the placeholder count of `fairlib.evaluation` read outside
  a run, so they see the registered tools only.
- **Breaking:** `AbstractTool.on_run_start` is async, and fires once per tool instance per run id, tracked on the executor,
  when the instance first becomes visible under that id: at the run's start for a registered tool, at the read that first
  lists it for a source's. A later `run()` under the id fires nothing for an instance that has seen it, and a new executor or
  a new process fires it again. Migration: `def on_run_start` is `async def on_run_start`, and a tool that keeps runs apart
  keys its state by `context.run_id`.
- `fairlib.VERIFIED_NO_AGENT_SIDE_EGRESS` is public, the declaration of a tool that makes no agent-side connection.
- **Breaking:** the tool executor is one concrete class, `ToolExecutor` in `fairlib.core.tool_executor`;
  `AbstractToolExecutor`, `fairlib.core.interfaces.executor` and `fairlib.modules.action.executor` do not exist, and every
  signature that takes an executor names `ToolExecutor`. An adopter passes tools, never a dispatcher, and `SimpleAgent`
  refuses anything else with `ConfigurationError`. Migration: `from fairlib import ToolExecutor` is unchanged, a deep import
  is `from fairlib.core.tool_executor import ToolExecutor`, and an executor of your own becomes a tool or a subclass.
- **Breaking:** `ToolExecutor.run(*, run_id=None)`, an async context manager that yields the run id, owns a run's duties:
  it uses the id it is given or mints one, binds and resets the run's security manager, calls `begin_run` on the executor's
  own manager, and calls `on_run_start` on every registered tool. `start_run` does not exist, and `SimpleAgent` opens one
  `run()` per `arun` and mints no id of its own. A run belongs to the task that entered it and the tasks it starts, and a
  nested run does every duty again. Migration: `tool_executor.start_run(ToolRunContext(run_id=...))` in a loop of your own
  is `async with tool_executor.run(run_id=...):` around its dispatches.
- **Breaking:** `aexecute` and `aexecute_batch` outside a run of that executor are refused with `ConfigurationError`.
  `aexecute_batch` returns a security refusal as a failed `ToolCallResult` and does not raise it, so a custom loop
  reads `ToolCallResult.security_refusal` itself, and one that ignores it sees a failed result. Migration: dispatch inside
  `async with executor.run():`.
- `SimpleAgent.arun` refuses bad `generation_options` and a bad user turn before the run starts, so neither calls
  `begin_run` or `on_run_start`.
- **Breaking:** `MCPServer.arun` is one run of its executor for the server's life, so `begin_run` and a served tool's
  `on_run_start` fire once per server, run-scoped tool state spans all of the server's clients, and a spent EXTERNAL call
  ceiling stays spent. A run that cannot start raises its typed error from `arun` and `run`, and the transport does not
  open. `MCPServer` refuses an executor that is not a `ToolExecutor` or holds no security manager; it does not guard the
  executor's own members.
- **Breaking:** `ToolExecutor` reads `tool.isolation`, `tool.output_schema`, `tool.required_capability`,
  `tool.reaches_network` and `tool.network_egress` directly, and an unknown tool is its one lookup refusal: a registry that
  raises anything but `ToolNotFoundError` from `get_by_name`, returns `None`, or cannot list its tools gets no special
  handling, and `SimpleAgent` does not check the shape of what `aexecute_batch` returns. Migration: a tool subclasses
  `AbstractTool`, and a registry subclass keeps `ToolRegistry`'s lookup contract.
- `fairlib.core.security_context.is_security_refusal` is the name of the reader `ToolCallResult.security_refusal` uses.
- **Breaking:** the tool registry is one concrete class, `ToolRegistry` in `fairlib.core.tool_registry`;
  `AbstractToolRegistry` and `fairlib.modules.action.tools.registry` do not exist, and every signature that takes a
  registry names `ToolRegistry`, which holds `register_group` and `get_group`. Migration: replace `AbstractToolRegistry` with `ToolRegistry`; `from fairlib import ToolRegistry` is
  unchanged, and a deep import is `from fairlib.core.tool_registry import ToolRegistry`.
- **Breaking:** `ToolRegistry.register_group` validates every member against everything `register_tool` checks (the name
  rule, the input-schema grammar, the required declarations and `network_egress`) before it registers any, so a refused
  member leaves the registry untouched.
- **Breaking:** `scheduling_side_effect` does not exist. `ToolRegistry` refuses a tool whose `side_effect` is not a
  `SideEffect` member at registration, and the executor and the prompt catalog read `tool.side_effect`. The executor
  schedules a non-member, such as a value reassigned after registration, as MUTATING, as it does a call whose tool cannot
  be found; a catalog that shows scheduling refuses a non-member with `ConfigurationError`. Migration: read
  `tool.side_effect`.
- **Breaking:** the event bus is one concrete class, `AgentEventBus` in `fairlib.core.event_bus`; `AbstractEventBus` and
  `fairlib.core.interfaces.event_bus` do not exist, and every signature that takes a bus names `AgentEventBus`. Migration:
  replace `AbstractEventBus` with `AgentEventBus`; a bus of your own becomes a subscriber to `AgentEventBus`.
- `AgentEventBus.subscribe_all(callback)` delivers every event to one callback, with the delivery and error behavior of
  `subscribe`: registration order across both kinds of subscription, an isolated exception, and a handle `unsubscribe`
  takes. A plain subscription and `subscribe_all` for one event deliver once each.
- **Breaking:** an event subclasses `FairlibEvent` directly and no other event. A class that subclasses another event
  raises `EventBusError` where it is defined, naming the rule and the class; a base that is not an event, such as a mixin,
  is accepted. Migration: declare the event as a direct subclass of `FairlibEvent` with its own fields, and put shared
  fields on a mixin that is not an event.
- **Breaking:** `AgentEventBus.subscribe` refuses `FairlibEvent` itself with `EventBusError` naming `subscribe_all`, since
  no event has that exact type. Migration: call `subscribe_all`, or subscribe to each event type.
- `demos/events/demo_subscribe_all.py` replaces `demos/events/demo_custom_event_bus.py`.
- **Breaking:** `Message.provenance` says which part of the framework wrote a turn, and `Message.metadata` is the
  caller's alone. `Provenance` is an enum and a root export, with the members `OBSERVATION`, `CORRECTION`, `SUMMARY` and
  `CONTEXT`; the field is `None` on a turn the conversation supplied. `Message.user` and `Message.assistant` take
  `provenance=`, and a value that is not a member or `None` is refused with `ConfigurationError`. `has_marker`,
  `FRAMEWORK_MARKER_KEYS`, `OBSERVATION_MARKER_KEY`, `CORRECTION_MARKER_KEY`, `RE_GROUND_MARKER_KEY`,
  `SUMMARY_MARKER_KEY`, `SUMMARY_BODY_KEY` and `WORKER_SUMMARY_MARKER_KEY` do not exist. Migration: `has_marker(message,
  OBSERVATION_MARKER_KEY)` is `message.provenance is Provenance.OBSERVATION`, and the same for the other members;
  `metadata={SUMMARY_MARKER_KEY: True}` is `provenance=Provenance.SUMMARY`. A key such as `fairlib.observation` in
  `metadata` is an ordinary key, and fairlib reads no key of `metadata` to tell what a message is.
- **Breaking:** fairlib stamps `Provenance.OBSERVATION` on what `render_observation`
  returns, so a custom planner writes nothing, and only the shape refusals apply to what it returns.
  Migration: drop
  `metadata={OBSERVATION_MARKER_KEY: True}` from a planner's `render_observation`.
- `SimpleAgent` refuses a user `Message` holding a provenance with `InvalidAgentInputError`, and accepts any `metadata`.
- **Breaking:** a worker summary on a communicator is recognized by its block: the role "tool" message whose
  `ToolResultBlock` has no `tool_call_id` and names the worker. Migration: `has_marker(message,
  WORKER_SUMMARY_MARKER_KEY)` is `message.role == "tool"` on a mailbox that holds no other tool results.
- `MemorySummarizedEvent.messages` holds the turns of the recorded `Range`, the summary among them, and the event is how a reader finds it.
- **Breaking:** `Message.to_dict` writes `provenance`, the member's value or null; `Message.from_dict` refuses a value
  naming no member and reads a missing one as `None`.
- `request_digest` values change for the same request, since `Message.to_dict` holds `provenance`, and a digest saved by
  an earlier version does not match.
- **Breaking:** `Message` holds content blocks. `Message.content` is a tuple of `TextBlock`, `MediaBlock`,
  `ThinkingBlock`, `ToolCallBlock` and `ToolResultBlock`, all root exports, with the `Block` union for annotations. The
  fields are `role`, `content`, `metadata`, `importance` and `usage`. `Message.text` is the turn's text: its text blocks
  and tool results joined in order. `Message.user(text)`, `Message.system(text)`, `Message.assistant(text)` and
  `Message.tool_result(tool_call_id, text)` build a turn in one line, and `Message.with_text(text)` copies one with new
  text. A string in `content=` is refused with `ConfigurationError`. `MediaBlock(media_type, data)` carries any media
  type. `ThinkingBlock(text, token)` holds an opaque provider token nothing above the adapters reads. The tool-call data
  rules (JSON data, finite floats, str keys, the depth limit, stored read-only) apply when a `ToolCallBlock` is built.
  Migration: `Message(role="user", content=text)` is
  `Message.user(text)`; `message.content` read as text is `message.text`; `Message(role="tool", content=text,
  tool_call_id=i, name=n)` is `Message.tool_result(i, text, name=n)`; `images=(data,)` is a
  `MediaBlock("image/png", data)` beside a `TextBlock` in `content=`; `tool_calls=[{"id": i, "type": "function",
  "function": {"name": n, "arguments": a}}]` is a `ToolCallBlock(i, n, a)` in `content=`;
  `dataclasses.replace(message, content=text)` is `message.with_text(text)`. `name` belongs to a tool result, and a name
  on another role does not reach a provider. A turn holds at most one `ToolResultBlock`; more than one is refused
  with `ConfigurationError`, and each result is its own role "tool" message.
- A control-token text split across two blocks of one message is refused with `ConfigurationError` on a model that
  declares that text, whatever blocks lie between the two parts: `Message.text` joins blocks with nothing between them,
  so the joined text is scanned after each block is neutralized.
- `request_digest` values change for the same request, since they hash `Message.to_dict`, so a digest saved by an earlier version does not match.
- **Breaking:** `Message.to_dict` writes `content` as a list of block objects, each with a `type` of `text`, `media`
  (`data` in base64), `thinking`, `tool_call` or `tool_result`. `Message.from_dict` reads only that shape and refuses a
  string `content` and the retired keys `tool_calls`, `name`, `tool_call_id` and `images`. A request digest is taken
  over the new shape, so the same request has a new digest.
- **Breaking:** `fairlib/core/interfaces/` holds the contracts and the value types live in `fairlib/core/`.
  `SubscriptionHandle` is in `fairlib.core.events`. `SideEffect`, `ToolOutput`, `TextResult`, `WorkerSummaryResult`,
  `StringInput`, `ToolRunContext`, `ToolCallResult`, `VerificationContext`, `VerificationResult`, `ModelCapabilities`,
  `ModelDescription`, `TaskSpec`, `JobRecord`, `JobStatus`, `SessionStatus` and `ResponsePoolState` are
  in `fairlib.core.types`. The root exports hold the same names, so `from fairlib import SideEffect, ToolOutput` is the
  path to use. Migration: a deep import through an interface module, such as
  `from fairlib.core.interfaces.tools import ToolOutput`, is `from fairlib.core.types import ToolOutput`, and the module
  `fairlib.core.interfaces.response_pool` does not exist. A test holds every source file to reading a name through an
  interface module only when that module defines it or holds it from a sibling interface.
- **Breaking:** the helpers that read and check a tool's declarations are in `fairlib.core.tool_declarations`:
  `VERIFIED_NO_AGENT_SIDE_EGRESS`, `is_verified_no_agent_side_egress`, `declares_network_reach`,
  `validate_network_egress_declaration`, `validate_tool_declarations` and `tool_name_refusal`.
  Migration: `from fairlib.core.interfaces.tools import tool_name_refusal` is
  `from fairlib.core.tool_declarations import tool_name_refusal`.
  `_is_payload_schema` and `_declared_output` are private to `fairlib.core.tool_executor`.
- **Breaking:** `current_request_index` is a function in `fairlib.core.message`, and the root
  exports it. Migration: `self.current_request_index(messages)` is
  `current_request_index(messages)`, with `from fairlib import current_request_index` the path to use.
- **Breaking:** `checked_metadata_filter` is a function in `fairlib.core.metadata_filter`, which replaces
  `fairlib.core.interfaces._metadata_filter`, and the root exports it. `AbstractVectorStore` states the filter
  vocabulary. Migration: `self.checked_metadata_filter(metadata_filter)` in a custom store is
  `checked_metadata_filter(metadata_filter)`, with `from fairlib import checked_metadata_filter` the path to use.
- **Breaking:** `AbstractTool` has no `invoke`. Migration: `await tool.invoke(model)` is `await tool.acall(model)` for
  a direct call, which raises what the tool raises, and `await executor.aexecute(name, model)` for the typed wrapping
  and the `output_schema` check.
- **Breaking:** `AbstractTool.path_grants` defaults to `None`, which grants nothing, as an empty `PathGrants` does. The
  dispatch and the tool conformance suite read `None` as no grants. Migration: code that reads
  `tool.path_grants.read` on a tool that declares nothing checks for `None` first.
- **Breaking:** `ToolRegistry.register_tool` and `register_group` refuse with `ConfigurationError` a tool that does not
  hold `name`, `description`, `input_schema`, `output_schema` and `side_effect`, each of its kind, through
  `fairlib.core.tool_declarations.validate_tool_declarations`. `register_group` checks every member before it
  registers any. The refusal says a member is missing when the tool's type does not define it, and says reading it
  raised, with what it raised, for a read that raises anything, `AttributeError` included. An
  empty `description` is held; the tool conformance suite refuses it. Migration: a tool with no `side_effect`, or
  `side_effect = None`, declares a `SideEffect` member, and `SideEffect.MUTATING` is the class that tool ran under.
- `CapabilityBag.for_tools` refuses with `ConfigurationError` a tool that does not hold what `AbstractTool` requires,
  through `validate_tool_declarations`, before it reads `tool.name` and `tool.required_capability`.
- **Breaking:** `fairlib.conformance` has one entry, `async check_conformance(case) -> ConformanceReport`, dispatching
  on the case's type and refusing an unknown type with `ConfigurationError`. A case is a frozen, keyword-only
  `ConformanceCase` holding `make` (a fresh subject per check, sync or async), `name` and `timeout_seconds` (positive
  and finite, 30 seconds by default). The vector-store suite runs on it: each check gets a fresh
  subject, every touch of the subject runs off the loop under the bound, and two `make` calls returning one object
  fail every check. Migration: `check_vector_store_conformance(VectorStoreConformanceCase(name=n, make_store=f))` is
  `await check_conformance(VectorStoreCase(make=f, name=n))`; a sync caller wraps it in `asyncio.run`.
  `check_security_manager_conformance` and `SecurityManagerConformanceCase` have no replacement: `SecurityManager`
  is a concrete class proved by its own tests. The tool suite keeps its own entries.
- **Breaking:** a conformance check has four statuses: `CheckStatus.PASSED`, `FAILED`, `NOT_APPLICABLE` (the subject's
  declaration rules the check out) and `NOT_OBSERVED` (the check had no way to see the property). `ConformanceReport.ok`
  is True only with no `FAILED` and no `NOT_OBSERVED`, and `render()` says "not proven" for a report holding a
  not-observed check. `ConformanceReport` carries `interface` beside `subject`, and its header reads
  `subject (interface): verdict`. Migration: `CheckStatus.SKIPPED` is one of the two new statuses, `report.skipped` is
  `report.not_observed`, and an `assert report.ok` over a tool or chat model whose case gives no way to see a check
  reads `report.failures` or supplies what the check needs.
- A conformance suite's loop check measures the largest gap between the event loop's turns across a call, the wall from
  the start to the first turn and from the last turn to the end included. A gap over the budget fails the row and
  anything else passes it, with the gap in the detail: a body that blocks and then awaits fails, and a fast body passes.
  A member over the budget fails the row at once, and a passing row names the member with the largest gap, and that gap.
- A blown deadline is not a typed refusal in a conformance suite: a call that overran `timeout_seconds` and then
  returned or raised is reported as a timeout, whatever it raised. `KeyboardInterrupt`, `SystemExit`, `GeneratorExit` or
  `StopIteration` raised by a subject during a synchronous touch is a failed finding naming it. A coroutine raising
  `KeyboardInterrupt` or `SystemExit` on the loop still escapes, and an async body that blocks and never returns hangs
  the suite.
- A conformance suite's bound leaves a call behind when it will not stop: past `timeout_seconds` the call is cancelled and
  gets as long again, and one still running gets a second cancel and is a failed finding, a `CallDeadlineError` the
  report reads as a timeout. A body that swallows every cancel in a loop still blocks `asyncio.run` at shutdown.
- New: `fairlib.conformance.callables` holds the shared rows of a callable contract's suite, and
  `fairlib.conformance.partners` holds the minimal partners a suite runs a subject against, starting with
  `MinimalEmbedder`; a sweep test holds every partner to the partner rules. Every callable contract is async:
  `CallableContract` takes `name`, `arguments` and `returns`, and the row `gives_an_awaitable` fails a callable whose
  call gives no awaitable.
- New demos: `demos/rag/demo_document_upload.py` shows a document upload end to end (upload settings set through
  `settings_overlay`, OCR of a scanned PDF at two `ocr_dpi` values, `DocumentProcessingError` for an unsupported type
  and for an upload over `limits.documents.max_upload_mb`, and an agent answering from the uploads);
  `demos/rag/demo_custom_grounding.py` writes a `GroundedContextBuilder` with a one-line-per-source block and
  verifies the answer's citations with `CitationVerifier`.
- **Breaking:** `repeated_call_threshold` of 1 is refused with `ConfigurationError`, in
  `agent.loop_guard.repeated_call_threshold` and in the `SimpleAgent` keyword: one call is not a repeat, so the guard
  would trip on the first call of every tool. Valid values are 0 (off) or at least 2. Migration: use 2 for the
  earliest trip, or 0 to turn the guard off.
- `DEFAULT_SHELL_EXECUTABLES` is exported from `fairlib`, so `ShellTool(root, executables=(*DEFAULT_SHELL_EXECUTABLES,
  "git"))` works with a root import.
- `AgentRunTrace.status` documents the values `TraceRecorder` writes: "ok" for a run that returned its answer, "paused",
  with `output` None, for one that returned `NeedsInput`, and "error" for one that raised.
- New demo: `demos/persistence/demo_work_queue.py` implements `AbstractJobStore` in memory and runs
  `JobRunner` over a `WorkQueue` on it with a real agent: one claim takes the job back from a worker whose lease expired,
  the run completes it with its answer as the result, and the stalled worker's renew raises `LeaseLostError`.
- New demo: `demos/evaluation/demo_evaluation_grid.py` evaluates a calculator agent and a no-tools agent on three
  arithmetic tasks of the demo's own (an `AgentBuilder`, `TaskSpec`s whose checkers read only the
  answer) with `arun_cell`, prints each cell's evidence directory and `TaskResult`s, and prints the `SUMMARY.md` that
  `write_report` writes.
- New demos teach the worker seams: `demos/multi_agent/demo_custom_worker_agent.py` subclasses `AbstractAgent` as a
  tool-free worker (one model call per delegation, its role set through `role_description`) and delegates to it
  through `WorkerAgentTool` and `build_worker_manager`; `demos/multi_agent/demo_custom_communicator.py` implements
  `AbstractCommunicator`, passes it to `build_worker_manager(communicator=)`, and reads the worker summary back with
  `areceive_message`, recognized by its role "tool".
- New demos: `demos/security/demo_bounded_entry_point.py` (with its helper `demos/security/number_factoring.py`)
  teaches `arun_bounded` as the path for an application's own compute that is not a tool
  (`BoundedResult`, `RaisedInChild`, `ResourceBoundExceededError`); `demos/conformance/demo_input_screen_conformance.py`
  teaches giving `SecurityManager` an input screen of your own, proving the screen with
  `check_conformance(InputScreenCase(...))`, then running an agent under the manager.
- New demos: `demos/planner/demo_temporal_context.py` (the Current Time prompt section, `PromptBuilder.temporal_context`
  and the settings `prompts.temporal_context` / `prompts.temporal_context_time`),
  `demos/custom_tools/demo_per_run_tool_state.py` (a tool's per-run state through `on_run_start` and `ToolRunContext`)
  and `demos/events/demo_subscribe_all.py` (`AgentEventBus.subscribe_all` keeping a timeline of an agent run and the
  application's own `FairlibEvent`).
- The file_tools demos read each tool call's typed result from `ToolCallPostEvent.output` (`DirListing`,
  `GlobMatches`, `GrepResult`, `FileContent`, `ShellResult`, `EditResult`, `WriteResult`, `ReplaceResult`) and set
  `ReadFileTool(max_bytes=)`, `WriteFileTool(max_bytes=)`, `EditFileTool(max_bytes=)` and `ShellTool(executables=)`.
- The models demos show the sampling and stop options sent only where a model declares them and
  `response_schema_refusal` asked before a schema is sent (`demos/models/demo_model_capabilities.py`); `llm.timeout`,
  per-row `kwargs` and an optional `api_keys.gemini_api_key` in ModelManager settings files
  (`demos/models/demo_model_manager.py`); and `ChatTemplateFallbackEvent` from a model with no chat template
  (`demos/models/demo_request_shape_across_routes.py`). Their prints show what reached the model in place of computed
  verdicts.
- `demos/mcp/demo_mcp_agent_tool_calling.py` shows `get_tools_by_server`, `discover_tools` and `remove_server` on its
  `MCPToolSource`;
  `demos/mcp/demo_mcp_hostile_server.py` caps observations with `ToolExecutor(max_observation_chars=)` in its hardened
  pass; `demos/usage_telemetry/demo_usage_telemetry.py` routes each reply on its `DoneReason` member, STOP and LENGTH.
- The conformance demos await the suites' async entry, `check_conformance`.
  `demos/conformance/demo_chat_model_conformance.py` prints its report from the typed `ConformanceFinding` and
  `CheckStatus` values; `demos/conformance/demo_tool_conformance.py` decodes greedily.
  `demos/getting_started/demo_advanced_calculator_calculus.py` prints the `CalculusResult` it reads from
  `ToolCallPostEvent.output`.
- `demos/persistence/demo_orchestration_layer.py` provokes lease-expiry reclaim (`JobReclaimedEvent`), quarantine of
  a corrupt job file (`JobQuarantinedEvent`) and dead-lettering at `max_attempts` (`JobDeadLetterEvent`), and its
  worker crash is a real stop of a running worker in place of a `SimpleAgent` subclass.
- `demos/rag/demo_rag_from_documents.py` chunks with an overlapping `Chunker` of its own
  passed to `split_text(strategy=)`;
  `demos/rag/demo_faiss_rag_from_readme.py` passes its CrossEncoder to `CrossEncoderRerankingRetriever` as a
  `CrossEncoderScorer` and decodes greedily.
- `demos/planner/demo_multi_tool_turn.py` runs qwen25-14b under greedy decoding, so the model batches its lookups, and
  contrasts `ToolExecutor(max_parallel_tools=)` with `parallel_read_only=False` through each `ScheduledGroup`;
  `demos/planner/demo_named_prompt_instructions.py` shows `remove_format_instruction`, one structured `Example` rendered
  in the JSON and key-value reply formats, a stale example refused at `render_system_prompt()`,
  `PromptCapture` and `PromptsReloadedEvent` with its `PromptContent`; `demos/planner/demo_constrained_tool_input.py`
  provokes `ConstrainedDecodingDeclinedEvent` with a tool schema keyword the grammar dialect cannot express.
- `demos/multi_agent/demo_worker_fanout.py` gives each worker a role through `SimpleAgent(role_description=)` and its
  setter, uses that role as the description the manager sees, and builds the manager with
  `build_worker_manager(max_actions_per_turn=2)`. `demos/multi_agent/demo_multi_agent_isolation.py` addresses
  worker summaries to `parent_agent_id="lead"`, prints the worker's own session log before and after a delegation in place of
  pass/fail checks, and decodes greedily. `demos/events/demo_streaming_agent.py` keeps a stream's final-answer text
  only when its `StreamFinishReason` is `COMPLETED`.
- `demos/security/demo_bounded_tool_evaluation.py` runs a tool of the adopter's own, `PrecisionCalculatorTool` in
  `demos/security/precision_calculator.py`, in an isolated child beside `AdvancedCalculusTool`, with per-tool bounds
  from `bounded_tools=` and `limits.compute.tools`, and shows `ResourceExhaustedError` with its `Bound` and a
  `SandboxWorkerError` reply refusal; `demos/security/demo_secure_configuration.py` shows a `security.grants.hosts`
  refusal before dispatch and `SandboxUnavailableError` for a confined tool on an executor with no security manager,
  and prints each part's posts and answer in place of pass/fail checks. Both run on qwen25-7b with greedy decoding.
- The memory demos read history through the agent's transcript. `demos/memory/demo_smarter_compaction.py` sets `SummarizingCompactor(max_summary_chars=,
  generation_options=)`; `demos/custom_tools/demo_response_pool_template_cycling.py` saves and
  restores a `ResponsePoolState`.
- `demos/persistence/demo_save_load_single_agent.py` saves an agent with a tool of its own, shows `load_agent`
  refusing the unknown tool, loads it through `AgentFactory(llm, tool_classes=)` and reads the loaded agent back as an
  `AgentConfigDocument`; `demos/persistence/demo_save_load_multi_agent.py` reads the team file as a
  `MultiAgentConfigDocument` with `AgentFactory.read_document`. Both decode greedily.
- `demos/reliability/demo_loop_guard.py` teaches SimpleAgent's repeated-call loop guard on a small model that
  re-checks an order status that has not changed: `repeated_call_threshold`, `LoopGuardTrippedEvent`, the note committed
  after a repeated call, and `agent.loop_guard.stop_on_trip` set through `settings_overlay` around the agent's
  construction, which ends the run in `LoopGuardStoppedError`.
- `demos/events/demo_event_bus.py` shows `EventBusError` refusing a subscription to an event name given as text, and
  runs on qwen25-7b with greedy decoding; `demos/events/demo_structured_trace_export.py` reads a run that raised
  `MaxStepsExceeded` from `recorder.trace`, whose steps are `TraceStepRecord`s of `TraceEventRecord`s.
- `demos/usage_telemetry/demo_agent_usage_telemetry.py` shows `TruncatedFinalAnswerEvent` on a whole answer whose
  call stopped on LENGTH, and the `limits.agent.length_retry_max_tokens_step` / `length_retry_max_tokens_ceiling`
  policy asking a cut turn again; the run that ended in `PlannerParseError` is gone (that is
  `demo_parse_error_recovery`'s lesson). `demos/usage_telemetry/demo_token_cost_budgeting.py` shows `BudgetScope`,
  `CostBudget(day_usd_ceiling=, ledger=FileCostLedger(path))`, `CostBudget.from_settings` reading the same ledger, `cost_usd` and
  `estimate_call_usd`, with its taught `arun` calls in `main()`.
- `demos/custom_tools/demo_response_pool_template_cycling.py` teaches the pool without a loop guard: its tool returns a
  different redirect on every call, so the repeated-call guard never trips there. `demos/events/demo_event_bus.py`,
  `demos/security/demo_bounded_tool_evaluation.py` and `demos/autograders/autograder_common.py` print a trip's step,
  count and threshold.
- `demos/rag/demo_two_sided_grounding.py` passes `RAGQueryTool` the agent's bus, prints
  `GroundingAppliedEvent` and `CitationVerificationEvent` from it, reads `GroundedContext` and
  `GroundedSource` by type, extracts each answer's citations with `extract_citations`, verifies them with a
  `SourceLookup` of its own (a link catalog answering with `SourceLookupResult`), and shows
  `CitationVerificationError` when the catalog file is missing.
- `demos/reliability/demo_arun_validator.py` passes `arun(similarity_threshold=)` and shows stalled rewrites tripping
  it, and a validator that raises ending the run with `ValidatorError`. `demos/reliability/demo_action_verifier.py`
  passes a verifier to `arun(action_verifier=)` for one run, and one that raises ends the run with
  `ActionVerificationError`; it decodes greedily. `demos/reliability/demo_lifecycle_hooks.py` passes
  `LifecycleHooks(pre_model=, post_tool=)`, a pre-model `HookVeto` answering a password request and a post-tool
  `ObservationRewrite` labelling observations, while an `Authorizer` caps a ticket read and denies a forbidden tool.
- `demos/custom_tools/demo_typed_tool_registry.py` catches `ToolLookupError`, `ToolNotFoundError`,
  `AmbiguousToolError` and `ToolGroupNotFoundError` from the registry's lookups, and reads `CalculatorResult` from
  `ToolCallPostEvent.output`; the agent's group holds the calculator, so its question asks for a computed total.
  `demos/custom_tools/demo_tool_catalog_and_validation.py` declares a `ToolOutput` subclass whose `render()` writes the
  observation, shown next to the typed value on `ToolCallPostEvent.output`, and reads the transcript through
  `agent.transcript.messages`.
- `demos/mcp/demo_mcp_server.py` teaches serving fairlib tools over MCP: `demos/mcp/notebook_mcp_server.py`, spawned
  by path over a stdio `MCPServerConfig`, serves `save_note` with `MCPServer(ToolExecutor(registry,
  SecurityManager(LocalWorkspace())))`; an agent calls it through `MCPToolSource`, and a note holding a prompt-injection pattern
  is refused by the server's security manager and reaches the client as a failed tool call.
  `demos/models/demo_custom_chat_model.py` teaches implementing `AbstractModelAdapter` over Ollama's `/api/chat` with
  httpx: `control_token_texts` read from `/api/show`, Ollama's terminal frame mapped to `Usage` and `DoneReason`, a
  `ModelAdapterCase` whose `make` wires a fresh adapter for each `ModelScenario`, and the `check_conformance` report;
  then a `SimpleAgent` runs on the model.
- `demos/getting_started/demo_settings.py` teaches where settings come from (the packaged `settings.yml`,
  `FAIR_LLM_SETTINGS`, `configure_settings` loading a file into the singleton in place), how far a `settings_overlay`
  reaches and its refusal of a misspelled key, and `limits.observation.max_result_chars` truncating a tool result in a
  real agent run, where the capped run's model answers from the head of the text.
- `demos/planner/demo_reply_formats.py` teaches the two `ReActPlanner` reply formats under `constrained_decoding=False`:
  one agent's planner is swapped through the `SimpleAgent.planner` setter from `ReplyFormat.KEY_VALUE` to
  `ReplyFormat.JSON_ACTION`, and for each the demo prints the prompt the model read (`capture_rendered_prompt=True`,
  `ModelRequestEvent.rendered`), the model's reply and the `ToolCallBatch` it parsed into, then the agent's final
  answer. `demos/planner/demo_custom_planner.py` teaches implementing `AbstractPlanner`: a one-line CALL / ANSWER
  planner that overrides `llm` and `tool_registry`, builds its catalog with `PromptBuilder.add_tool_registry` and
  `render_tool_catalog`, joins user turns with `coalesce_user_turns`, forwards aplan's `generation_options` to the
  model, carries the reply's usage on each step, and answers a real model's run under `SimpleAgent`.
- `demos/reliability/demo_parse_error_recovery.py` teaches parse-error recovery on a small model's mis-formatted
  key-value reply: the correction carrying the parse error's wording, the retry, `PlannerParseErrorEvent`'s `attempt`
  and `will_retry`, and `PlannerParseError` once `max_parse_attempts` runs out.
- `demos/conformance/demo_vector_store_conformance.py` teaches implementing
  `AbstractVectorStore`: a cosine-similarity store that reads filters through `checked_metadata_filter`, passes all
  `check_conformance(VectorStoreCase(...))` checks, and backs an agent's `RAGQueryTool` over a `SimpleRetriever`.
- `demos/reliability/demo_circuit_breaker.py` teaches the MAL circuit breaker: `breaker.*` set through
  `settings_overlay` around an `OllamaAdapter`'s construction, a local proxy in front of Ollama answering HTTP 503,
  five `SERVER_ERROR` failures opening the breaker with a `BreakerStateChangeEvent`, later calls refused in
  milliseconds as `CIRCUIT_OPEN`, and after the cooldown a half-open probe the real server answers, closing the
  breaker before the model's answer.
- `demos/security/demo_network_egress.py` teaches a tool's `network_egress` and `reaches_network` declarations under
  `SecurityManager(LocalWorkspace(), allowed_egress=)`: an allowlisted target dispatches, while an off-list target and an undeclared
  network tool are refused before the tool runs, with `NetworkEgressDeniedEvent`.
  `demos/security/demo_input_validation.py` teaches the executor's pre-dispatch input screen: a tool input matching a
  security-manager pattern is refused and the tool never runs.
- `demos/reliability/demo_tool_retry.py` teaches tool retry: a READ_ONLY tool raises a retryable `ToolInvocationError`
  of kind `TIMEOUT` twice, and `SimpleAgent(max_tool_retries=2)` re-dispatches it after the tool's `retry_after`, with a
  `ToolCallRetryEvent` before each retry. `demos/reliability/demo_error_routing.py` teaches that every failure out of
  `arun` is a `FairlibError` routed on its type and kind (`CONNECTION` from a host with nothing listening, `TIMEOUT`
  from a local server that never answers, `InvalidAgentInputError` for an assistant `Message`), then a real model's
  answer, every failure built through public constructors; it replaces `demos/reliability/demo_hard_timeout.py`.
- Every demo passes a HuggingFace model's output budget and greedy decoding as
  `HuggingFaceAdapter(model, options={"max_tokens": N, "do_sample": False})`, the form `routes.yml` uses, in place of
  `max_new_tokens=N`.
- `demos/models/demo_vision_message.py` teaches a vision message to a real model and the typed refusal of an image
  sent to a model without vision; `demos/conformance/demo_chat_model_conformance.py` names its tokenizer and pipeline
  hooks as the case-owned recording the suite asks for.
- `demos/memory/demo_pinned_messages.py` teaches that a pinned message survives a `SummarizingCompactor`'s compaction
  verbatim and that each compaction is a `MemorySummarizedEvent` naming the compactor and its cause.
  `demos/reliability/demo_arun_validator.py` holds every final answer to a Pydantic JSON schema through
  `arun(validator=)`. `demos/models/demo_request_shape_across_routes.py` prints each route's answer and run time, a
  failed route's typed error in its place, and runs the Gemini route only when `GEMINI_API_KEY` (or `GOOGLE_API_KEY`)
  is set. `demos/events/demo_structured_trace_export.py` records a session of several runs with `TraceRecorder`.
  `demo_immutable_history.py`, `demo_memory_pinning_events.py`, `demo_structured_output.py` and
  `demo_model_comparison.py` are removed.
- **Breaking:** `MCPServer` takes the `ToolExecutor` that dispatches its tool calls as its required first
  argument, `tool_executor`, in place of `tool_registry`: it serves the tools in `tool_executor.tool_registry`, and
  every call a client makes goes through that executor, so its security manager's input scan, egress check and
  capability bag apply. A value that is not a `ToolExecutor` is refused with `ConfigurationError` (its message names
  the migration), and so is an
  executor whose `security_manager` is None, since an MCP server faces external clients. A call the executor fails
  with an untyped exception, or answers with a value that is not a str, reaches the client as a tool error bounded to
  4000 characters (the untyped raise is logged once with its traceback); a call refused by the server's security
  configuration reads "refused by the server's security configuration", with the detail logged on the server.
  `prompts=` and `resources=` must be a list or tuple of `MCPPromptSpec` / `MCPResourceSpec`. `MCPServer(version=...)`
  reaches the client as the initialization's `server_version`, a resource is read with its `mime_type`, and a
  prompts/get or resources/read for a name or URI the server does not serve fails with `ConfigurationError` naming it
  (bounded to 80 characters). `MCPServer` has no `name`, `version`, `tool_count`, `prompt_count` or `resource_count`
  properties. Migration: `MCPServer(registry)` becomes `MCPServer(ToolExecutor(registry, SecurityManager(LocalWorkspace())))`.
- **Breaking:** `MCPPromptSpec`, `MCPPromptArgument` and `MCPResourceSpec` refuse a bad field with
  `ConfigurationError` when built: a role other than "user" or "assistant", a text, name or URI that is not a string,
  an empty prompt name, argument name or resource URI, a `required` that is not a bool, an argument name used twice,
  and messages or arguments that are not tuples of the declared shape (a message is a (role, text) pair). `render`
  leaves a placeholder that does not render (a missing attribute or index) as written. Migration: pass messages and
  arguments as tuples, roles "user" or "assistant", and str fields.
- **Breaking:** an adopter evaluates their own agent on their own tasks. An `AgentBuilder`
  (`fairlib.core.interfaces.evaluation`) builds a new agent for every
  run of a task, its file tools rooted at the run's fresh workspace, its run publishing on `agent.events`.
  `fairlib.evaluation.arun_cell(builder, tasks, *, out_dir, label, condition=None, repetition=1,
  task_delay_seconds=0.0, task_timeout_seconds=0.0)` replaces `run_cell`: it takes no `llm`, `route` or `planner_name`,
  records `condition` as a name and never applies an overlay (so a `settings_overlay` around it is live for the cell),
  and counts the typed events on each agent's own bus. Before any evidence is touched it refuses, with
  `ConfigurationError`, a builder that is not callable, a task list that is not a
  sequence or is empty, an entry that is not a `TaskSpec`, a repeated `task_id`, a `task_id`, label or condition that
  is not a plain name, a label or condition named like a report file (in any case), a repetition that is not an int
  of at least 1, a delay or timeout that is not a non-negative number, an output directory that is not a path or does
  not resolve, and a cell directory reached through a link or holding an evidence file that is not a regular file;
  during the cell it refuses a builder's result that is not an `AbstractAgent`, an agent returned before in the cell
  (the gap re-run included), and an agent with no event bus; a `FairlibError` or `ImportError` from the builder
  propagates unchanged and any other exception is wrapped in `ConfigurationError`. The delay and the timeout are
  finite numbers of at least 0 (a bool, NaN or infinity is refused). The overlay an adopter enters is
  process-global, so variants run one after another.
  Evidence is written under `out/[condition/]label/rep<k>`
  (`cell_directory(out_dir, label, *, condition=None, repetition=1)`); rows, calls and `cell.json` carry `label`,
  `condition` and `repetition` in place of `route` and `planner`; `CellResult` holds `directory` and `tasks`. The
  report keys cells by `(label, condition)`, reads evidence only from regular files under its root (a link, a pipe or
  a directory in an evidence file's place is refused), writes `SUMMARY.md` and `DIFF.md` atomically without following
  a link, refuses a row whose identity disagrees with its directory, whose names are not plain, or whose `task_id`
  repeats, and a directory not named `rep<k>` or named like a report file, and shows a `label | condition` column
  pair; the DIFF matches by label. `GridRoutes(routes)` holds the
  routes, `grid_builder(llm, planner_name)` gives the grid's `AgentBuilder`, and `python -m fairlib.evaluation run` writes
  `out/<condition>/<route>.<planner>/rep<k>`, checks every `<route>.<planner>` label (also under `--dry-run`) before
  writing the plan file or building a route, and enters each condition's overlay around its cell. The report's titles
  are "# Evaluation summary" and "# Evaluation diff", and an empty root is refused as holding no evaluation evidence.
  Migration:
  `run_cell(c, llm, route="r", planner_name="p", condition=condition_by_name("C0"), tasks=t, out_dir=o)` becomes
  `with applied(condition_by_name("C0")): await arun_cell(grid_builder(llm, "p"), t, out_dir=o, label="r.p",
  condition="C0")`; report older evidence with the tree that wrote it.
- **Breaking:** `TaskSpec` lives in `fairlib.core.types` and `Checker` in `fairlib.core.interfaces.evaluation`. `TaskSpec` is frozen and
  keyword-only, `TaskSpec(task_id=, prompt=, check=, tools=(), fixtures=None)`: `task_id` is a plain name (1 to 128
  letters, digits, `.`, `-` and `_`, starting with a letter or digit and not ending with `.`), `tools` is any sequence
  of names held as a tuple (a bare string is refused), `fixtures` is a `Path` or None, and a field of the wrong type
  raises `ConfigurationError`. `TaskCategory`,
  `TOOL_NAMES`, `copy_fixtures`, `TaskSpec.category`, `reference_answer` and `reference_change` are removed, and
  `Checker`, `TaskSpec` and `numbers_in` are not in `fairlib.evaluation.tasks.__all__`. Migration:
  `TaskSpec("T01", TaskCategory.X, prompt, tools, check, ref)` becomes
  `TaskSpec(task_id="T01", prompt=prompt, tools=tools, check=check, fixtures=FIXTURES_DIR)`.
- **Breaking:** the evaluation grid's composition refuses a task whose tool list is empty, names a tool the grid does
  not build, or repeats one, and its message lists the grid's tools. The runner copies `task.fixtures` into each run's
  fresh workspace, or starts the workspace empty when it is None; every task's fixture tree is checked before the
  cell's evidence is touched, and a tree holding a link, a pipe, a socket, a device or an unreadable file, a fixtures
  path that is not a directory, or an output directory inside a fixture tree raises `ConfigurationError` before any
  agent is built.
- **Breaking:** evaluation rows carry no `schema_declared`, and the constrained column is `schema_calls` of
  `model_calls` on every route; the `repaired` column and the dashes for older rows are gone. The report refuses a row
  without `schema_calls`, `declined_calls`, `truncated_final_answers` or `placeholder_inputs` (`placeholder_inputs`
  may be null, shown as "-", when the copies could not be judged: the agent has no tool executor, or a tool's input has
  no JSON Schema). `render_summary` and `render_diff` take no `title=`, `CellSummary` has no `repetition`,
  `prompt_tokens` or `completion_tokens`, and `Condition` has no `description` (`Condition(name, overlay={...})`).
  `python -m fairlib.evaluation run` logs once per route whether its model declares `response_schema`. Migration:
  report older evidence with the tree that wrote it.
- **Breaking:** `AbstractAgent.events` declares the bus a run publishes on, which a `TraceRecorder` records, and None
  declares no events. A `TraceRecorder` refuses an agent with no bus before the run starts. On `SimpleAgent`, setting
  `events` to anything but an `AgentEventBus` raises `ConfigurationError`; it is set once, so a different bus when one
  is set raises `ConfigurationError` and the same bus again changes nothing, and `SimpleAgent(events=...)` refuses a
  non-bus before anything is bound. Migration: an `AbstractAgent` subclass that traces sets
  `self.events = AgentEventBus()` once; code that probed an agent with `hasattr(agent, "events")` or
  `getattr(agent, "events", None)` reads `agent.events`, which is None when the agent declares no bus.
- **Breaking:** `build_worker_manager` always stamps each `WorkerAgentTool`'s communicator and delegator id, and
  refuses, with `ConfigurationError` naming the tool, a tool an earlier build already wired to a different
  communicator ("give each team its own WorkerAgentTool instance"); a refused build stamps nothing. A rebuild with
  the same communicator re-stamps the delegator id, so a manager nested inside another keeps working with default
  arguments. Migration: build a separate `WorkerAgentTool` for each team that has its own communicator.
- The demos are grouped into folders by what they teach: `getting_started/`, `models/`, `custom_tools/`, `planner/`,
  `file_tools/`, `memory/`, `reliability/`, `events/`, `usage_telemetry/`, `security/`, `rag/`, `persistence/`,
  `multi_agent/`, `mcp/`, `conformance/` and `autograders/`, and a demo runs as `python demos/<folder>/<demo>.py`.
  The save-and-load demos are in `demos/persistence/` and keep the file they write in `demos/persistence/outputs/`.
  The README's "Learn with Demos" section lists every demo under its folder.
- **Breaking:** `HuggingFaceAdapter` streams on every instance: `stream()` and `astream()` always deliver the reply in
  chunks, and `get_model_capabilities().streaming` is `True`. The constructor has no `stream` keyword, and the
  adapter's command line has no `--stream` flag. A `stream=` argument, or a `stream` entry in `options`, is refused
  with `ConfigurationError` as an unsupported option. Migration: drop `stream=...` from the constructor call and from
  any settings row or saved adapter options that carry it.
- **Breaking:** `ReadFileTool` (`read_file`) takes `start_line`, numbered from 1 (default 1, at least 1), in place of
  the zero-based `offset`, so the line a read starts on is the number its header and every `edit_file` refusal print.
  `FileContent.start_line` is the number of the first line returned, counted from 1. A `start_line` past the last line
  is refused with `ToolInvocationError` stating the file's line count ("start_line 9 is past the end of 'g.py', which
  has 6 lines."); an empty file reads as no lines at `start_line` 1. An input that names `offset` is refused with
  `ToolInputValidationError`, as any undeclared field is. Migration: `{"offset": N}` becomes `{"start_line": N + 1}`.
- `EditFileTool` (`edit_file`) applies an `old_string` that does not occur as written but occurs at exactly one place
  once one indentation, a run of spaces or of tabs, is added to each of its non-blank lines. Its first line may start
  mid-line, and then the indentation is the one its other lines show. `new_string` takes the same indentation on its
  non-blank lines (its blank lines stay as they are), and the result says so: "old_string matched lines 6-8 with 4
  more spaces on each line; new_string was indented the same way." An exact match always wins, a block that fits
  zero or several places is refused, and the shift never mixes tabs and spaces. `EditResult.note` holds
  that sentence, and is empty for an exact match.
- `edit_file` refuses an `old_string` equal to its `new_string` with `ToolInvocationError` naming the lines that
  already read so, and leaves the file unchanged.
- `edit_file`'s refusal of an `old_string` the file lacks shows the file's text there whole, never cut: a block of
  more than 8000 characters is named by its lines with how to read them (`start_line` and `limit`) instead. Without a
  whitespace-ignored match it names the block of the file that lines up with the most of `old_string`'s lines, with
  whitespace ignored, so a wrong or extra first line does not hide the rest; with no line in common, the block
  around the line most like any of `old_string`'s lines. Both kinds say which of `old_string`'s lines differ.
- `edit_file`'s refusal of an `old_string` found several times names the lines where the first five start, each
  shown with the line before it, and how many more there are.
- **Breaking:** `edit_file`'s result names the edited lines and shows the file as it now reads, without line
  numbers, between marker lines that name the lines shown: the whole file when it has 100 lines or fewer
  ("The edit is at line 2. The whole file now reads:"), otherwise 100 lines holding the edit, centred on it where the
  file allows ("The file has 300 lines; lines 101-200 now read:"), followed by the lines not shown and how to read
  them ("The rest of the file is not shown: read lines 1-100 (start_line 1, limit 100) and lines 201-300 (start_line
  201, limit 100)."). Edited lines beyond the first 100 are named the same way. An edit that removes whole lines says
  where ("The edit removed whole lines between line 1 and line 2."), and an emptied file says so. When those lines
  hold more than 8000 characters, line ends included, the window shrinks around the edited lines until it fits, first
  to as many of the edited lines as fit, then with context taken a line before and a line after in turn, and the lines
  not shown are named the same way ("The file has 300 lines; lines 131-169 now read:"); only an edited first line too
  long to show alone is named with how to read it instead. A shift note comes first. `EditResult` carries
  `edited_first`, `edited_last`, `total_lines`, `shown_first` and `shown_last`, and `excerpt` holds the shown lines,
  None when the first edited line alone is too long to show. Migration: code that builds an `EditResult` passes those
  fields, and code that reads `excerpt` handles None.
- `write_file`'s description and its refusal of an existing file state the fact ("File 'solution.py' already
  exists.") without naming another tool, and `edit_file`'s `old_string` field says it is copied from the file with
  its indentation.
- `edit_file` refuses a one-line `old_string` (no line break but at most one at its end) that occurs once, after the
  whitespace that begins its line, when placed as written `new_string` would leave the line's indentation:
  `new_string`'s first line starts with other whitespace than `old_string` does, so it would begin deeper or shallower
  than the line, a `new_string` of one line included, or, when `new_string` holds a line break, a non-blank later line
  of it does not start with the whitespace that begins the line. The refusal names the indentation exactly ("4
  spaces", "2 tabs", "1 tab and 4 spaces"), the part of it before `old_string` when `old_string` holds the rest, and
  the lines, and shows the line last, or how to read it when it is longer than 8000 characters: "old_string starts
  after the indentation that begins line 7 of 'solution.py': 4 spaces. new_string's line 1 starts with 4 spaces where
  old_string starts with no indentation, so as written it would begin with 8 spaces where line 7 begins with 4 spaces.
  An old_string that starts at the beginning of line 7, with its indentation, places new_string's lines exactly as
  written. Line 7 reads:", then the line between marker lines. When `old_string` holds part of the indentation, the
  refusal starts "old_string starts after 8 spaces of the indentation that begins line 13 of 'solution.py', which is
  12 spaces." and names the later lines that do not start with all 12. The file is unchanged.
- `edit_file` refuses a shifted edit (an `old_string` matched with an indentation added) when `new_string` holds the
  place's enclosing line more times than `old_string` does, the lines compared without their leading whitespace. The
  enclosing line is the nearest non-blank line before the match's first line indented less than the shift; a match on
  the file's first line has none. Indented the same way, such an edit would nest a second copy of that line, such as a
  re-typed `def`, inside its own block. The refusal shows the line and states that "An old_string that starts at
  line 1 replaces that line too." An `old_string` that holds the line as often, such as a nested `if`/`else` whose
  `old_string` holds the enclosing `else:`, applies. Known limits: a comment line between the opening line and the
  match is the enclosing line; a nested block with the same opening line, a `try:` inside a `try:`, is refused too,
  and applies when sent with the file's own indentation; a `new_string` whose first line is relative and whose later
  lines are absolute, re-typing no enclosing line, is shifted as a whole.
- `edit_file`'s refusal of an `old_string` the file lacks names, before the rest of the hint, each line of
  `old_string` that is not in the file but reads as consecutive lines of the file, with whitespace ignored, once two
  backslashes are read as one and a backslash and an n as a line break: "old_string's line 2 holds two backslashes
  where the file's line 3 holds one." or "old_string's line 1 holds a backslash and an n where the file has a line
  break, 9 times; read with line breaks there, it is the file's lines 2-11.", and says when the indentation or spacing
  differs too. It names `new_string`'s same text for the kinds `old_string` holds ("new_string holds two backslashes
  at its lines 2 and 5."), a backslash and an n only when `new_string` has no line break. Nothing is applied, and a
  file that holds two backslashes matches them exactly. Only those two escapes are read: a quote written in place of
  the file's other quote gets no such sentence.
- `edit_file`'s refusal of an `old_string` the file lacks says when `old_string` is the end of the file but for a final
  line break the file does not end with, in place of the whitespace-ignored sentence, and shows the lines: "old_string
  ends with a line break, and line 18 is the file's last line, which has none." Nothing is applied.
- `ToolInvocationError.failure_text`, the text every tool's failure reaches the model as, adopters' tools
  included, starts its closing sentence ("The call did not work, and there is no result from it.") on a line of its
  own after a failure message of several lines whose last line does not end with '.', '!' or '?', such as one that
  ends with a shown line of a file, and adds no period to that line. A one-line message without one still gets a
  period and a space, and a message that ends with one is followed by a space. With `text_hygiene.collapse_untrusted`
  on, the message is collapsed to one line first, so it takes the one-line rule.
- **Breaking:** `write_file`'s result shows the file as created, as `replace_file`'s does: "Created new.py (12 bytes).
  The whole file now reads:" for a file of 100 lines or fewer, otherwise its first 100 lines, fewer when those exceed
  8000 characters, with the lines not shown named and how to read them. `WriteResult` carries `total_lines`,
  `shown_first`, `shown_last` and `excerpt` beside `path` and `bytes_written`, as `ReplaceResult` does; `excerpt` is
  None when the first line alone is too long to show. Migration: code that builds a `WriteResult` passes those fields,
  and code that reads its rendering reads "Created <path> (<n> bytes)." in place of "Wrote <n> bytes to <path>.".
- `SimpleAgent` has one loop guard, on by default, that changes what every agent's model reads. A dispatched call
  whose tool, input and result equal an earlier call of the same `arun` trips it once that call has been made
  `agent.loop_guard.repeated_call_threshold` times (default 2, the first repeat; 0 disables it), and every later repeat
  trips it again, interleaved calls included. The result is the tool's own observation text as `ToolCallPostEvent`
  carries it, before the post-tool hook and the action verifier; a refused call counts like any other. Each trip emits
  one `LoopGuardTrippedEvent` (`count`, `threshold`, `step`) whose `count` is the times that call has been made so far,
  so it can exceed `threshold`. While the run goes on, a turn with a trip ends with one user-role turn holding
  `Provenance.CORRECTION`, after its observations, holding one sentence per repeated call in call order: "Your call to
  <tool> with this same input was already made earlier in this task, and it gave this same result." The tool's
  observation is unchanged. `SimpleAgent` takes `repeated_call_threshold`, checked as `max_parse_attempts` is; None
  reads the setting. To turn the guard and its note off, set `agent.loop_guard.repeated_call_threshold: 0` or pass
  `repeated_call_threshold=0`.
- With `agent.loop_guard.stop_on_trip` on, a run stops at its first repeated identical call, after that call runs:
  `LoopGuardStoppedError` (`threshold`, `step`, `partial_history`) follows the trip's event, the turn that made the
  call is committed, and no note is.
- **Breaking:** `SimpleAgent`'s `tool_executor` is keyword-only and optional. None for `tool_executor` gives a `ToolExecutor` over
  `planner.tool_registry` (over a fresh empty `ToolRegistry` when the planner's registry is None), with no security
  manager, under the same registry and event-bus checks and binding as a given executor, and assigning
  `agent.tool_executor = None` follows the same rule. A given executor is used as given, and an executor over a
  registry other than the planner's is refused with `ConfigurationError`. A tool that needs a security manager, such as
  one that runs in a child, is refused under the default executor, so an agent with such a tool passes its own
  executor. Migration: `SimpleAgent(llm, planner, executor)` becomes
  `SimpleAgent(llm, planner, tool_executor=executor)`; a toolless agent is `SimpleAgent(llm, planner)`.
  Calls that pass every collaborator by keyword are unchanged.
- An agent with no tools needs no registry. `ReActPlanner(llm)` takes `tool_registry=None`, which gives the planner a
  fresh empty `ToolRegistry`: its catalog lists only `final_answer`, and a tool registered later on
  `planner.tool_registry` joins it; assigning `planner.tool_registry = None` follows the same rule.
- The default `tool_classes` of `AgentFactory`, which `load_agent` and `load_multi_agent` use, holds every shipped
  tool that builds with no arguments: `SimpleCalculatorTool` and `AdvancedCalculusTool`. A saved file records each tool
  by its class name and load builds it with no arguments, so a file naming either tool loads without a `tool_classes`
  map: a team of a calculator worker and a calculus worker saved with `save_multi_agent_config(manager, path)` loads
  back with `load_multi_agent(path, llm)`. `AdvancedCalculusTool` is imported only when a file names it, so the
  factory imports without sympy, and loading such a file without sympy raises `MissingExtraError` naming the `math`
  extra. A `tool_classes` map passed to `AgentFactory(llm, tool_classes=...)` replaces the default and lists every
  class a file may build; with none passed, `AgentFactory.tool_classes` is a read-only mapping.
- `demos/persistence/` holds the save-and-load demos, and each keeps the file it writes in `demos/persistence/outputs/`
  after the run. `demo_save_load_single_agent.py` saves a calculator agent with `save_agent_config`, prints the
  `agent` and `prompts.content` sections of the YAML file, edits the role in the file, and loads it with `load_agent`
  to answer the same question in words. `demo_save_load_multi_agent.py` saves a manager with a calculator worker and
  a calculus worker with `save_multi_agent_config`, prints each worker's name, description, tools and role from the
  file, loads the team with `load_multi_agent`, and prints each delegation the loaded manager makes.
  `demos/demo_agent_config_export_load.py` is removed.

- `CodeExecutionTool` and `RunPythonTool` each run a driver of fairlib's own, a function in
  `fairlib.modules.security.code_drivers` registered with `bounded_entry_point` (`run_tests` and `run_script`), through
  the bound manager's `arun_bounded` at `IsolationLevel.ISOLATED`, named for the tool (`run_code_with_tests`,
  `run_python`) on its `BoundedRunEvent`. Each driver reads its level before it writes or runs anything, and refuses with `SandboxUnavailableError` below `ISOLATED`. A run keeps its steps: copies of the root's files in the child's own run directory, a traceback or a
  pytest report that names files by their paths in the root, and a `MemoryError` that is the run's memory bound or its
  raise. `CodeExecutionTool` keeps its pinned pytest run, its test counts (`OutcomeCounter`, the counting plugin, is a
  class of that module) and its set-up-failure report; `RunPythonTool` keeps an empty standard input and the exit code
  of a `SystemExit`. Both tools need fairlib's isolated worker, since it alone binds the level they
  read. The adopter's path is unchanged.
- `require_reached_level(manager, result, required)` is exported from `fairlib`. It returns the `BoundedResult` of a
  run of `arun_bounded` when the level the result reports satisfies `required`, and raises
  `SandboxUnavailableError` for a weaker level or for a result that is not a `BoundedResult` or reports no
  `IsolationLevel`; a `required` that is not an `IsolationLevel` is a `ConfigurationError`. A manager's override can
  answer at a weaker level than it was asked for, so a caller that runs compute of its own through it
  checks the result with it, as `arun_tool_bounded` and the code tools do.

- **Breaking:** `AdvancedCalculusTool` takes typed fields, not a command string. Its input, `CalculusInput`, is
  `operation` (`"derivative"` or `"integral"`), `expression` (the function, in Python math syntax), `variable`
  (required), and `lower` and `upper`, the optional bounds of a definite integral. A bound is read with the expression
  grammar (`pi`, `oo` and `1/2` are bounds), and a JSON number in a field is read as its text (`"lower": 0`). The
  schema refuses one bound without the other and bounds on a derivative, so the executor answers such a call with
  `ToolInputValidationError` and the field hint before the tool runs. Its output is `CalculusResult`, exported from
  `fairlib` (it needs the `math` extra): `operation`, `expression`, `variable`, `lower` and `upper` (SymPy's text for
  the bounds, None without them) and `value` (SymPy's text for the result). It renders as the sentence the model reads,
  such as "The derivative of x**2 with respect to x is: 2*x" or "The definite integral of x**2 from 0 to 2 with respect
  to x is: 8/3". The tool description says what the tool computes and shows no command syntax. An expression names a
  function or a constant by its bare name: a dotted name such as `math.exp(x)` or `math.pi` is refused with a message
  that quotes it and names the bare form to write (`exp(...)`, `pi`), and any other call target is refused with the
  list of supported functions.
  Migration: the call `{"expression": "integral(x**2, x, 0, 2)"}` is `{"operation": "integral", "expression": "x**2",
  "variable": "x", "lower": "0", "upper": "2"}`; a verifier or hook that read the result from the observation text
  reads `CalculusResult.value`.

- **Breaking:** `AdvancedCalculusTool` sets no size limit of its own on the numbers it computes with, and each call
  evaluates on its own worker thread, so one long computation does not hold back another; the derivative of
  `x**5000` computes. Runaway work is bounded by configuration: the tool declares `IsolationLevel.BOUNDED`, so with
  `limits.compute` set (or the tool's entry under `limits.compute.tools`, or a security manager's `compute_bounds`)
  every call runs in a bounded child, stopped at its CPU, wall-clock or memory bound and reported as
  `ResourceExhaustedError`. With no bounds configured, a runaway expression such as `9**9**9` runs in-process until it
  finishes. A result whose text exceeds the interpreter's integer digit limit is a `ToolInvocationError` of kind
  `UNKNOWN`.
  Migration: an application that relied on the tool refusing huge numbers sets `limits.compute`;
  `demos/security/demo_bounded_tool_evaluation.py` shows the bounded child.

- **Breaking:** a tool result reaches the model as an observation block that names its tool and closes:
  `<observation tool="NAME">`, a newline, the result text, a newline, `</observation>`. Single-call and batch turns
  use the one shape, and in a batch the `tool` attribute pairs each result to its call. An `</observation` inside the result is written `<\/observation`, so tool output cannot close
  its block, and the tool name is bounded to 80 characters with `"`, `<` and `>` replaced by `_`. `ReActPlanner.render_observation`
  builds it. A text planner's
  call stops at `"\n<observation"`, so a reply ends before the model writes an observation of its own, and the
  key-value reader (`kv_scaffolding_label`) treats a line that starts with `<observation` as a
  model-written observation. The rejection and error texts sit inside the block.
  Migration: `OBSERVATION_PREFIX` is removed; a custom planner's
  `render_observation` builds its content with `observation_text(tool_name, text)`, exported from
  `fairlib`.

- **Breaking:** `ReActPlanner` is the one text planner. Its reply format and its per-turn action count are keyword-only
  settings: `ReActPlanner(llm, tool_registry, prompt_builder=None, *, reply_format=ReplyFormat.JSON_ACTION,
  max_actions_per_turn=1, stream=None, constrained_decoding=None)`, read back through the read-only `reply_format` and
  `max_actions_per_turn` properties. `reply_format` is the format of a text-path reply: `ReplyFormat.KEY_VALUE` (the
  `Thought:` / `Action:` / `tool_name:` / `tool_input:` lines; a reply that is one JSON action object is read too) or
  `ReplyFormat.JSON_ACTION` (one JSON object); a constrained call is JSON whatever the setting. With one action per turn
  the JSON reply holds an `"action"` object; with more it holds an `"actions"` array of at most that many calls, the
  catalog states the scheduling rule and each tool's effect, the `final_answer` entry says to use it as the only action,
  and each observation names its tool. The JSON format rules are one text for every count: the reply is exactly one
  JSON object, and `tool_name` names the tool exactly as the tool list does. A `reply_format` that is neither a
  `ReplyFormat` member nor its value, a `max_actions_per_turn`
  that is not an int of at least 1 (a bool, a float or a str is refused, not converted), and `KEY_VALUE` with more than
  one action are refused with `ConfigurationError` at construction. A parse error's message starts with `ReActPlanner:`.
  A reply whose `tool_input` holds a lone surrogate escape (a `\u` escape in the range D800 to DFFF with no partner) in
  a key or a string is refused with `PlannerParseError` naming the tool and the key path, as the thought, the tool name
  and the final answer's text are, so every step `aplan` returns is JSON data. A refusal quotes a tool name the reply
  wrote bounded, the key-value reader's `tool_input` refusal included. `render_step` refuses a tool batch
  that holds more actions than the planner's `max_actions_per_turn` (naming both numbers), whose thought text is not a
  str or whose `tool_input` is not JSON data (a value JSON cannot write, a non-finite float, a key that is not a str, a
  lone surrogate), and a `FinalAnswer` whose text is not a str, with `ConfigurationError` naming the tool, in every
  configuration; no action is dropped and no value is converted to text. A key-value planner on the text path renders
  a turn as the key-value block only when the block reads every part of it back: a turn whose tool name the key-value
  block cannot write (a line break, surrounding whitespace, a key-value label) or whose thought or tool name holds a lone
  surrogate renders as the JSON action object, which the planner reads back. A `FinalAnswer`'s text renders as
  `json.dumps` writes it, so a validator-approved rewrite or a lifecycle hook's block reason that holds a lone
  surrogate renders as its escape and the run returns it. Migration: `SimpleReActPlanner(llm, registry, ...)` is
  `ReActPlanner(llm, registry, ..., reply_format=ReplyFormat.KEY_VALUE)`; `MultiActionReActPlanner(llm, registry,
  builder, n)` is `ReActPlanner(llm, registry, builder, max_actions_per_turn=n)`; an omitted count is 1; `provider=` is
  not a parameter: a call that passes it raises TypeError, so drop the keyword.
- **Breaking:** `AbstractPlanner.max_actions_per_turn` is a read-only property, None by default: the most tool calls one
  reply of the planner holds, or None when the planner states no bound. `SimpleAgent` takes no `max_actions_per_turn`
  argument. Its per-turn ceiling, the `max_actions_per_turn` property, is its planner's count when the planner states
  one; for a planner that states None it is `limits.agent.max_actions_per_turn_ceiling` when that setting is above 0,
  and otherwise None, which bounds nothing. `limits.agent.max_actions_per_turn_ceiling` (default 0, unlimited) also
  refuses a planner whose stated count is above it. `SimpleAgent.planner` is a property: assigning a planner runs the
  checks construction runs (the shared model, the shared tool registry, a count that is None or an int of at least 1
  and not above the limit) and binds the agent's event bus into it; a refused planner raises `ConfigurationError` and
  the agent keeps its current planner. A planner property those checks read (`max_actions_per_turn`, `llm`,
  `tool_registry`) that raises an exception that is not a fairlib error is refused with `ConfigurationError` naming the
  planner class and the property, chained; a fairlib error passes through unchanged. A turn over the ceiling is refused
  with a `PlannerParseError` whose text tells the model how many calls a turn may hold and whose `raw_output` is the
  reply. `tool_dispatch.max_actions_per_turn` is the count a batch planner fairlib builds takes when none is passed
  (`build_worker_manager` and the evaluation grid's `json_action_batch` configuration); it bounds no agent, and it is
  an exact int (`True` and `"4"` are refused). Settings whose `tool_dispatch.max_actions_per_turn` is above a
  `limits.agent.max_actions_per_turn_ceiling` that is above 0 are refused when they load, with `ConfigurationError`
  naming both keys and values; nothing is clamped. An agent over a default or `KEY_VALUE` `ReActPlanner` has a
  per-turn ceiling of 1. Migration: drop `max_actions_per_turn=` from `SimpleAgent(...)` and set
  the count on the planner; a custom planner that reads several calls from one reply returns that count from
  `max_actions_per_turn`; an agent over a planner that states no count has no per-turn bound unless
  `limits.agent.max_actions_per_turn_ceiling` is set; code that reads `agent.max_actions_per_turn` reads the planner's
  count, the limit, or None.
- **Breaking:** A tool catalog entry's `Example call` is the whole call in the reply format of the planner's call path,
  naming the tool: `Example call: {"tool_name": "get_time", "tool_input": {}}` in JSON, and in key-value an `Example
  call:` line followed by indented `tool_name: get_time` and `tool_input: {}` lines. Its tool_input is
  `render_schema_example`'s text, the text the planner's refusals and the executor's refusal hint show.
  `render_schema_hint(schema, *, tool_name=None, example_call=None)`, `ToolCatalogEntry(..., example_call=None)` and
  `PromptBuilder.add_tool_registry(..., example_call=None)` take an example renderer: a callable from a tool's name and
  its tool_input text to the text of its example, indented under the entry; `ReActPlanner` passes the renderer of its
  call path's reply format. `render_schema_hint` given only one of `tool_name` and `example_call`, a renderer that is
  not callable, a renderer whose result is not an exact str that contains the tool_input text, or a renderer that raises
  an exception that is not a fairlib error, raises `ConfigurationError`. With no renderer (the executor's refusal hint,
  a planner that teaches no call syntax) the hint shows the fields and the tool_input object as `Example input: {...}`.
  A tool with no input fields reads `Input: none; send the empty object {} as its tool_input.` when its schema is
  closed, and, with no example, `Input: the tool did not define fields.` when its schema allows other keys, or `Input:
  the tool declared fields that are not listed here.` when its input model is an `UnlistedKeysInput`
  (`fairlib.core.tool_input_schema`); a subclass of `UnlistedKeysInput` that sets `extra` to anything but `"allow"` is
  refused with `ConfigurationError` when the class is defined. The format rules describe `tool_input` as the tool_input
  of the tool's Example call, and a tool listed with no Example call as taking one JSON object of the keys the model
  sends it; a refusal shows the whole call, or the whole reply, in the format of the reply it refused (on the key-value
  text path a reply that opens with `{` is read, and refused, as JSON). Migration: text that matched a `(no input)` line
  or an `Example call:` line holding only the input object matches the lines above; a planner other than `ReActPlanner`
  calls `add_tool_registry` with no renderer and shows the tool_input object alone, or passes its own `example_call` to
  show its own call syntax.
- **Breaking:** `fairlib.core.events` does not list `ReplyFormat`; `from fairlib import ReplyFormat` works as it is.
  Migration: import it from `fairlib`.
- **Breaking (config):** An agent config document records its planner as `agent.planner_type` (`ReActPlanner`, the
  default when absent), `agent.planner_keywords` (its constructor keywords, such as `reply_format: key_value`) and
  `agent.max_actions_per_turn` (an int of at least 1). An export writes `agent.planner_keywords` from the planner's
  `PromptCapture.planner_keywords` (a `ReActPlanner` reports its configured format whatever call path the export is
  taken on: a key-value planner on a constrained route records `reply_format: key_value`), and
  `agent.max_actions_per_turn` from the planner's `max_actions_per_turn` property when the planner states it. Load
  constructs the planner class as `cls(llm, tool_registry)` plus each keyword `agent.planner_keywords` records and
  `max_actions_per_turn=` when the document records it; that is the contract for a class passed through
  `AgentFactory(planner_classes=...)`, and a class that cannot take a recorded value is refused with
  `ConfigurationError` at load. A loaded agent's per-turn ceiling is its planner's count. A document naming
  `SimpleReActPlanner` or `MultiActionReActPlanner` is refused as an unknown planner type. A multi-agent manager is a
  `ReActPlanner` with JSON replies: a manager record whose `planner_keywords` is neither empty nor
  `reply_format: json_action`, or with another `planner_type`, is refused; an export records the manager's count as `manager.agent.max_actions_per_turn`, and load builds the manager
  with it (the setting's count when absent). Documents are version 1.4. Migration: `planner_type: SimpleReActPlanner`
  is `planner_type: ReActPlanner` with `planner_keywords: {reply_format: key_value}`; `planner_type: MultiActionReActPlanner` is
  `planner_type: ReActPlanner` with `max_actions_per_turn: <n>`; a document with no `planner_type` builds JSON replies
  on the text path; a custom planner class takes `(llm, tool_registry)`, plus a constructor keyword of the same name
  for a count it states through `max_actions_per_turn` and for each keyword its capture reports in
  `planner_keywords`.
- **Breaking:** A tool name is one line, has no surrounding whitespace and holds no lone surrogate:
  `register_tool` refuses a name that holds a line break, starts or ends with whitespace or holds a lone surrogate
  with `ConfigurationError`, and MCP discovery drops such a tool with a warning and keeps the server's other tools; the tool
  conformance suite's `name` check refuses the same names, and a name the registry accepts passes it, a space inside
  the name included (`echo tool`). Migration: rename the tool.
- **Breaking:** The evaluation grid's planner configurations are `key_value` (`ReActPlanner` with
  `reply_format=ReplyFormat.KEY_VALUE`), `json_action` (the default `ReActPlanner`) and `json_action_batch`
  (`ReActPlanner` with `max_actions_per_turn` read from `tool_dispatch.max_actions_per_turn` when the agent is built):
  the keys of `fairlib.evaluation.composition.PLANNERS`, the values `--planners` takes and the planner label of each
  evidence row. Migration: `--planners simple_react,react,multi_action` is `--planners
  key_value,json_action,json_action_batch`; an evidence directory whose rows carry the labels `simple_react`, `react`
  or `multi_action` pairs with these rows through a label map.
- An MCP tool whose server declares no input properties has a closed input model with no fields: its catalog entry
  reads `Input: none; send the empty object {} as its tool_input.` with an Example call holding `{}`, the executor
  refuses any key with `ToolInputValidationError` before the call reaches the server, and constructing its input model
  with a key raises pydantic's `ValidationError`. A schema with no top-level properties that carries a composition or
  reference keyword (`$ref`, `allOf`, `anyOf`, `oneOf`, `not`) or an `additionalProperties` that allows other keys
  gets the same closed model, and a warning names the tool and the keywords. An MCP tool whose schema is over
  `max_tool_schema_properties`, or cannot be turned into a model, has a permissive input model, an
  `UnlistedKeysInput`: its entry reads `Input: the tool declared fields that are not listed here.`, and a refusal lists
  the keys the server declares. A server tool name no input model can be named after (one holding a NUL) raises
  `MCPError`, so discovery drops that tool and keeps the server's others.
- **Breaking:** `ModelCapabilities` requires `guaranteed_concurrent_calls`, a floor: `ainvoke` serves at least that many
  calls in flight at once (the largest count so guaranteed) before any call can wait on a bound of the adapter's client
  side; more may run, and None declares no such bound. The shipped adapters declare `HuggingFaceAdapter` 1 (one
  generation at a time), `OpenAIAdapter` and `AnthropicAdapter` 1000 (their SDK connection pools), and `GeminiAdapter`,
  `OllamaAdapter` and `LoadBalancerAdapter` None. Migration: a third-party adapter adds `guaranteed_concurrent_calls=`
  to its record (None when nothing on its client side bounds concurrent calls).
- **Breaking:** `ChatModel` states how one instance serves concurrent calls: each call its own request and outcome, one
  `ModelInvocationEvent` per `ainvoke` and one stream start/end pair per consumed stream, nothing lost or duplicated, one
  budget step each; a call waiting on a client-side bound ends in a typed outcome within its timeout. The model adapter
  suite checks that each call holds its own outcome (`serves_concurrent_calls`) and that the declared floor is met by the
  adapter's own code (`concurrency_floor_honest`: locks, semaphores, executors). Migration: run `check_conformance`; an
  adapter that keeps per-call state on the instance moves it into the call.
- **Breaking:** `LoadBalancerAdapter` serves `ainvoke` and `astream` through one async path over
  httpx:
  - concurrent calls are not limited by a thread pool or a connection pool;
  - a cancelled `ainvoke` or `astream` closes its request, and is not charged when no chunk had reached a stream's caller;
  - Construction and `get_health_status` keep their 30 s per-request bound.
  - Every client it builds verifies with one TLS context, built once per process the way httpx builds its default
    (`SSL_CERT_FILE` / `SSL_CERT_DIR` are read when it is built).
  - `port` is an int from 1 to 65535; any other value (a str, a bool, 0) is refused with `ConfigurationError` at
    construction, before any request.
  - A client failure outside httpx's own errors (a URL httpx refuses, a client closed or bound to another event loop)
    ends the call with a typed `DegradedResponse`, as the construction and health reads do.
  Migration: pass `port` as an int. Tests that patched `fairlib.modules.mal.load_balancer_adapter.requests` run a loopback
  manager.
- `LoadBalancerAdapter` and `OllamaAdapter` raise `ConfigurationError`, before any request, wherever they cannot
  build an HTTP client (the shared TLS context failing to build from a bad `SSL_CERT_FILE`, an `ssl.SSLError` or
  `OSError`, say): at construction, on every call (`ainvoke`, `astream`),
  and on the `LoadBalancerAdapter` manager reads (`get_health_status`, `get_supported_models`, the model check at
  construction). The error names the cause's type and bounded text and chains it, and the client the adapter holds
  stays in service. A `FairlibError`, a cancellation or an interrupt from the client factory passes through
  unchanged.
- A 503 from the manager whose body cannot be parsed (a proxy's HTML, JSON nested deeper than the parser recurses) is
  `SERVER_ERROR` on `LoadBalancerAdapter`.
- **Breaking:** A stream that receives usage before its end yields it on a chunk with empty content and a cumulative
  `Usage` without `done_reason`, only when a token count changed; the last chunk carries the final `Usage` with its
  `done_reason`. `ChatModel.astream` charges the last usage seen when the stream ends in a `DegradedResponse` that
  carries none, and the call's `ModelInvocationEvent` records the charge; the stream's start event can
  precede its first content. The model adapter suite's row `partial_usage_cumulative` accepts such chunks and checks they are cumulative. Migration:
  code that reads `chunk.usage` from a stream takes the last one, as `consume_model_stream` does.
- **Breaking:** session ids and work-queue job ids are 1 to 128 characters of `A-Z a-z 0-9 _ . -` and do not start
  with a dot. Any other id is refused with `ConfigurationError` before a file is touched. A work-queue job file
  that is not valid UTF-8 or JSON, or not a record of the expected shape (a missing field, an unknown status, a
  wrong type in a field, an `attempt` that is not an int of at least 0, or a `restart_backoff_seconds` that is not
  a finite number) is quarantined with `JobQuarantinedEvent`; a job file whose move into `corrupt/` fails is
  left in place with one warning naming it per queue instance, and no event is emitted; a queue names at most 1024
  such files at a time and forgets one that a scan of its folder no longer lists, and a queue operation that meets
  more counts them in one warning, given when that count differs from the last one the queue reported. A pending job, or a claimed job
  whose lease has expired, whose id is outside the alphabet is quarantined with `JobQuarantinedEvent`, and
  `list_jobs` skips any job file whose id is outside it with a warning, finished jobs included, leaving it in
  place. Migration: rename stored jobs whose id falls outside the alphabet (the warning names each file); repair or
  delete a job file the load names as malformed.
- **Breaking:** session, trace, work-queue payload and FAISS mapping data are written as JSON data only:
  str keys, finite numbers, valid UTF-8 text, nesting within the reader's depth limit, and dict, list, str, int,
  float, bool or None (an enum member is written as its value). A tuple, set, datetime, dataclass, non-str key, NaN
  or infinity is refused with `ConfigurationError` naming the key path. A file holding NaN or an infinity loads, and
  its next save refuses that value. Migration: clean non-JSON metadata, NaN included.
- **Breaking:** a new session, trace or budget-ledger file is created with mode 0600 (readable by its
  owner only; the umask applies); a rewritten file keeps its mode. A new work-queue file is 0600 too; a new
  agent-config export takes the mode a plain write gives, and a new FAISS `mapping.json` takes that mode too, the
  mode of the `index.faiss` file beside it. Migration: chmod a new file that a group must read, and
  point a session, trace or ledger path at the real file rather than a symlink.
- **Breaking:** `SessionStatus` is defined in `fairlib.core.types`; import it from `fairlib` or there.
- A `FileCostLedger` is shared without losing a call or a charge. Each reserve, settle and release is one
  read-modify-write of the file (a model call writes it twice: reserve and settle). Ledgers on one path in one
  process run their writes in order on one thread per path (`fairlib-day-ledger`); the cross-process lock waits up to
  30 s for another process, so `DayLedgerBusyError` means a peer process held it that long. That wait is paid once per
  queue of calls waiting behind it: the calls queued on the path while a wait ran out, on every ledger of the path, try
  the lock once each, so a reserve among them is refused at once and an apply goes to a side file; a call that arrives
  after the wait ran out waits in full again, so a peer that stays stuck costs each later arrival a whole wait. Each
  write fsyncs the file under the lock and the directory after the lock is released. An apply that a busy lock or an
  `OSError` keeps from the file is logged, written to a durable side file and folded once by the next ledger write.
  Reading a day's total takes no lock. A budget's `session_spent_usd`, `reserved_usd` and `attach` never wait on a
  ledger write: they return the figures as of the last completed step, whose reserved and session spend change together
  once its write ends, and a reserve's hold counts from before its ledger call. One ledger is a serial resource of about one call per two durable writes (about 8 calls/s across
  processes measured on a local disk).
- A `FileCostLedger`'s work never blocks the event loop: its writes run on the path's thread. A reservation its
  caller's cancel keeps from it is handed back, on the ledger too, once the reserve has answered. `BudgetExceededEvent` is published where the budget's coroutine
  runs, before the `BudgetExceededError` it accompanies.
- A `FileCostLedger` is read as a strict JSON document: a ledger that is not valid UTF-8, repeats a day, holds a number
  too long to read or nests too deep is `ConfigurationError`, and the budget fails closed on it as on any corrupt
  ledger; a missing ledger is an empty day.
- A warning, a quarantine reason note or a `JobQuarantinedEvent.job_id` that names a stored file shows the name on
  one visible line, bounded to 255 characters, and a warning naming skipped files names the first 20 and counts the
  rest.
- **Breaking:** `CrossEncoderRerankingRetriever` takes a `rerank_k` that is an int above 0 and a cross-encoder with a
  callable `predict` returning one finite real number per pair: a Python or numpy int or float. A str, a bool, a
  numpy bool, an array, a torch tensor, or a score that cannot be read as a float is refused with
  `ConfigurationError` naming the index; a result with more scores than pairs, or one that never ends, is refused
  naming the expected count after at most one score past it is read. Migration: have a cross-encoder return Python
  or numpy numbers (`.tolist()` on a tensor).
- **Breaking:** `AppSettings` refuses a non-empty `default_model` that names no configured model when the settings
  load. Migration: fix a settings file whose `default_model` names no model.
- **Breaking:** `exception_text` returns at most 16 KiB (16384 characters); a longer message is cut and ends with
  `...`.
- **Breaking:** `MemorySummarizedEvent.dropped` carries the original messages on every path.
- **Breaking:** `SimpleAgent`'s `max_parse_attempts` and `repeated_call_threshold` are exact ints in range
  (`max_parse_attempts` at least 1), else `ConfigurationError`; left as None they read the `agent` settings section.
  Migration: pass an int, or set the `agent` section.
- **Breaking:** `SimpleAgent` refuses a `budget` that is not a `CostBudget` with `ConfigurationError`, before
  attaching it.
  Migration: pass a `CostBudget` as an agent's `budget`.
- **Breaking:** `RAGQueryTool.reset_grounding` is removed: every new run starts at `[S1]` through
  `AbstractTool.on_run_start`, which the executor awaits for every registered tool under each new run id (an agent
  loop of your own opens `tool_executor.run()`), and a resumed run continues the markers it saved, given back through
  `AbstractTool.restore_run_state`; `grounded_context` stays readable after
  the run. Migration: delete calls to `reset_grounding` (an agent loop of your own opens `tool_executor.run()`
  per run).
- **Breaking:** `FaissVectorStore` reads and writes `mapping.json` only. A store persisted by fair-llm 0.5.0 or later
  loads unchanged; a directory holding only `mapping.pkl`, or a `mapping.json` that is not the shape fairlib writes,
  is refused with `ConfigurationError` naming the file. Migration: re-ingest a pickle-only FAISS index.
- **Breaking:** `metadata_filter` means the same on every vector store, and `metadata_matches` applies the same
  rules. A filter key is a str. A filter value is a str, a bool, an enum member (compared as its value), or an int
  or finite float from -2**63 up to, but not reaching, 2**63 as a float (so 1e19 and `float(2**63)` are refused,
  and so are the 512 largest ints below 2**63, `sys.maxsize` among them, whose nearest float is 2**63); a list,
  tuple, set or frozenset of them is membership, and one membership may mix value types; several keys must all
  match; an empty membership matches nothing. A bool matches only a bool, and an int and a float compare by value
  (`1` matches `1.0`, `1.5` matches neither, `2**53 + 1` does not match `2.0**53`). A set or frozenset holding a
  bool beside an int or a float is refused, because Python merges `1` and `True` in a set; write that filter as a
  list. A callable, None, a mapping, NaN, a number outside that range, any other type, a key that is not a str or
  starts with `$`, or a key or str value holding a lone surrogate is refused with `ConfigurationError` (filter the
  returned documents instead). Chroma answers two-key, membership and mixed-type membership filters. Migration:
  replace callable or None metadata filters with post-filtering, write a bool filter as a bool, write a set that
  mixes bools and numbers as a list, and keep filter keys str and filter numbers below 2**63.
- **Breaking:** `DocumentProcessor` sets metadata `source` to the path relative to the loaded folder with forward
  slashes (`sub/beta.txt`) in both loaders, so same-named files in different folders stay distinct; a chunk's label
  keeps its page, segment and chunk suffix (`sub/notes.pdf - Page 3 (Chunk 2)`), and `filename` stays the file name.
  Migration: read the file name with `Path(source).name`.
- **Breaking:** constructing a `DocumentProcessor` touches no files: `files_directory` is created by
  `save_uploaded_file` on its first write, and `ensure_files_directory` is removed. `load_documents_from_folder` and
  `load_whole_documents` raise `FileNotFoundError` for a folder that does not exist, the default `files_directory`
  included. Migration: call `os.makedirs(processor.files_directory,
  exist_ok=True)` where `ensure_files_directory()` was called.
- **Breaking:** `DocumentProcessor` raises for a file it cannot read. `extract_segments`,
  `process_file` and `read_file_text` raise `FileNotFoundError`, `PermissionError` or `IsADirectoryError` for a path
  that is missing, unreadable or a folder, whatever its extension, and `DocumentProcessingError` naming the file, with
  the extractor's exception as its cause, for a file that opens but cannot be extracted, such as a corrupt PDF or
  DOCX. `load_documents_from_folder` and `load_whole_documents` stop at the first such file with that error. Migration: catch `DocumentProcessingError` and the
  filesystem errors where an empty result marked a bad file.
- **Breaking:** `DocumentProcessor` reads a file completely or raises. A workbook sheet that cannot be read, and with
  `enable_ocr` on a PDF page with no text layer that cannot be rasterized or OCR'd (the poppler or tesseract binary
  missing included), a raster DOCX image or PPTX picture that cannot be opened or OCR'd, or a DOCX archive that cannot
  be opened for its images, raises `DocumentProcessingError` naming the file and the page, image, slide or sheet, with
  the failure as its cause; the rest of the file is never returned as its text. Which embedded images OCR reads is a
  rule on the format the image's name carries, applied before anything opens it: PNG, JPEG, GIF, BMP, TIFF and WebP
  are read, and a vector image such as EMF, WMF or SVG is passed over, not an error. Migration: catch `DocumentProcessingError` where a partly
  read file was accepted.
- **Breaking:** `DocumentProcessor` reads plain-text files (`.txt`, `.csv`, `.sql`, `.md`, and any other extension
  without an extractor of its own) as strict UTF-8; a leading UTF-8
  byte-order mark, as Excel writes before a CSV, is dropped. A file that is not UTF-8, such as a Latin-1 or
  Windows-1252 export, raises `DocumentProcessingError` naming the file and the byte offset of the first byte that
  does not decode, with the `UnicodeDecodeError` as its cause. Migration: save the file as UTF-8 before reading it.
- **Breaking:** `extract_segments`, `process_file` and `read_file_text` raise `DocumentProcessingError` naming the file
  for a file whose extension is not in `supported_extensions`. The folder
  readers read only the files whose extension is supported and pass over the rest unread. Migration: add the
  extension to `supported_extensions`, or check it before the call.
- **Breaking:** `load_documents_from_folder` and `load_whole_documents` raise `MissingExtraError` for a file whose
  extractor needs an optional extra that is not installed, as the single-file readers do; the
  error carries the install guidance.
  Migration: install the `documents` extra, or catch `MissingExtraError` where a skipped file was accepted.
- **Breaking:** `DocumentProcessor.extract_text_with_fallback` is renamed `extract_segments`: it returns the file's
  text segments and falls back to nothing. Migration: call `extract_segments`.
- `DocumentProcessor` logs no error line for a file it cannot read: the raised error carries the failure.
- **Breaking (config):** `rag_system.paths.files_directory` defaults to `./uploads` in both the schema and the shipped
  `settings.yml`. `DocumentProcessor` takes its defaults from those settings alone, and a `rag_system` section set to
  null reads as the schema's defaults (so `max_chunk_chars` is 1500 there). Migration: set
  `rag_system.paths.files_directory` to keep another folder.
- **Breaking (config):** `rag_system.paths.vector_store_dir` is removed from the schema and the shipped `settings.yml`;
  nothing in fairlib reads it, and a settings file that still carries it has it ignored. `demo_faiss_rag_from_readme.py`
  keeps its FAISS store in `demos/rag/outputs/faiss_rag_from_readme/`. Migration: keep a vector-store folder in your own
  code or configuration.
- **Breaking (config):** The settings keys nothing in fairlib reads are removed from the schema and the shipped
  `settings.yml`: `security.enable_input_validation` and `security.max_input_length`; the `rag_system.embeddings`,
  `rag_system.retrieval` and `rag_system.vector_store` sections (`EmbeddingSettings`, `RetrievalSettings`,
  `VectorStoreSettings`); `llm.max_retries`; and the top-level `cache` section (`CacheSettings`, `AppSettings.cache`).
  `security`, `rag_system` and `llm` refuse a key they do not declare, so a file that carries any of these except the
  `cache` section is refused with a `ConfigurationError` naming the key; a `cache` section loads and is ignored.
  `SecurityManager` screens input with its patterns whatever the file says. The `settings.example.yml` of the 13
  capstone templates (pinned to 0.6.1) and of behavioral-chat (pinned to 0.6.3) carry these keys and drop them when
  they re-pin. Migration: delete the keys and the `cache` section; choose the embedding and re-ranking models,
  `rerank_k` and `use_gpu` in the code that builds the embedder, `CrossEncoderRerankingRetriever` and
  `FaissVectorStore`.
- **Breaking:** `MCPServer` refuses two resources whose URIs normalize to the same one, two prompts with one name, or a
  resource URI that does not parse, with `ConfigurationError` when it is built. Migration: give `MCPServer` distinct
  resource URIs and prompt names.
- **Breaking:** `MCPClient.call_tool` raises `ToolInvocationError` with kind `CONNECTION` (not retryable) when the
  client is not connected and with kind `TIMEOUT` (retryable) when the call exceeds the configured timeout.
  Migration: catch `ToolInvocationError` and route on its `kind` around `call_tool`.
- **Breaking:** the grading tools send no sampling option of their own: a grading call runs at the run's generation
  options (`arun(..., generation_options=...)`) over the model's configured defaults. To grade greedily, configure
  the grading model greedy (`HuggingFaceAdapter(..., do_sample=False)`, or `temperature: 0` for an API model).
  Migration: configure the grading model's sampling, or pass `generation_options` to `arun`.
- **Breaking:** `ToolInvocationError.classify` keeps a `DegradedResponse`'s retryability and back-off, and its kind
  where the tool kinds name it (rate limit, timeout, connection, resource exhausted); any other kind, a server error
  included, is `UNKNOWN` with the `DegradedResponse`'s retryability. Tools that call a model surface those failures
  this way (the grading tools and `RAGQueryTool` raise `ToolInvocationError.wrap` of the failure). Migration: route
  on `ToolInvocationError.kind` RATE_LIMIT / TIMEOUT / CONNECTION and on `retryable` for model failures inside
  tools.
- Session, trace, budget-ledger, queue, agent-config and FAISS `mapping.json` files are written
  atomically (a crash leaves the previous file). A symlink at the target is replaced by a regular file, not written
  through; the file the link names is untouched. A directory fsync that fails with an I/O error is logged at most
  once per directory until 256 directories have warned, when the record starts over; a platform that cannot sync a
  directory is not.
- When the summarizer's reply is cut off by its output budget or is empty, the history is kept verbatim and
  `CompactionFailedEvent` names the `DegradedResponse` the summarizer raised.
- MCP: resource URIs are normalized once, so a resource is listed and read under one URI; a connect
  that does not end ready (a timeout, a failed connection, or the caller's cancellation) tears down the connection
  and a stdio server process at once; cancelling the task awaiting `connect` (while it waits for the server or
  during the teardown) or `disconnect` raises `CancelledError` in it after the teardown; a client tool failure
  keeps its kind through `MCPToolAdapter`; a null the model wrote is forwarded, and a field it left out is not
  sent.
- An MCP tool's description is the server's own description, cleaned (collapsed to one line and bounded by
  `max_tool_description_chars`), or "No description available."; the tool catalog shows MCP and local tools alike,
  and the registered tool name (`<prefix>_<server>_<tool>`) names the server.
- **Breaking:** text-path replies are read one way. A `ReActPlanner` with `reply_format=KEY_VALUE` reads its
  `tool_input` line as one JSON object (a final answer's is `{"text": "..."}`), and a JSON `ReActPlanner` reply, at
  any per-turn count, is one JSON object.
  Anything else (field=value text, bare text, a quoted string, a markdown fence, text before or after the object, a
  second action, an invalid escape, a raw control character inside a string) is refused with the tool's schema
  hint and retried. The text path is what a model that does not declare `response_schema` gets (the load balancer
  by default, HF without the grammar extra, a custom adapter), and what a call declined by the provider or
  `planner.constrained_decoding: false` gets. A streamed final answer streams the text of its `{"text": "..."}`
  object and nothing for any other reply.

- **Breaking:** the lenient recovery readers are removed with their events and settings:
  `fairlib.modules.planning.kv_repair` and `fairlib.modules.planning.json_recovery`; `ToolInputRepairedEvent`,
  `PlannerKvFallbackEvent`, `LeadingJsonRecoveredEvent`, `MarkdownFenceStrippedEvent` and
  `DegenerateOutputTrimmedEvent` (`fairlib.core.events`); `fairlib.modules.mal.degenerate_output`; the `sanitizer`
  settings section (`SanitizerSettings`); `limits.planner.max_event_text_chars`; the planners'
  `sanitizer_enabled` keyword and `parse_helpers.sanitizer_enabled_from_settings`; `SanitizerRecord`,
  `ResolvedSettings.sanitizer` and `PromptCapture.sanitizer_enabled`; the `anchored` keyword of
  `KVFinalAnswerStreamFilter` and `match_key_value_reply`. Migration: delete the `sanitizer` section and
  `limits.planner.max_event_text_chars` from a settings file, drop the two keywords, and drop a subscription to those events.

- **Breaking:** `ReActPlanner` takes `stream` by keyword only. A positional `stream`
  raises TypeError, so no value binds to the wrong parameter. Migration: pass `stream=` by name.

- **Breaking:** `ToolExecutor` reads a string tool input only as one JSON object: a dict, a model, or JSON text
  holding one object is converted (a StringInput tool takes an object without `input`, sent either way, as its
  payload text); a bare string such as "echo hi", field=value text, a fence or a JSON string literal is refused
  before the tool runs, for every input schema. Migration: send a dict or one JSON object that matches the schema; a tool that
  parses its own payload declares `StringInput`.

- Migration: a consumer subscribed to a removed event subscribes to `PlannerParseErrorEvent`; a prompt example in
  key-value field text, bare text or a plain-string final answer is rewritten in the one shape (an example that
  does not parse is refused when the prompt is prepared); a direct `ToolExecutor` caller sends a dict, a model or
  JSON text holding one object; a model that fences or writes prose around its JSON takes
  the constrained path where it declares `response_schema`, else it is retried; a positional planner call names
  `provider=` and `stream=`. An agent config document recording `sanitizer: {enabled: false}` or
  `sanitizer_enabled: false` loads and drops the record; one recording `enabled: true` is refused with a
  ConfigurationError naming the field. A settings file carrying `sanitizer.enabled: false` or
  `limits.planner.max_event_text_chars` loads and drops the key; `sanitizer.enabled: true` is refused with a
  ConfigurationError naming it.

- `WorkerAgentTool` input schemas may declare further required fields, and a defaulted `subtask` is accepted.

- A refusal of an unclosed JSON object names how many braces it opens and closes.

- **Breaking:** pydantic refuses undeclared tool-input keys. `validate_tool_input(schema, value, *, tool_name)`
  (fairlib.core.tool_input_schema, exported) is the one validation `ToolExecutor`, the bounded child and the tool
  conformance suite run. It takes a dict, a model instance or JSON text (`read_json_strict`: exactly one JSON value; a
  repeated key, an invalid escape, a raw control character, NaN, Infinity, an overflowing number, an over-long integer
  or text nested deeper than 256 containers is refused), reads it as `input_wire_dump` writes it (every key under the
  key validation reads; nested and own-class model instances as their fields; subclasses of dict, list, tuple, set,
  frozenset and deque as their base; dict keys as JSON scalars; str and bytes subclasses and other non-iterable values
  as leaves; enum members per the input language below; IPv4Network and IPv6Network as their text form), validates
  that once with pydantic's validation-time `extra="forbid"`, and hands the tool the validated instance. Serializers,
  serialization aliases, `exclude` and secret types play no part in input validity, and a validator runs once per
  dict input. `read_json_strict` names where its decoder stopped as `<reason>: line L column C`. Refused with `ToolInputValidationError` (tool name and schema hint): an undeclared key at any depth,
  named by its dotted path (a union member's label is not part of the path); the refusal text names the input's paths
  and keys and none of its values: a pydantic message that carries input text (a parser's error, the tag a
  discriminated union read, the time zone, import path, byte unit or base64 error pydantic's own validators quote) is
  written from its error type, pydantic's email check is stated without its reason, an empty message is named by its type, and a count past
  the errors read is stated as a lower bound; an adopter validator's own message is quoted as it wrote it; a model instance that never passed
  validation (`model_construct`), anywhere in the value or as the input itself; any iterable value outside the input
  language (the language is text, dict, list, tuple, set, frozenset and deque with their subclasses, models and
  dataclasses, enum members (a container- or iteration-mixin member is read as its base or refused), IPv4Network and
  IPv6Network, and non-iterable values; so a mapping proxy, a UserDict, a dict view, a
  generator or a class with its own iteration is refused, by type, without calling it); a value nested deeper than 256
  containers or referring to itself; a string, value or key, that is not valid UTF-8 text (a lone surrogate); a value
  the security scan cannot serialize. Accepted: every value in the input language above that pydantic validates, a
  valid nested model instance included; NaN and infinity follow the field's pydantic settings. A field typed Any receives the JSON shape of what it
  held (a tuple, set or deque as a list; a mapping or a model instance as a dict); a non-container value in an Any
  field is passed through as given and pydantic does not validate inside it. A `__getitem__`-only object is an
  iterable outside the language and is refused. An own-class instance is validated
  again, so its non-idempotent validators run once more and its `model_fields_set` is every field it stores. An input
  that one member of an overlapping union takes is accepted. A tool that runs isolated receives the validated input as
  its wire form (validation keys, JSON values) and validates it again in the child; a secret field crosses as its
  value; NaN, infinity, an integer longer than `sys.get_int_max_str_digits()` digits (4300 by default), non-UTF-8 bytes (a SecretBytes value included) and two keys of one map that JSON writes as the same text (`1` and `"1"`, `None` and `"null"`) are refused with `ToolInputValidationError`
  naming the field before any child starts. `register_tool` refuses a schema level that declares `from_attributes=True`. A schema that declares
  `extra="allow"` at any level validates with its declared configuration and declares `extra` at every model,
  TypedDict and dataclass level, or `register_tool` refuses it naming the level. Registration refuses aliased fields
  under by-name settings, before/wrap/plain validators on containers, validator-wrapped map keys and integer-literal map
  keys. `read_json_strict` (fairlib.core.json_utils) is the non-repairing reader. Removed: `undeclared_input_keys`.
  Migration: none for a model that leaves `extra` at the default; a model that declares `allow` declares every level;
  code that builds tool input with `model_construct` validates it; a caller that passes a mapping proxy, a UserDict or
  a generator passes a dict or a list; a tool that reads an Any-typed field reads JSON shapes; an own-class instance
  with a validator that is not idempotent, or a tool that reads `model_fields_set`, passes a dict instead; a schema
  that reads attributes declares its levels without `from_attributes`; a caller that passes a dict view or a custom
  iterable passes a list; a tool receives a
  validated instance, never the caller's object, except a non-container value inside an Any field; an Enum whose
  members mix in tuple or frozenset, or a plain Enum whose values are tuples, passes the member's name or value, or
  declares a plain Enum with scalar values; a tool that reads a network from an Any field parses its text; a dict
  keyed by objects passes JSON-scalar keys. A Flag or IntFlag member is accepted.

- **Breaking:** `final_answer` is a catalog entry with the input schema `{text: string}`; `ReActPlanner` teaches
  `{"text": "..."}` in every configuration and a key-value final answer is `tool_input: {"text": "..."}` (a
  multi-line answer is JSON-escaped). Text after the final answer's object is refused and a `tool_input` that is not one JSON object is a
  parse error the planner retries; every reply is read by `read_json_strict`, never repaired.
  Stored text turns of a `reply_format=KEY_VALUE` planner keep the key-value shape whatever the answer's line count,
  and a thought that shape cannot carry is stored as JSON; on a constrained call a key-value planner teaches and
  stores the JSON action object. A JSON `ReActPlanner` stores compact JSON at any per-turn count. A JSON
  `ReActPlanner` at one action per turn (and a key-value one on a constrained call) states the JSON-only rule once,
  in one sentence that names the reply's first character `{` and its last `}`. A null or missing `tool_input` is a
  parse error naming `tool_input`. A final answer
  whose model call reports done_reason LENGTH is not complete: with `limits.agent.length_retry_*` set it is re-planned
  at a larger budget, otherwise it is returned and `TruncatedFinalAnswerEvent` fires; a validator rewrite cut off the
  same way takes the same path under the policy (a `PlannerParseErrorEvent` per cut with the step of the answer it
  rewrites, asked again within `max_parse_attempts` calls at a larger budget when the run set `max_tokens` and at the
  adapter's own budget otherwise, and a `PlannerParseError` carrying its usage when it is still cut off), and an
  approved one fires the event otherwise, with the step of the answer it rewrote. Removed:
  `render_text_input_hint`, `FINAL_ANSWER_SHAPE`. Migration: read the final answer's `text` field; subscribe to
  `TruncatedFinalAnswerEvent` or set the length policy.

- The key-value stream filter reads its labels from the key-value reply reader (`key_value_reply`) and streams the decoded text of a
  `{"text": ...}` final answer. The key-value finders fold only ASCII letters to match a label in any case, so a
  character whose lowercase is longer (U+0130) leaves the offsets they read unchanged.

- **Breaking:** on Gemini the call option `response_schema` is fairlib's neutral JSON Schema option, carried as
  `response_json_schema` with `response_mime_type: application/json`; the SDK's OpenAPI-subset schema field is not a
  call option. Migration: pass a JSON Schema as `response_schema`.

- **Breaking:** `SimpleAgent.role_description` sets the planner's role definition and the validator rewrite's system
  message together. A planner with no prompt configuration refuses with `PromptConfigurationUnsupportedError` (a
  `ConfigurationError`; the `AbstractPlanner` default for capture and apply), and the agent then holds the role
  itself; any other `ConfigurationError` from the planner's capture is raised when the role is set or read. Migration:
  pass a `PromptBuilder` to the planner to keep them apart; a planner that has no prompt configuration inherits the
  default or raises `PromptConfigurationUnsupportedError`.

- **Breaking:** assigning `SimpleAgent.tool_executor` runs the construction guards and refuses an executor whose registry
  differs from the planner's. Migration: assign a planner and executor built on one registry.

- **Breaking:** `SimpleAgent(max_tool_retries=None)` is the default and reads `tool_dispatch.max_tool_retries`
  (default 0); an explicit value is an exact non-negative int, and a string is refused with `ConfigurationError`.
  Migration: pass an int, or set `tool_dispatch.max_tool_retries`.

- **Breaking:** the prompt's time line is `PromptBuilder.temporal_context`
  (default off; `None` follows the setting `prompts.temporal_context`). When
  on, the system prompt carries `Current time: <local ISO-8601 to the second
  with UTC offset> (<English weekday>)` in its own `Current Time` section right
  after the role section; `prompts.temporal_context_time` pins the instant (an
  ISO-8601 time with an offset; null reads the clock at each render).
  `PromptBuilder.render_temporal_context()` returns the line or None. The
  builder attribute is read each time a planner prepares its builder for a
  call. It is True, False or
  None; any other value is refused with `ConfigurationError` naming its
  type. Example Workflows render before Output Format, so the format rules
  close the system prompt. Removed: `DateContextMixin` (with
  `enhance_with_date`), `PromptBuilder.date_context`,
  `get_date_context_line`, the `include_date_context` keyword (the keyword is
  `build_system_prompt_string(*, temporal_context=None)`),
  `PromptCapture.date_context`, `PromptRendered.date_context`, and
  `fairlib.utils.rag_prompts` (`RAGPromptBuilder`, which nothing imported).
  Agent config documents, single and multi-agent, from version 1.3 on:
  `prompts.content.temporal_context` (a strict bool or null) loads;
  `resolved_settings.prompts` records the resolved switch and the configured
  pin (null when the clock is read; never a clock reading), and is absent when
  the planner's capture reports neither, and its `temporal_context_time` is
  printable ASCII; `prompts.content.constrained_decoding` (a strict bool or
  null) loads as the planner's keyword (null records none: a built planner follows `planner.constrained_decoding`,
  and a hot reload or `apply_prompt_configuration` keeps the planner's own), on a single
  agent, on hot reload and on a multi-agent manager, and an export writes
  there, and in `resolved_settings.planner` (`PlannerRecord`), the value the
  planner resolved, so a loaded agent decodes as the exported one did
  whatever the settings at load; a `prompts.rendered.date_context` key loads and is dropped
  in a 1.0-1.2 document and is refused in a document of 1.3 or later or with no version, the
  root document's version deciding for every node it holds (a document whose
  version is unsupported reports the version); a worker chain too deep to
  validate is a `ConfigurationError` from `parse_agent_document` and
  `parse_multi_agent_document`; 1.0-1.2 documents
  load unchanged otherwise. Migration: the time line is off
  unless turned on; to keep one, set `prompts.temporal_context: true` or
  `builder.temporal_context = True`. Replace `builder.date_context = None` with
  `builder.temporal_context = False`, and `include_date_context=False` with
  `temporal_context=False`. Build the string you need from
  `datetime.now().astimezone()` where code called
  `DateContextMixin().get_current_date_context()`.

- **Breaking:** a planner whose `max_actions_per_turn` is above 1
  (a batch `ReActPlanner`) shows each tool's declared effect in its catalog
  and one generated sentence, the first catalog line, saying which adjacent
  calls run at the same time, from `SideEffect.parallel_safe` and
  `tool_dispatch.parallel_read_only`, the rule `ToolExecutor` states; every
  other call reads that it runs by itself, after the calls before it, still in
  that turn;
  `PromptBuilder.add_tool_registry(registry, *, show_scheduling=False)` and
  `ToolCatalogEntry(..., *, side_effect=None, parallel_read_only=True)` render
  it. A batch `ReActPlanner` states the per-turn ceiling, one data-flow
  fact ("An input can use only results you have already seen in an
  observation."), that calls which do not need each other's results go in the
  same turn, and one bracket-placeholder example of a two-call turn, and its
  `final_answer` catalog line says to use it as the only action; the executor
  decides what runs together. `ReActPlanner` teaches one call shape in every configuration: `tool_input` is the
  tool_input of that tool's `Example call` in its catalog entry, with the
  model's values, the object the refusal hint shows as its example input; a
  tool with no input fields has the tool_input `{}` (a tool whose schema
  allows any key shows no example), in the catalog and in the refusal hint
  alike; there is no planner header under the
  builder's and no Markdown formatting (the "```json" fence is named only as
  what not to write); the `final_answer` input rule is stated once, in its
  catalog entry (`FINAL_ANSWER_INPUT_RULE` is removed). ReAct's
  `absolute_rule` format entry is removed; its rule is a `json_rules` bullet,
  and an application may name its own format entry `absolute_rule`. The
  unknown-tool refusal text is
  `Unknown tool '<name>'. The tools are: <registered names>.`, or
  `Unknown tool '<name>'. No tools are registered.` when there are none, or
  `Unknown tool '<name>'. The registered tools could not be listed.` when the
  registry fails to list them (logged as a registry defect) (the name quoted
  bounded, also as the error's `tool_name`; kind TOOL_NOT_FOUND unchanged).
  A registry whose `get_by_name` returns None gets the same refusal, and a
  batch `ReActPlanner`'s observation tag quotes the name bounded alike.
  Every tool-input refusal asks for a JSON object with the schema's fields,
  including the refusal of input wrapped in a code fence.
  Prompt snapshots regenerated; the continuation text is unchanged.

- **Breaking:** the message-role contract on `ChatModel`. An adapter
  sends messages as given: the leading run of system messages is the system
  instruction, and a system message after any non-system message is refused
  with `ConfigurationError` naming its index (never moved); so is a role
  outside the Role vocabulary. `ModelCapabilities` requires `tool_results`. A
  model that declares `tool_results=True` carries a role "tool" message only
  when its `tool_call_id` equals the `id` of a `tool_calls` entry on the
  nearest preceding assistant message, as the provider's tool turn in
  position; it refuses an unkeyed, unpaired or malformed one. A model that
  declares False refuses every role "tool" message and every assistant message
  carrying `tool_calls`. Only an
  assistant message carries `tool_calls`: `tool_calls` on any other role is
  refused with `ConfigurationError` naming its index, whatever the model
  declares, and the HuggingFace and Ollama payloads attach `tool_calls` only
  to an assistant turn. Declared values: `OpenAIAdapter`, `AnthropicAdapter`,
  `GeminiAdapter` and `LoadBalancerAdapter` declare `tool_results=False`;
  `OpenAIAdapter` also declares `tool_calling=False` (it sends no tool
  definitions, and its reply carries no `tool_calls`); `HuggingFaceAdapter`
  decides at load by rendering a paired tool turn through the tokenizer's chat
  template (True for the cached Qwen2.5, Qwen3-Coder and Ministral-8B
  templates, False for gemma-3-12b-it, False before load); `OllamaAdapter`
  reads it once from the server's `/api/show` reply (verbose: the same reply
  gives the model's control-token vocabulary) on the first request that
  carries a tool turn (a tool message or an assistant's tool calls) or whose
  message content, read as its exact text (a `str` subclass cannot answer for
  itself), holds `<` or `[`, under that call's deadline and circuit breaker,
  and declares True only when the capabilities list contains "tools" and the
  template renders both a tool-role turn and the assistant's tool calls (False
  before that request; a request with neither never reads it and never fails
  because of it; a failed read, or a reply without the tokenizer arrays,
  raises `DegradedResponse` on that request only and is read again by the next
  request that needs it, so a server whose reply has no tokenizer arrays
  cannot run tool turns or agent runs on that model); on
  True it sends the assistant's calls with object arguments and the tool turn
  in position. The shared check is `ChatModel`'s message gate with
  `tool_turn_violation`; the model adapter suite checks `turn_order_carried` and
  `tool_turn_carried`, and every input-side refusal (role, tool turn,
  capability gate, image) runs on `ainvoke` and `astream`. Control-token text inside a message reaches the HuggingFace and
  Ollama models as text (see the `control_token_texts` bullets; the residual
  is in docs/THREAT_MODEL.md). Migration: a third-party adapter adds
  `tool_results=` to its record; a caller that sends system text
  mid-conversation sends it as a user turn; a caller that sends a role "tool"
  message to a model that declares `tool_results=False` sends the result as
  user text itself; `GeminiAdapter` refuses such a message like every other
  adapter.

- **Breaking:** provider synonyms of neutral generation options are declared
  on the interface. `AbstractModelAdapter.provider_option_aliases` maps a
  provider option name to the neutral option it spells (empty by default);
  each synonym is one of the adapter's `provider_option_names` and each target
  a name in `GENERATION_OPTION_NAMES` or `CALL_ONLY_OPTION_NAMES`, and a malformed declaration is refused
  with `ConfigurationError` on every option check. The option rule applies the
  neutral option's checks to a synonym's value (a `stop_sequences` value gets
  the stop shape and `max_stop_sequences` count checks) and refuses a call, or
  a constructor `options` mapping, that names a neutral option together with a
  synonym of it, or two synonyms of one neutral option, with
  `ConfigurationError` naming both, before any transport call. A run's options
  count as named in the call they apply to. Declarations: `GeminiAdapter`
  `stop_sequences` -> `stop`, `max_output_tokens` -> `max_tokens` and
  `response_json_schema` -> `response_schema`;
  `AnthropicAdapter` `stop_sequences` -> `stop`; `OpenAIAdapter`
  `max_completion_tokens` -> `max_tokens`; `HuggingFaceAdapter`
  `max_new_tokens` -> `max_tokens`; `OllamaAdapter` `num_predict` ->
  `max_tokens`. `AnthropicAdapter` and `OllamaAdapter` refuse a call naming
  both spellings, as every adapter does, and `GeminiAdapter` refuses one
  whatever the key order. A call option outranks a construction option under
  either spelling, except stop, whose sequences add up (see the stop entry
  below). A constructor keyword that becomes a generation default (the
  `HuggingFaceAdapter` `do_sample=`, `max_new_tokens=`, `stop=`,
  `temperature=`, `top_k=` and `top_p=` keywords, and the
  `LoadBalancerAdapter` keyword defaults) is held to the same option rule at
  construction, so `HuggingFaceAdapter(stop="")` is refused with
  `ConfigurationError`.
  Migration: name one spelling per call; a third-party adapter that accepts a
  provider spelling of a neutral option declares it in
  `provider_option_aliases`.

- **Breaking:** `HuggingFaceAdapter` raises `ConfigurationError` carrying the
  template's own message when a chat template refuses the conversation. The
  plain `role: content` transcript is sent only for a tokenizer with no chat
  template, and each such call emits `ChatTemplateFallbackEvent`. Migration:
  send the portable shape (a leading system message, then alternating user
  and assistant turns ending on a user turn).

- **Breaking:** observations and framework corrections are user-role turns in
  position. `ReActPlanner.render_observation` returns role "user",
  fairlib stamps `Provenance.OBSERVATION` on what a planner renders, and it refuses a
  planner whose observation is neither that nor a keyed, paired role "tool"
  message on a model that declares `tool_results`; the agent's truncation and
  parse-failure corrections are user turns holding `Provenance.CORRECTION`,
  which `current_request_index` skips; every request fairlib composes (planner
  call, validator rewrite, summarizer) joins adjacent user turns into one user
  message through `coalesce_user_turns`; `ReActPlanner` sends the
  continuation prompt after an observation
  (`ReActPlanner._continuation_prompt`), which names an error or failed
  check first (that step did not work: never a success, never a made-up
  output) and allows `final_answer` only when the observations show
  everything the request asks for, a change confirmation answering only the
  request to make the change. Memory recognizes an observation by
  `Provenance.OBSERVATION` alone; the
  summarizer's transcript labels an observation `observation:` and a correction
  `correction:`; `arun` refuses a user `Message` that holds a provenance.
  A `ToolCallBlock`'s arguments are copied and stored read-only when the
  block is built (compare them with plain dicts; convert with `plain_data`
  before mutating or serializing). Migration: a planner's
  `render_observation` returns role "user" (or role "tool" only
  after reading `tool_results`, with the matching `tool_calls` entry on its
  assistant turn); a consumer that matched
  `role == "system"` or the "Observation: " prefix reads
  `message.provenance is Provenance.OBSERVATION`.

- **Breaking:** the grading tools send fairlib's grading instruction and the
  grade schema as the leading system message and the rubric, the analyses and
  the submission as a user turn; each tool's `EXTRACTION_PROMPT_TEMPLATE`
  attribute is replaced by `GRADER_INSTRUCTIONS_TEMPLATE` and
  `GRADING_REQUEST_TEMPLATE`. Migration: code that overrides or reads the old
  attribute sets the two new ones.

- **Breaking:** `bind_event_bus` adds a bus and `unbind_event_bus` removes it:
  a model delivers each event once to every bound bus, a bus bound twice is
  delivered to once and stays bound until unbound twice, and whoever binds a
  bus unbinds it. `ModelInvocation`'s first argument is an `emit` callable
  (the model's delivery to the call's buses).
  Migration: an application
  that calls a model directly and wants its events binds and unbinds its own
  bus; an adapter publishes through the base class and overrides neither
  method.

- **Breaking:** call options and constructor `options` are the neutral names
  the model declares plus the provider names in the adapter's
  `provider_option_names`; every other name is refused with
  `ConfigurationError`, and a refused value is never echoed. Transport
  settings are not options: `extra_headers`, `extra_body`, `extra_query`,
  `headers`, `http_options`, `base_url` and a call-time `timeout` are refused
  on every adapter, and `timeout` is an argument of `ChatModel`. HuggingFace load
  settings (`batch_size`, `device_map`, `dtype`,
  `trust_remote_code`, `verbose`) are constructor keywords, not `options`
  entries. The declared
  provider names: OpenAI `max_completion_tokens`; Anthropic `stop_sequences`;
  Gemini `candidate_count`, `max_output_tokens`, `response_json_schema`,
  `response_mime_type`, `response_schema`, `safety_settings`,
  `stop_sequences`, `thinking_config`; HuggingFace `do_sample`,
  `max_new_tokens`; Ollama `num_predict`, `num_ctx`; the load balancer none (a
  per-call `model=` is refused). A `stop` value is a non-empty str, or a
  non-empty list or tuple of non-empty str (a tuple is carried as a list).
  Migration: pass `timeout` to `ChatModel` (settings `llm.timeout`); drop
  transport names from `options`; a third-party adapter declares
  `provider_option_names = frozenset({...})` for every provider-specific name
  it accepts, because the default (empty) refuses them all.

- **Breaking:** a run's `generation_options` reach every model call the run
  causes. `SimpleAgent.arun` takes `generation_options` and runs inside
  `generation_options_scope`. `ChatModel` applies the current run's options
  (`current_generation_options`) under a call's own keywords, so delegated
  workers of any agent type, the summarizer and a tool that calls a model use
  them. A run option overrides, per name, the same option in a model's
  constructor `options`, except that options given to
  `SummarizingCompactor(generation_options=)` take precedence per name for the
  summarizer's calls; an option the receiving model does not declare is
  refused with `ConfigurationError`. Migration: a caller whose model must keep a configured option during a
  run leaves that name out of the run's options.

- `HuggingFaceAdapter` declares and implements `stop` (generation ends at the
  first stop string and the reply is cut before it, streams included); the
  text planners add the opening of an observation block (`"\n<observation"`)
  as a stop sequence to their own call when the model declares `stop`.

- **Breaking:** a call's stop sequences add to the model's configured ones.
  Stop is a set of terminators, and its layers combine in order: the model's
  construction stop (an `options` entry or a constructor keyword), then the
  run's (`generation_options_scope`), then the call's, each sequence kept once
  at its first position. Every other option keeps "a later layer wins per
  name". The merged list is held to `max_stop_sequences`, so a construction
  stop counts against the limit: an `OpenAIAdapter` built with four stops
  refuses a text planner's call (which adds its action boundary) with
  `ConfigurationError` before any request is sent. The shared rule is
  `ChatModel`'s option merge, which holds each layer under neutral names. A text
  planner's boundary stop rides beside a stop configured on the model, and its
  own limit check counts the run's and the call's stops together. Migration: a
  caller that relied on a call's stop replacing the construction stop builds
  the model without it.

- **Breaking:** `ModelCapabilities` requires `max_stop_sequences`, the most
  stop sequences the provider takes in one request (`None` for no limit; a
  bool, a non-int or a non-positive int is refused with
  `ConfigurationError`). A model that carries `stop` refuses a longer stop
  list with `ConfigurationError` on every entry before any request is sent,
  and a text planner refuses a call whose stop already fills the limit, so
  its action boundary cannot be added, with a `ConfigurationError` naming
  both counts. Declared values: `OpenAIAdapter` 4, `GeminiAdapter` 5;
  `AnthropicAdapter`, `OllamaAdapter`, `HuggingFaceAdapter` and
  `LoadBalancerAdapter` None. Conformance check `stop_carried`.
  Migration: a third-party adapter adds `max_stop_sequences=` to its record;
  a caller of a text planner on OpenAI passes at most 3 stop sequences of its
  own (at most 4 on Gemini).

- Every adapter's last stream chunk carries `Usage` with `done_reason`, and no
  earlier chunk does (`OpenAIAdapter` asks for it with
  `stream_options.include_usage`; `AnthropicAdapter` reads the final message;
  `HuggingFaceAdapter` measures it with the length observer; `GeminiAdapter`
  moves it to the last chunk). `ModelStreamStartEvent` and
  `ModelStreamEndEvent` carry `model_name`, `provider` and `request_digest`,
  and a stream observed by a bus is refused with `ConfigurationError` when the
  model's description cannot supply them. The model adapter suite's row is `usage_on_the_last_chunk`.

- `OllamaAdapter` classifies a malformed body or stream line as
  `MALFORMED_RESPONSE`. `ModelManager` always passes `timeout` to the `ChatModel`
  (None for no deadline).

- `DegradedResponse.Kind.NOT_FOUND` classifies HTTP 404 (not retryable, a
  miss in the evaluation grid); 409, 413 and 422 classify as `BAD_REQUEST`
  unless the provider's text reports a context-length overflow.

- The run trace (`TraceRecorder`) records
  `DegradedResponseEvent`, so a degraded run is reproducible from its
  trace, and renders an exception (in an event payload
  and as the run's `error_type` / `error_message`) through
  `exception_type_name` and `exception_text`, classified with
  `exact_isinstance`. `TraceRecorder.arun` stores `trace` when the
  run is cancelled as well as when it raises, then re-raises.

- The tool conformance suite runs every static check, and every declared
  attribute a behavioral check reads, on a worker thread under the case's
  `timeout_seconds`, so a tool property that blocks is a timed-out finding
  and the event loop does not hang; both suites share one bound
  (`fairlib.conformance._bounded`), and the worker thread runs in a copy of
  the caller's context, so a security manager bound where the suite runs is
  bound there too.

- `make qa-fast` runs `ruff check .` and `ruff format --check .`, so the
  whole tree (stubs and README code blocks included) is the lint gate;
  `make package-smoke` holds the installed wheel's pyright type completeness
  to the committed floor in `scripts/pyright-floor.txt`
  (`pyright_baseline.py check-verifytypes --floor`); the CI step label names
  the type gate; `scripts/install_security_cli.sh` resolves its directory
  with CDPATH cleared.

- Semgrep is green over the tree and runs in CI (the `semgrep.yml`
  workflow): the exec rule excludes no shipped file; the test files that run
  fixed sources in-process are excluded per file with the reason; the YAML
  rule accepts only `SafeLoader`, `CSafeLoader` and fairlib's alias-refusing
  SafeLoader subclass. A manual (`workflow_dispatch`) security run scans the
  whole git history with gitleaks (`make qa-gitleaks GITLEAKS_FULL_HISTORY=1`).

- **Breaking:** `pip install fair-llm` installs the lightweight base, what fairlib's always-loaded core imports:
  httpx, pydantic, pyyaml and typing-extensions. Every other backend is an extra: `openai`, `anthropic`, `gemini`,
  `local` (torch, transformers and accelerate for `HuggingFaceAdapter`; `huggingface` is its alias), `grammar`
  (xgrammar constrained decoding, with `local`), `rag` (chromadb, faiss-cpu, numpy, sentence-transformers),
  `documents` (pillow, python-docx, pandas, python-pptx, openpyxl and the PDF and OCR libraries), `mcp`, `math`
  (sympy); `all` installs every one. Requirements are ranges, not pins: each has a floor the suite was proven on
  (pydantic 2.12, httpx 0.28.1), and the only upper bounds are openai<4, google-genai<3, anthropic<2, transformers<6,
  mcp<2 (the 2.x line fails the MCP suite), pydantic<3 and httpx<1. `uv.lock` is the reproducible development and CI
  environment and `requirements.txt` its export. The `test` extra declares what the tests and scripts import (aiohttp,
  httpx2, jsonschema, psutil) with floors at the locked tool versions; ruff and pyright stay exact. Beautifulsoup4,
  matplotlib, pypdf, pypdf2, python-dotenv, typer, posthog, tiktoken, kubernetes, opentelemetry, uvicorn and the other
  packages fairlib never imports are not declared. Migration: install the extra a feature names (`pip install
  'fair-llm[openai]'`, `fair-llm[rag,documents]`, or `fair-llm[all]` for every backend); a feature whose extra is
  missing raises `MissingExtraError` naming it. An application pinned to an earlier fair-llm is unaffected until it
  upgrades; on upgrade it adds the extras it uses. A project that imports numpy, pandas,
  pillow, kubernetes, opentelemetry, uvicorn or tiktoken declares it itself. A project that pins a
  shared package (numpy, pydantic, pandas, openai) to a version inside these ranges installs beside fair-llm without a
  conflict. `tests/test_dependency_declarations.py` holds the base, the extras, the floors and the caps to these
  rules. The pip-audit baseline lists only the advisories a live audit reports, each with its own `expires=` date, and
  `scripts/pip_audit_baseline.py` refuses an entry with no date or a passed one.
- **Breaking:** the `rag` extra needs chromadb 1.5.3 or later, which has no posthog dependency, so a Chroma client
  with `anonymized_telemetry=False` logs no telemetry failure. Migration: chromadb 1.5 migrates a persistent store
  (a `PersistentClient` path written by chromadb 1.0.x) on its first open, silently and one way; the store opens,
  queries and accepts adds unchanged, but chromadb 1.0.x cannot open it afterwards (it raises
  `pyo3_runtime.PanicException` at client construction, which `except Exception` does not catch). Copy the persist
  directory before the first run on chromadb 1.5 if a rollback may be needed. A Chroma server (`HttpClient`) is
  unaffected: its data migrates only when the server itself is upgraded.
- The `local` extra needs transformers 5.6 or later, which prints no LOAD REPORT banner when a checkpoint carries a
  buffer the model class no longer has (the legacy `embeddings.position_ids` of most BERT checkpoints). The `rag`
  extra, which holds `SentenceTransformerEmbedder` and the cross-encoder reranker, sets no transformers floor of its
  own: with the `local` or `all` extra, or from `uv.lock`, transformers is 5.6 or later and loading either prints
  nothing of the kind; with `rag` alone, an earlier transformers that sentence-transformers accepts can print it.
- fair-llm supports Python 3.11, 3.12, 3.13 and 3.14: `requires-python` is `>=3.11` with no upper bound (a bound makes
  an installer fall back to an older fair-llm instead of failing clearly), and the classifiers name each supported
  version. CI runs the suite on each of them for every pull request to `main` and every push to `main`. The license is
  the SPDX expression `MIT` with `LICENSE.md` under `[project]` `license-files`; the build needs setuptools 77 or
  later.
- The README, which PyPI shows as the project page, states the supported Python versions, what the base install
  holds, every extra with what it installs, and links the versioning and deprecation policy; one Contact section
  names the address for questions, security reports and conduct concerns. The package's `Homepage` URL is its PyPI
  page. `LICENSE.md` is the MIT License text under its title, in ASCII.
- The README names `docs/SECURITY.md`, `docs/THREAT_MODEL.md` and the capability-enforcement design record by path,
  as it names the community files, since PyPI cannot resolve a relative link. Every file the source distribution
  publishes (the changelog, the security guide, the threat model and the design record included) is held to the
  public-file allowlist: the changelog names the Keep a Changelog and Semantic Versioning conventions without a
  link, and the security guide's grant example names a placeholder provider host.
- `from fairlib import *` needs `fair-llm[all]`: it resolves every name in `fairlib.__all__`, and on a smaller
  install it raises `MissingExtraError` naming a missing extra. The README and `docs/VERSIONING.md` say so.
- Every `actions/checkout` in the workflows sets `persist-credentials: false`, so no later step can read the job
  token from the git configuration; the release build's tag and `main` fetches pass the read-only job token for that step alone.
- The `standalone-security` job installs uv through the SHA-pinned `astral-sh/setup-uv` step at the version
  `uv.lock` records and runs `make qa-standalone UV=uv`. The Security workflow's `pip-audit` job installs pip-audit
  and uv from the lock (the same setup-uv step, then `uv sync --frozen --extra all --extra test`); no workflow installs uv, or an extra that declares it, with pip. The constraints exported from `uv.lock` for the
  `slim-install-tests` job and for `make qa-standalone` carry the lock's hashes, and uv checks every installed
  package against them.
- `scripts/release_checks.py` and `scripts/import_walk.py` print their help under `python -OO`.
- The Tests workflow's `make qa-integrity` step checks `requirements.txt` and `build-constraints.txt` for drift
  against `uv.lock` as well as the lock itself, as it does locally; the `CHECK_REQUIREMENTS_DRIFT` switch is removed.
  The recipe fails when either file has drifted.

- The executor validates model-written data in one place
  (`ToolExecutor._validated`): the undeclared-key check, then the schema.
  Objects, the `StringInput` payload, a list, a model of another class and
  the no-argument call all go through it.

- **Breaking:** `register_tool` refuses, with `ConfigurationError` naming the
  tool, the class and field, and the construct, a tool whose `input_schema`
  is outside the tool input grammar (a step after the name check; the grammar is checked on
  pydantic's core schema, the object validation runs). Accepted: a
  `BaseModel` with named fields made of models, TypedDicts, stdlib and
  pydantic dataclasses; lists, tuples, sets, frozensets and deques; maps
  keyed by plain text or integers (`str`, `int`, a `str` `Literal`, a str or
  int `Enum`, `Any`); JSON text fields, optionals, defaults, unions in either
  mode, tagged unions with a field discriminator, `Any`; after-validators
  anywhere; and any validator but a plain one on a leaf value (text, a
  number, a date, a path, an enum). Refused: a `RootModel` input schema, a
  type pydantic has no JSON Schema for, a `NamedTuple` or `namedtuple`, an
  `Iterable`, `Iterator` or `Generator`, a `Sequence`, `OrderedDict`,
  `DefaultDict` or `Counter`, a before, wrap or plain validator around a
  value with keys or items (`model_validator(mode="before")` or `"wrap"`
  included), a `PlainValidator` anywhere, a validator with
  `json_schema_input_type`, a map key matched by a pattern, rewritten
  (`to_lower`, `to_upper`, `strip_whitespace`, or the config's `str_to_lower`,
  `str_to_upper`, `str_strip_whitespace`, `coerce_numbers_to_str`) or wrapped
  in a validator, a float, bool, date, UUID, tuple or integer-`Literal` map
  key, an `AliasPath` of any length, an `AliasChoices` with more than one
  choice, an aliased field under `populate_by_name`, `validate_by_name` or
  `validate_by_alias=False`, an aliased TypedDict field, two fields that read
  one key, a level that declares no `extra` of its own (forbid or allow) in
  a schema that declares `extra="allow"` at another level, a level that
  reads object attributes (`from_attributes=True`), a custom `__init__`, a callable
  `Discriminator`, and a custom JSON Schema hook (`WithJsonSchema`,
  `SkipJsonSchema`, `Examples`, a custom `__get_pydantic_json_schema__`, a
  `json_schema_extra` that is callable or sets a structural keyword such as
  `type`, `properties` or `additionalProperties`). `MCPToolSource` applies
  the same check to each discovered tool and drops a refused one with a
  warning. The tool conformance check `input_schema` fails with the same
  reason. The `AbstractTool` docstring states the `input_schema` contract.
  **Migration:** declare a `BaseModel` with named fields (a `RootModel`
  input becomes one field of that type); a `NamedTuple` becomes a model or a
  `Tuple`; an `Iterable`, `Iterator` or `Generator` a `List`; a `Sequence`,
  `OrderedDict`, `DefaultDict` or `Counter` a `List` or `Dict`; a before,
  wrap or plain validator on an object, list or map (and a before or wrap
  `model_validator`) an after validator; a pattern, normalizing or
  validated map key a plain `str` or `int` key, normalized in the tool; an
  `AliasPath` or several `AliasChoices` one `alias=`; an alias under
  `populate_by_name`, `validate_by_name` or `validate_by_alias=False` one
  `alias=` and neither setting; an aliased TypedDict field a key named
  itself, or a model; each level of a schema that declares `extra="allow"`
  its own `extra` in `model_config` or `__pydantic_config__`; a custom
  `__init__` fields only; a JSON Schema hook `Field(description=...)`; a
  callable `Discriminator` a field discriminator.

- **Breaking:** an integer-keyed map (`Dict[int, X]`, or keyed by an
  `IntEnum`) takes each integer once, written in plain form (`1`, `-20`) or
  as an int: `"01"`, `"+1"`, `" 2"`, and one integer under two spellings,
  are refused when the input is read (`input_wire_dump`), before
  validation could read two of them as one entry. Its published JSON Schema names the keys
  by the pattern of a plain integer (`propertyNames: {"pattern":
  "^-?(0|[1-9][0-9]*)$"}`), standard JSON Schema an MCP client and the MCP
  SDK's own argument check validate against.
  **Migration:** write each map key as a plain integer.

- `fairlib.core.tool_input_schema` (`input_json_schema`,
  `input_schema_keys`, `input_schema_required`, `validate_tool_input`,
  `input_wire_dump`, `resolve_ref`, `is_json_text`) builds a tool's input
  JSON Schema once per class from pydantic's generator after the grammar
  check, in standard JSON Schema: each property is named by the one key
  validation reads (its alias, or its name), a dataclass field with no init
  argument is not a property, every object level states
  `additionalProperties` (false unless the level declares `extra="allow"`,
  then true or the extra keys' schema), no level has
  `patternProperties`, and a model that refers to itself has its properties
  at the top. `input_schema_required` reads the top-level required keys,
  `resolve_ref` follows a local `$ref` (the renderer and the executor share
  it), `is_json_text` tells a `Json` field, and `input_wire_dump` writes a
  tool input in the input language under its wire keys (a validated
  `Json` field as JSON text again).

- The tool catalog (`render_schema_fields`, `render_schema_example`,
  `render_schema_hint`) renders from the input JSON Schema, the schema the
  executor checks keys against; every shipped tool's catalog text is
  unchanged. A nested `RootModel` field renders as its root value (`env
  (object, required)`, `jobs (array of object {cmd (string)}, required)`),
  a nested TypedDict or dataclass expands like a nested model, a `Json`
  field reads as a string and its example is its content's example as JSON
  text, a fixed tuple's example has one item per position, and a model
  nested two levels down shows its required fields, so every example input
  has the shape and keys the executor takes. A type pydantic describes as a
  string (a date, a UUID) reads as "string", and a field of any type as
  "any". A recursive type renders its name where it recurs (`v (array of
  integer or Nested, required)`), and its example stops there with an empty
  array or object.

- **Breaking:** a tool_input wrapped in a markdown code fence is refused
  with the schema hint, by the planner on the text path and by
  `ToolExecutor` for a direct caller; the value is never unwrapped from the
  fence.
  **Migration:** none for a tool; a model is coached to send one JSON
  object.

- An MCP tool's synthesized input model names each field positionally
  (`field_0`, ...), so no server text is a field name (a property named
  `Config`, `schema` or `model_config` is an ordinary field); each field is
  written under the cleaned property name the catalog shows (its
  validation alias) and sent under the raw property name (its
  serialization alias). A cleaned or fallback name never equals another
  property's raw name. A schema that cannot be synthesized falls back to
  the open bag with a warning naming the tool and the error type.
  `MCPServer` publishes each tool's input JSON Schema
  (`input_json_schema`).

- `ToolExecutor` states its conversion rules in its class
  docstring. `ToolInputValidationError` states that an open-bag tool may
  raise it from `acall` for a key it refuses.

- The tool conformance check `catalog_from_schema` sends the catalog
  entry's example input to the executor as text and fails when it is
  refused; the output-backstop check sends the sample input under its wire
  keys (`input_wire_dump`), so a field with a validation-only alias is sent
  under the key the executor reads.

- **Breaking:** `read_first_json_value` and `read_leading_json`
  (`fairlib.core.json_utils`) raise `NoJsonValueError`, a new
  `PlannerParseError` subclass exported from `fairlib`, for text with no JSON
  value to read (the message names the decoder's reason), and
  `PlannerParseError` for a value the decoder refuses (a repeated key,
  nesting deeper than `MAX_JSON_DEPTH`, a number too long to convert); they
  raise no `json.JSONDecodeError`. `safe_json_loads` keeps its contract: `json.JSONDecodeError` for text that is not one JSON
  value, `PlannerParseError` for a refused value.
  **Migration:** catch `PlannerParseError` from the two readers, or
  `NoJsonValueError` for "no JSON value here" apart from a refusal.

- A tool call whose model call reports the output budget was reached
  (`Usage.done_reason` is `DoneReason.LENGTH`) is refused by `SimpleAgent`,
  never dispatched: the agent raises `PlannerParseError` carrying that usage,
  so a cut tool call (a `write_file` whose content was cut mid-line) is never
  run, and the length-retry path asks again (`PlannerParseErrorEvent.truncated`
  is True; its `raw_output` is the reply text the step was parsed from). The
  rule is the agent loop's, so every `AbstractPlanner` is covered; a planner
  carries the usage of its model call on the step it returns
  (`ToolCallBatch.usage`), and `AbstractPlanner`'s docstring states that
  contract. A step whose model call reports no usage cannot be judged and is
  dispatched. A final answer cut off the same way is re-planned under the
  length-retry policy, or returned with `TruncatedFinalAnswerEvent`.


- **Breaking:** `FinalGrade` refuses a criterion name that appears more
  than once (`grading_criterion_repeated`, located at `graded_criteria`),
  so a grade's total counts each criterion once. An empty `graded_criteria` is
  refused too (`grading_no_criteria`: "The grade has no criteria; grade each
  criterion of the rubric.").
  `GradeEssayFromRubricTool` and `GradeCodeFromRubricTool` refuse a reply
  that grades no criterion ("The grade has no criteria") and a reply that
  repeats a criterion; each refusal goes back to the model like the other
  refusals, and a budget of them ends in "No grade was produced".
  **Migration:** give each criterion one entry in a serialized or hand-built
  grade, and grade at least one.

- `AdvancedCalculusTool` checks SymPy's result structurally: an `Integral`
  or `Derivative` left anywhere in it (the derivative of `abs(x)`
  included) is "Could not compute", and a result holding `nan` or `zoo`
  (the integral of 1/x from -1 to 1, of tan(x) from 0 to pi) is a
  `ToolInvocationError` saying it has no value, and one holding
  `AccumBounds` (the integrals of sin(x), cos(x) and exp(x)*sin(x) from 0 to
  oo) says the integral does not converge. A divergent integral keeps
  its value `oo`. A name SymPy prints for one of its constants (`zoo`,
  `nan`, `I`, `EulerGamma`, `Catalan`, `GoldenRatio`,
  `TribonacciConstant`) is refused as a symbol or a variable with
  `ToolInputValidationError`, since the result could not be read back.

- **Breaking:** `JobRunner.run_one` completes a job whose agent's `arun`
  returns anything other than a non-empty str or `NeedsInput`, None and the
  empty str included, failed with a `ConfigurationError` naming the type.
  `WorkQueue.complete` refuses a `result` that is not text with
  `ConfigurationError` and leaves the claim live.
  Migration: an agent run by a job runner returns its answer text.

- MCP server text reaches the model through one renderer,
  `render_server_text` (strip invisible characters when
  `text_hygiene.strip_invisible` is on, then bound), for a tool result, the
  server's `isError` text and any other failure text of the call; the
  isError detail is cleaned before its 4000-character bound.

- **Breaking:** `extract_leading_markdown_fence` lives in
  `fairlib.core.json_utils` only.
  **Migration:** import it from `fairlib.core.json_utils`.

- Every `FairlibEvent` subclass is exported from `fairlib`, including
  `BreakerStateChangeEvent`, so a subscriber
  imports every event it subscribes to from the package root.

- **Breaking:** A dict, an already-built model (read under its wire keys,
  `input_wire_dump`), a JSON-object tool_input, or text wrapped into a
  field, with a key the tool's input schema does not declare, is refused by
  `ToolExecutor` with `ToolInputValidationError` naming the key's dotted
  path and carrying the schema hint, never dropped: the planners pass every
  key the model wrote, so `{"pattern": "TODO", "file_glob": "*.py"}` to grep
  is refused. Every value the executor
  validates goes through `validate_tool_input`, whose validation-time
  `extra="forbid"` refuses the key at any depth (`cfg.junk`, `job.sudo`,
  `jobs.1.as_root`, `op.path`, `td.s.junk`, `items.0.junk`); the input
  JSON Schema, `fairlib.core.tool_input_schema.input_json_schema(input_schema)`,
  the schema the tool catalog renders and an MCP server publishes, states
  `additionalProperties: false` at every level that does not declare
  `extra="allow"`. An object where the schema takes a scalar is pydantic's
  refusal at that field (`pattern`). A refusal names at most eight keys,
  each quoted and bounded, and counts the rest, in the one wording
  `fairlib.core.prompts.schema_render.undeclared_keys_message` renders for
  the executor and the MCP adapter; `input_errors_message` writes every
  refusal from pydantic's errors with no input value in it, a union
  member's label left out of the path and, of a union's members, the one
  with the fewest errors reported. A tool that takes no input is refused
  any key. A model whose value is not a dict is refused with the hint, or
  goes to a `StringInput` tool as JSON text. A `StringInput` tool still
  receives an object without the `input` key as JSON text; an object with
  the `input` key and other keys is refused. An MCP tool's synthesized
  schema names the server's declared properties only, so an undeclared key
  is refused; a tool whose schema could not be synthesized is an open bag
  whose adapter forwards only the server's declared properties and refuses
  any other key with `ToolInputValidationError` naming the keys, its hint
  listing the keys the server's schema declares; the server is not called.
  `filter_tool_input_to_schema` is removed.
  **Migration:** send only the tool's declared fields, each once, under the
  key the catalog shows; a caller of `filter_tool_input_to_schema` drops the
  call and lets the executor refuse an undeclared key; a schema that means
  to take other keys declares `extra="allow"`; a Python caller passes a
  dict, list or tuple, not a mapping proxy, `UserDict` or generator.

- **Breaking:** `match_key_value_reply` in
  `fairlib.modules.planning.key_value_reply` returns a `KeyValueMatch`
  (its `thought` and `tool_name`), whose `tool_input_remainder()` reads the
  tool_input's text, so no caller decides where tool_input ends.
  **Migration:** read `match.thought` and `match.tool_name` instead of
  unpacking a tuple.

- **Breaking:** JSON a model writes is read by one decoder in
  `fairlib.core.json_utils` (`safe_json_loads` for one value,
  `read_first_json_value` for the first value of a text, `read_leading_json`
  after a leading fence, each returning the value and the text it was read
  from, and `read_json_strict`, which repairs nothing), which refuses a JSON object that repeats a key, at any depth, with
  `PlannerParseError` naming the key, and
  refuses nesting of arrays and objects deeper than `MAX_JSON_DEPTH` (256),
  which keeps every fairlib consumer of the value (a deep copy, the deepest at about two frames a level, the stored-turn
  writer and schema validation; the executor's key check keeps its own
  stack)
  well inside the interpreter's recursion limit; `safe_json_loads` raises only `json.JSONDecodeError` (no JSON value) or
  `PlannerParseError` (a repeated key, nesting too deep, or a number over
  the interpreter's integer digit limit), and the `read_first_json_value` /
  `read_leading_json` forms raise `NoJsonValueError` or `PlannerParseError`.
  The grading tools and `format_report` read through the repairing mode, so
  a grade holding LaTeX (an invalid escape such as `\d`) is read; the
  planners, `ToolExecutor` and `validate_tool_input` read through
  `read_json_strict`, which refuses it. `MAX_QUOTED_KEY_CHARS` bounds a
  model-written key a refusal quotes (the repeated-key refusal and the
  executor's undeclared-key refusal). `read_first_json_value` and `read_leading_json` return `retained` as the model's own text (a prefix of the stripped
  text, or of a leading fence's stripped inner text), never the sanitized form, so
  its length counts characters the model wrote. `sanitize_json_string` runs in linear time.
  **Migration:** a caller that relied on the last of repeated keys receives
  `PlannerParseError`; catch it beside `json.JSONDecodeError` from
  `safe_json_loads`.

- **Breaking:** A field is written under one key, its wire key: its alias
  (`alias=`, a str `validation_alias`, or an `AliasChoices` of one choice)
  or, with no alias, its name; a field that validation would read under a
  second spelling (`populate_by_name`, `validate_by_name`,
  `validate_by_alias=False`, several `AliasChoices`) is refused at
  registration. The catalog field lines, the Example call's tool_input (nested
  models included), the executor's refusal hint and the undeclared-key
  check all use that key (the
  property names of `input_json_schema`), so no text is read under another
  spelling. `path=...` text for an aliased field is not read.
  `allowed_keys_for_tool` is removed.
  **Migration:** write an aliased field under its alias; declare one
  `alias=` for a field read under several spellings; a prompt snapshot of
  a tool with an aliased field regenerates.

- **Breaking:** `fairlib.core.sandbox.is_plain_name` is the one plain-name
  predicate (a non-empty str with no slash or NUL, neither `.` nor `..`),
  used for an artifact's file name and a tool's declared program name; it
  replaces `is_artifact_name`.
  **Migration:** call `is_plain_name`.

- **Breaking:** `WindowCompactor(max_size=...)` refuses a `max_size` below 2
  or one that is not an `int` with `ConfigurationError` at construction: 2
  is the smallest window that keeps the request of the turn in progress and
  the newest message after it.
  **Migration:** pass a `max_size` of at least 2 (the default is 20).

- **Breaking:** `GraphingTool` (with its bounded entry point
  `fairlib.modules.action.tools.graphing_render`) and `WebDataExtractor`
  (`fairlib.modules.action.tools.builtin_tools.data_extractor`) are removed,
  along with `demos/demo_web_search_plot_agent.py`. fairlib ships no plotting
  or web data extraction tool.
  **Migration:** take plotting and web data extraction from an MCP server's
  tools: describe the server with `MCPServerConfig` and pass an `MCPToolSource`
  to the local registry's `add_source`, so the planner and the
  executor see one toolbelt.

- **Breaking:** `WebSearcherTool`
  (`fairlib.modules.action.tools.builtin_tools.web_searcher`, with its
  `WebSearchInput`, `SearchProvider` and `GooglePSEProvider`) is removed,
  along with `demos/demo_multi_agent.py`, whose researcher worker searched
  through it. fairlib ships no web search tool.
  `demos/mcp/demo_multi_agent_research_team.py` takes web search from the
  Brave Search MCP server only; without that server its researcher runs
  without tools. `demos/multi_agent/demo_worker_fanout.py` is the introductory
  manager-worker demo.
  **Migration:** take web search from an MCP server's search tools: describe
  the server with `MCPServerConfig` and pass an `MCPToolSource` to the local
  registry's `add_source`.

- **Breaking:** Tool input normalization dispatches only input the tool's
  schema accepts. `ToolExecutor` refuses, with `ToolInputValidationError`
  carrying the schema hint, a dict or JSON object that fails the input
  schema (such an object is not JSON-wrapped into a text field). A blank
  string for a schema with a required field is refused (a schema with no
  required field still runs it as a no-argument call). A tool whose
  input_schema is `StringInput` receives a JSON object as text when the
  object has no `input` key. No text planner reads tool_input written as
  field=value or field: value pairs into the tool's fields. The comma-only repair
  helpers `repair_mangled_kv_tool_input` and `should_repair_kv_tool_input`
  are removed. The
  format rules of `ReActPlanner` describe tool_input in every configuration
  as one JSON object, the tool_input of the tool's Example call, never as a
  string; the JSON format rules name no example tool (the tool_name is
  exactly as the tool list names it). **Migration:** a
  tool that parses its own payload declares `StringInput`; a caller of
  `ToolExecutor.aexecute` sends a dict or JSON object that matches the
  schema; a custom planner that passes field=value text receives the typed
  refusal with the hint; a test pinning the planner prompt regenerates its
  snapshot.

- A tool catalog entry ends with its Example call, the whole call in the
  planner's reply format, whose tool_input is generated from the tool's
  input schema by the same renderer as the executor's refusal hint (there
  `Example input: {...}`), so the model sees the call shape before its first
  call. The example input holds required fields as placeholders (a string field reads
  "[field_name]", numbers meet the field's bounds) and optional fields only
  at their concrete defaults; an optional field without one is omitted.
  Planner prompt snapshots gain these lines.

- The final_answer catalog entry of `ReActPlanner` is generated like every
  other entry: its text field and an Example call whose tool_input is
  `{"text": "[text]"}`. At one action per turn its summary reads "Use this
  tool to provide the final answer when the task is complete." in either
  reply format.

- `safe_json_loads` and the first-value decoder (`read_first_json_value`,
  `read_leading_json`) accept a literal newline or tab inside a string value
  (they parse with `strict=False`), so a grade a model writes with raw line
  breaks parses.

- **Breaking:** The model-invocation seam and the budget scope accept only
  `CostBudget` instances (including subclasses) or `None` (issue 226).
  `ModelInvocation` and `cost_budget_scope` refuse other budget types with
  `ConfigurationError` before any reservation or provider call, using
  `require_cost_budget` in `fairlib.core.budget` to report the rejected type.
  `ModelInvocation` types its budget as `Optional[CostBudget]` and its model
  as `Optional[ChatModel]`.
  A settle or release owns the fail-soft policy, including streams with a
  zero-priced reservation that report usage: a busy ledger defers with the
  budget open; other ledger failures mark it unusable while preserving the
  paid result or provider error. **Migration:** a custom budget subclasses
  `CostBudget`.

- **Breaking:** `DayLedgerBusyError` subclasses `FairlibError` directly,
  not `ConfigurationError` (issue 225). A busy shared day-ledger lock is
  runtime contention, so `except ConfigurationError` does not catch it.
  When a busy lock blocks the unusable-ledger re-check, `gate_before_call`
  and `reserve_before_call` raise `DayLedgerBusyError`.
  **Migration:** use `from fairlib import DayLedgerBusyError` and catch it
  explicitly to handle contention; catch `FairlibError` if you intend to
  handle all fairlib errors. Keep configuration-repair handling in a separate
  `except ConfigurationError` clause.

- **Breaking:** `CapabilityBag` validates its fields on construction: each is
  a `frozenset` of `str`, path prefixes are absolute and normalized, hosts are
  in the normalized grant form, and a violation raises `ConfigurationError`.
  `CapabilityBag.from_grants` produces valid bags.
  **Migration:** build bags with `from_grants`.

- The tool conformance suite's executor checks build their `ToolExecutor`
  with the security manager bound where the suite runs
  (`security_manager_scope`), none when none is bound, so a tool that runs
  work through its dispatch's manager is checked by binding one around
  `check_conformance`.

- **Breaking:** The executor refuses a tool instance whose isolation does not
  satisfy its class declaration (issue 48). At the start of every dispatch,
  with a security manager bound or none, an instance whose `isolation` is
  `None` or a level that does not satisfy the level its class declares raises
  `SandboxUnavailableError` naming the tool, the class level and the
  instance's value (the cause of the call's `ToolInvocationError`); the tool
  never runs. An instance may raise its class's level. A value that is not an
  `IsolationLevel` keeps its `ConfigurationError`.
  **Migration:** declare the weaker level on a subclass instead of lowering it
  on an instance.

- A bounded or isolated child whose leader is stopped by a signal (a command
  running `kill -STOP $PPID` or `kill -STOP 0`) is detected by the parent: its process group is killed and the call ends as a
  `SandboxWorkerError` naming the stop, with or without a wall clock, at every
  level and under a task scope. A leader that dies of SIGALRM before its wall
  clock has passed is a failed child (`SandboxWorkerError`), not a
  `Bound.WALL` trip.

- **Breaking:** `ShellTool(root, *, executables=DEFAULT_SHELL_EXECUTABLES)`
  declares `exec_isolation` as `IsolationLevel.ISOLATED` and runs every
  command as `sh -c` by its call's workspace's `exec`, with its root as the
  working directory (issue 48). The command writes only its root, cut to the
  capability bag's path prefixes, and its scratch directory; reads only those
  plus the interpreter, the system libraries, fairlib's code and the declared
  programs; opens no network or listening socket (only a connected Unix stream
  pair); and can still read any path's metadata and see which processes exist.
  `DEFAULT_SHELL_EXECUTABLES` (in `shell_tool`) names `sh`, `python3`,
  `python`, `ls`, `cat`, `head`, `tail`, `wc`, `grep`, `sort`, `uniq`, `sed`,
  `find`, `mkdir`, `cp`, `mv`, `rm`, `ln`, `echo`, `env`, `date` and `diff`;
  `python3` and `python` start the running interpreter as it was started,
  whatever the interpreter's directory holds: from that directory when its
  entry of the name resolves to the running interpreter, otherwise through a
  script in the child's work directory; `executables=` replaces it, `sh` and `python3` are always added, a name given twice is
  declared once, and a host lacking a declared program refuses every call, naming it. Each declared name
  is a bare program name, never a path, in a tuple (`"/bin/ls"`, `"."`, `".."`
  and a list are a `ConfigurationError`, which shows a malformed tuple of
  plain `str` by its repr and any other value by its type name). The tool's
  description says the command can run
  these host programs and that any other host program fails with Permission
  denied. It needs a `ToolExecutor`
  whose security manager's workspace reaches `IsolationLevel.ISOLATED`, and under a `CapabilityBag` one granting
  `shell.exec` and its root: without the level every call is refused with
  `SandboxUnavailableError` (a direct `acall` with no backend refuses the
  same way), and a root the bag leaves ungranted is refused before anything
  runs with a `ToolInvocationError`, `retryable=False`, naming the fix. ShellTool has no screen of its own: the executor's manager
  screens the command in its JSON form, so a pattern anchored to the start of
  a command or spanning a newline, tab, quote or backslash does not match it
  the way it matches the raw text, and a policy that parses the command must
  read the `command` field. A command holding a NUL byte, which no program
  argument can carry, is refused by `ShellInput`, so the executor refuses it
  with `ToolInputValidationError` before the command runs. A timeout (the call's `timeout`, at least 1, or
  `limits.shell.default_timeout_seconds`, 0 = none; `max_timeout_seconds`,
  0 = no ceiling, refuses a call over it or without one, and is the only
  ceiling; a value no finite float holds, which no wait can be set to, is
  refused by the schema and by the settings before anything runs), and any
  other wall on the run, ends the command's process group, even a command
  that ignores SIGTERM, and returns `ShellResult(timed_out=True,
  exit_code=-1)` with the partial output; the group ends when the command's
  foreground exits. `ShellResult` holds its invariant: a
  timed-out result has `exit_code` -1. Each of stdout and stderr keeps its
  first 1 MiB, clamped by `limits.compute.output_bytes`, with a truncation
  note. Commands that change file metadata fail
  (touch, chmod, cp -p/-a, tar x, install; sed -i and cp -r warn), and so do
  job control and multiprocessing. The `timeout` command, when it fires, and
  `kill 0` signal the group the command leads, which ends it with exit -15;
  the description says so, and says the `timeout`
  command is not available unless it is declared. `date` prints UTC and
  `ls -l` numeric owners. A root of `~name` whose home directory cannot be
  determined is a `ConfigurationError` for every rooted file tool.
  **Migration:** drop the `security` argument (`ShellTool(root, security)`
  raises `TypeError`) and pass a manager that reaches ISOLATED
  (`SecurityManager` or a subclass) to `ToolExecutor` with a bag granting
  `shell.exec`, the agent's model and the root:
  `ToolExecutor(registry, manager.with_capability_bag(CapabilityBag.from_grants(
  tools=["shell.exec"], path_prefixes=[str(root)], models=[model_id])))`. Add a
  program with `ShellTool(root, executables=(*DEFAULT_SHELL_EXECUTABLES,
  "git"))`.

- **Breaking:** `CodeExecutionTool(root, wall_seconds)` runs the tests with pytest
  in an isolated child through `run_tests`, a driver of fairlib's own, and returns a `CodeTestReport` (`exit_code`,
  `passed`, `stdout`, `stderr`, `timed_out`, `tests_collected`,
  `tests_passed`, `tests_failed`, `tests_skipped`; exported from `fairlib`)
  (issue 48). The tool itself runs in
  the agent's process and declares no isolation level; the files of its root
  reach fairlib's fixed pytest driver as data, never as source
  text. The driver runs pytest in-process in a subdirectory of the child's
  working directory with the cache plugin off, plugin autoloading off (so
  pytest-asyncio and anyio are not loaded) and its ini file, rootdir and
  conftest cutoff pinned there, and counts the test outcomes with a plugin it
  passes to `pytest.main`, each collected test once by its node id, so a
  test's subtests count as that test and a failing subtest fails it; each of
  stdout and stderr keeps its last 65,536 characters of text, with a truncation note. `wall_seconds` bounds each run, the child's
  start-up included, clamped to `limits.compute`; it is required, greater
  than 0 and read-only after construction (the root entry below). Exactly three outcomes are
  a grade: the driver's report, a raise in the child (`passed` false,
  `exit_code` -1, the raised text in `stderr`) and a run the wall bound ended
  (`timed_out` true, `exit_code` -1). The report is `passed` only when pytest
  exited 0, at least one test was collected, every collected test passed, and
  none failed, errored, was skipped or was an expected failure: a
  `pytest.skip()`, `pytest.xfail()` or `pytest.exit(returncode=0)` in the
  code under test, or a teacher's test whose `pytest.importorskip` skips, is not
  a pass. `CodeTestReport` holds these invariants on construction. A result of
  any other shape is never a pass. A driver that reports it cannot set the
  run up (pytest not importable in the child, say) raises
  `ConfigurationError`; the code under test can forge that report as it can any
  result. A worker failure (`os._exit` in the submission
  included) propagates as `SandboxWorkerError` and is never a grade, and so do
  `SandboxUnavailableError` and every other bound's
  `ResourceBoundExceededError`. With no security manager bound a call raises
  `SandboxUnavailableError`, and without pytest installed in the agent's
  environment a `ConfigurationError` naming the install. A `MemoryError`
  raised in a test, during collection, in pytest itself, or while the driver
  sets the run up or builds its result ends the run, and reads as neither a
  failed test nor a set-up failure: under a memory bound it is `ResourceBoundExceededError` for the
  memory bound, never a grade, and with no memory bound it is a raise in the
  child (`passed` false, `exit_code` -1, the `MemoryError` and, for one
  raised while pytest ran, the tail of pytest's report, where its summary is, in `stderr`). Do not name the tool under
  `limits.compute.tools`: it already runs its work in a child of its own.
  Named there, it runs inside a bounded child, and a bounded child does not
  start a bounded child: every call's run is refused with
  `SandboxUnavailableError` naming the setting. `code_execution_tool` holds no module function that runs code. The grade is not tamper-proof: the code under test shares
  the driver's interpreter. Anything that uses multiprocessing fails in the
  child.
  **Migration:** run the tool through a `ToolExecutor` whose manager reaches
  `IsolationLevel.ISOLATED` (`SecurityManager.from_settings(settings, LocalWorkspace())`),
  with a bag granting `code_execution` and the agent's model when a bag is
  used; set `wall_seconds`; read `report.passed` and the other fields instead
  of the text.

- **Breaking (config):** `limits.graphing.render_wait_seconds` (the
  `GraphingLimits` group) is removed with `GraphingTool`, and
  `limits.extraction` (the `ExtractionLimits` group:
  `max_llm_text_chars`, `max_context_chars`) with `WebDataExtractor`.
  **Migration:** delete `limits.graphing` and `limits.extraction` from a
  settings file; a file that still carries either loads and the key is
  ignored.

- **Breaking (config):** the top-level `search_engine` settings section (the
  `SearchEngineSettings` model: `google_cse_search_api`,
  `google_cse_search_engine_id`, `web_search_cache_ttl`,
  `web_search_cache_max_size`, `web_search_max_results`) and the
  `AppSettings.search_engine` field are removed with `WebSearcherTool`.
  **Migration:** delete `search_engine` from a settings file; a file that
  still carries it loads and the key is ignored. Search credentials belong
  to the MCP server that provides the search tool.

- The input screen's contract states that the `ToolExecutor`
  passes a tool input as its JSON text, so a pattern anchored to the start of
  a field or spanning a newline, tab, quote or backslash meets the field's
  JSON form, and a policy that inspects one field parses the JSON (issue 48).
  The README, `docs/SECURITY.md`, `docs/THREAT_MODEL.md` and the guide
  chapters describe `ShellTool` and `CodeExecutionTool` at the isolated
  level: `executables` as a grant rather than an allowlist, a
  `SideEffect.MUTATING` isolated tool with no `path_grants` writing every path
  its bag grants, granting a scratch copy rather than a
  live repository, what fails in the confined shell, and that the grade is not
  tamper-proof. The README demo index lists `demo_sandboxed_edit_run.py`, and
  `demo_tool_conformance.py` sets the case's `security_manager` to the
  `SecurityManager` its agent's executor holds.

- **Breaking:** `SummarizingCompactor` keeps the request of the turn in
  progress (the message `current_request_index` names)
  verbatim, with pinned messages and the verbatim tail; the opening message
  of the history has no special standing and is summarized like every other
  unpinned message. When compaction fires mid-turn, earlier turns are
  summarized into one exchange before the request, framed as a recap of
  earlier turns, and the request's own summarized steps into one exchange
  after the request and the pinned messages that follow it (the summary
  opens with "Steps already taken for the request above:"), so the model
  never reads its own tool results as coming before the question. Each
  summary is its own model call and fires its own `MemorySummarizedEvent`
  (its `dropped` are the messages it replaced); a failure of either call
  keeps the history verbatim and fires the one fallback event.
  `WindowCompactor` trims the
  oldest messages but keeps the request of the turn in progress at the head
  of its window; its first message has no special standing.
  **Migration:** a message that must outlive later turns (a leading system
  instruction, a submitted answer) is added with `importance="pinned"`.

- **Breaking:** `AdvancedCalculusTool` raises every failure; no failure is
  returned as "Error: ..." text in a successful result, so the executor reports
  the call failed (`ToolCallPostEvent.succeeded` is false) and the observation
  is the typed error's. An input it cannot read (text outside the expression
  grammar, a variable that is not a plain name) is a
  `ToolInputValidationError`; an expression SymPy
  returns unevaluated, or an error inside SymPy, is a `ToolInvocationError`
  of kind `UNKNOWN`, not retryable. The shipped-tool conformance run checks
  its typed failure.
  **Migration:** a caller that looked for "Error" in the calculus tool's text
  catches `ToolInvocationError` (or reads the failed `ToolCallResult` /
  `ToolCallPostEvent`).

- **Breaking:** `WorkQueue.complete` takes a keyword-only
  `result: Optional[str] = None`, the answer of a succeeded run. The finished
  `JobRecord.result` stores it and `JobCompletedEvent.result` carries it;
  passing a result with `succeeded=False` raises `ConfigurationError`.
  `JobRunner.run_one` completes a succeeded job with the answer
  `arun` returned, so an adopter reads the answer from the job record or the
  event, with no subclass of the agent. `FileJobStore` persists the field
  and reads records written without it as `None`.

- **Breaking:** `FinalGrade` and `GradingCriterion` hold their score
  invariants at validation. A criterion's `score` lies in `0..max_score`
  inclusive, or the grade is a pydantic `ValidationError`.
  `FinalGrade.final_score` is a computed field, the sum of the criterion
  scores: it is serialized with the grade but is
  not an input field, so `FinalGrade.model_json_schema()`, the schema a
  grader fills, has no total. A `final_score` supplied at validation (a
  serialized grade read back, a caller that passes one) is read as a whole
  number the way a criterion score is (`8.0` and `"8"` read as 8) and must
  equal that sum, or the grade is a `ValidationError`: a bool or a value
  that does not read as a whole number is refused naming its type
  (`grading_total_not_whole`), a whole number off the sum as
  `grading_total_mismatch`, whatever mapping the grade is read from.
  `GradingCriterion` refuses a bool `score` or `max_score`
  (`grading_score_not_whole`).
  `GradeEssayFromRubricTool` and `GradeCodeFromRubricTool` never ask the
  model for the total; they read its response leniently
  (`read_leading_json`: a markdown fence, a raw newline inside a string and
  trailing prose are accepted), validate it as a `FinalGrade`, and send a
  refused response back to the model with the reason (each problem's field
  path and message, or the JSON parse error), for three responses in all,
  before raising `ToolInvocationError` ("No grade was produced ...").
  **Migration:** code that builds a `FinalGrade` stops passing
  `final_score` (a supplied one must equal the criteria sum) and keeps each
  score within its `max_score`; a prompt or schema that asked a model for
  the total drops it; code that parsed a drifting grade and re-summed it
  reads `final_score` instead.

- **Breaking:** The observation for a tool call with no result says so and
  forbids stating one. `synthetic_tool_observation(tool_name, reason, *,
  dispatched)` (`fairlib.core.tool_observations`) takes whether the tool
  ran: a pre-tool lifecycle-hook veto reads "Tool 'x' did not run:
  <reason>. There is no result from it; do not state or guess one.", and a
  post-tool veto, a missing batch observation or an output that did not
  render reads "Tool 'x' gave no result: <reason>. ..." with the same
  second sentence. The reason is the caller's, bounded by
  `limits.agent.max_verification_feedback_chars` for a hook veto.
  **Migration:** a caller passes `dispatched=False` for a call that never
  ran and `dispatched=True` for one that ran; a test matching the old
  "synthetic result" wording matches "There is no result from it".

- `read_leading_json` (`fairlib.core.json_utils`) reads the JSON object or
  array a model wrote at the start of its text: a leading markdown fence is
  unwrapped, the parse is lenient (a raw newline inside a string and an
  invalid backslash escape are accepted), and trailing siblings or prose
  are ignored with the same leniency; it returns the value and the text
  parsed, or raises `NoJsonValueError` (no JSON value) or
  `PlannerParseError` (JSON the decoder refuses).
  `extract_leading_markdown_fence` lives beside it in
  `fairlib.core.json_utils`. `read_first_json_value` is its first-value read.

- The declared keys of a tool's input are
  `fairlib.core.tool_input_schema.input_schema_keys`.

- `SimpleAgent.role_description` is a property: a value set on the agent
  (in a constructor or assigned later) wins, and unset (never set, or set
  to `None`) it reads as the agent's `_default_role_description()`. It is one
  text: the planner's
  `role_definition` (set through `apply_prompt_configuration`), the system
  message of the validator rewrite, and the description a manager sees for
  the agent as a worker when its config gives none. It reads the planner's
  `role_definition` through `capture_prompt_configuration`, or "A helpful AI
  assistant." when the planner has none, so a validator rewrite runs under
  the role the agent answered under; a planner that captures no prompt
  configuration leaves the value on the agent. `AgentFactory` (`load_agent`,
  `load_multi_agent` and the hot-reload `load_prompts_into`) loads the
  planner's `role_definition`, so `role_description` reads the loaded role
  and follows a later change to it; a loaded empty `role_definition` reads
  as "A helpful AI assistant.".
  **Migration:** a `SimpleAgent` subclass that declared `role_description` as
  a class attribute overrides `_default_role_description` instead (or sets
  `role_description` in its constructor).

- **Breaking:** `HuggingFaceAdapter` with `do_sample=False` sends every
  sampling field at its neutral value, so neither the adapter's defaults
  nor the model's `generation_config.json` reach a greedy `generate`. A
  greedy adapter declares `generation_options={"max_tokens"}`;
  `temperature`, `top_k` or `top_p` set with `do_sample=False` (in the
  constructor, the options, or a call) raise `ConfigurationError`, and
  `do_sample` must be a bool.
  **Migration:** drop sampling options from greedy adapters, or set
  `do_sample=True`; a greedy adapter's `describe_config().adapter_kwargs`
  carries no `temperature` or `top_p`.

- **Breaking:** `MCPServer` answers a tool call that fails with a typed
  fairlib error (any `FairlibError`: the tool's `ToolInvocationError`, or a
  typed refusal before the tool runs, such as a registry lookup that fails)
  with the protocol's error result (`isError: true`) carrying bounded text
  ("Error executing tool '<name>': ..."), and `MCPClient`
  raises `ToolInvocationError` for a result with `isError` set, rather than
  returning the error text as tool output.
  **Migration:** a caller that read an MCP tool's error text from its
  output catches `ToolInvocationError`.

- `build_worker_manager` reports a worker that keeps its own executor
  security manager at INFO, naming what governs it.

- `SimpleCalculatorTool` evaluates numbers through its `ast.Constant` branch
  only (Python 3.11 and later parse every number literal as
  `ast.Constant`).
- **Breaking:** an Enum member in a tool call is validated as its value (an `int` field refuses a member whose value
  is `"abc"`, and a field typed `Any` receives the member's value, not the member; a field of the Enum type still
  receives the member). A tool is refused at registration with `ConfigurationError` naming the field and the fix when
  its input schema holds an undiscriminated union of models on a recursive definition (`Field(discriminator=...)` on
  each such union), a strict field of any `Enum` type (`Field(strict=True)` or a strict model config; drop `strict` on
  that field), or a `Literal` or union tag whose value is a member of a plain `Enum` or `Flag` (write `Literal["abc"]`
  or use the Enum type). A `Literal` of a `str`/`int` Enum member and every non-strict Enum field register.
  MCP tools are not affected: their input model holds JSON scalar or `Any` fields only.
- **Breaking:** `SecurityManager` enforces the capability bag a manager stores. Its
  `check_tool_capability`, `check_path_capability`, `check_host_capability` and `check_model_capability` read
  `get_capability_bag()`: with no bag every check permits; with a bag, a resource the bag does not grant is refused
  with `CapabilityDeniedError` carrying the grant kind and the resource. Its `check_egress`
  calls `check_host_capability`. A bounded run requested inside a bounded child is refused with
  `SandboxUnavailableError` by its bounded-run methods. Migration: hand the manager a bag
  (`with_capability_bag`); a policy of your own is passed in, not subclassed.
- **Breaking:** `build_worker_manager` refuses a security manager that carries a bag when no `capability_bag` is
  given (`ConfigurationError`; pass the bag the workers run under, or `capability_bag=CapabilityBag()`, which denies
  the workers everything: a delegation under it ends the manager's run with `CapabilityAttenuationError`, since the
  worker's own model is not granted), and refuses a `capability_bag` that grants anything the manager's own bag does not
  (`CapabilityAttenuationError` naming the excess). A `WorkerAgentTool` that carries a `worker_bag` and would get no
  `parent_bag` from wiring is refused with `ConfigurationError` naming the tool, and so is one `WorkerAgentTool`
  instance reached under two different ceilings (on the roster and under another worker, or under two workers;
  the error names both delegators), or one already carrying a `parent_bag` other than the ceiling the build gives
  it, set by hand or stamped by an earlier build under another bag (a tool reused in a team under an equal bag
  builds). With no `capability_bag` a roster tool's own `parent_bag` stands; a tool nested under a delegating worker
  that carries a bag (a `parent_bag` or a `worker_bag`) is held to its delegator's child bag, and one with a
  hand-set `parent_bag` other than that is refused naming "its delegator's child bag". A security manager that is not a `SecurityManager` is refused with
  `ConfigurationError` naming its type. Every refusal of the build is raised before any tool, communicator or clone
  is changed, and a tool used outside the helper is refused when it delegates. A delegation whose child bag grants
  outside the bag of the run delegating to it (a `WorkerAgentTool` wired or changed after the build with a wider
  `parent_bag`) is refused by the binding of its child manager with `CapabilityAttenuationError` naming the tool,
  chained from the binding's refusal, before its worker runs, and ends that run.
- **Breaking:** `set_security_manager` and `security_manager_scope` hold the manager they bind to the bag of the
  manager already bound. Under a manager that carries a bag, binding a manager with no bag, `None`, or a manager
  whose bag grants outside it (`CapabilityBag.is_subset_of`) is refused with `CapabilityAttenuationError` naming both
  managers and the excess (`parent` is the bound bag, `requested` the other's or `None`), and nothing is bound;
  binding the manager already bound, binding with nothing bound, or binding under a manager with no bag is allowed.
  A refused read of either bag is the bag read's `ConfigurationError`. Every binding is held so, a delegation tool
  an adopter writes included: its worker never runs wider than the run delegating to it, and the agent loop ends
  that run with the refusal. Migration: bind a manager whose bag lies inside the bound one.
  A team built by the agent factory under `security.grants` runs its workers under that bag: the manager's executor
  checks each worker's tool name against `security.grants.tools`, so the worker names are listed there, and a nested
  worker document runs under the same settings bag, never wider.
- **Breaking:** `SimpleAgent.arun` and `ToolExecutor` run under the executor's security manager when it has one and
  under the manager of the enclosing `security_manager_scope` when it has none. When the enclosing manager carries
  a bag, the executor's manager must carry a bag inside it (`CapabilityBag.is_subset_of`, which compares tool
  grants by name or tag literally); an executor manager with no bag or a wider bag is refused with
  `CapabilityAttenuationError` naming both before any tool runs; a manager whose `get_capability_bag` answers
  anything but `None` or a `CapabilityBag`, or raises anything but a `ConfigurationError`, is refused with
  `ConfigurationError` naming it (the raised exception chained), never read as carrying no bag. Every read of a
  manager's bag in fairlib reads it so: the run, the dispatch, `build_worker_manager`, the agent factory, the model
  check and the checks `SecurityManager` implements; a `ConfigurationError` the read raises passes unchanged,
  and a `MemoryError` propagates as raised. The enclosing bag is the ceiling; input validation, isolation levels,
  `allowed_egress`, bounded-run policy and the EXTERNAL ceiling stay the executor manager's. A call refused for
  security settles in `aexecute_batch` as a failed `ToolCallResult` whose `security_refusal` is the refusal, so every
  other call of the batch still settles; `aexecute` raises it typed; `SimpleAgent.arun` raises it before any
  observation of that batch reaches the model or memory, and dispatches no further tool retry once any result of the
  turn carries it. A security refusal is a `CapabilityAttenuationError` (the executor's bag, a nested agent's
  refusal, or a worker bag wider than its parent) or the refusal of a bag read, wherever the dispatch or the tool
  read the bag (the run's start, the dispatch, the tool check, the egress check, a bounded run, a path or model check
  inside the tool), so a bag read that fails at any point of a run ends it typed; a `ConfigurationError` a tool
  raises for itself is an observation. `ToolCallResult.security_refusal` is typed
  `Optional[ConfigurationError]`. Each call of a batch refused by the dispatch's security decision carries its own
  refusal: an exact `CapabilityAttenuationError` or `ConfigurationError` is built again from its message, fields and
  cause, a subclass of `CapabilityAttenuationError` a manager raised is built as an exact
  `CapabilityAttenuationError` chained from it (so a caller routing on that type sees it whichever bag read failed),
  and any other refusal (a subclass a manager raised, whatever its constructor takes) is carried as a
  `ConfigurationError` naming its type, chained from it. A refused bag read inside the egress check is passed on as
  that refusal: no `NetworkEgressDeniedEvent` and no malformed-host warning is reported for it. A run resets the
  EXTERNAL counters of its executor's own manager only, never of an enclosing manager it inherits.
- **Breaking:** `SimpleAgent` binds its event bus on its executor's security manager when it takes the executor, so its
  `BoundedRunEvent` and `BudgetExceededEvent` reach where the agent listens; the bind replaces a bus bound on the manager
  before, and a manager shared by two agents emits on the bus of the agent that took it last. Migration: subscribe on
  `agent.events` for those events, and give each agent its own manager to keep their events apart.
- **Breaking:** a bounded child does not start a bounded child. A tool that runs its own bounded run (such as
  `CodeExecutionTool`) and is named under `limits.compute.tools` has its inner run refused with
  `SandboxUnavailableError` naming the setting.
- **Breaking:** a capability-bag path prefix or a declared path grant that would give an isolated child the
  filesystem root, the interpreter or the fairlib package, for reading or for writing, is refused with
  `ConfigurationError` before any process starts.
- **Breaking:** a scoped bounded run that exits 1 before its handshake is reported as `SandboxUnavailableError`
  naming the launcher, with its stderr quoted (bounded), whatever that stderr says.
- **Breaking:** an isolated tool runs with its declared `path_grants`. With no bag, a rooted file tool reads its
  root, and a rooted write tool or `ShellTool` also writes it (and only it). Under a bag, a tool gets the
  intersection of its declaration and the bag's path prefixes (a declared path wider than a prefix is cut to that
  prefix), and a mutating tool with a declaration writes only that intersection of its write paths; a tool that
  declares no path grants keeps the bag's prefixes as its rules. A declared path is resolved when the declaration
  is built, and a dispatch whose declared path has come to pass a link is refused with `ConfigurationError` before
  any process starts. Migration: a bag keeps the path prefixes it grants; they are the ceiling each tool's root is
  cut to.
- **Breaking:** the day ledger refuses a ledger path that is a symbolic link (an `O_NOFOLLOW` open, at construction
  and in every transaction) and a ledger file holding a negative day value (`ConfigurationError`); the ledger,
  side-file and work-queue lock files are opened without following a symbolic link. A charge or release deferred past
  the ledger wait is written to its own file in `<ledger>.deferred/` and folded into the ledger exactly once, on the
  day it was deferred for, by the next ledger transaction of any process; a folded file is removed only after the
  ledger's directory is synced. The ledger records the folded files under the key `folded` until they are removed and
  counts its writes under the key `seq`; a read of the day's spend outside the ledger lock retries when a transaction
  lands during it, and otherwise refuses on an upper bound, never a lower one, with a warning naming the ledger the
  first time it happens for that ledger path in the process and again after a read of that path is exact (the
  fallbacks between log at debug). A deferral whose file cannot be written raises `DayLedgerBusyError`, so the budget
  keeps its deltas and writes them before its next reserve; a side-file directory that is a symbolic link is refused with `ConfigurationError`.
  Migration: point `limits.budget.day_ledger_path` at the real file rather than a link.
- **Breaking:** a `Message`'s tool calls are plain JSON data, or the message is refused when it is built. A tool
  call is read by its real type: a `str` subclass as its text, any mapping as a dict, a list or tuple (a subclass
  included) as a tuple, an `int` or `float` subclass as its exact base; a set, bytes, a deque or any other object, a
  `float` that is NaN or an infinity (no JSON request carries one), a key that is not a `str`, a container that
  contains itself, and arguments nesting more than `MAX_JSON_DEPTH` containers (the strict reader's bound for a
  model's tool input) are refused with `ConfigurationError` naming the tool call and the path, so a turn no request
  could carry is refused once, when it is built, rather than on every later request. A request to a HuggingFace or
  Ollama model that declares control-token texts reads each tool call by the same walk and also refuses two keys
  that read alike once their control-token texts are made inert; that depends on the model's texts, so it is decided
  when the request is built. Migration: build tool-call arguments from str, int, finite float, bool, None, mappings
  and lists.
- **Breaking:** `sandbox_worker.collect_artifacts` returns a `CollectedArtifacts` in place of a dict of files or a str
  reason. It holds exactly one outcome, built by `CollectedArtifacts.found(files)`, `.refused(reason)` or
  `.ran_out_of_memory()`, so no collection carries files beside a refusal or beside running out of memory; `files`
  (the files by name in base64, empty unless found), `refusal` (None unless refused) and `out_of_memory` read it.
  Migration: read `.files` and `.refusal`.
- **Breaking:** the model adapter suite fails an adapter that does not override `control_token_texts`
  (row `control_token_texts_declared`), and each
  declared text in message content, names, tool-call ids and tool-call arguments never reaches the request verbatim.
  Migration: an adapter returns its model's control-token texts, or `frozenset()` when its wire carries roles as
  structure.
- **Breaking:** integer settings have upper bounds: every integer field of the settings schema (the agent's
  `max_parse_attempts`, its loop-guard thresholds and `tool_dispatch.max_tool_retries` included) is at most `2**63 -
  1`, each `security.allowed_egress` port is in 0..65535, and the seconds of `limits.compute` (`cpu_seconds`,
  `wall_seconds`, `kill_grace_seconds`, and `cpu_seconds` / `wall_seconds` under `limits.compute.tools`) and of
  `limits.shell` (`default_timeout_seconds`, `max_timeout_seconds`) at most `2**31 - 1`. The ceilings are checked at
  load and when a `ComputeBounds` is built in code; a value past its ceiling is `ConfigurationError`. A cap read from
  settings that holds an int wider than 64 bits is refused naming its width.
- **Breaking:** integer settings and arguments read by the file tools, the security manager, the executor, the
  summarizer and the cost budget are exact integers or `ConfigurationError`:
  `SecurityManager(LocalWorkspace(), external_call_ceiling=...)`, `set_external_tool_ceiling`, `limits.budget.max_external_calls`,
  the `read_file` and write-tool byte caps, `ToolExecutor(max_observation_chars=...)`, `SummarizingCompactor`'s
  `observation_snip_chars` and `max_summary_chars`, and `CostBudget(estimated_completion_tokens=...)`
  refuse a string, a float or a bool (such as `"2"`, `2.0`, `True`), a negative value and an int wider than 64 bits.
  Migration: pass an exact `int` of 0 or more.
- The test suite runs in parallel: `pytest-xdist` is in the `test` extra, and `make qa` runs the suite on
  `PYTEST_WORKERS` workers (default `auto`) and then, in a serial pass that appends to the same coverage and checks
  the floor, the tests marked `serial` (the day-ledger contention tests, which bound lock waits in wall-clock seconds
  on an idle CPU). Every test id is the same under any hash seed, so the workers collect one suite.
- The coverage floor is 93%: `COV_FAIL_UNDER` in the `Makefile`, checked by `make qa` and by the Tests workflow's
  `unit-tests` job.
- **Breaking:** a feature whose optional package is not installed raises `MissingExtraError` (an `ImportError`
  subclass) naming the fair-llm extra that installs it: constructing `OpenAIAdapter`, `AnthropicAdapter`,
  `GeminiAdapter` or `MCPServer`, or calling `MCPToolSource.add_server`, names `fair-llm[openai]`, `[anthropic]`,
  `[gemini]` or `[mcp]`;
  importing `FaissVectorStore` without numpy, `AdvancedCalculusTool` without sympy, or `DocumentProcessor` without
  pillow, python-docx, pandas or python-pptx names `[rag]`, `[math]` or `[documents]`. The top-level lazy exports
  (`from fairlib import DocumentProcessor`) raise that `MissingExtraError` unchanged. The evaluation grid imports
  without sympy; a task that names `advanced_calculus_tool` needs the `math` extra.
- `demos/mcp/demo_mcp_agent_tool_calling.py` combines a local `ToolRegistry` (`ListDirTool` and `ReadFileTool`
  rooted at `demos/`) with a Brave Search `MCPToolSource` through `add_source`, so one agent plans over
  local and MCP tools from one schema-generated catalog; it exits with status 1 when the Brave server is not
  reachable.
- Demos import public names from top-level `fairlib`, and `tests/test_demo_imports.py` holds them to it: a demo
  that imports a fairlib submodule, or a name not in `fairlib.__all__`, fails the test.

- **Breaking:** `WorkQueue`, `FileJobStore` and `JobRunner` take no `limits` keyword: `WorkQueue` and `JobRunner` read
  `settings.limits.orchestration` once, when each is built, so the orchestration caps are configured one way.
  The settings schema checks the ranges. Migration: set the caps under `limits.orchestration` in `settings.yml`, or
  build the queue and the runner inside `settings_overlay({"limits.orchestration.max_attempts": 3})`.
- `docs/VERSIONING.md`: every public name, interfaces included, is imported from top-level `fairlib`, and the
  abstract base classes the stable surface covers are the ones `fairlib.__all__` names.
- The two committee autograder demos run out of the box on built-in samples written to a temporary folder. Their
  input arguments are optional, a missing companion is a usage error, reports go to `demos/outputs/<demo>/` by
  default, and the essay demo's course-materials flag is `--course-materials`.
- Demos:
  - the committee autograder demos and the helpers they share live in `demos/autograders/`, beside `demos/mcp/`;
  - the committee autograder demos give each submission a case folder (the submission, the tests, the rubric and a
    `reviews/` folder): reviewers read it with `ReadFileTool` under plain `WorkerAgentTool` wrappers, the code runner
    runs the tests with `CodeExecutionTool(case, wall_seconds)`, the manager calls `GradeCodeFromRubricTool` /
    `GradeEssayFromRubricTool` with file paths, and each review, test report and grade is read from
    `ToolCallPostEvent.output`; no demo subclasses a fairlib class. The coding demo's tests import the code under
    test from `solution`, reports default to `demos/outputs/<name>_autograder/`, and the helpers both demos share
    live in `demos/autograders/autograder_common.py`;
  - `demo_sandboxed_edit_run.py` sets the shell timeout for its run with `settings_overlay`;
  - `demo_mcp_hostile_server.py` runs a real agent on `qwen25-14b` in each pass and prints what reached the model
    from the agent's event bus: the prompt the model read (`ModelRequestEvent.rendered`, with
    `capture_rendered_prompt=True`) and each tool observation (`ToolCallPostEvent`); the hostile server and its
    tools go by harmless names (`records`, `fetch_report`), and its flood result is 40,000 characters, sized to fit
    the model's context window; its hardened pass sets the caps and hygiene with `settings_overlay`, and
    `demos/mcp/hostile_demo_settings.yml` is removed;
  - `demo_bounded_tool_evaluation.py` asks two questions, both answered through `AdvancedCalculusTool`;
  - `demo_smarter_compaction.py` reads a turn's `Message.provenance`;
  - `demo_orchestration_layer.py` sets its caps with `settings_overlay`;
  - `demo_mcp_agent_tool_calling.py` registers the Brave tools under the `mcp` prefix
    (`mcp_brave-search_brave_web_search`), and one stateful agent answers the scripted query and the interactive
    chat;
  - `demo_advanced_calculator_calculus.py` hands symbolic input (d/dx, the integral sign) to the agent as typed, and
    the model fills the calculus tool's fields from it.
- **Breaking:** `CodeExecutionTool(root, wall_seconds)` is confined to one root directory, as the rooted file tools
  are, and its input is `{"test_file": ...}`: the path of a pytest test module relative to `root`, resolved with the
  rooted tools' rules (a path out of `root`, by `..`, an absolute path or a link, is refused with
  `ToolInvocationError`, and so is a missing path, a directory, a file in a `__pycache__` directory, and a path a
  capability bag does not grant). The tool reads every regular file of `root` in the agent's process, as
  `RunPythonTool` does (binary files included, the `__pycache__` directories left out, and a link out of `root` or to
  a directory, a broken link, a special file, a name that is not UTF-8, an unreadable file or directory, and files
  together past `limits.compute.request_bytes`, counted as the base64 text sent, or 256 MiB when that is 0, each
  refused with `ToolInvocationError` naming the path). The driver writes them as copies in the child's own run
  directory and runs pytest on the test file there as `python -m pytest <test_file>` would from `root`: the copy of
  `root` is the working directory and first on `sys.path`, so the test imports the code under test by its own module
  name and opens the files of `root` by relative path, and a `conftest.py` of `root` is used; the ini file stays
  pinned to the driver's own empty one, so an ini file of `root` is not read. In the report's `stdout` and `stderr`
  the files read by their paths relative to `root` (`solution.py:5`, `File "solution.py", line 1`), as the model names
  them to its tools: the driver rewrites the absolute path of the child's own case directory out of pytest's output, a
  traceback's and a collection error's included, and leaves other text that resembles a path as it is. The isolated
  child is never granted `root` (its `path_grants` is empty), so the code under test works on copies and cannot change
  the test file, the submission or anything else in `root`. The `student_code` module and its `temp_student_code`
  alias are removed. `wall_seconds` is required and greater than 0 (0, a negative, non-finite or non-numeric value is
  a `ConfigurationError`), the one exception to limits being off by default: a run with no wall bound never returns
  from code that loops forever. `bounded_construction()` returns `root` and `wall_seconds`. The name, the
  `code_execution` capability, the mutating side effect and `CodeTestReport` are unchanged. Migration: write the
  submission and its tests into a folder and pass it, `CodeExecutionTool(case, wall_seconds=60)`; the model then calls
  `run_code_with_tests` with `{"test_file": "test_solution.py"}` instead of the code's text, and the tests import the
  code under test by its module name (`from solution import add`) instead of from `student_code`.
- **Breaking:** `GradeCodeFromRubricTool(llm, root)` and `GradeEssayFromRubricTool(llm, root)` read every input from a
  file of `root`, their case folder, and take paths relative to it, never text: `GradeCodeInput` is `{rubric_file,
  code_file, test_results_file, static_analysis_file, logic_review_file}` and `GradeEssayInput` is `{rubric_file,
  essay_file, content_feedback_file, style_feedback_file, fact_check_results_file}`. Each path resolves with the
  rooted tools' rules, and a missing file (a review not written yet), a path out of `root`, a directory, a binary
  file, a file that is not UTF-8 text, a path a capability bag does not grant, and a file past
  `limits.files.max_read_bytes` (the read tool's own limit, applied to each file; 0, the default, reads whole files)
  are each refused with `ToolInvocationError` naming the file, before the model is called, so a grade never rests on
  part of a file; the model reads the refusal as an observation. The request the model receives
  holds the files' text in the same template. Each tool declares `root` as its read path grant; its name,
  `SideEffect.EXTERNAL`, `required_capability` (none), its egress declaration and `GradeResult` are unchanged. A
  rooted tool given no root, or one that is not an existing directory, raises `ConfigurationError` naming its class.
  Migration: write the rubric, the submission and the reviews into the case folder and pass it,
  `GradeCodeFromRubricTool(llm, case)`; the model then calls `grade_code_from_rubric` with
  `{"rubric_file": "rubric.md", "code_file": "solution.py", ...}`, and a reviewer agent writes its review to a file of
  the folder rather than passing its text.
- `EditFileTool` (`edit_file`) refuses an `old_string` the file lacks with a hint naming where it was likely meant:
  when it matches with whitespace ignored (indentation, spacing, line ends), the refusal names those lines and shows
  them exactly as the file has them, between marker lines, and how many places match that way; otherwise it shows the
  lines from the one most like `old_string`'s first line (`difflib`'s ratio of at least 0.6, the first on a tie), or
  says that no line is close. At most 12 lines of at most 200 characters each are shown, nothing is applied, and the
  hint is the same for the same file and input.
- **Breaking:** `VerificationContext` requires `output`, the field before `call_id`: a copy of the `ToolOutput` the
  tool returned (an instance of its `output_schema`), whole even when the observation is cut to the executor's cap.
  `observation` stays the text the model reads, after any post-tool hook rewrote it. A verifier that checks a tool's
  result reads `ctx.output` (for example `ctx.output.value` from `simple_calculator`) and never parses the observation;
  a mutation of `ctx.output` does not reach the value the tool returned. Migration: a test or a consumer that builds
  a `VerificationContext(...)` passes `output=` (a `TextResult(result=...)` for plain text).
- **Breaking:** `ToolCallResult` checks at construction the pairing its docstring states: a succeeded result whose
  `output` is not a `ToolOutput` and a failed result with an `output` are refused with `ConfigurationError`, so a
  `ToolExecutor` subclass cannot hand the agent a success without the value it succeeded with. Migration: a
  `ToolExecutor` subclass or a test fake that builds `ToolCallResult(succeeded=True, ...)` passes `output=` the `ToolOutput`
  the observation was rendered from (a `TextResult(result=observation)` for plain text), and a failed result passes
  none.
- **Breaking:** `SimpleCalculatorTool` (`simple_calculator`) returns a `CalculatorResult` and refuses a `bool` constant
  (`True + 1`) with its "Only numeric constants are allowed" `ToolInvocationError`, as it refuses any other
  non-number. The observation is the same text as before, `The result of '<expression>' is <value>`. Migration: code
  that read the old `TextResult` with `.result` calls `.render()` for the text, or reads `.value` for the number;
  an expression that used `True` or `False` as 1 or 0 writes the number.
- The observation of a tool call the action verifier rejects is the tool's observation followed by: `Verification
  failed: tool '<tool_name>' ran, and any change it made stands, but the application rejected its result.`, then
  `Reason: <feedback>` (the bounded feedback), then `Undo or correct it with another tool call before you answer; the
  rejected result is not an answer.` It is built by `rejected_tool_observation` in `fairlib.core.tool_observations`.
- A failed tool call's observation, `ToolInvocationError.failure_text()`, is `Error in tool '<name>': <message>
  The call did not work, and there is no result from it.` `ToolInputValidationError` and `ResourceExhaustedError`
  add their guidance (the expected input, the partial output and the bound) after that sentence. A message whose last
  non-space character is not `.`, `!` or `?` gets a period before that sentence, and its trailing whitespace is
  dropped.
- `edit_file`'s observation shows the file around the edit: `Edited <path> (<n> bytes). The file around the edit now
  reads:` followed by `EditResult.excerpt` on the next lines, so the model reads the file's new text and can copy the
  next `old_string` from it.
- The continuation prompt `ReActPlanner` sends as the last user turn after the observations is: `Compare the user's
  original request with the observations so far. If an observation shows something is still wrong, fix it with another
  tool call. If nothing is still wrong and the user's original request is done or cannot be completed, call the
  'final_answer' tool and report what the observations show.` What an observation shows is still wrong is fixed with
  another tool call, and `final_answer` comes only when nothing is still wrong and the request is done or cannot be
  completed. It states no outcome and no rule for reading an observation: each observation says what its outcome means (a
  rejection, a tool error and a pre-tool veto each say whether the tool ran and that there is no usable result).
- **Breaking:** a tool's result must be an instance of its declared `output_schema` (a subclass of it is accepted):
  `ToolExecutor` dispatch refuses any other `ToolOutput` with a
  `ToolInvocationError` naming the tool, the returned type and the declared type, as a bounded child's result
  is. A tool that declares no `ToolOutput` subclass as its `output_schema` is refused the same way. The result is
  classified by its real type, so a `__class__` that claims the declared schema does not pass. Migration: return the
  declared type, or declare the type the tool returns.
- **Breaking:** `normalize_user_input` returns a user `Message` as a copy whose metadata holds its own deep copy of every value, so the user turn `SimpleAgent` stores is equal to the caller's `Message` but not the same object, and a later edit of a container the caller holds reaches no record. Metadata that cannot be deep-copied is refused with `InvalidAgentInputError`. Migration: compare a stored user turn with `==`, not `is`.

### Fixed
- A `SimpleAgent` construction refused by any of its checks (`repeated_call_threshold`, `max_parse_attempts`, `max_tool_retries`, `perception`, `lifecycle_hooks`, `budget`, `role_description` and the planner's prompt configuration) binds nothing: its `ToolExecutor` and the executor's security manager, its planner, its session log and its budget stay unbound, so the next agent built over them with another bus is accepted. Every construction check runs before the first bind.
- `ToolRegistry` refuses with `ConfigurationError`, at registration, a tool whose `acall` cannot take `(tool_input, context)`, where it was admitted and every dispatch failed. `validate_tool_declarations` runs the check (`acall_refusal`), and the tool conformance suite's `acall_signature` row refuses in the same words.
- `MCPClient.call_tool` reads a result's content as a list, and a content block as text or media, by its real type only, so a block whose `__class__` claims to be `TextContent`, `ImageContent` or `AudioContent` is named by its type and size, not read.
- `SessionLog.open` refuses with `ConfigurationError`, naming the store's `read`, a store whose `read` answers anything but a tuple, where a raw `TypeError` escaped.
- A stream filter whose `feed` or `finish` returns a coroutine is refused with the coroutine closed, so no "never awaited" warning follows the refusal.
- With `logging.safe_logs` on, a Mapping log argument that raises while it is rebuilt renders as `<unrenderable TYPE>`, and as `<unrenderable object>` when its type's `__name__` raises, so a hostile metaclass never breaks the log call.
- `PromptBuilder.build_message_list` takes the last history entry as the request when it is the conversation's own user turn with the request's text, whatever its importance, metadata or media, so a pinned or tagged request reaches the model once, as stored, keeping its `importance`, and a user turn's images reach the model at step 0. A framework-written turn (one with a `provenance`) with the same text is never taken for it.
- `ToolExecutor.refresh_tools` in a task that outlives its run refuses with `ConfigurationError`, and the run's tool view stays empty: once a run ends, no source is read for it again.
- A `WorkerAgentTool`'s delegation lock is one per worker agent and event loop, so a worker kept across two `asyncio.run` calls serializes its delegations on each loop, and threads running loops of their own share it.
- An `MCPToolSource` kept across two `asyncio.run` calls serializes its discoveries and removals on each loop: its lock is one per event loop, and none is awaited on a loop it is not bound to.
- A shared library the memory bound would not let map, at either level, reads the memory bound (`ResourceBoundExceededError`, `Bound.MEMORY`). The worker reads the dynamic loader's `ImportError` as exhaustion under a memory bound only, for fairlib's own import, the entry point's module and the entry point's body; with no memory bound the same text stays the failure of the install or the module. The loader's `ImportError` holds a `path` and its words name the shared object refused, the extension or a library it links; an `ImportError` holding those words without a `path`, or with no shared object named before them, a tool's own included, reads as what it is, and one with both reads as the bound whoever raised it. A library on a noexec mount gives the loader the same words, so under a memory bound it reads as the bound too.
- A bounded child under a file size bound writes no bytecode file, since the bound cuts a write past it short with no error and a short `.pyc` would break every later import of its module.
- `MCPToolSource` discovery holds one lock across a server's list, build and swap, and `remove_server` takes the
  same lock, so concurrent `discover_tools()` calls or a concurrent `remove_server` leave each server exactly one owned
  set of tools within `max_tools_per_server`, and no tool of a removed server stays registered.
- `HuggingFaceAdapter` decodes every reply (`ainvoke`, a `response_schema` call, `astream`) with the tokenizer's own `clean_up_tokenization_spaces`, so a Qwen2.5 reply holding `' '` or `a != b` reaches the caller as the model wrote it, not as `''` or `a!= b`.
- `edit_file` and `grep` number a file's lines as `read_file` does, ending a line wherever `str.splitlines` ends
  one: a form feed, a vertical tab, the separators `\x1c` to `\x1e`, `\x85`, `\u2028` and `\u2029` start a line as a
  newline does. A line number in an applied edit, its shift note, a no-op or ambiguity refusal, or a grep match is the
  `start_line` that reads that line.
- `edit_file` keeps the line ends of a file whose line ends are all CRLF: it matches the edit on the file's text with
  LF line ends, reads CRLF in `old_string` and `new_string` as LF too, and writes the file back with CRLF on every
  line, the edited lines included. The result, its line numbers and every refusal read as they do for the same file
  with LF line ends, and `bytes_written` counts the CRLF bytes written. Any other file is read with each CR or CRLF
  line end as LF and written so; `replace_file` writes its `content` as given.
- A bounded run that reaches its memory bound on Python 3.11 is the memory bound (`ResourceExhaustedError` with
  `Bound.MEMORY` at a tool boundary) also when the interpreter raises `SystemError` in place of `MemoryError`
  because it cannot map a new frame ("error return without exception set"). Under a memory bound a bounded child
  holds its own `/proc/self/status` open, close-on-exec, from before the handshake; a `SystemError` of exactly that
  type at any step is the memory status when the kernel's peak address space (`VmPeak`) came within 1 MiB of the
  bound. Below it, with no memory bound, for a subclass, and in an isolated child (which reads no `/proc`), it is
  reported as raised.
- No file of the locked environment is installed by two distributions: typer-slim, which shipped typer's own
  files, is not in it. `tests/test_installed_distributions.py` holds whichever environment the suite runs in to
  that, an identical empty namespace file (the `nvidia` stubs) excepted.
- The `glob` tool and the `grep` tool's `glob` filter refuse a pattern in which `**` is part of a path component
  (`src**/*.py`, a comma-joined `**/*.md,**/*.txt`) with the `ToolInvocationError` naming a valid glob on every
  Python. The rule is the tools' own, not pathlib's, which accepts such a pattern on Python 3.13 and later.
- The sandbox's confinement module loads without a ctypes `DeprecationWarning` on Python 3.14: the packed
  Landlock path-beneath structure names its layout, and its twelve-byte image is unchanged on every Python.
- JSON a model wrote that breaks inside nesting deeper than `MAX_JSON_DEPTH` (256) is refused with the
  `PlannerParseError` "JSON nesting too deep to parse safely." on every Python, by every reader of the one decoder
  (`safe_json_loads`, `read_first_json_value`, `read_leading_json`, `read_json_strict`, the tool-input and grading
  reads). The depth is measured from the text the decoder read before it stopped, brackets inside strings not
  counted, so it does not depend on the interpreter's recursion limit, which Python 3.14's decoder does not reach
  on such text.
- The dash-punctuation table behind the compaction banner check is Unicode 16's Pd category (it adds U+10D6E GARAY
  HYPHEN), the same on every Python whatever Unicode version its `unicodedata` carries.
- A bounded or isolated child marks every descriptor above 2 close-on-exec before its entry point is imported, so a
  program the entry point starts inherits only descriptors 0, 1 and 2, on every Python. A library may hold a
  descriptor it opened without close-on-exec (libffi before 3.5.2, which Python 3.14 initializes when ctypes is
  imported, keeps the interpreter file open). The child marks them with `close_range`, or by walking
  `/proc/self/fd` when that call is refused or the confinement module did not load. A child that can do neither
  refuses the run with `SandboxUnavailableError` (`available` empty) at `BOUNDED` and at `ISOLATED`; a `BOUNDED`
  run on such a host raises `SandboxUnavailableError` where a failed child raises `SandboxWorkerError`. The worker
  protocol is version 10, with the `seal_failed` status (exit code 72).
- `CostBudget.reserved_usd` is exactly 0 once every reservation has been settled or released, whatever order the
  reservations come back in.
- `OllamaAdapter`'s HTTP clients carry no connection cap. Its clients verify with one TLS context built once per
  process, as `LoadBalancerAdapter`'s do.
- A Gemini or Anthropic stream that fails, or stalls past the per-chunk deadline, after the provider reported usage
  is charged that usage once. An Anthropic stream whose usage snapshot cannot be read logs the failure's type at
  DEBUG.
- `OllamaAdapter` and `LoadBalancerAdapter` called from several event loops at once on one instance hand each call
  a client bound to its own loop, and a client replaced for another loop is closed on its own loop once no call
  holds it. When building the new client fails, the client it would replace stays the
  adapter's client, open and bound to its own loop.
- The dispatch scans every tool input with the input screen of the effective security manager, the executor's own
  or an enclosing scope's, whatever the manager's truth value: a manager that reads as False (one defining
  `__len__` or `__bool__`) has each input scanned before the tool runs.
- A work-queue job file whose `restart_backoff_seconds` is an int too large for a float is quarantined like any
  other malformed job file, so `claim`, `list_jobs` and `get` go on past it.
- `write_text_atomic` sets a replaced file's mode on the temporary file before any data is written, so the text is
  never readable more widely than the file it replaces, and a failure to remove the temporary file never hides the
  write's own error.
- A record ABC's read member declared as `X | None` is checked as optional, and one declared as a union of two
  non-None types is refused with `ConfigurationError` naming it.
- `Message.to_dict` returns each tool call as JSON data (its lists as lists), so a stored turn whose tool call
  holds a list saves as strict JSON.
- A completed job whose final session save fails keeps its answer and completes succeeded; the save failure is
  logged and recorded on the job.
- Load-balancer and document-processor error text is bounded.
- A lone surrogate in a thought or a tool name is refused as a parse error, and the key-value final-answer stream
  filter does work linear in the text it is fed.
- The agent-config export renders a malformed planner capture's own exception through `exception_text` (bounded,
  read through the exception's real type).
- `optional_int` returns exactly `int` for an int subclass value such as an `IntEnum` member.
  `ToolExecutor` classifies a tool's result by its real type and names one that is not a
  `ToolOutput` by that type, never through the result's own methods.
- A final answer whose text holds a lone surrogate is refused as a parse error. The refusal names the unpaired
  surrogate escape as its cause and quotes nothing from the reply, so the retry knows what to change.

- The planner and both final-answer stream filters read the final_answer name with one predicate, an exact match:
  `KVFinalAnswerStreamFilter` streams a key-value turn only when its tool name is exactly `final_answer`, so a turn
  naming `Final_Answer`, which a key-value `ReActPlanner` reads as a call to that tool, streams nothing.

- The isolated child reads the system library directory the interpreter's
  dynamic loader lies in, with its twin across `/usr`, so a standalone
  interpreter such as setup-python's or uv's imports fairlib in the child:
  an extension module loads `libgcc_s.so.1` from that directory. The
  directory must lie in a system library tree and pass the read-root
  refusal; `/` and `/usr` are never granted whole. The loader must be an
  absolute path that resolves to a regular file; a loader that names a
  directory, nothing, or a relative path grants no directory; a declared
  program with such a loader is refused with the reason. The ELF loader
  reader and the loader-directory rule live in `confinement`, shared with
  the declared-program grant of `bounded_runner`. The selftest entry point
  `load_library` reports whether the child can load a shared library.
  When the loader's directory cannot be granted (a loader outside the
  system library trees, as on NixOS or Guix, a directory the read roots
  refuse, or a loader that is not a file), the run is not refused: the child
  states the reason in its handshake, and the parent names it, bounded, on a
  raised `ImportError`, `ModuleNotFoundError` or `OSError`, on the
  `not_importable` status, and on every `internal` status, a failure of the
  child itself with fairlib's own import among them. A run that completes,
  any other raise or status, and a run whose grant takes carry no note. The
  note is bounded on its own, apart from the cut of the child's text.
  `confinement.interpreter_loader_refusal` gives the reason from the same
  answer `library_paths` grants from.

- `ToolExecutor.aexecute_batch` schedules a call whose registry lookup raises
  any exception as MUTATING; the lookup's failure is that call's typed failed
  result inside the batch, and the other calls run. KeyboardInterrupt and
  SystemExit propagate. `ToolExecutor.aexecute` raises such a failure as a
  `ToolInvocationError` wrapping the registry's error, like every other
  dispatch-path failure. Every lookup failure quotes the tool name bounded,
  in the message and as the error's `tool_name`; a `ToolInvocationError`
  from the lookup keeps its kind, and an untyped one is logged once as a
  registry defect naming the registry's type and the exception's type.

- `ChatModel` refuses with `ConfigurationError` a message whose read raises
  anything other than a fairlib error, naming the adapter class and the
  exception's type and text; a fairlib error from the read passes unchanged.

- A validator-approved rewrite is stored with the usage of the model call
  that wrote it, on the one-shot and the streaming rewrite path.

- `SummarizingCompactor` measures a message list by the messages it holds: a
  token estimate is cached per message for one pass, never a list's result
  under the list's address, so a cheap snip that brings the history under
  budget always emits `MemorySummarizedEvent`.

- The message-role contract refuses two `tool_calls` entries sharing one id
  and a second answer to one entry; a `tool_calls` entry holding a container
  that contains itself is a `ConfigurationError`, not a raw `RecursionError`.
  Every `httpx` failure on the `OllamaAdapter` show, chat and stream calls
  is a `DegradedResponse`. A single `stop` string reaches Anthropic, Gemini
  and Ollama as a one-entry list. `bind_event_bus`
  refuses a bus without a callable `emit`, and binding is thread-safe. A
  session record with a negative version is refused. An agent `arun` that
  takes `generation_options` by position runs in its scope, and one that
  takes `**kwargs` is handed the keyword only when the caller passed it. A
  HuggingFace chat template's error text is bounded in the refusal.

- Dependencies: `sentence-transformers` 5.6.0 (CVE-2026-68770), relocked with
  `requirements.txt` regenerated. CVE-2026-80047 in `transformers` 5.1.0 has no
  fixed release; it is held in the dated pip-audit baseline beside the other
  `transformers` 5.1.0 entries until one ships.

- Dependencies: `urllib3` 2.8.0 (CVE-2026-97687, CVE-2026-97689) and
  `pyjwt[crypto]` 2.15.1 (CVE-2026-101918), relocked with `requirements.txt`
  regenerated; the pip-audit baseline carries no `urllib3` 2.5.0 entry, and
  `make qa-security` is green.

- `SimpleCalculatorTool` raises `ToolInvocationError` for arithmetic it
  cannot do (`10 / 0`), never an untyped `ZeroDivisionError`.

- `scripts/pip_audit_baseline.py` (`make qa-security`) fails on an ignore id
  that pip-audit no longer reports (by id or alias), on a malformed
  `expires=` value and on a second `expires=` on one line; the semgrep yaml
  rule also flags `yaml.load_all`, `unsafe_load`, `full_load` and their
  `_all` forms.

- `ToolCallRetryEvent` is exported from `fairlib.core.events` (`__all__`).

- A recursive type alias (`TypeAliasType("Nested", List[Union[int,
  "Nested"]])`) in a tool input renders: the catalog and every refusal
  hint name the alias where it recurs.

- An integer-keyed map is called through `MCPServer`: its published
  `propertyNames` is standard JSON Schema, so the MCP SDK's argument check
  takes plain-integer keys.

- An open-bag MCP tool's undeclared-key refusal hint lists the keys the
  server's schema declares.

- `HuggingFaceAdapter` counts a reply's completion tokens as the ids the
  generation produced (the sequence generate built, minus the prompt), not by
  re-tokenizing the reply text, and counts the prompt the way generate
  reads it. A reply the output budget cut on a whitespace token
  reports `DoneReason.LENGTH`; a reply whose last generated id is an
  end-of-sequence id stopped on its own and reports `DoneReason.STOP` even
  at the budget (`usage_from_local_counts(ended_on_its_own=...)`). A
  generation whose ids were not observed reports no completion count and no
  stop reason.

- An MCP tool property whose name pydantic reserves for the model itself
  (`model_config`, `schema`, a `model_` or leading-underscore name) becomes
  a positional field (`field_0`) that keeps the raw name as its alias, so
  the synthesized schema declares it and the wire key reaches the server.

- The conformance `catalog_from_schema` check requires the renderer's own
  field lines (`render_schema_fields`) whole and in order in the tool's
  catalog entry. The renderer names each field by its wire key, so a tool
  whose schema validates a field only by its alias conforms.
- `CodeExecutionTool`: for a MemoryError raised while pytest ran (no memory
  bound), the report's stderr carries the tail of pytest's report, where
  its summary is, cut once to fit the report's 4000-character limit.

- The tool conformance check `typed_failure` judges the tool's own raise
  whenever the dispatch policy runs the tool in-process, a declared
  isolation level included, so a tool that raises
  `ToolInvocationError(...) from exc` passes; a tool that runs in a child
  is still judged through the executor by the type it raised there.
- A standard file tool (and `ShellTool`) given a root that holds a NUL byte
  raises `ConfigurationError` at construction.
- The committee autograder demos print each seat's subtask and report, the
  grade, a planner parse error's raw output and the manager's final answer
  whole; they label submissions by their position in the batch
  ("Submission 1", "Essay 1"), and the essay demo's delegation example names
  only the seats that are registered (no `fact_checker` without
  `--materials`). The agentic-search, sandboxed-edit, typed-registry,
  bounded-evaluation, config-export, trace-export, MCP tool-calling,
  smarter-compaction and tool-catalog demos print tool observations whole,
  and the research-team demo prints each delegation's subtask.

- `ReActPlanner.render_step` renders a final answer as its
  `{"text": "..."}` input in every configuration, so the rendered turn reads
  back to the same text whatever the answer holds; a key-value planner on the
  text path renders an object tool_input in the key-value form as one JSON
  object on one line when its thought is equal to its strip and holds no line
  the parser reads as a format label, and the turn in the JSON form otherwise.
- `format_report` reads the grade with `safe_json_loads`: a grade holding a
  LaTeX escape is read, and a repeated key, deep nesting or an over-long
  number degrades to the "Could not parse the final AI evaluation" report.

- A key-value `ReActPlanner` reads a key-value final answer's body, everything after `tool_input:` through the end of
  the response, as one `{"text": "..."}` object, and `KVFinalAnswerStreamFilter` streams that object's text.
- `ReActPlanner`'s continuation prompt states no outcome of its own, in
  every configuration. It says an observation reporting an error or a
  failed check is not a success, allows final_answer only when the
  observations show everything the request asks for, reported as the
  observations show it, and asks for the next remaining step without
  checks the user did not ask for.

- Multi-agent teams loaded with `AgentFactory.load_multi` /
  `from_multi_document` (and any `build_worker_manager` call given a
  security manager that carries no bag and no capability bag) run every
  worker's own model call. A worker executor carries the fail-closed empty
  bag between delegations only when a bag governs it (`capability_bag` is
  given or the worker tool has a `parent_bag`); with no bag configured
  anywhere, the propagated manager enforces none. Bagged teams are unchanged: default deny
  between delegations, the attenuated child bag during one.
- `AgentRunTrace.steps` holds step-less events (`ModelInvocationEvent`, model
  stream start and end, `BoundedRunEvent`, `MemorySummarizedEvent`): each goes
  to the step open at its sequence (the latest `AgentStepEvent` before it;
  after the last one, the last step). Events recorded before the first step
  are in `AgentRunTrace.before_first_step`. The flat `events` list is
  unchanged.

- A `SummarizingCompactor` compaction between the steps of a turn keeps the
  request being answered verbatim, so the planner reads the question in
  progress rather than an earlier one (the defect answered the second
  question of `demos/events/demo_event_bus.py` with the first one's result).
  `demo_event_bus.py` runs an 8-message window with a 3-message tail.
- `JobRunner.run_one` completes a succeeded job with the answer
  `arun` returned, and `demos/persistence/demo_orchestration_layer.py` reads it from the
  job record and `JobCompletedEvent`.
- The validator rewrite asks for only the rewritten answer: its request
  states the rejection reason and asks the model not to mention the
  previous response, the reason or the request; it carries no framing
  sentence a model could narrate back into the answer.
- An `MCPClient` connect failure names its real cause: each leaf of the
  transport's exception group and the root of its cause chain, bounded; the `MCPError` chains
  the original error. The cause walk never truth-tests an exception, so
  one whose `__bool__` raises is still followed.
- Every observation in the agent loop logs at INFO, a failed tool call's
  and an action-verifier rejection's included: each is a handled outcome
  the model reads as feedback, and `ToolCallPostEvent` or
  `ActionVerificationEvent` carries it. An untyped exception (not a
  `FairlibError`) on a dispatch is a defect, and `ToolExecutor` logs it once
  at ERROR with its traceback where it wraps it into `ToolInvocationError`:
  one the tool raises where the tool runs, and one raised around it (a
  security-manager hook, an egress check) where the call's result is built,
  naming the dispatch.
- `GrepTool` refuses a `glob` that pathlib refuses (such as
  `**/*.md,**/*.txt`) with `ToolInvocationError`, where pathlib's
  `ValueError` escaped the tool; `GlobTool` refuses a bad pattern the same
  way. The error names the glob and says what a valid one is: one relative
  pattern in which `**` stands alone as a path component, one pattern per
  call.
- The committee autograder demos
  (`demos/autograders/demo_committee_of_agents_{coding,essay}_autograder.py`) state a
  score only from a grade the grading tool returned: after a grading error
  the manager calls the tool once more, and if it fails again it answers
  that no grade was produced.

- Rooted file tools refuse a path holding a NUL byte with `ToolInputValidationError`, a capability grant holding one
  with `ConfigurationError`; `GlobTool` and `GrepTool` refuse a `..` or absolute pattern before reading the
  filesystem; `GrepTool` reads no file a symbolic link inside a granted prefix points outside it.
- A missing path names the tool's root and the root-relative rule; an isolated shell command that is not runnable
  (exit 126) names the runnable programs, taken from the tool's declaration.
- Exception text that fairlib renders from a caught exception (tool `raw_output`, error messages, log records) is
  bounded and rendered from the exception's real type; a file tool's failed read or write reports the system's
  message for the error number, never the host path the exception holds.
- The tool conformance check `catalog_from_schema` passes tools with formatted or constrained string fields.
- Glob results with equal modification times come back in path order.
- The sandbox worker signals its process group by its id.
- A bound too large for the kernel call that applies it (`setrlimit` for the CPU, memory and file-size bounds,
  `setitimer` for the wall clock) is reported by the sandbox worker as the `confinement_failed` status naming that
  bound, never as an internal failure.
- A malformed work-queue claim marker (not valid UTF-8, not one JSON object, nested too deep, a number too long
  to read, a `worker_id` or `lease_token` that is not text) or one that is a symbolic link refuses that job's
  release, completion or renewal with `ConfigurationError` naming the marker; other jobs are unaffected, and once
  the lease runs out the job is reclaimed and its marker rewritten. A missing marker still reads as no marker.
- Control-token text in message content, names, tool-call ids and tool-call arguments (every string at any depth,
  keys included, a `str` subclass read as its text, inside any mapping, list or tuple) reaches HuggingFace and
  Ollama models as text, never as a turn, tool-call or tool-result token: the model's control tokens, the added
  tokens its chat template uses, and every added token of a model the server formats with a built-in renderer. An
  ASCII space is written after the first character of every occurrence of every such text, nested and overlapping
  ones included, in one pass, so no declared text reaches the model verbatim; text holding none is sent byte for
  byte. A declared text of fewer than two characters, or holding a whitespace character, is refused with
  `ConfigurationError` naming the adapter: under that rule one pass leaves no declared text, and a text that still
  holds one after it is refused with `ConfigurationError` rather than sent. The HuggingFace transcript of a
  tokenizer with no chat template is built from the same neutralized messages. The declared texts are compiled once
  per declared value, so an adapter that returns a fresh equal set on every call costs no recompilation, and they
  are compiled as a prefix tree, so the cost at each position of a text follows how many declared texts share the
  prefix found there, not how many are declared (a megabyte under a thousand-text vocabulary is neutralized in
  hundredths of a second, prose and text dense in `<` alike), except a declaration whose tree would nest deeper than
  64 branches, which is compiled as one flat alternation whose cost grows with the number of declared texts.
- The sandbox liveness pids file is written atomically: a caller polling it reads the earlier file or the whole
  list, never part of one.
- Memory exhaustion while collecting artifacts is reported as memory: under a memory bound, a child that runs out
  of memory opening or reading its working directory or a file in it answers the memory status, and a file it could
  not read for lack of memory is never an OK result without it (the file is still named on its
  standard error). `sandbox_worker.collect_artifacts(..., memory_bound=True)` reports such a collection with
  `out_of_memory` True.
- A cross-process lock file (the day ledger's, the work queue's) is closed when its wait ends by any exception, an
  interrupt included, so no descriptor is left open.
- Worker security-manager clones publish `BoundedRunEvent` and `BudgetExceededEvent` on the manager's bus.
- A model-capability denial publishes one `CapabilityDeniedEvent` on every bus bound to the model, inside or outside
  an agent run; a registry lookup that raises `CapabilityDeniedError` publishes one too.
- `uv.lock` and `requirements.txt` pin `pypika` at 0.51.1, which ships a wheel and installs on Python 3.14.
- `make package-smoke` runs the isolation escape suite from a scratch directory holding it and the test modules it imports at their relative paths, with no import rewritten, and a row in `tests/test_ci_policy.py` fails when the suite imports a module under `tests` the recipe does not copy.
- `arun_cell` refuses an output directory that is a link loop, or lies beneath one, with a `ConfigurationError` saying the cell directory does not resolve, on every Python.
- The `gemini` extra requires `google-genai>=1.50.1`, the first release that takes the httpx client `GeminiAdapter` builds, sends one request per call through it and keeps no spent connection per event loop. Migration: an environment below it upgrades.
- `exact_isinstance` lets a `RecursionError` through, so `read_only_containers` and `plain_containers` refuse a value that holds itself or nests too deep at every stack depth on every Python.
- A silent `SystemError` in an isolated child reads as the memory status when the child still has no room left under its memory bound as the failure is read, on every Python.
- A tool input schema reads alike across the declared pydantic range: from pydantic 2.14 a `Deque` field is accepted and a `NamedTuple`, `OrderedDict` or `Counter` field is refused, as they are below it.
- `uv.lock` clears the pip-audit findings that have a fixed release: pillow 13.0.0, filelock 4.2.11, protobuf 7.36.2, pyasn1 0.6.5, opentelemetry 1.45.2, certifi 2026.10.23, msgpack 1.2.4, oauthlib 4.0.1, setuptools 84.2.1 (the build backend) and uv 0.13.9. `requirements.txt` and `build-constraints.txt` are regenerated from it. The audit ignore list keeps only the torch ids (torch stays on its CUDA 12 line) and the chromadb ids (no fixed release).
- Importing `fairlib.modules.security.sandbox_selftest` imports neither ctypes nor the confinement module, so it opens no libffi descriptor, and its `report_environment` states the access mode, name count and permission bits of each regular file the child holds.

### Removed
- `SimpleAgent`'s rewrite of a tool result whose observation is None or not a str is removed. `ToolExecutor` gives every result a str observation, and it fails a tool that renders anything else with a typed `ToolInvocationError`.
- The tool retry's guards are removed: the wrap of an untyped `aexecute_batch` raise in `ConfigurationError`, the result-count check and the refusal of a call that names no call id. A retry raises what the executor raises, as the step's first dispatch does. The executor returns one result per call, and the agent mints every call id before dispatch.
- Action verification's refusal of a succeeded outcome without a `ToolOutput` is removed. `ToolCallResult` refuses a succeeded result without one at construction.
- `demos/getting_started/demo_settings.py` is removed. Where settings come from stays documented in `fairlib/config/settings.yml`, and `settings_overlay` is shown in the demos that use it.
- **Breaking:** `fairlib.modules.planning.example_turns` (`json_example_turns`, `strip_assistant_labels`) and `key_value_blocks` (`fairlib.modules.planning.key_value_reply`) are removed, as only text examples read them. Migration: none; an example is structured and the planner renders its turns.
- **Breaking:** the pre-tool hook point is removed: `pre_tool`, `PreToolHookContext`, `HookResult.modify_tool_input` and `LifecycleHookPoint.PRE_TOOL`. Migration: an `Authorizer` decides whether a call runs and with what input (`Deny`, `Allow(arguments=)`), on `SecurityManager(authorizers=)` or for one run as `arun(authorizers=)`.
- **Breaking:** the request rewrite is removed: `HookResult.modify_request` and `override_request`. Migration: a `Perception` turns the caller's input into the user turn, and a `ContextProvider` adds to what each request sends.
- **Breaking:** the post-tool veto is removed. Migration: an `Authorizer` refuses a call before it runs, and an `ActionVerifier` rejects a result.
- **Breaking:** `AbstractLifecycleHooks`, `CallableLifecycleHooks`, `HookResult`, `registered_points`, `LifecycleHookRunner`, `LifecycleHookPointSpec` with its spec table, `serialize_hook_audit_value` and the warning for a hooks object that registers no point are removed. The runner is private to `modules/agent/hooks.py`. Migration: pass `LifecycleHooks(pre_model=, post_tool=)`, each an async callable or None, in place of a hooks object, and prove each hook with `PreModelHookCase` or `PostToolHookCase`.
- **Breaking:** `AbstractMemory`, `WorkingMemory` and `SummarizingMemory` are gone, with their root names, `fairlib.modules.memory.base` and `fairlib.modules.memory.summarization`, and a memory's sync `add_message`, `get_history`, `clear`, `stored_history` and `replace_history` with them: an agent's session is its `SessionLog`, a `Compactor` bounds what the model reads of it, and `agent.transcript.messages` is that view. Migration: `WorkingMemory(max_size=n)` is `SimpleAgent(..., compactor=WindowCompactor(max_size=n))`, `SummarizingMemory(llm, ...)` is `compactor=SummarizingCompactor(llm, ...)` with the same keywords but `events=`, since the agent binds its own bus, a session kept across processes is `session_log=await SessionLog.open(store, session_id)`, a read of the history is `agent.transcript.messages`, an added message is `await agent.session_log.append([Commit(kind, message)])` and `clear` is `await agent.session_log.reset()`.
- **Breaking:** `AbstractWorkQueue` and its `bind_event_bus`, `confirm_claim` and the queue members on the contract. Migration: implement `AbstractJobStore` and drive it with `WorkQueue`; in place of `confirm_claim`, call `WorkQueue.renew`, which raises `LeaseLostError` for a claim that is not live.
- **Breaking:** `MinimalWorkQueue` and `minimal_lease_expiry` (`fairlib.conformance.partners`). Migration: use `WorkQueue(MinimalJobStore())`; a test that expires a lease moves the queue's clock.
- **Breaking:** `fairlib.modules.orchestration.limits` (`orchestration_limits`, `backoff_for_attempt`). Migration: `WorkQueue` reads `settings.limits.orchestration` when it is built and writes each restart's backoff on the record as `restart_backoff_seconds`; read it there.
- **Breaking:** `FileWorkQueue` and its module `fairlib.modules.orchestration.queue`, with its `pending/`, `claimed/`, `waiting/` and `done/` folders, its claim markers and its `.queue.lock`. `FileJobStore` reads `<root>/jobs/` alone, so a queue directory written before is not read. Migration: build `WorkQueue(FileJobStore(root))`, bind the bus with `WorkQueue.bind_event_bus(bus)` and pass `FileJobStore(root, events=bus)` for `JobQuarantinedEvent`; the jobs of an older directory stay as JSON files in its folders, to finish or enqueue again by hand.
- **Breaking:** `CheckpointWorkRunner` and its module `fairlib.modules.orchestration.runner`. Migration: build `JobRunner(queue, worker_id=, sessions=)` (`fairlib` or `fairlib.modules.orchestration`, module `job_runner`) over a `WorkQueue`; it refuses any other queue with `ConfigurationError`, checks its fresh claim with `WorkQueue.renew` where the old runner called `confirm_claim`, and waits the claimed record's `restart_backoff_seconds` rather than working a backoff out itself.
- **Breaking:** `WorkQueueCase` and the module `fairlib.conformance.work_queues` leave `fairlib.conformance` and the package root, and `check_conformance` takes the case no more. Migration: prove a job store with `check_conformance(JobStoreCase(make=...))`; `expire` and `max_attempts` have no place in it, since the store keeps no clock and no ceiling, and the queue rows (claim, lease, release, dead-letter, park, resume, events) are `WorkQueue`'s own, tested by fairlib over `MinimalJobStore`.
- **Breaking:** `AbstractArtifactReGrounder` and `PathArtifactReGrounder` (`fairlib.modules.memory.artifact_re_grounding`) are gone, with `SummarizingCompactor(artifact_re_grounder=)`: a compactor adds no file text, and its view keeps no re-grounded message. Migration: pass `FileContextProvider(paths, max_chars_per_file=, root=)` in `SimpleAgent(context_providers=)`; it reads the files for every model request, not only after a compaction, its messages are never stored or pinned, and a file it cannot read fails the run where the re-grounder skipped it. An application's own re-grounder becomes a `ContextProvider` whose `async provide(view, request)` returns its messages.
- **Breaking:** `ModelStreamEndEvent.usage`. What a stream was charged is on the `ModelInvocationEvent` the model publishes for the call, under the same `request_digest`. Migration: bind the model to the bus (`model.bind_event_bus(bus)`, as an agent does for its run) and read `ModelInvocationEvent.usage`.
- **Breaking:** `ModelStreamStartEvent.reply_format` and `consume_model_stream(reply_format=)`. `ReplyFormat` names a planner's wire format and says nothing about streams. Migration: pass the planner's filter as `consume_model_stream(stream_filter=planner.stream_filter())`, and read `ModelStreamAnswerEvent` instead of building a filter from the start event.
- **Breaking:** `final_answer_stream_filter` (`modules/planning/streaming.py`, and its root name). Migration: a consumer subscribes to `ModelStreamAnswerEvent`; code that needs a planner's filter calls `planner.stream_filter()`.
- **Breaking:** `KEY_VALUE_LABELS` and `fold_label_case` in `core/types.py`; the key-value labels and their case fold are `modules/planning/key_value_reply.py`'s own. Migration: a key-value reader of your own imports them from there.
- **Breaking:** `ReActPlanner.invalidate_prompt_cache()`, with the planner's prepared-prompt and action-schema caches. Migration: delete the call; an edit to the builder or a tool reaches the next call.
- **Breaking:** `PlannerParseError.missing_labels` and `PlannerParseErrorEvent.missing_labels`. Migration: the error's message, also the correction the model reads, names the lines a near-miss omitted.
- **Breaking:** `AbstractPlanner.plan` and `ReActPlanner.plan`, the sync twins of `aplan`. Migration: `await planner.aplan(...)`, or `asyncio.run(planner.aplan(...))` from sync code.
- **Breaking:** `SummarizationReason` (`core/events.py`, a root name) and `MemorySummarizedEvent`'s `kept`, `summary` and `reason`. Migration: the event's `messages` hold the summary, `cause` names the change and `compactor_id` the compactor; a failure is `CompactionFailedEvent`.
- **Breaking:** `JsonSessionStore`, `SessionRecord`, `AgentCheckpoint`, `AbstractCheckpoint`, `AbstractSessionRecord`, `AbstractSessionRecordStore`, `recover_interrupted_sessions`, `save_agent`, `restore_agent` (`core/session.py`, `core/checkpoint.py`, `core/interfaces/checkpoint.py` and `core/interfaces/_read_members.py` are gone), `SimpleAgent.checkpoints`, `replace_checkpoints`, `save_state` and `load_state`, and the old `SessionRegistry` members `register`, `get`, `unregister`, `persist`, `recover` and `list_active`. A log persists as it appends: `session_log.position` and `await session_log.rewind(position)` replace a checkpoint, `await SessionLog.open(store, session_id)` over a `FileSessionStore` or `SqliteSessionStore` replaces a save and a restore, and `SessionRegistry(store)` reads status and metadata and recovers interrupted sessions over that store. Migration: `agent.save_state()` becomes `position = agent.session_log.position`; `agent.load_state(checkpoint)` becomes `await agent.session_log.rewind(position)`; `store.save_agent(id, agent)` and `store.restore_agent(id, agent)` become `SimpleAgent(..., session_log=await SessionLog.open(store, id))`; `store.recover_interrupted_sessions()` becomes `await SessionRegistry(store).recover_interrupted()`; `record.metadata` becomes `await registry.metadata(id)` after `await registry.annotate(id, metadata)`.
- `typing-extensions` is a `test` extra, not a base dependency: nothing fairlib imports at runtime reads it, and the tests that do install it through `[test]`.
- **Breaking:** `SecurityManager` takes no `patterns` argument and has no `validation_patterns` or `validate_input`; `input_screen` follows the workspace as a keyword. Migration: a custom pattern list becomes an `InputScreen`, a short async function returning `Verdict.reject(reason)` on a match and `Verdict.approve()` otherwise, passed as `SecurityManager(workspace, input_screen=screen)`; a subclass that overrode `validate_input` passes that screen instead; a caller of `validate_input(text)` reads `(await default_input_screen(text)).approved`, or awaits the manager's `input_screen`.
- **Breaking:** `SecurityManagerCase` and the security-manager conformance suite (`fairlib.conformance.security_managers`)
  are removed. `SecurityManager` is a concrete class proved by its own unit tests, and an adopter's policy is passed
  in (`authorizers=`, `input_screen=`, `capability_bag=`, `allowed_egress=`, `compute_bounds=`, `bounded_tools=`).
  Migration: drop the manager's conformance case; prove an input screen with `InputScreenCase`, an authorizer with
  `AuthorizerCase` and a workspace backend with `WorkspaceCase`.
- **Breaking:** the code run is removed: `SecurityManager.asandbox_code_execution` (and the synchronous
  `sandbox_code_execution`), the entry point `fairlib.modules.security.code_run:run_code` with its module,
  `CODE_RUN_ENTRY_POINT`, `CODE_RUN_VALUE`, `CODE_RUN_STDOUT` and `code_run_result` in `fairlib.core.sandbox`, and
  `code_run_arguments` in `fairlib.core.bounded_request`. Model-written code runs only through a code tool, whose
  driver runs in a child at `IsolationLevel.ISOLATED` and refuses below it, and compute that is not a tool is
  `SecurityManager.arun_bounded`. No file of fairlib calls `exec`, `eval` or `compile`. Migration: give the agent
  `RunPythonTool` or `CodeExecutionTool` for model-written code; for an application's own compute, register a
  function with `bounded_entry_point` and run it with
  `await manager.arun_bounded("package.module:function", {...}, required=IsolationLevel.ISOLATED)`, passing data
  as its JSON arguments and reading `result.value`, `result.raised` and `result.artifacts`.
- **Breaking:** `ToolConformanceCase`, `check_tool_conformance`, `acheck_tool_conformance` and `fairlib.conformance.tools.ResetHookError` are gone. Migration: `await check_conformance(ToolCase(make=MyTool, example_input={...}, failing_input={...}))`, or `asyncio.run(...)` from sync code; `tool=` becomes `make=` (a callable returning a fresh tool), `sample_input=` becomes `example_input=`, `label=` becomes `name=`, and `timeout_seconds` is a positive bound (30 seconds by default). A case whose `security_manager` does not grant the run's model (`scripted`) reads its `runs_with_partners` row as not observed; grant it in the case's bag to prove the row.
- **Breaking:** `ModelCapabilities.vision` is removed. `input_media` is a `frozenset[str]`, default empty and never None: a record that names no media declares none. The media gate reads `input_media` alone, and its refusal names `input_media` and the media type refused. Migration: `vision=True` on a record is `input_media=frozenset({"image/png", ...})`, and `capabilities.vision` is `"image/png" in capabilities.input_media`. `OllamaAdapter(vision=...)` stays that adapter's keyword and sets its `input_media`; the adapter has no `vision` attribute.
- **Breaking:** `Message.images`, `Message.tool_calls`, `Message.tool_call_id` and `Message.name` are removed; `Message.text` stays. Migration: read the blocks of `message.content`: `MediaBlock.data`, a `ToolCallBlock`'s `id`, `name` and `arguments`, and a `ToolResultBlock`'s `tool_call_id` and `name`. `Message.to_dict` and the wire document are unchanged.
- **Breaking:** `fairlib.modules.mal.egress_targets` is removed, with `declared_egress_for_llm` and `is_local_llm_adapter`. Migration: `llm.network_egress()`, whose empty answer means the model's transport opens no connection.
- **Breaking:** `GradeEssayFromRubricTool` and `GradeCodeFromRubricTool` take no `network_egress` keyword: they read `llm.network_egress()`. Over a model stating targets a tool declares them with `reaches_network=True`, and over a model stating none it declares `VERIFIED_NO_AGENT_SIDE_EGRESS` with `reaches_network=False`, so it passes the tool suite's `network_declaration` row. Migration: drop the keyword, and declare a model's targets on its adapter.
- **Breaking:** `AbstractChatModel`, `fairlib/core/interfaces/llm.py` and the root export are removed, and `ChatModel` is a concrete class with no base. `ChatModel` has no `provider_option_names` or `provider_option_aliases`, which an adapter declares. Migration: write an `AbstractModelAdapter`, with the payload in `prepare` and the transport call in `generate`, wrap it as `ChatModel(adapter)`, and annotate a model `ChatModel`.
- **Breaking:** `fairlib.conformance.chat_models` is removed, with `ChatModelConformanceCase`, `check_chat_model_conformance`, `acheck_chat_model_conformance` and `default_sample_messages`. Migration: `await check_conformance(ModelAdapterCase(make=...))`. `ConcurrencyGate` stays exported from `fairlib.conformance`.
- **Breaking:** `declares_response_schema` is removed. Migration: `"response_schema" in llm.get_model_capabilities().generation_options`.
- **Breaking:** `ModelInvocation` is an async context manager only. Migration: `async with ModelInvocation(...)`.
- **Breaking:** `ChatModel.invoke`, `ChatModel.stream`, `AbstractChatModel.invoke` and `AbstractChatModel.stream` are removed: a model call is async. Migration: `reply = await llm.ainvoke(messages)` and `async for chunk in llm.astream(messages)`; a plain script writes `asyncio.run(llm.ainvoke(messages))`.
- **Breaking:** `LoadProfile` and `python -m fairlib.evaluation load` have no `invoke` entry, `fairlib.evaluation.load.ENTRIES` is `("ainvoke", "astream")`, and a report or baseline cell naming `invoke` is refused. `scripts/lb_load_rig.sh` runs the two entries and `docs/evaluation/load/baseline_env-austin.json` holds their cells. Migration: a profile or a `--cell` names `ainvoke`.

- **Breaking:** `fairlib.modules.mal.huggingface_adapter.run_cli` and running that module as a script. Migration: write the loop over `ChatModel.astream`,
  as `demos/models/demo_huggingface_adapter.py` does.
- **Breaking:** transformers v4 support in `HuggingFaceAdapter` and its `torch_dtype` keyword. Migration: the `local` extra already needs transformers 5.6 or
  later; pass `dtype=`.
- **Breaking:** `simulated` on `ModelStreamStartEvent` and `ModelStreamEndEvent`, with the replay it marked. Migration: stop reading it;
  every stream is what the model yielded.
- **Breaking:** `AbstractChatModel.bind_cost_budget` and `AbstractChatModel.cost_budget`. A model holds no budget. Migration: `SimpleAgent(..., budget=...)`
  for a run, `cost_budget_scope(budget)` around a bare model call, and `current_cost_budget()` to read the budget in force.
- **Breaking:** `save_agent_config` and `save_multi_agent_config` return None; the dict they returned was a second
  spelling of `AgentFactory.export(...).model_dump(mode="json")`. Migration: read the saved document with
  `AgentFactory.export` or `AgentFactory.read_document`. fair_prompt_optimizer's interface test reads the old dict and
  migrates after 1.0.
- **Breaking:** `SimpleAgent` has one loop guard, the repeated-call guard. The repeat-signature guard (the same tool
  calls on consecutive turns, whatever their results) and the consecutive-error guard (consecutive turns with a failed
  call) are removed, with their settings `agent.loop_guard.repeat_signature_threshold` and
  `agent.loop_guard.consecutive_error_threshold` and their `SimpleAgent` keywords of the same names; both settings
  keys and both keywords are refused as unknown names. `GuardType` is removed, with `LoopGuardTrippedEvent.guard_type`
  and `LoopGuardStoppedError.guard_type` (its positional first argument): every trip is a repeated call.
  `LoopGuardStoppedError.count` is removed too, since the run stops at the first trip, where the count equals
  `threshold`. `agent.loop_guard.stop_on_trip` stays, and stops a run only at a call whose tool, input and result
  equal an earlier call's, after that call runs: nothing stops a run before dispatch, a run of failed calls, or a
  repeated call whose result changes; `max_steps` and `limits.budget.max_external_calls` bound those. Migration: delete
  the two settings keys and keywords, read a trip's `count`, `threshold` and `step` in place of `guard_type`, and read
  `threshold` in place of `LoopGuardStoppedError.count`. fairlib-tutorials chapter 07 (the keywords and `guard_type`)
  and fair_llm_tutor's `tutor/session.py` (which reads `ev.guard_type`) migrate at their v1 migration.
- **Breaking:** the root does not export `BreakerState`; no public surface returns or takes it, and
  `BreakerStateChangeEvent.old_state` and `.new_state` are the strings "closed", "open" and "half_open". Migration:
  compare the event's fields with those strings. fairlib-tutorials chapter 07 migrates at its v1 migration.
- **Breaking:** `MCPPromptArgument`, `MCPPromptSpec` and `MCPResourceSpec` live in `fairlib.core.mcp_specs`;
  `fairlib.modules.mcp.server.mcp_server` does not export them. Migration: import them from `fairlib`.
- **Breaking:** the root does not export `CircuitBreakerRegistry`; a breaker is configured through `settings.breaker`
  (`enabled`, `failure_threshold`, `window_seconds`, `cooldown_seconds`), and its state changes reach the bus as
  `BreakerStateChangeEvent`. Migration: set `breaker.enabled` in settings and subscribe to `BreakerStateChangeEvent`.
  fairlib-tutorials chapter 07 migrates at its v1 migration.
- **Breaking:** `AbstractTraceRecorder` is removed; `TraceRecorder` is a context manager of its own
  (`with TraceRecorder(bus) as recorder:`). Migration: a custom trace subscribes to the event bus.
- **Breaking:** `AbstractCitationVerifier` and its `averify` are removed. Migration:
  `await CitationVerifier().verify(text, context, lookup=)` is the check, and `lookup` is a `SourceLookup`.
- **Breaking:** `AbstractSessionRegistry` is removed; `SessionRegistry(store)` takes any `AbstractSessionStore`.
  `SessionRegistry.persist` refuses a session id with no registered agent with `ConfigurationError` naming the id.
  Migration: catch `ConfigurationError` in place of `KeyError`.
- **Breaking:** `WorkerAgentTool` takes no `communicator` or `parent_agent_id` keyword;
  `build_worker_manager(communicator=, parent_agent_id=)` wires both. Migration: pass them to `build_worker_manager`.
- **Breaking:** `MCPToolSource.discover_tools()` takes no `refresh` argument: each call asks every connected server
  for its current tool list and rebuilds that server's tools. Migration: drop `refresh=True`.
- **Breaking:** `resolve_chunking_strategy` and the `chunking_strategy` config key accept exactly "semantic",
  "sentence" and "fixed" (no case or whitespace variants); any other name is refused with `ConfigurationError`. Migration: "meaning" and "by-meaning" become
  "semantic"; "sentences" and "by-sentence" become "sentence"; "fixed-size", "fixed_size", "chars" and "character"
  become "fixed".
- **Breaking:** `ResponsePool` takes no `start_index`; its cursor starts at 0. Migration: call `pool.reset(n)` or
  `load_state(...)`.
- **Breaking:** `fairlib.modules.mcp.server` re-exports nothing. Migration: import `MCPServer` from `fairlib`.
- **Breaking:** the root does not export `current_generation_options`; `SimpleAgent.arun(generation_options=)` sets a
  run's options, and it stays in `fairlib.core.generation_options` for fairlib's own use. Migration: pass
  `generation_options=` to `arun`.
- **Breaking:** neither the root, `fairlib.modules.mcp` nor `fairlib.modules.mcp.client` exports `MCPClient` or
  `MCPToolAdapter`; `MCPToolSource` builds both itself. Migration: configure an `MCPServerConfig` and call
  `registry.add_source(MCPToolSource([config]))`; the source's tools are `AbstractTool`s.
- **Breaking:** the root does not export `KVFinalAnswerStreamFilter` or `JsonFinalAnswerStreamFilter`; a planner
  supplies its filter through `AbstractPlanner.stream_filter()`. Migration: subscribe to `ModelStreamAnswerEvent`, or
  call `planner.stream_filter()` for a planner's filter. behavioral-chat (pinned to 0.6.3) and fairlib-tutorials chapter 06 migrate at their
  re-pins.
- **Breaking:** the root does not export `CallDeadlineError` or `ResetHookError`; the conformance suites report them
  as findings, and neither `fairlib.conformance` nor the root exports them. Migration: read the finding.
- **Breaking:** the root does not export `attenuate`; `WorkerAgentTool(parent_bag=, worker_bag=)` and
  `build_worker_manager` narrow a worker's capability bag. Migration: pass the bags to `WorkerAgentTool`.
- **Breaking:** fairlib has no `extract_multi_agent_config()`; `AgentFactory().export_multi(manager)` returns the typed
  `MultiAgentConfigDocument`. Migration: `extract_multi_agent_config(manager)` becomes
  `AgentFactory().export_multi(manager).model_dump(mode="json")`. fair_prompt_optimizer migrates post-1.0.
- **Breaking:** `DocumentProcessor` has no `split_text_semantic()`, and reads its chunking strategy from the
  `chunking_strategy` config key only (a `chunking` key is not read). Migration: `await split_text(text,
  strategy="semantic")`, and rename a `"chunking"` key to `"chunking_strategy"`. The tutor web UI (pinned to 0.3.3;
  its local venv is an editable install, `api/server.py`) migrates its PDF ingest path.
- **Breaking:** `ResponsePool` has no `templates` or `index` property, and is neither iterable nor callable. Migration:
  `pool.index` becomes `pool.state().index`, `pool(**values)` becomes `pool.render(**values)`, and `next(iter(pool))`
  becomes `pool.next()`; `pool.templates` has no replacement, so keep the sequence you passed in.
- **Breaking:** fairlib ships no `DummyEmbedder`; `SentenceTransformerEmbedder` is the shipped `AbstractEmbedder`.
  Migration: a test that needs a model-free embedder subclasses `AbstractEmbedder` with `aembed_documents` and
  `aembed_query`. behavioral-chat (pinned to 0.6.3) writes its own for its
  `embedder: dummy` option at its re-pin.
- **Breaking:** fairlib has no `deterministic_view`, `AgentConfigDocument.deterministic_view()` or
  `MultiAgentConfigDocument.deterministic_view()`. Migration: to compare two exports, compare their
  `model_dump(mode="json")` with each node's `snapshot_id` and `metadata` left out.
- **Breaking:** fairlib has no `LongTermMemory`; a RAG agent searches an `AbstractVectorStore` through an
  `AbstractRetriever`. Migration: `LongTermMemory(store).add_document(text, metadata)` becomes
  `await store.aadd_documents([Document(text, metadata)])`; `retrieve_relevant_chunks(query, top_k)` becomes
  `[d.page_content for d in await SimpleRetriever(store).aretrieve(query, top_k=top_k)]`; `memory.vector_store` is the store
  itself. relational-jailbreaking (editable install, `relbreak/agentic/memory_tiers.py`) migrates to
  `await store.aadd_documents([Document(e) for e in entries])`; fairlib-tutorials chapter 05 migrates at its v1 migration.
- **Breaking:** fairlib has no `AbstractResponsePool`. `ResponsePool` is a plain class, and `ResponsePoolState` is
  exported from the root and from `fairlib.core.types`. Migration: type against `ResponsePool`.
- **Breaking:** fairlib has no `SentenceChunker` or `SemanticChunker`; the "sentence" and "semantic" strategy names
  select those splits. Migration: pass `strategy="sentence"` or `strategy="semantic"` to `DocumentProcessor.split_text`,
  or pass `chunking_strategy` in the `DocumentProcessor` config. `strategy=` also takes `fixed_size_chunks` or a
  `Chunker` of your own.
- **Breaking:** neither `fairlib.conformance` nor the root exports `CHAT_MODEL_CHECKS`, `TOOL_CHECKS`,
  `VECTOR_STORE_CHECKS` or `SECURITY_MANAGER_CHECKS`. Migration: `[finding.check for finding in report.findings]`
  lists every check a suite ran, in order. behavior_science_agent (pinned to 0.6.3) reads
  `conformance.CHAT_MODEL_CHECKS` in its conformance test and migrates at its re-pin.
- **Breaking:** `DocumentProcessor` keeps no counters: it has no `get_stats()`, `reset_stats()` or `stats` attribute.
  Migration: count what the processor returns, for example `len(processor.process_file(path))`. At their re-pins,
  fair-lab-tracker (0.6.4) deletes its `processor.stats` check, since `read_file_text` raises
  `DocumentProcessingError`; the tutor web UI (pinned to 0.3.3; its local venv is an editable install) keeps its own
  counters; fairlib-tutorials chapter 12 migrates.
- **Breaking:** fairlib has no `extract_config()`; `AgentFactory().export(agent)` returns the typed
  `AgentConfigDocument`. Migration: `extract_config(agent)` becomes
  `AgentFactory().export(agent).model_dump(mode="json")`.
- **Breaking:** `FaissVectorStore` takes no `batch_size` keyword and has no `batch_size` attribute; it embeds every
  text in one call. Migration: drop `batch_size=` from the call.
- **Breaking:** `AbstractPerception`, `TextParser` and `EchoPreprocessor` are removed, with
  `fairlib.core.interfaces.perception` and `fairlib.modules.perception`; no seam accepted a perception component.
  Migration: screen input through the security manager's input scan, and carry multimodal input as `Message` content.
- **Breaking:** `AgentCapability` (`fairlib.core.capabilities`) and `SimpleAgent`'s `capability=` keyword are removed;
  nothing read them. `SimpleAgent`'s `role_description` is keyword-only. Migration: drop `capability=`, and pass
  `role_description=` by name.
- **Breaking:** `History` (`fairlib.core.history`, the `fairlib.modules.memory.history` shim, and its `fairlib` and
  `fairlib.core.prompts` exports) is removed; no planner rendered through it. Migration: the planner builds its message
  list from memory, and `PromptBuilder.build_message_list` renders a history.
- **Breaking:** `fairlib.modules.learning` (`ModelSelector`) is removed. Migration: choose a model alias in settings
  and get it with `ModelManager.get_model(alias)`.
- **Breaking:** `AbstractChatModel.chat` and `AnthropicAdapter`'s override are removed. Migration: call
  `ainvoke(messages)` and read `.content`; set temperature in the model's settings or call
  options.
- **Breaking:** `AbstractLanguageModel` and `ModelManager.get_model`'s `model_type` argument are removed.
  `get_model(model_id=None)` returns a `ChatModel` and refuses, with `ConfigurationError`, an adapter that
  does not implement it. Migration: drop the second argument.
- **Breaking:** `AbstractModelManager` (`fairlib.core.interfaces.model_manager`) and its root export are removed;
  `ModelManager` is the exported class. Migration: import and type against `ModelManager`.
- **Breaking:** `WorkerInstruction`, `PromptBuilder.worker_instructions` and the "Available Workers" prompt section are
  removed; the tool catalog the `WorkerAgentTool`s generate already names every worker. The prompt content's
  `worker_instructions` key is dropped from a 1.0-1.2 agent config document and refused, naming its path, in a
  document of 1.3 or later or with no version. Migration: delete the key from such documents, and describe a worker
  through its
  `WorkerAgentTool`.
- **Breaking:** `fairlib.chaos` is removed: `FaultInjector`, `ChaosScenario`, `ChaosSeed`, `SeededRNG`, `ChaosEventBus`,
  `ChaosRunAbortError`, `FaultKind`, `ScheduledStepResult`, `get_scenario` and `registered_scenarios`. The breaker,
  timeout, event-bus isolation, validator-retry and session-restore behaviours it exercised are tested on their own
  surfaces. A fault-injection wrapper around a real adapter is tracked in #289. Migration: drop any `fairlib.chaos`
  import; a test that needs a failing provider raises `DegradedResponse.for_kind(...)` from a stub.
- **Breaking:** `OBSERVATION_PREFIX` (the `"Observation: "` label): an observation is the block `observation_text`
  builds (Changed, above). Migration: build observation text with `observation_text(tool_name, text)`, and recognize
  an observation message by `message.provenance is Provenance.OBSERVATION`.
- **Breaking:** `SimpleReActPlanner`, `MultiActionReActPlanner` and their base `BaseTextPlanner` (the modules
  `fairlib.modules.planning.simple_react_planner`, `multi_action_planner` and `base_text_planner`): `ReActPlanner` with
  `reply_format` and `max_actions_per_turn` is the one text planner (Changed, above). Migration: as the `ReActPlanner`
  entry under Changed.
- **Breaking:** The key-value reader module `fairlib.modules.planning.simple_react_kv` is
  `fairlib.modules.planning.key_value_reply`, and its names are: `SimpleReactKVMatch` -> `KeyValueMatch`,
  `match_simple_react_kv` -> `match_key_value_reply`, `missing_simple_react_kv_labels` -> `missing_key_value_labels`,
  and `SIMPLE_REACT_KV_LABELS` -> `KEY_VALUE_LABELS`;
  `fold_label_case`, `label_end_after_whitespace`, `kv_scaffolding_label` and `FOREIGN_FINAL_ANSWER_LABEL` keep their names.
  Removed, as nothing in fairlib read them: `strip_chat_role_prefix`, `simple_react_kv_tool_input_remainder`, the
  match's `response_text` field (`KeyValueMatch` holds `thought`, `tool_name`, `text` and `tool_input_at`) and the
  `field_names` parameter of `kv_scaffolding_label`, which takes the line alone. `simple_react_kv_blocks` is removed
  with the text examples it split (the `example_turns` entry above). Migration: import the new names from
  the new modules; `match_key_value_reply(text)` and its `tool_input_remainder()` read what
  `simple_react_kv_tool_input_remainder(text)` returned (None without the key-value block); call
  `kv_scaffolding_label(line)`.
- **Breaking:** `PromptCapture.max_actions_per_turn`, `PromptCapture.provider` and `PromptCapture.planner_class`, and
  the text planner's `provider` keyword with `fairlib.modules.planning.parse_helpers.provider_from_llm`, which filled
  it: a planner states its per-turn count through `AbstractPlanner.max_actions_per_turn` alone, and the factory export
  reads it there, records the model's identity from the agent's model and the planner type from the planner's class.
  `PromptCapture` refuses these fields as unknown. Migration: drop them from a custom `capture_prompt_configuration()`,
  return the count from the `max_actions_per_turn` property, and drop `provider=` from a planner construction.
- **Breaking:** The `max_actions_per_turn` argument of `SimpleAgent`: the per-turn ceiling is the planner's count, or
  the opt-in `limits.agent.max_actions_per_turn_ceiling` for a planner that states none (Changed, above). Migration: as
  that entry.
- **Breaking (config):** `resolved_settings.tool_dispatch.max_actions_per_turn`: an agent's per-turn ceiling is its
  planner's count, which `agent.max_actions_per_turn` records. A 1.0-1.2 document that carries the key loads with it
  dropped; a document of 1.3 or later that carries it is refused with `ConfigurationError` naming the key. Migration:
  delete the key from such a document.
- The Dependabot configuration (`.github/dependabot.yml`): dependency and Action-pin updates are made by hand
  (`docs/QA_AND_DEPENDENCIES.md`, Dependency updates).
- `demos/mcp/mcp_filesystem_server.py`: the MCP tool-calling demo takes its file tools from fairlib's own
  `ListDirTool` and `ReadFileTool`, and `demos/mcp/demo_mcp_hostile_server.py` demonstrates the stdio transport.
- **Breaking:** `fairlib.utils.autograder_utils` (`create_agent`, `format_report`, `setup_knowledge_base`,
  `GradeAggregator`, `aggregate_and_format_report`, `run_consistent_grading`, `set_global_seed`,
  `configure_llm_deterministic`) and `fairlib.utils.math_expression_parser` (`parse_math_expression`). They are demo
  code: the committee demos' helpers are in `demos/autograders/autograder_common.py`, and the calculus demo needs no
  parser, since the model fills the calculus tool's fields from symbolic input.
  Migration: copy the helper you use from `autograder_common.py`.
- **Breaking (config):** the `limits.autograder` settings section (`AutograderLimits`: `max_report_name_chars`,
  `max_raw_output_chars`); nothing in fairlib reads it, and a settings file that carries it has it ignored. Migration: delete the section.
- The sync-folder workflow, which pushed `demos/` to the fair_llm_demos repository on every push to `main` with the
  `PAT_TOKEN` secret. Every workflow checkout sets `persist-credentials: false` with no exception.
- The sample data folders `demos/coding_autograder_files/` and `demos/essay_autograder_files/`.
- **Breaking:** `create_mcp_enhanced_registry` (`fairlib`, `fairlib.modules.mcp`), which connected MCP servers and
  logged and skipped one that failed to connect. Removed with it, as nothing else read them: the `mcp` settings section
  (`MCPSettings`: `enabled`, `servers`, `tool_prefix`, `auto_discover`; the `AppSettings.mcp` field) and
  `MCPServerConfig.enabled`. A settings file whose `mcp` section records `enabled: false` (or no value) loads with the
  section dropped; one recording any other value is refused with `ConfigurationError` naming `mcp.enabled`. Migration:
  configure each MCP server in code with `MCPServerConfig` and call
  `local_registry.add_source(MCPToolSource(configs, tool_prefix="mcp"))`; each run connects the servers and closes them
  (a server that cannot be reached raises `MCPError`); drop `enabled=` from an `MCPServerConfig`.
- **Breaking:** `AbstractActionVerifier`, `CallableActionVerifier` (`fairlib`, `fairlib.core.interfaces.action_verifier`)
  and the `VerificationContext.succeeded` field, which was always True because only a successful outcome is verified.
  An action verifier is an async callable from `VerificationContext` to `VerificationResult` (`ActionVerifier`), passed
  as `action_verifier=` to `SimpleAgent` or to `arun`; a verifier that keeps state is an object with an
  `async def __call__`. A result whose real type is not `VerificationResult` is refused with `ActionVerificationError`,
  whatever its `__class__` reports. Migration: pass the function directly instead of wrapping it in
  `CallableActionVerifier`; a subclass of `AbstractActionVerifier` becomes an object with `async def __call__`, or pass
  its bound `averify` method; drop `succeeded=` from a `VerificationContext(...)`.
- **Breaking:** `WeatherTool` (`fairlib`) and its input `WeatherInput` (the module
  `fairlib.modules.action.tools.builtin_tools.weather`), a simulated forecast tool. Migration: a simulated tool belongs
  to the application, written as its own `AbstractTool` with its own input and output schemas, as
  `demos/reliability/demo_lifecycle_hooks.py` does with its `WeatherLookupTool`.
- **Breaking:** `AbstractSecurityManager` (`fairlib.core.interfaces.security`) and `BasicSecurityManager`
  (`fairlib.modules.security.basic_security_manager`) are removed. `SecurityManager` is the one security manager, a
  concrete class fairlib owns, built on the workspace its runs go to. Migration: replace `BasicSecurityManager(...)` with
  `SecurityManager(LocalWorkspace(), ...)` or `SecurityManager.from_settings(settings, LocalWorkspace())`. A subclass that
  carried its own policy becomes an `Authorizer` passed as `authorizers=` or an `InputScreen` passed as `input_screen=`,
  and one that ran commands its own way implements `AbstractWorkspace`.
- **Breaking:** `OrchestrationLimits` (`fairlib.core.interfaces.orchestration`) and the `limits=` keyword of `WorkQueue`
  and `JobRunner` are removed. Both read `claim_lease_seconds`, `poll_seconds`, `max_attempts`, `base_backoff_seconds`
  and `max_backoff_seconds` from the `limits.orchestration` settings section when built. Migration: set those keys in
  `settings.yml` or a settings overlay instead of passing `limits=OrchestrationLimits(...)`.

## [0.6.4] - 2026-09-23

### Added

- Settings-driven `ModelManager` implementation and public
  `AbstractModelManager`/`ModelManager` exports, with lazy provider loading and
  cached adapter construction (issue 139).

- Orchestration layer (issue 70): single-node `FileWorkQueue` with
  cross-process leased claims (shared POSIX flock helper),
  `CheckpointWorkRunner` that resumes conversation state from
  `AbstractSessionStore` (keyed by job_id) and charges the one
  `CostBudget`, typed claim/reclaim/release/complete/quarantine/
  dead-letter/restart events, `LeaseLostError`, and opt-in
  `limits.orchestration` in `settings.yml` (0 = unlimited on
  max_attempts). Demo: `demos/demo_orchestration_layer.py`
  (`FAIR_LLM_DEMO_MODEL`).
  The contract lives in `fairlib.core.interfaces.orchestration`:
  `AbstractWorkQueue` (enqueue, claim, confirm_claim, renew, complete,
  release, get, list_jobs), the frozen `JobRecord`, the `JobStatus` enum
  and `OrchestrationLimits`; a networked queue implements
  `AbstractWorkQueue`. The concretes import from
  `fairlib.modules.orchestration` (`FileWorkQueue`, `CheckpointWorkRunner`,
  `orchestration_limits_from_settings`, `resolve_orchestration_limits`);
  neither the contract nor the concretes are top-level `fairlib` exports.
  The job lifecycle events are exported from `fairlib`: `JobClaimedEvent`,
  `JobReclaimedEvent`, `JobReleasedEvent`, `JobRestartEvent`,
  `JobDeadLetterEvent`, `JobQuarantinedEvent` and `JobCompletedEvent`,
  and so are the typed errors `LeaseLostError`, `DuplicateJobError`
  (enqueue with an existing job_id) and `WorkQueueBusyError` (the queue
  lock could not be taken); catch them by type.

- Token/cost budgeting for issue 53: `CostBudget` reserves and settles USD
  ceilings on the model-invocation seam (exact transported messages, including
  streams and re-prompts), with optional shared day ledger; `SimpleAgent` and
  `AgentFactory` bind one budget per model; `BasicSecurityManager` meters
  EXTERNAL / EXTERNAL_READ tool calls via `limits.budget.max_external_calls`
  (0 = unlimited). Demo: `demos/demo_token_cost_budgeting.py` (requires
  `pip install 'fair-llm[local]'` for HuggingFaceAdapter / torch).
  `CostBudget`, `CostRates` (per-token USD rates) and `BudgetScope` import
  from `fairlib`; build a `CostBudget(pricing=CostRates(...), ...)` or take
  the settings-driven one `AgentFactory` binds. `limits.budget` in
  `settings.yml` takes `session_usd_ceiling`, `day_usd_ceiling`,
  `usd_per_prompt_token`, `usd_per_completion_token`,
  `estimated_completion_tokens`, `max_external_calls` and
  `day_ledger_path`, all 0 or unset (unlimited) by default.
  `AbstractChatModel` gains `bind_cost_budget(budget)` and a read-only
  `cost_budget` property; one model shares one budget, so two agents on
  the same model share one `CostBudget` (as `AgentFactory` does), and
  binding a second, different budget raises `ConfigurationError` until
  `bind_cost_budget(None)` clears the first. The base `_invocation`
  passes `budget=` and `llm=` into `ModelInvocation`; an adapter that
  constructs `ModelInvocation` itself passes `budget=self.cost_budget,
  llm=self` to keep reservations. `AbstractSecurityManager` gains
  `check_external_tool_budget(*, tool_name)` and
  `record_external_tool_call()` with no-op defaults; a custom manager that
  meters external calls overrides both, and the executor calls them around
  every EXTERNAL / EXTERNAL_READ dispatch. A refused call raises
  `BudgetExceededError` and publishes `BudgetExceededEvent(scope, limit,
  observed, estimate)`, both exported from `fairlib`; `DayLedgerBusyError`
  (a `ConfigurationError`, raised when the shared day-ledger lock cannot
  be taken) imports from `fairlib.core.errors`. `ModelInvocationEvent`
  carries `reserved_usd`, the USD the bound budget reserved for the call
  (0.0 with no budget); a subscriber that serializes the event by field
  list adds it.

- `fairlib` ships a `py.typed` marker, so mypy and pyright read its
  annotations in consumer projects. `make package-smoke` checks the marker in
  the built wheel and reports `pyright --verifytypes fairlib` completeness from
  a clean install.

- `CrossEncoderRerankingRetriever`, `InMemoryCommunicator` and
  `AbstractCommunicator` import from `fairlib`. A test holds every python
  block in `README.md` and `docs/` to the top-level surface: a name imported
  from `fairlib` must be exported, and an exported name is imported from
  `fairlib`, not a deep module path.

- The `mcp` extra installs the MCP SDK that `fairlib.modules.mcp` imports; `all`
  includes it.

- `make qa` runs pyright (standard mode) over `fairlib/` against the committed
  baseline `scripts/pyright-baseline.txt`. A new error, a stale entry, or any
  error in `fairlib/core/interfaces/` or `fairlib/__init__.py` fails the gate;
  a change that fixes errors shrinks the baseline with
  `python scripts/pyright_baseline.py --update`.

### Changed

- `ModelManager.get_model()` (and `AbstractModelManager`) accepts optional
  `model_id=None`, which resolves to `settings.default_model`. A dangling
  default reports `default_model '<alias>' is not configured.`

- `ModelManager._adapter_kwargs` uses one provider-free constructor contract:
  `model_name`, optional `timeout`, `options` under the neutral generation
  names, and `api_key` when set. HuggingFace and load-balancer adapters own
  their spellings and refusals; the manager names no provider.

- `ModelSettings.max_tokens` defaults to `None` (like `temperature`): None
  means the adapter's own default applies. Packaged `settings.yml` rows still
  state `max_tokens` explicitly.

- `HuggingFaceAdapter` accepts `options=` with neutral generation names and
  maps `max_tokens` to `max_new_tokens`; a name given both in `options` and as
  a flat keyword is a `ConfigurationError`. Flat keywords remain for direct
  callers.

- `LoadBalancerAdapter` accepts `model_name` alongside `model` (exactly one)
  and `options=` merged into keyword defaults before the unsupported-option
  check, so an explicit default outside a narrowed `generation_options` is
  refused.

- `ModelSettings.kwargs` carries provider-specific constructor arguments.
  OpenAI, Anthropic, Gemini, and Ollama adapters take generation defaults
  through `options`; Hugging Face accepts `revision` and honors `do_sample`;
  `describe_config().adapter_kwargs` records nested `options` where applicable.
  Non-mapping `options` values and credential-bearing nested option keys are
  rejected before config export.

- Packaged `api_keys` entries are null so each adapter's environment-variable
  fallback remains active when a key is unset.

- The packaged Anthropic example targets `claude-opus-4-8`.
  `ModelSettings.temperature` is optional; only an explicitly configured value
  is forwarded to adapters.

- OpenAI adapters alias the neutral `max_tokens` option to
  `max_completion_tokens` for chat completions.

- Load-balancer adapters validate `manager_ip` as an IP address or RFC 1123
  hostname (underscore labels and one trailing-dot FQDN accepted; bare IPv6
  must be bracketed), refuse undeclared generation option names at
  construction (including values forwarded via `options=`), refuse undeclared
  `do_sample` / `max_new_tokens` at construction, and apply one finite
  Retry-After parse for both sleep and `DegradedResponse.retry_after` (capped
  by `limits.mal.max_retry_after_seconds` when that cap is non-zero, else the
  adapter timeout).

- `AbstractPlanner` declares two optional read-only properties, `llm`
  (the planner's model) and `tool_registry` (its catalog registry), each
  defaulting to `None`; a custom planner that holds either overrides the
  property so `SimpleAgent` can check it against its own wiring (below,
  under Fixed).

- `AbstractTool.acall` takes `tool_input: Any`. A tool annotates its own input
  schema (`acall(self, tool_input: WeatherInput)`), which type checkers accept
  as an override.

- `AbstractTool.invoke` raises `ToolInputValidationError` when `tool_input` is
  not an instance of the tool's `input_schema`, or when the tool has no
  `BaseModel` subclass as its `input_schema`; unlike `ToolExecutor`, it does
  not re-validate a different model. Migration: pass an instance of
  `tool.input_schema`.

- `AbstractChatModel.astream` and `AbstractLanguageModel.astream` are declared
  as plain methods returning an async iterator. `async def` generator
  implementations conform; call sites iterate the result with `async for` and
  do not await the call.

- `JsonSessionStore.save` accepts any `AbstractCheckpoint`. A checkpoint that
  is not an `AgentCheckpoint` (including a subclass) is stored as one when its
  `to_dict()` carries the `AgentCheckpoint` fields with their types and the
  current `version`, and its `metadata` is a dict of plain JSON data (dicts
  with `str` keys, lists, `str`, `int`, finite `float`, `bool` and `None`);
  otherwise `save` raises `ConfigurationError` before writing. A value whose
  type subclasses one of these is stored as the base value it holds, read
  without calling its own methods. A list is stored as it stands at the
  moment it is copied, so `save` does bounded work while another thread
  appends to it. A `to_dict()` that raises
  a fairlib error propagates it; any other exception it raises becomes
  `ConfigurationError`. Loaded checkpoints are `AgentCheckpoint` instances.

- `BaseAgent.arun` accepts keyword-only `resume: bool = False`. Custom
  subclasses that do not implement resume behavior may ignore it, but must add
  the keyword before use with `CheckpointWorkRunner`.

- Breaking: `get_model_capabilities()` returns a `ModelCapabilities` record
  (`fairlib.core.interfaces.llm`, exported from `fairlib`) instead of a
  provider-shaped dict. The record is a frozen dataclass with a closed,
  required vocabulary: `streaming`, `tool_calling`, `vision`,
  `max_context_window` (an int, or `None` when the adapter cannot know
  it) and `generation_options` (a frozenset of the provider-neutral
  option names the adapter carries). Every shipped adapter declares the
  whole set; an ill-typed declaration (each field must be exactly its
  declared type, a subclass included) is refused with a
  `ConfigurationError` at construction, rendered without running the
  value's own methods, and a partial declaration or an unknown field is
  refused by the dataclass itself, so a consumer branches on the record
  without knowing which provider it holds. The base-class image refusal,
  generation-option check and context-window warning read the record (the
  warning treats a window that is not positive as unknown), and the
  chat-model conformance suite requires it (`capabilities` fails a model
  that returns anything else). Migration: `caps["vision"]` and
  `caps.get("vision")` become `caps.vision`; `supports_streaming` and
  `streaming` are `streaming`; `supports_tool_calling` and `tool_calling`
  are `tool_calling`; `caps.get("generation_options")` is
  `caps.generation_options` and is never `None`; `"max_context_window" in
  caps` is `caps.max_context_window is not None`. Dropped keys:
  `supports_async` (every chat model implements the async entry points),
  `function_calling` (an alias of `tool_calling`), `supports_system_prompt`
  (declared by one adapter, read by nothing), and the load balancer's
  `distributed` and `model` (identity lives in `describe_config()`). A
  custom adapter returns `ModelCapabilities(...)` from
  `get_model_capabilities()`; `dataclasses.replace` builds a variant.
  New demo: `demos/demo_model_capabilities.py`.

- The chat-model conformance check `vision_image_handling` passes a model
  that does not declare vision only when it refuses images with a
  `ConfigurationError`; a refusal that surfaces as any other fairlib error
  (a provider degradation for a local wiring mistake) fails the check.
  Every shipped adapter's conformance run sends a vision sample.
  `HuggingFaceAdapter` lets that refusal through its inference, streaming
  and async-streaming wrappers instead of reporting it as a
  `DegradedResponse`.

- `checked_generation_options` and `ModelCapabilities` render a refused
  option-name list through one renderer, `option_name_labels` in
  `fairlib.core.generation_options`: at most five names in sorted order,
  each quoted and capped at 80 characters, and the rest counted, so a
  refusal's size is independent of how many names the caller supplied.

- The context-window warning applies the record's own window rule
  (exactly an int, positive, at most 64 bits) before any comparison, so a
  forged record's or a duck-typed capabilities object's window of any
  other shape is an unknown window rather than a raw comparison error.
  `HuggingFaceAdapter` declares `streaming` as the bool of its `stream`
  argument and counts a context-window candidate only when its type is
  exactly int, so a bool or an int subclass from a tokenizer or config
  never passes the sanity range and then refuses the record.

- `LoadBalancerAdapter` builds its `ModelCapabilities` record when it is
  constructed, so a `generation_options` name outside the provider-neutral
  vocabulary is refused with a `ConfigurationError` at wiring rather than
  on every call.

- The base-class readers of a `ModelCapabilities` record classify every
  value by exact type before operating on it: the image check declares
  vision only for an exact `True`, and the generation-option check reads
  a declaration only from an exact frozenset, counting only names in the
  neutral vocabulary as carried. A forged record of any other shape is
  read as declaring nothing, never as a raw error, and a refusal's size
  is bounded by the vocabulary rather than by the declaration.

- The conformance suite's `vision_image_handling` and
  `generation_option_handling` checks classify a record's field values by
  exact type inside their off-loop read, so a forged value's own methods
  never run on the loop thread, and a declaration that is not a frozenset
  is a failed finding that says so. The suite's details render only
  fairlib's own names: the `capabilities` detail lists flags by the record
  class's fields, and the `generation_option_handling` detail lists carried
  names from the neutral vocabulary, so a record subclass, a forged field
  table, or a foreign declared name never reaches a report line.

- Breaking: the core data types are immutable. `Message`, `Thought`,
  `Action`, `Observation`, `FinalAnswer` and `AgentCapability` are frozen
  dataclasses, so an event subscriber, a lifecycle hook, or any other
  holder of a message cannot change what memory stores. `Message.metadata`
  is a read-only mapping over a private copy and `Message.tool_calls` a
  tuple; `AgentCapability`'s list fields are tuples. Values nested inside
  metadata or a tool call are not copied. Migration: build a changed copy
  with `dataclasses.replace(message, content=...)`, and pass metadata at
  construction or through `replace(message, metadata={**message.metadata,
  key: value})`; compare `tool_calls` against a tuple. `Message.to_dict()`
  returns the same plain dict and list as before (a dataclass nested in
  metadata or a tool call still expands to a dict of its fields), so
  stored sessions and request digests are unchanged, and a message still
  pickles and deep-copies. A `Message` given metadata that is not a
  mapping, or `tool_calls` that are not a list or tuple, or a container
  whose own methods fail while it is copied, is refused with a
  `ConfigurationError`, and so is an `AgentCapability` sequence field that
  is not a list or tuple. `Message.to_dict()` and the session, checkpoint,
  run-trace and vector-store saves built on it refuse a value they cannot
  copy - a container whose own methods fail, or an object that cannot be
  deep-copied - with a `ConfigurationError`.

- Breaking: fairlib's enums are plain `Enum` classes (`SideEffect`,
  `SessionStatus`, `DoneReason`,
  `LifecycleHookPoint`, `LifecycleHookAction`, `StreamSource`,
  `StreamFinishReason`, `ModelInvocationOutcome`, `CitationCheckStatus`,
  `SourceLookupStatus`, `CitationKind`, `GrantKind`, `BreakerState`,
  `CheckStatus`, and `DegradedResponse.Kind` and
  `ToolInvocationError.Kind`). A member does not equal its string value.
  Migration: compare against the member (`status is
  SessionStatus.COMPLETED`), and read `.value` for the
  string. An enum member is written as its value wherever fairlib hands
  data on for storage or the wire: a message's, a session's, a
  checkpoint's or a run trace's metadata, a FAISS or ChromaDB vector
  store's document metadata, the run trace's event payloads (keys
  included), the hook audit text, and request digests; a ChromaDB
  metadata filter sends a member as its value too. Vector-store metadata
  filters compare a member by its value, so a filter written with a member
  matches metadata stored as the member or as its value (the form a
  persisted store holds), and the reverse; every other value, a dataclass
  included, compares with its own equality, and a metadata value or filter
  whose own methods fail while the filter compares them is refused with a
  `ConfigurationError`.
  `plain_data` in
  `fairlib.core.json_utils` is that one conversion: it follows the
  `dataclasses.asdict` walk, adds read-only mappings and enum members, and
  refuses a value it cannot copy with a `ConfigurationError`.

- `fairlib/` type-checks clean: pyright (standard mode) reports no errors,
  warnings or notes, and `scripts/pyright-baseline.txt` holds no entries, so
  any pyright error fails `make qa`. An optional SDK import is visible to the
  type checker through an `if TYPE_CHECKING:` import beside its runtime guard,
  which keeps every module-level name and `*_INSTALLED` flag it had.
  `typings/faiss/` records the faiss signatures a caller gets at runtime,
  which the package's generated source does not show.
- `fairlib.core.interfaces.memory.AbstractEmbedder` is
  `fairlib.core.interfaces.embedder.AbstractEmbedder`: one class on both
  import paths, so a shipped embedder is an instance of the interface that
  `FaissVectorStore` and `ChromaDBVectorStore` take as their `embedder`.
- `limit()` and `limit_float()` raise `ConfigurationError` for a settings
  path whose value no usable number can be read from: a settings group, text
  that is not numeric, NaN, an infinity, or an int wider than a machine
  word (no usable cap, and past the integer-string-conversion limit the next
  message that renders it fails).
- `optional_float` converts through `int`'s and `float`'s own `__float__`
  and returns an exact `float`, so a subclass value (a `numpy.float64`
  included) is kept as the plain float it stores, and a subclass cannot
  raise from the conversion or answer with another number.
- `WorkerAgentTool._compose_task` raises `ToolInputValidationError` for an
  input with no str `subtask`.
- `GraphingTool` raises `ToolInvocationError` for a column name that appears
  more than once, for JSON input that is not an object ("No data provided
  for plotting"), and for instruction-driven plot code on a tool built
  without a language model.
- Annotations state what the code does: `ModelSelector.select_model` returns
  `Optional[str]`; `MCPPromptSpec` message roles are `"user"` or
  `"assistant"`; `ChunkingStrategy.name` is read-only;
  `WebDataExtractorTool(output_model=...)` takes a model class;
  `GraphingTool(allowed_libraries=...)` accepts None;
  `AbstractCommunicator.send_message`, `asend_message` and `broadcast`
  are annotated `-> None`.

### Fixed

- `HuggingFaceAdapter` serializes generate with a per-adapter lock, stops a
  cancelled stream worker through cooperative `stopping_criteria`, and claims
  or joins that lock from a thread pool on `astream` so a second concurrent
  stream cannot deadlock the event loop (issue 211). Cancel-safe hops use
  interruptible claim slices, shielded join before unlock, and a bounded lock
  wait when `timeout` is set, so a cancelled waiter cannot strand the adapter
  or overlap a still-running generate. Tokenize uses
  `add_special_tokens=False` only when a chat template already supplied
  specials; the plain-string fallback keeps them.

- `SimpleAgent` rejects construction with a `ConfigurationError` when the
  planner's and the agent's `llm` are different objects, matching the
  event-bus and registry guards (issue 118). Construction and config
  export share this check, including after a planner llm swap. Same-object
  wiring and planners without an llm remain supported.
  `AbstractPlanner.llm` declares the optional model, defaulting to
  `None` for planners that expose none.

- `SimpleAgent` rejects construction with a `ConfigurationError` when the
  planner's and executor's tool registries are different objects, matching
  the event-bus guard (issue 117). Construction and config export share this
  check, including for custom planners after a registry swap. Same-object
  wiring and planners without a registry remain supported.
  `AbstractPlanner.tool_registry` declares the optional catalog registry,
  defaulting to `None` for planners that offer no tools.

- `AnthropicAdapter` reads text blocks from a reply and skips a leading
  thinking block, so a Claude 5 reply is text rather than a
  `MALFORMED_RESPONSE`; a reply with no text block is still one (issue 210).

- `BaseAgent.load_state` rewinds to a checkpoint that is not an
  `AgentCheckpoint` by reading it through its `to_dict`, and raises
  `ConfigurationError` when that `to_dict` raises or hands back something
  that is not a checkpoint payload; memory is left as it was.
- `JsonSessionStore.save_agent` raises `ConfigurationError` when the agent's
  memory returns a history that holds no messages to read (a non-iterable),
  so such a memory is never saved as an empty session.
- `AgentFactory.export_multi` raises a `ConfigurationError` naming a worker
  that is not a `SimpleAgent`, which has no planner or model for a config
  document to record.
- `MCPClient.call_tool` reads text only from the SDK's text blocks, so a
  server block of another type carrying a non-str `text` field renders as
  its own text and the call raises nothing but `MCPError`.
- An MCP tool schema whose property declares a list of types keeps every
  declared field; that property is typed `Any`.
- `DocumentProcessor()` uses its built-in defaults when the settings file
  leaves `rag_system` unset.
- The chaos harness's breaker listener drops a state change when the harness
  has no bus bound.

## [0.6.3] - 2026-09-10

### Added

- Prompt instructions and examples can be named, and every worked example
  is checked against the planner that will read it. `FormatInstruction`
  and `Example` take an optional `name`; `PromptBuilder` replaces or
  removes one by name (`set_format_instruction`,
  `remove_format_instruction`, `set_example`, `remove_example`), so a
  consumer customizes one instruction without rewriting the section, and
  names never render into the prompt. A name is unique within its
  section, and each planner's mandatory format instructions carry
  reserved names (`response_format`, `json_rules`, `absolute_rule`) that
  an application entry cannot take. Names travel through the agent config
  as `{"name": ..., "text": ...}` entries (`PromptEntry`) beside plain
  strings, round-tripping through `save_agent_config`, `load_agent` and
  `load_prompts_into_agent`. When a planner prepares its prompt it splits
  each example into the response turns it demonstrates (JSON objects that
  start a line, and key-value blocks for `SimpleReActPlanner`, with
  assistant labels and observation payloads left out) and parses every
  turn through its own parser without emitting events;
  `validate_examples()` runs the same check on demand. The
  `prompt_builder` property stays the whole-builder customization surface.
  Demo: `demos/demo_named_prompt_instructions.py`.

- Generation options are carried or refused, never silently dropped. Every
  chat model declares the provider-neutral generation options it carries
  under the `generation_options` key of `get_model_capabilities()`, and
  `AbstractChatModel` refuses a name the bound model does not declare with a
  `ConfigurationError` before any transport call, so an option a provider
  has no field for is a typed wiring error rather than a raw error out of
  the SDK, a provider `DegradedResponse` for a local mistake, or a value the
  provider quietly ignores. `max_tokens` is declared by every shipped
  adapter, the agent's length-retry policy depending on it; the rest vary
  with the provider - Ollama carries the whole vocabulary, Gemini all but
  the two penalties (the API answers 400 for those on the flash models),
  OpenAI all but `top_k` (not a Chat Completions parameter), Anthropic
  sampling, budget and `stop` under the API's own `stop_sequences`, and
  HuggingFace sampling and budget. The load balancer fronts an arbitrary
  OpenAI-compatible server, so the wirer declares what their backend takes
  through its `generation_options` argument, defaulting to the portable set.
  An option value the Ollama endpoint cannot receive as JSON is refused the
  same typed way. The chat-model conformance suite's
  `generation_option_handling` check proves each declaration on the wire: a
  declared name reaches the recorded request payload, an undeclared name is
  refused with a `FairlibError`, and a model that declares nothing fails.
  Every chat model reads a call's option names through the base `str` once
  at its entry (`canonical_option_names` in `core/generation_options.py`,
  shared with the agent channel's check), so a `str`-subclass key is
  checked, aliased and sent under the same name on every adapter, and a
  call naming one option under two keys is refused with a
  `ConfigurationError`. A refusal names the offending object's type through
  `core/limits.py`'s `type_name`, which reads a type whose metaclass
  `__name__` raises as a fixed word, so the refusal stays a
  `ConfigurationError` whatever the caller handed in.

- A run's generation options travel with every model call, and a cut-off
  planner turn is reported as a truncation. `SimpleAgent.arun` takes
  `generation_options`, a mapping of provider-neutral generation options
  (`max_tokens`, `temperature`, `top_p`, `stop`, `seed`, ...) that the
  planner forwards to the model on every turn (the `aplan` contract
  documents the `generation_options` key), the stream consumer forwards on
  a stream, and a validator rewrite forwards on its direct call. The names
  that may travel are the provider-neutral vocabulary in
  `core/generation_options.py` (`frequency_penalty`, `max_tokens`,
  `presence_penalty`, `seed`, `stop`, `temperature`, `top_k`, `top_p`),
  checked at the run's entry and again where the planner forwards, with
  keys read through the base str type; any other name, an SDK's header or
  transport parameters among them, is refused with a `ConfigurationError`
  before any model call, so the agent channel cannot carry a credential or
  a destination on any adapter. Every
  adapter accepts `max_tokens` as the output budget under that one name:
  OpenAI, Anthropic and the load balancer natively, Gemini as
  `max_output_tokens`, Ollama as `num_predict` and HuggingFace as
  `max_new_tokens`. The output-budget contract is stated on the four
  `AbstractChatModel` call methods and pinned by the shared chat-model
  conformance suite: the `output_budget_accepted` check sends a budget
  and fails a model that does not carry the value into its request, so
  an adapter cannot pass the suite while dropping it. Each layer is
  aliased before it is merged, so a call's `max_tokens` outranks a
  construction-time provider name (a length retry's raised budget is never
  discarded by a stale default) while an explicit provider name in the same
  call still wins over its alias.
  `GeminiAdapter` also takes construction-time `options`, the same names a
  call may pass, checked at wiring time and overridden key by key by a
  call, and reports them in `describe_config`. A `PlannerParseError`
  carries the `usage` of the call whose text failed to parse, and the
  agent's `PlannerParseErrorEvent` carries `truncated` (the call stopped
  on `LENGTH`) and `retry_max_tokens`; a truncated turn's corrective
  message names the budget, not the format. The opt-in length-retry
  policy, `limits.agent.length_retry_max_tokens_step` and
  `length_retry_max_tokens_ceiling` (both 0 and off by default), raises the
  run's `max_tokens` by the step for the retry, up to the ceiling, when the
  run set a budget; a run that set none keeps the adapter's own budget and
  the event says so. `demos/demo_agent_usage_telemetry.py` drives the
  budgeted run through `generation_options` on both local backends.
- A Google Gemini adapter. `GeminiAdapter` in `modules/mal/` implements
  `AbstractChatModel` over the `google-genai` SDK, which the slim install
  ships beside `anthropic` and `openai`: sync and async invocation,
  streaming, and images carried as inline data parts typed from the image
  bytes themselves (JPEG, PNG, WebP, GIF, HEIC/HEIF; an image of an
  unidentifiable format is refused with a typed `ConfigurationError`
  before any bytes move, as is an image on a system message, since the
  API's system instruction is text only). System messages are hoisted
  into the request's system instruction, assistant turns take the API's
  model role, and a
  tool observation is sent as user text in its place in the conversation.
  The key comes from the constructor, `GEMINI_API_KEY`, or
  `GOOGLE_API_KEY` (a `gemini_api_key` slot joins `api_keys` in
  `settings.yml`); `timeout` reaches the SDK's own request deadline and
  the shared circuit breaker; the declared network egress is the public
  endpoint, so host grants gate it like every other remote adapter. Usage
  maps through the shared vocabulary in
  `modules/mal/usage_mapping.py`: `MAX_TOKENS` is `DoneReason.LENGTH`,
  the safety family is `CONTENT_FILTER`, the raw finish reason rides
  along, and thinking tokens count as completion tokens. Every one-shot
  call emits one `ModelInvocationEvent`. A candidate that stopped before
  any text (a thinking model that spent a small budget on its thoughts,
  or a safety stop) is an empty reply whose usage carries the stop
  reason; only a response with no candidate at all is a
  `MALFORMED_RESPONSE`. A call may set generation options only
  (sampling, budget, stop, seed, output shape, thinking, safety); any
  other field of the SDK's request config, `http_options` among them, is
  refused with a `ConfigurationError` before any call, so a call cannot
  move the request off the class's fixed destination. Image bytes are
  read through the base bytes type, so a subclass with its own reading
  hooks can neither raise out of the adapter nor misreport its format.
  The adapter passes the shared
  chat-model conformance suite on a recorded fake transport, joins the
  per-adapter timeout, tool-role, event, and egress test matrices, and
  `demos/demo_gemini_adapter.py` exercises it against the live API.
- Usage telemetry is a contract on every adapter, and agents can see it.
  Each chat model surfaces the provider's `Usage` record on every one-shot
  reply: OpenAI (usage block and `finish_reason`), Anthropic (usage block
  and `stop_reason`), the load balancer (its OpenAI-shaped body), Ollama
  (its counts and `done_reason`), and HuggingFace, which runs the model
  in-process and measures prompt and completion tokens with the model's
  own tokenizer, reporting `LENGTH` when the completion fills
  `max_new_tokens`. The overflow family (`length`, `max_tokens`) maps to
  the one `DoneReason.LENGTH` sentinel with the raw provider string kept.
  The provider vocabularies live in `modules/mal/usage_mapping.py`. Every
  one-shot call (`invoke` or `ainvoke`, wherever it starts: a planner
  turn, a validator rewrite, a direct call, the replay behind a simulated
  stream) emits exactly one `ModelInvocationEvent` on the bus bound with
  `bind_event_bus`: model name, provider, fairlib-measured wall-clock
  milliseconds, the `Usage` record, the outcome (`ModelInvocationOutcome`
  completed or failed, with the typed error class name), a blake2b digest
  of the request (the word `unavailable` when the request cannot be
  serialized), and the message count, never content. Accounting never
  fails or masks the call it describes: every read of the request or the
  reply is total, and a custom bus that raises on delivery is logged at
  warning rather than failing the call. The usage record is read off a
  reply or a stream chunk through one total reader (`reply_usage` in
  `core/model_invocation.py`) wherever the framework consumes it - the
  event, the stream result and the planner's stored turn - so a reply
  that cannot vouch for its usage yields none rather than a non-`Usage`
  value or a raw error. The planner's provider label and the
  event's identity are read through the one resolver in the same module,
  so both consumers validate a description the same way. `SimpleAgent`
  binds its bus to the model already, so an agent author subscribes to the
  event to see cost and truncation; `arun` keeps returning a string. The
  model identity the event carries is resolved once when the bus is
  bound, so a `describe_config` that cannot be read fails at wiring time
  as `ConfigurationError`. The turn a planner stores in memory carries the
  usage of the call that produced it (`FinalAnswer.usage`,
  `ToolCallBatch.usage`), so a session trace reproduces cost and
  truncation on its own, and the structured trace records the event. A
  stream's final chunk carries the usage record where the transport sends
  one (Ollama's terminal frame; the load balancer's single full-reply
  chunk), `consume_model_stream` returns a `StreamResult` of text and
  usage, and `ModelStreamEndEvent` gains `usage`; OpenAI and Anthropic
  streams report no usage yet. `OllamaAdapter` takes `options`
  (generation options sent with every call, overridden key by key by a
  call's kwargs) so a generation budget is a constructor and config
  setting like HuggingFace's `max_new_tokens`. Migration: the
  `usage_reporting` conformance check is unconditional and the
  `expects_usage` field is gone from `ChatModelConformanceCase`; drop the
  kwarg. The suite gains `model_invocation_event` (fifteen checks) and a
  recorded fake transport must carry a usage block. An adapter that
  overrides `bind_event_bus` calls the base implementation first.
- Default-deny `CapabilityBag` (tools, path prefixes, hosts, models) with
  spawn-time attenuation (`attenuate`), ambient security-manager scoping
  for worker delegation, and enforcement on tool dispatch, rooted-file
  path resolution, network egress (including input-derived hosts), and
  chat-model calls. Worker isolation clears memory per delegation and
  returns a provenance-tagged `WorkerSummaryResult` (issues #47, #65).
- Per-call usage telemetry on adapter replies: `Message.usage`, an
  optional `Usage` record (prompt and completion token counts,
  total_duration_ms, model, and a normalized `DoneReason` plus the raw
  provider string), attached to the message an adapter returns when the
  provider reports a usage block and `None` otherwise. `DoneReason` is a
  closed enum whose `LENGTH` value is the context/output truncation
  signal a caller branches on without matching provider text - the
  success-path stop reason, distinct from `StreamFinishReason` (stream
  lifecycle) and `DegradedResponse.Kind.CONTEXT_LENGTH` (the error path).
  `Message.to_dict`/`from_dict` round-trip the record, and it surfaces in
  `core/trace.py` structured traces. The `OllamaAdapter` maps Ollama's
  `prompt_eval_count` / `eval_count` / `total_duration` / `done_reason` /
  `model`; the shared conformance suite gains a `usage_reporting`
  check. An untrusted usage field - from a provider
  body or a tampered persisted record - is kept only when it already is
  its slot's type and is safe for every later render, and dropped to
  `None` otherwise (a non-string `done_reason` is kept as `OTHER`), so a
  malformed field never crashes the call or the session load; the
  `optional_int` (word-sized ints), `optional_float` (finite floats), and
  `optional_str` coercion primitives in `core/limits.py` back this.
  Existing code that ignores the new field is unaffected.
- Local/CI QA entrypoints (`make qa-fast`, `make qa`, `make qa-security`,
  `make qa-integrity`, `make package-smoke`, `make qa-deep`,
  `make requirements`) with an 85% coverage floor, Dependabot
  (`uv` + `github-actions`), dependency-review honesty path, and a
  locked-export `pip-audit` gate under `scripts/`.
- `test` extra gains `pytest-cov`, `pip-audit`, `uv`, and `build` so one
  `pip install -e ".[all,test]"` provides the QA toolchain.
- `requirements.txt` is generated from `uv.lock` via `make requirements`
  (never hand-edited); local `qa-integrity` checks drift.
- Blocking Semgrep (`.semgrep.yml`), gitleaks, and actionlint gates; review
  triage docs. CodeQL and CI LLM review remain UNAVAILABLE without GHAS /
  API secrets.
- Vision-capable messages: `Message.images`, a tuple of raw image bytes
  riding first-class on a conversation turn (excluded from repr; encoded
  to base64 text by `to_dict` so the session-storage JSON shape stays
  serializable, decoded back by `from_dict`). `from_dict` validates every
  images entry - base64 text (strictly validated, with the true character
  data materialized by the `exact_str` primitive before decoding, since
  the decoder consults the value's own `encode` method and a `str`
  subclass overriding it could otherwise raise or substitute content) or
  bytes-like values,
  materialized by the `exact_bytes` primitive in `core/limits.py`, which
  reads only the base type's buffer so a subclass hook (a `__bytes__` or
  `__buffer__` override) can neither raise across the boundary nor
  substitute content - and refuses anything else with
  `ConfigurationError`, the same type the session and checkpoint record
  loaders raise, so a malformed persisted record fails loudly on one
  typed channel instead of manufacturing image bytes or escaping as a
  raw builtin error. `OllamaAdapter` accepts a
  `vision` constructor flag, reports it in `get_model_capabilities()`
  under the `"vision"` key so callers branch on capability rather than
  adapter type, and lifts a message's images into the provider payload
  as base64 strings, attaching the `images` key only when a message
  carries them. Images are never silently dropped: an adapter whose
  capability dict does not declare vision refuses a message carrying
  images with a `ConfigurationError` (the shared guard lives on
  `AbstractChatModel`, and every shipped adapter's payload path calls
  it - in the HuggingFace adapter the guard fires before the
  no-chat-template prompt fallback, so the refusal reaches the caller
  on every path), and the conformance suite's vision check holds
  adapters to both halves - carriage when declared, typed refusal when
  not.
- `fairlib.conformance.chat_models`: the chat-model (adapter) conformance
  suite. Fifteen named checks written against the `AbstractChatModel`
  contract: the declared surface, a `ModelDescription` from
  `describe_config`, the capability dict, a sane token estimate, an
  assistant `Message` from every call, the system turn reaching the
  provider payload, statelessness across identical calls, honest image
  handling (sample images reach the provider payload when the model
  declares the vision capability, and are refused on the typed channel
  when it does not), the provider's usage block surfaced as
  `Message.usage` when the case declares the transport reports one,
  sync/async
  parity, streaming that concatenates to the one-shot content, failures
  on the typed channel (`AdapterError`, with `DegradedResponse` carrying
  the recovery policy), model capability gating against the ambient
  security bag, and cooperation with the event loop. An adapter
  author declares one `ChatModelConformanceCase` (the model, optional
  sample messages, a recorded-request hook for the wire-level checks, a
  failure-mode hook, an optional vision sample carrying image bytes, a
  determinism declaration, an optional timeout, an opt-in usage
  expectation) and
  reads a `ConformanceReport`; a check that could not observe the
  property it names reports skipped, never passed (a system turn with no
  content skips the delivery check, since an empty needle would match
  every payload). Every synchronous touch of the model - the surface
  reads, and the attribute lookups and coroutine construction behind
  each call, the case's transport-wired hooks, and the reads, validation,
  and rendering of everything the model returns - runs on its own
  daemon thread under the case's timeout, so a touch that never returns
  is a timed-out finding rather than a hang
  and never holds up loop shutdown or interpreter exit; a
  report-name read that never returns falls the subject back to the
  model's class name. Every adapter fairlib
  ships passes it over a recording fake transport
  (`tests/modules/mal/conformance/`). Both suites share the verdict
  types, and a report names its `subject`. Demo:
  `demos/demo_chat_model_conformance.py`.
- `fairlib.conformance`: the tool (effector) conformance suite. Thirteen
  named checks written against the `AbstractTool` contract and the executor:
  the declared attributes, the catalog entry rendered from the input schema,
  the typed output on a sample input, failure on the typed channel (the tool
  itself raises `ToolInvocationError`), the declared side-effect class
  against observed behavior for the read classes (identical observations
  for identical input, an untouched watched root), cooperation with the
  event loop, and the observation backstop reached with the dict shape a
  planner produces, directly and through `CompositeToolRegistry`. A check
  that could not observe the property it names reports skipped, never
  passed. A tool author declares one `ToolConformanceCase` (the tool, a
  sample input, an optional failing input, an optional reset hook for a
  single-use mutating sample, an optional timeout) and reads a
  `ConformanceReport`; nothing the tool throws escapes a check, whatever
  its base class (a failing tool is described, not thrown), the suite
  treats the tool as untrusted
  (every attribute read under a guard, every rendered text measured as an
  exact str, report lines kept to plain visible text so a control byte in
  a tool-authored name or message cannot forge one, and the required-field
  probe done as a single validation of an empty payload so its cost stays
  linear in the declared schema, with enforcement evidenced only for
  plainly named fields - a field that validates through an alias is
  reported unobserved, never passed on inferred evidence), is pytest-free,
  ships in the wheel, and its public names are importable from the fairlib
  top level alongside the rest of the public API.
  Every tool fairlib ships passes it
  (`tests/modules/action/tools/test_shipped_tools_conform.py`),
  MCP-backed tools included, and a guard test that walks the package on
  disk fails when a tool appears without a case. Demo:
  `demos/demo_tool_conformance.py`.

### Fixed

- Worked-example validation and the key-value response matcher run in
  time linear in the text's length. The JSON turn splitter scans each
  candidate object once and decodes only that object, and the key-value
  label finders check a label's line start without rescanning the line,
  so a large or malformed example, or a long key-value response, cannot
  stall the event loop at any `limits.planner.max_kv_response_chars`
  setting. The repeated-entry-name check runs in time linear in the
  entry count, in both the agent config loader and `PromptBuilder`,
  which share one implementation.

- A format instruction or example name given as a `str` subclass is
  read as plain text wherever `PromptBuilder`, the agent config export,
  and example validation compare or report it, so the subclass's own
  hash, equality, or repr never runs; a name that is not a string is
  refused with a `ConfigurationError`.

- `SimpleReActPlanner`'s mandatory format instructions demonstrate the
  complete Action block. Both worked examples (the packed-fields WRONG
  case and the JSON RIGHT case) show the `tool_name:` line above the
  `tool_input:` line, carrying a bracketed placeholder rather than a
  plausible tool name (a named example tool is imitated as a real call
  by some models), and the closing instruction names the two-line
  block instead of the `tool_input:` line alone, so a model that imitates
  the demonstrated shape emits the line the parser requires. Measured on
  a coder-shaped prompt before the change, `qwen2.5:14b` omitted
  `tool_name:` on every first attempt (2.00 model calls per turn) while
  `llama3.1:8b` did not (1.00); the same prompt is meant to cost one call
  regardless of the model behind the adapter. When a response still omits
  a required line, the `PlannerParseError` names the missing line and the
  lines that were present, and, on a turn the output budget did not cut
  off, that wording is what the agent's corrective retry message carries
  back to the model. The omitted labels also travel as data:
  `PlannerParseError.missing_labels` and
  `PlannerParseErrorEvent.missing_labels` hold them in contract order,
  empty when the planner made no line-level diagnosis. The diagnosis is
  bounded by `limits.planner.max_kv_response_chars` like the matcher, so
  a response over the cap is not searched a second time. A test renders each
  text planner's prompt and asserts every demonstrated `tool_input:` line
  sits under a `tool_name:` line and that the closing instruction names
  the block; the two SimpleReActPlanner prompt snapshots are regenerated
  for the new text.

### Changed

- Breaking: a planner refuses an example its own parser cannot read. The
  first plan call, `render_system_prompt` or config capture after a new or
  edited builder raises `ConfigurationError` naming the example and the
  failing turn, where the example used to be sent to the model and
  imitated into a failed parse on every call. Agent config documents are
  written as version `1.2`, since a named entry is an object older
  readers reject; versions `1.0`, `1.1` and `1.2` all load. Migration:
  fix or remove an example the error names, and read `1.2` files with
  this release or later.

- The conformance and chaos suites are top-level packages:
  `fairlib.conformance` and `fairlib.chaos`. A shipped proving
  instrument is concrete implementation, not test code, so nothing in
  fairlib lives under a testing umbrella. Migration: imports of
  `fairlib.testing.chaos` (0.6.2) become `fairlib.chaos`; the
  conformance suite has only ever shipped as `fairlib.conformance`.
- `OllamaAdapter` rebuilds its httpx client when a direct async call
  arrives on a different event loop than the last one: the client's
  connection pool is bound to the first loop that uses it, and a caller
  hopping loops would otherwise hit the raw RuntimeError from the pool.
  A test double installed on the client attribute is never replaced.
  The synchronous invoke and stream drive each call on a per-call
  ephemeral client, closed on the private loop before that loop closes,
  so the bridges never mutate or close adapter client state, one
  adapter instance is safe for concurrent sync calls across threads,
  and an installed test double is passed through untouched (a genuine
  httpx client installed on the attribute serves the async path only).
  Surfaced by the first live conformance run of the adapter, where the
  parity and streaming checks crossed loops and hit the raw
  RuntimeError from the pool.
- `AnthropicAdapter` relays the sampling parameters `temperature`,
  `top_p`, and `top_k` to the provider through the SDK's `extra_body`
  channel on both `ainvoke` and `astream`, matching the anthropic 1.x
  client signature, which accepts no typed sampling keywords.
- `AnthropicAdapter.stream` and `OllamaAdapter.stream` drive their
  async generators on a private event loop, so a caller thread that
  has no event loop of its own can iterate them; a failure while
  closing the underlying generator is logged, never discarded. The
  chat-model conformance suite holds every shipped adapter to this.
- Shipped tools whose bodies block hand that work to a thread, so the event
  loop stays free for everything else on it (the event bus, streaming,
  sibling agents, and the parallel read group) while the work runs:
  `CodeExecutionTool` (the test runner), `ShellTool` (the command),
  `GraphingTool` (the sandbox and plotting), `WebDataExtractor` (fetching
  and parsing); `GradeEssayFromRubricTool` and `GradeCodeFromRubricTool`
  await the chat model's `ainvoke`; `RAGQueryTool` awaits the retriever's
  `aretrieve`. A body handed to a thread owns every piece of state it
  touches (the `SideEffect` docstring states the rule): `GraphingTool`
  serializes its plot execution process-wide because pyplot keeps one
  figure stack per process, and `WebDataExtractor` serializes fetches on
  its shared HTTP session because a `requests.Session` is not safe to use
  from two threads at once. The loop check of the conformance suite holds
  every shipped tool with a behavioral case to this. The sandbox has no
  timeout of its own, so a plot that never returns holds the serialization
  point; `limits.graphing.render_wait_seconds` bounds how long a later
  render waits for it before failing with a `ToolInvocationError` of kind
  `TIMEOUT` (0, the default, waits as long as it takes).
- `CodeExecutionTool` runs each submission in its own temporary working
  directory: the submission is the module `student_code` and the tests run
  from `test_submission.py` with that directory as the working directory,
  so concurrent calls never see each other's files and nothing is written
  where the process runs. Migration: the older module name
  `temp_student_code` is an alias module for the submission, so a test
  written against either name resolves to it and the test text is never
  edited; write new tests against `student_code`. A test that reads files
  relative to the process working directory resolves them against the
  temporary directory.
- `GraphingTool` names each plot file uniquely per call (a timestamp plus a
  random suffix), so two renders in the same second never share a file or
  report each other's image.
- `pypdf` is pinned to 6.16.1 (the three advisories published against
  5.6.0 are fixed there), so the `pip-audit` gate passes on a branch cut
  from `main`. The PDF extractor imports `PyPDF2` first and falls back to
  `pypdf`, and `PdfReader` is unchanged across the bump.

## [0.6.2] - 2026-08-28

### Breaking

- Custom `AbstractToolRegistry` subclasses must implement `_register_tool` instead
  of overriding `register_tool`; name validation (including the `final_answer`
  reservation) is enforced by the base `register_tool` template method.
- Custom `AbstractToolExecutor` implementations must implement the read-only
  `tool_registry` property (see `core/interfaces/executor.py`).

### Added

- Typed agent configuration documents (`AgentConfigDocument`, `MultiAgentConfigDocument`)
  in `fairlib.core.agent_config` with prompt wire models (`PromptCapture`, `PromptContent`)
  in `fairlib.core.prompts.models`.
- `AgentFactory` in `fairlib.modules.agent.factory` with injectable tool and
  planner registries; export, save, load, and hot-reload entry points.
- Top-level `fairlib` exports: `save_agent_config`, `load_agent`,
  `load_prompts_into_agent`, `save_multi_agent_config`, `load_multi_agent`,
  `extract_config`, `extract_multi_agent_config`, `deterministic_view`, and
  `AgentFactory`.
- `describe_config()` on all shipped MAL adapters returning typed `ModelDescription`.
- `PromptsReloadedEvent` emitted when prompt content is hot-reloaded into a running agent.
- Smarter SummarizingMemory compaction (issue #52): cheap deterministic
  snip of long tool observations before an LLM summary; optional
  `max_context_tokens` / `overhead_token_count` token-budget trigger;
  summary reinjected as a user/assistant exchange (role alternation);
  optional `AbstractArtifactReGrounder` / `PathArtifactReGrounder` to
  re-read ground-truth artifacts after compaction; incremental pinned
  message counter (no O(history) scan on every `add_message`). New
  `SummarizationReason` values: `TOKEN_BUDGET_EXCEEDED`,
  `CHEAP_PASS_SUFFICIENT`, `PINNED_OBSERVATION_SNIPPED`, `PLUGIN_DEGRADED`.
  Re-grounded artifacts inject as user-role untrusted content (not system).
  Summary detection uses `SUMMARY_MARKER_KEY` metadata. Demo:
  `demos/demo_smarter_compaction.py` (live model by default via
  `FAIR_LLM_DEMO_MODEL`).

- Two-sided RAG grounding (issue #64): `GroundedContextBuilder` numbers
  retrieved hits as `[S1]..[Sn]` and injects a cite-only instruction;
  `CitationVerifier` checks generated citations against that allowed set
  (and an optional `AbstractSourceLookup`) and reports a fabrication rate
  that excludes `could_not_check` and `source_unreachable`.
  `RAGQueryTool` observations use the numbered format, accumulate a
  session-scoped `grounded_context` across retrieves, and expose
  `reset_grounding()`; the tool result carries no `Observation:` marker of
  its own (the planner adds the framework marker once). External lookup is
  opt-in via `AbstractSourceLookup` (no concrete HTTP lookup ships in this
  release). Demo:
  `demos/demo_two_sided_grounding.py` (live local model by default).

- `fairlib.testing.chaos` - seeded fault-injection helpers (`FaultInjector`,
  `ChaosScenario`, `ChaosEventBus`) for reproducible resilience tests.
  Scenarios walk a deterministic schedule that dispatches provider failures and
  timeouts through real MAL paths; harness-level `RUN_ABORT` aborts `run_scheduled`
  with partial results; `DROP_EVENT` is proven against a real `ToolExecutor` in
  `test_drop_event_hides_executor_tool_post_event` (not the synthetic schedule walk);
  tool-raised chaos errors are absorbed by
  standard tool-error isolation (demonstrated); session save/restore is exercised
  via `JsonSessionStore` against a real agent.
- Root-level exports: `load_agent`, `save_agent_config`, `BreakerState`,
  `CircuitBreakerRegistry`, `DocumentProcessor`, and
  `create_mcp_enhanced_registry` now resolve from the package root and are
  listed in `__all__`, locked by `tests/test_public_api.py`.
- `documents` optional extra (`pdfplumber`, `pdf2image`, `pytesseract`) for
  `DocumentProcessor` PDF ingestion; `[all]` includes it. The README notes the
  `poppler`/`tesseract` system binaries pip cannot install.
- `fairlib.core.text_hygiene`: `collapse_untrusted_text` renders untrusted
  text as one bounded visible line for a prompt, `strip_invisible_text`
  removes invisible characters from a data body while keeping its line
  structure, and `log_safe` is the one-line form for a log record. Invisible
  means Unicode Cc (except newline, tab, and carriage return), Cf, and the
  whole Default_Ignorable property (variation selectors, the combining
  grapheme joiner, script fillers, and the reserved code points in those
  blocks), so the invisible-ink byte channel is closed while ordinary
  combining accents survive. Both transforms are opt-in; see Changed.
- `RAGQueryTool` invisible-strips each retrieved passage body (when text
  hygiene is on) before the grounder numbers and frames it, so a poisoned
  document cannot smuggle a zero-width or bidi-override payload into the
  grounded observation.
- MCP tool adapter: schema property descriptions survive into the
  synthesized Pydantic input model, and every piece of server-declared text
  that reaches the tool catalog (property descriptions, property names, the
  tool name) passes through `collapse_untrusted_text`, bounded by
  `limits.mcp.max_schema_text_chars` and `limits.mcp.max_tool_name_chars`.
  The raw property name is kept as the field alias and the raw tool name for
  wire dispatch, so the server still receives its exact keys. When two
  server-declared tool names clean to the same catalog name the registry
  keeps the first and drops the collision with a warning. Malformed or
  hostile schema shapes (null property definitions, boolean sub-schemas, a
  non-list `required`) degrade to a plain description instead of dropping
  the tool. Tool results are invisible-stripped with line structure kept
  (all format characters go, including zero-width joiners, a deliberate
  security-over-fidelity trade). Per-server caps on `MCPServerConfig`,
  each 0 (unlimited) by default: `max_tool_description_chars` bounds the
  description line, a schema declaring more than
  `max_tool_schema_properties` properties or `required` entries falls back
  to the permissive extra-allow input model (the tool still dispatches;
  the call-time allowlist reads the raw schema), and tools past
  `max_tools_per_server` are dropped with a warning. The registry builds
  adapters in a worker thread, tracks tool ownership by exact server
  identity (never by prefix matching) so `remove_server` and
  `get_tools_by_server` cannot claim another server's tools, refuses a
  server name that extends another's at an underscore boundary (`docs` vs
  `docs_internal`) with a `ConfigurationError` because the composite
  catalog names would collide, refuses `register_tool` on a name already
  registered, swaps a server's replacement tool set in atomically after
  discovery, and drops a definition without a usable string `name` (the
  adapter raises the typed `MCPError`) while keeping the server's other
  tools.
- `DocumentProcessor.stats` gains `files_skipped_missing_deps`, counting
  files skipped by the folder loaders because an optional extra is not
  installed, so stats account for every attempted file.

### Changed

- Every cap fairlib applies lives in `settings.yml` under `limits:` and
  defaults to 0, which means unlimited; hardening is opt-in. The framework
  ships without bounds so the effect of an unbounded tool result, summary, or
  upload is visible rather than hidden. `fairlib.core.limits` (`limit`,
  `limit_float`, `switch`, `bounded`, `unlimited`) reads the values without
  importing the settings module at import time, so core modules can use it.
  `bounded` is the plain head cut in fairlib: a cut string is exactly the
  cap long and ends with `...`, so a trace, event, or report shows where a
  cut happened; `collapse_untrusted_text`, `log_safe`, the schema hint on a
  validation failure, and the lifecycle-hook audit values all cut through
  it, as do the `WebDataExtractor` context and extraction text
  (`limits.extraction`), the worker tool's raw_output and the parse-error
  wording in the agent's correction message (`limits.agent`), and the text
  every planner carries on a repair event
  (`json_recovery.event_text`, bounded by `limits.planner.max_event_text_chars`
  for `ReActPlanner` and `SimpleReActPlanner` alike). The compaction snips
  that keep a head and a
  tail, and the executor's observation cut, carry their own markers naming
  the dropped length. The module constants and inline literals that held
  these values are gone:

  | Setting | Read by | Replaces |
  |---|---|---|
  | `limits.observation.max_result_chars` | `ToolExecutor`, every observation | per-tool caps, `MCPServerConfig.max_tool_result_chars` |
  | `limits.observation.max_schema_hint_chars` | `ToolInputValidationError.render_observation` | `_MAX_SCHEMA_HINT_CHARS` |
  | `limits.planner.max_raw_output_chars` | `PlannerParseError.raw_output` | `PLANNER_RAW_OUTPUT_MAX` |
  | `limits.planner.max_event_text_chars` | planner repair events | `_EVENT_TEXT_MAX` |
  | `limits.planner.max_stream_hold_chars` | `KVFinalAnswerStreamFilter` | `_MAX_HELD` |
  | `limits.planner.max_kv_response_chars` | `match_simple_react_kv` | `_SIMPLE_REACT_KV_MAX_CHARS` |
  | `limits.agent.max_event_raw_output_chars` | `PlannerParseErrorEvent.raw_output` | `_RAW_OUTPUT_EVENT_MAX` |
  | `limits.agent.max_verification_feedback_chars` | verifier and lifecycle-hook feedback | `_VERIFICATION_FEEDBACK_EVENT_MAX`, `_HOOK_AUDIT_VALUE_MAX` |
  | `limits.agent.max_tool_retry_after_seconds` | tool retry delay clamp | `_MAX_TOOL_RETRY_AFTER_SECONDS` |
  | `limits.agent.max_steps_ceiling` | `load_agent` step validation | `_MAX_STEPS_CEILING` |
  | `limits.agent.max_worker_raw_output_chars` | `WorkerAgentTool` rejected-answer raw_output | literal 200 |
  | `limits.agent.max_correction_chars` | parse-error wording in the agent's correction message | literal 500 |
  | `limits.extraction.max_llm_text_chars` | fetched page, document, or table text in every `WebDataExtractor` prompt (`_prompt_text`) | literal 5000 |
  | `limits.extraction.max_context_chars` | the extraction context in every `WebDataExtractor` prompt and in result metadata (`_prompt_context`) | literal 200 |
  | `limits.logging.max_record_chars` | `log_safe`, safe logging | `_DEFAULT_LOG_MAX_CHARS` |
  | `limits.memory.max_summary_chars` | `SummarizingMemory` | `_DEFAULT_MAX_SUMMARY_CHARS` |
  | `limits.memory.observation_snip_chars` | `SummarizingMemory` (0 never snips) | `_DEFAULT_OBSERVATION_SNIP_CHARS` |
  | `limits.memory.max_artifact_chars` | `PathArtifactReGrounder` | `_DEFAULT_MAX_CHARS` |
  | `limits.mcp.max_schema_text_chars` | MCP schema property text | `_MAX_SCHEMA_TEXT_CHARS` |
  | `limits.mcp.max_tool_name_chars` | MCP tool names | `_MAX_TOOL_NAME_CHARS` |
  | `limits.documents.max_upload_name_chars` | `save_uploaded_file` | `_MAX_UPLOAD_NAME_CHARS` |
  | `limits.documents.max_upload_mb` | `save_uploaded_file` | `rag_system.document_processing.max_upload_bytes` |
  | `limits.autograder.max_report_name_chars`, `max_raw_output_chars` | grade reports | `_MAX_REPORT_NAME_CHARS`, `_MAX_RAW_OUTPUT_CHARS` |
  | `limits.files.max_read_bytes`, `max_write_bytes` | `ReadFileTool`, the write and edit file tools | `DEFAULT_MAX_BYTES`, `DEFAULT_MAX_WRITE_BYTES` |
  | `limits.shell.default_timeout_seconds`, `max_timeout_seconds` | `ShellTool` (0 = no timeout) | `DEFAULT_TIMEOUT_SECONDS`, `MAX_TIMEOUT_SECONDS` |
  | `limits.events.subscriber_warn_threshold` | `AgentEventBus` (0 = never warn) | `_SUBSCRIBER_WARN_THRESHOLD` |

  `MCPServerConfig.max_tool_description_chars`, `max_tool_schema_properties`,
  and `max_tools_per_server` stay per server and default to 0. Constructor
  overrides keep working where they existed (`SummarizingMemory`,
  `PathArtifactReGrounder`, `ReadFileTool`, the write tools, `ShellInput.timeout`)
  and `ToolExecutor` gains `max_observation_chars`. The shipped state costs
  what it says: no shell timeout unless one is set, no clamp on a
  tool-supplied `retry_after`, no bound on the streaming parser's hold
  buffer, and no observation snipping in compaction.
  `demos/mcp/hostile_demo_settings.yml` is a copy-and-paste hardened profile.
- Text hygiene is opt-in under `text_hygiene:` (`strip_invisible`,
  `collapse_untrusted`, both off). Until switched on, `strip_invisible_text`
  returns its input and `collapse_untrusted_text` only bounds length. A
  `max_chars` of 0 or `None` is unbounded for both helpers and for `log_safe`.
  One vendored table of invisible code points drives both the membership
  check and the regex, and the strip is a single regex substitution.
- Safe logging: every fairlib module obtains its logger from
  `fairlib.core.log.get_logger`, which attaches a filter that, when
  `logging.safe_logs` is on (off by default), collapses each record's message
  and arguments to one line bounded by `limits.logging.max_record_chars` (every
  non-string argument, numbers and bytes included, is wrapped so `%s`, `%r`,
  `%a`, and `format()` render the collapsed text, numeric conversions
  delegate to the object so `%d` and `%x` keep working, and a conversion that
  raises renders as a fixed token),
  and renders an attached `exc_info` traceback or `stack_info` to one bounded
  line the same way (an exception message carries the same untrusted text).
  Log call sites do not call `log_safe` by hand; `log_safe` stays exported
  for one-off use.
- One observation cap: `ToolExecutor` bounds every tool result and rendered
  failure at the point the observation is built
  (`limits.observation.max_result_chars`, one marker,
  `fairlib.modules.action.executor.OBSERVATION_TRUNCATION_MARKER`).
  `WebSearcherTool`'s `max_result_chars` config key,
  `WebDataExtractor(max_result_chars=)`, the RAG tool's `max_result_chars`,
  and `MCPServerConfig.max_tool_result_chars` are gone. Framework-authored
  observations the agent synthesizes itself (a missing observation, a hook
  veto, an abandoned retry) and text a post-tool lifecycle hook substitutes
  are not capped; verifier feedback appended to an observation is bounded by
  `limits.agent.max_verification_feedback_chars`.
- `KnowledgeBaseQueryTool` is `RAGQueryTool` in
  `fairlib.modules.action.tools.rag_tool`, its input model is `RAGQueryInput`,
  and its tool name is `search_knowledge_base`; the description does not
  speak of course materials. Prompts that name the old tool must change.
- Demos: every demo assembles the `SimpleAgent` it exercises.
  `demo_two_sided_grounding` runs retrieval through `RAGQueryTool` inside an
  agent and verifies the agent's answer; `demo_hard_timeout` shows the typed
  timeout at the adapter and out of `agent.arun`; `demo_huggingface` ends by
  putting the adapter behind an agent; `demo_smarter_compaction` Part 2
  drives an agent over `SummarizingMemory`; `demo_structured_output` uses
  `arun(validator=...)` instead of a hand-rolled retry loop.
  `demos/mcp/mcp_hostile_server.py` declares tools that abuse every channel
  into the prompt, and `demo_mcp_hostile_server.py` connects an agent to it
  under the shipped settings, then under `hostile_demo_settings.yml`, prints
  what reaches the model each time, and runs a real model over the hardened
  registry (`demo_mcp_single_agent.py` is gone; plain MCP tool calling is
  `demo_mcp_agent_tool_calling.py`).
- Demos never contain `assert` (rule in `CLAUDE.md`, enforced by the
  `py-guard` hook): `demo_multi_tool_turn`, `demo_smarter_compaction`,
  `demo_agent_config_export_load`, and the MCP demo print what happened
  instead. The scripted-only switch (`FAIR_DEMO_SCRIPTED_ONLY`) is gone; a
  demo always runs its model.
- Presentation text is ASCII across the repository: emoji, bullets, arrows,
  em dashes, and smart quotes in demos, prompts (`fairlib.utils.rag_prompts`),
  the `WeatherTool` result, test comments, and the README folder tree are
  spelled in ASCII. Invisible-character constants in the hostile MCP server
  and the text-hygiene tests are written as `\u` escapes so nothing hidden
  sits in the source.
- CI (`.github/workflows/tests.yml`) runs only for pull requests whose base
  is `main` (plus manual dispatch); pushes to feature branches do not run it.
- `ToolExecutor.aexecute` raises a typed `ToolInvocationError` for every
  failure on the single-call path, as `aexecute_batch` already did: a tool
  input the JSON encoder rejects (a lone surrogate the model emitted), a
  security manager that raises from `validate_input`, or a result whose
  rendering raises are all wrapped, never an untyped error out of the
  executor. Every plain head cut in fairlib (`fairlib.core.limits.bounded`,
  which the hook and verifier feedback bounds, the planner and event text
  bounds, and the MCP and autograder caps all use) and the observation cap
  measure and slice an exact `str` (`fairlib.core.limits.exact_str`), so a
  `str` subclass that lies in `__len__`, `__getitem__`, or `__str__` cannot
  slip past a configured cap.
- `SimpleAgent` tool retry: a `retry_after` the tool did not supply as a
  number (a header string, a bool, an object whose conversion raises) means
  no delay; it no longer raises out of the step loop.
- `FairlibError.__str__` never raises and always returns an exact `str`: a
  tool or plugin that raises a typed error with a message object whose
  `__str__` raises or lies renders as an unrenderable-message token, so the
  typed error survives every f-string, observation, and log line that
  formats it.
- `fairlib.core.limits.exception_text` is the one way a caught exception
  becomes message text at a plugin or provider boundary: `DegradedResponse`
  and `ToolInvocationError` classification, the action-verifier, lifecycle
  hook, and validator wrappers, the tool-retry and `describe_config`
  boundaries, `AgentFactory` construction errors, the executor's
  schema-mismatch message, the MCP tool adapter, the HuggingFace and
  load-balancer adapters' own diagnostics, and the RAG, grading, and
  extraction tools' failure paths all use it, so an exception whose
  `__str__` raises or lies renders as an unrenderable token instead of
  escaping untyped. Its companion `exception_type_name` renders the type
  name the same way (a metaclass whose `__name__` raises reads as
  "exception"); `FairlibError`'s own fallback and
  `BasicSecurityManager.sandbox_code_execution`'s error text use the
  helpers too. `exact_isinstance` classifies a caught exception by its real
  type, as an `except` clause does, so a `__class__` property that raises
  or lies cannot break `ToolInvocationError` classification, the circuit
  breaker, the egress check, the batch-dispatch wrappers, or the
  HuggingFace adapter's degrade path.
- `LoadBalancerAdapter` reports a load-manager body that is not JSON, or
  not a JSON object, as a typed `DegradedResponse` of kind
  `MALFORMED_RESPONSE` on every path that reads one (chat, health,
  supported models); a `supported_models` entry that is not a list is the
  same typed signal, and each name in it is read as an exact `str`.
  `DegradedResponse` reads a provider exception's
  `status_code`, `response`, and `retry_after`, and `ToolInvocationError`
  reads an httpx response's status, under the same guard (a property that
  raises reads as absent). Wrapper messages name the exception type and
  its text instead of its `repr`. `autograder_utils._safe_display` hands
  the raw value to `bounded`, which converts it under the same guard.
- `AdvancedCalculusTool` parses expression text with the `ast` module and
  builds its SymPy objects over a fixed allowlist of operators (`+ - * / **`,
  unary sign), constants (`pi`, `E`, `oo`), and functions (trigonometric,
  hyperbolic, `exp`, `log`/`ln`, `sqrt`, `Abs`); `sympify`, whose parser
  falls back to `eval`, is never handed model-authored text. Attribute
  access, subscripts, calls to any other name, keyword arguments, strings,
  and non-numeric constants read as the tool's usual "Error parsing" observation
  (a typed `ToolInputValidationError` at the parse seam), so
  `derivative(__import__('os').system(...), x)` is rejected, not executed.
  The variable of a command must be a plain identifier, and numeric
  constants must be finite. The size of every number the tool handles is
  bounded by the interpreter's integer-literal digit limit
  (`sys.get_int_max_str_digits`, 4300 by default, 0 = no limit): one
  measure, the largest number (rational or float, a float read from its
  binary exponent) anywhere in a value, is applied to every value the
  walker builds after SymPy builds it, so a number with more digits than
  that (a coefficient SymPy distributes, as in `(10**4299*x)**4300`, or a
  float such as `1e308**15`, included) or a power whose exponent's integer part
  (a float exponent measured the same way)
  is larger than that (rational exponents and exponents SymPy composes, such
  as `(x**4300)**4300` or `exp(10**7*log(x))`, included) is refused before
  any further computation; a power is estimated from the largest number
  in its base before it is evaluated, a definite integral whose estimate
  exceeds the limit is refused before integrating, and a result the
  interpreter cannot render within the limit is the same refusal. So
  `9**9**9`, `2**(10**10/3)`, `integral((x**4300)**4300, x, 0, 1)`,
  `derivative((10**4299*x)**4300, x)`, and `derivative(10**4298*x**4300, x)`
  all read as "too large to evaluate" instead of occupying the process or
  echoing the interpreter's advice. The rule bounds the numbers SymPy
  builds and renders; the algorithmic cost of a symbolic computation on
  small numbers stays SymPy's own.
  Parser and walker limits (source size, nesting depth) and a call with
  the wrong number of arguments are the same typed rejection, and the tool
  renders every failure through `exception_text`.
- `GraphingTool` raises a `ToolInvocationError` carrying its tool name for
  every failure: input with no plottable data, plotting code the sandbox
  rejected or that produced no file (`raw_output` carries the code), and any
  other error on the render path, wrapped through `ToolInvocationError.wrap`.
  The executor renders and audits the failure; the tool emits no error JSON
  and no error log record of its own, and a preview image that cannot be
  generated is logged through `exception_text` while the plot is still
  saved. Success is still the JSON metadata document.
- The interactive calculator demos (`demo_advanced_calculator_calculus.py`,
  `demo_single_agent_calculator.py`) end the session at end of input, so a
  piped run exits after its last question.
- `WebDataExtractor`'s API-documentation and form-interface prompts bound the
  fetch's resolved URL (server-chosen through redirects) by
  `limits.extraction.max_llm_text_chars`, the same cap as the fetched text.
- Safe logging: a `Mapping` argument that raises while the filter rebuilds
  it is replaced by a stand-in that renders every `%(key)s` as one
  unrenderable token, so a hostile mapping costs the record its values and
  never the log call.
- `SimpleAgent`'s per-step machinery lives in sibling modules under
  `fairlib.modules.agent`: `turn_normalize` (input and plan shapes),
  `hooks` (the three lifecycle points), `tool_retry` (re-dispatch of
  retryable failures), `verification` (post-action checks), and `screening`
  (the shared outcome shape). The public class surface is unchanged.
- Comments and docstrings across `fairlib/` say what the code does and why
  in plain prose; no markdown, no history, no threat-model essays.
- README: the install section is split into "Use fairlib in a project"
  (`pip install fair-llm` and the extras) and "Develop fairlib" (clone and
  `pip install -e ".[all,test]"`).

- Compaction reinjection sinks clean untrusted text: the model-written
  summary body is bounded by `limits.memory.max_summary_chars` (or
  `SummarizingMemory(max_summary_chars=)`), invisible-stripped, and
  banner-neutralized before it is framed, and `PathArtifactReGrounder` does
  the same to each file body bounded by `limits.memory.max_artifact_chars`.
  The banner vocabulary and the neutralizer live in
  `fairlib.modules.memory._compaction_text`; the neutralizer runs after the
  invisible strip (so a zero-width-split banner is caught when
  `text_hygiene.strip_invisible` is on), rewrites a spelled banner phrase to
  a hyphen-joined token, and absorbs the bar run touching it. The banner
  grammar accepts any Unicode dash-punctuation character, the minus sign,
  and the box-drawing horizontals as a bar, and the braille blank as a
  space (the bar set is the minus sign, the horizontal line extension, and
  every horizontal in the Box Drawing block, derived from the interpreter's
  character names); tests pin the dash table and the derived set. The
  pass is idempotent and is defense in depth: summary and re-ground
  detection keys on Message metadata, never on this text.

- `autograder_utils.format_report` and `aggregate_and_format_report` now
  sanitize the untrusted grade file name and the grading model's output in
  the report string they return, not only in their log lines. This covers
  the success path as well as the error paths: the model-authored
  `overall_feedback`, per-criterion `justification`, and `criterion` fields
  of a well-formed grade are invisible-stripped and length-bounded (the
  criterion label collapses to one line, prose keeps its structure) before
  they render, so a submission that steers the grader into a valid grade
  whose text fields carry a payload cannot smuggle a hidden or forged line
  into a report a downstream agent or UI re-reads. The bounds are
  `limits.autograder.max_report_name_chars` and `max_raw_output_chars`.
  `format_report` also holds its "always return a report, never raise over
  the fairlib boundary" contract on any malformed model output: the
  parse-failure branch catches the whole `ValueError` family (a grading
  model can emit a JSON integer literal past CPython's digit limit, which
  `json.loads` raises as a bare `ValueError`, not the `JSONDecodeError`
  subclass), and a final guarded branch degrades any other unanticipated
  failure to a marked error report while logging the unexpected type.
- `ToolInvocationError.render_observation` passes the rendered failure line
  through `collapse_untrusted_text` (one visible line when text hygiene is
  on); failure detail can quote whatever the tool talked to, so it gets the
  same treatment as a result. Length is the executor's job.
  `ToolInputValidationError.render_observation` appends the schema hint
  with its newlines kept, bounded by `limits.observation.max_schema_hint_chars`.
- `DocumentProcessor.save_uploaded_file` treats the caller-supplied file
  name as untrusted: it rejects a non-string name, reduces it to a bare
  basename, strips trailing dots and spaces, collapses the name to one
  visible line bounded by `limits.documents.max_upload_name_chars` (control,
  format, and invisible characters removed when text hygiene is on; a cut
  name ends in the cut marker), and verifies the resolved path stays under
  `files_directory`, raising `DocumentProcessingError` otherwise. Any
  `ValueError`/`OSError` raised while normalizing a hostile name (an embedded
  NUL, mixed separators) is converted to `DocumentProcessingError` so no
  untyped error crosses the boundary. The basename reduction and the
  containment check close path traversal (an absolute or `..`-bearing name
  handed straight to `os.path.join` discards the base directory or keeps the
  `..`, an arbitrary-file write outside the upload directory), and the name
  collapse closes log injection (a name carrying a newline forges a log
  record). The write opens with `O_NOFOLLOW`
  where the platform provides it, so a symlink planted at the target name
  between the containment check and the write is refused in the open
  syscall itself (surfaced as `DocumentProcessingError`) rather than
  followed - closing the check-then-act window instead of narrowing it.
  Upload content is bounded by `limits.documents.max_upload_mb` when set:
  an oversize base64 payload is rejected on its encoded length before the
  decode allocates, and the byte length is checked again before the write.
- `DocumentProcessor`: a file whose extractor needs a missing optional extra
  now surfaces the actionable `ImportError` instead of silently yielding zero
  segments; the folder loaders skip such files, keep the rest of the corpus,
  and log the install guidance.
- `enable_ocr` now defaults to `False` (was `True`) in both the config schema
  and `settings.yml`. OCR needs the optional `documents` extra plus the
  poppler and tesseract system binaries that pip cannot install, so a base
  install must not assume it. With the default off, a base install
  constructs and ingests non-OCR formats without touching the extra; a user
  who sets `enable_ocr: true` without the libs now gets a loud
  `MissingExtraError` at construction (it reliably signals intent). Consumers
  that relied on OCR-by-default must set `enable_ocr: true` explicitly.
- `pillow` 11.2.1 -> 12.3.0, in both `pyproject.toml` and the development
  `requirements.txt`; `requirements.txt` also gains the `documents` extra
  packages so the README's full-dependency dev flow covers PDF ingestion.
- `demos/demo_huggingface_v5.py` renamed to `demos/demo_huggingface.py`; it is
  the single HuggingFace adapter walkthrough for the pinned transformers 5.x.
- Packaging: the wheel ships only the `fairlib` package. The setuptools
  package discovery is scoped with `include = ["fairlib*"]`, so `demos`,
  `tests`, `tutorials`, and `outputs` do not land as top-level packages in
  a consumer's site-packages (an unscoped build's top_level.txt lists all
  of them). Verified by building the wheel and confirming
  top_level.txt contains only `fairlib`.
- Packaging: `multidict` pinned `6.5.0 -> 6.5.1` in both `pyproject.toml` and
  `requirements.txt`. 6.5.0 is yanked on PyPI (pip installs it with a warning,
  uv and poetry refuse it); 6.5.1 is the drop-in next release.
- Packaging: `requires-python` is now `>=3.11,<3.14`. Many pinned wheels
  (torch, faiss-cpu, onnxruntime, numpy, lxml, and others) have no cp314
  build and chromadb's pydantic.v1 shim is broken on 3.14, so a 3.14 install
  fails deep in a build trace; the upper bound turns that into a single clear
  "requires a different Python" message. The project stays on 3.11 - 3.13.
- Packaging: removed the empty repository-root `__init__.py`. It made
  `import fair_llm` resolve when Python ran from the directory above a source
  clone, which is a trap (the library package is `fairlib`); nothing in the
  workspace imported through it.
- Prompt configuration export: `save_agent_config` / `load_agent` capture the full
  prompt surface to deterministic JSON or YAML. The `model` and `resolved_settings`
  sections are audit metadata; load paths use the caller-supplied `llm`.
- Tool descriptions are generated from the tool registry only; hand-written
  `tool_instructions` in prompt content are rejected on load. Rendered audit keys
  are `prompts.rendered.tool_instructions`, `system_prompt`, `mandatory_instructions`,
  and `date_context`.
- Multi-agent configs use version `1.1` with workers nested under `manager.workers`;
  version `1.0` multi-agent files with top-level `workers` are normalized on load.
- `load_agent` rejects `type: multi_agent` configs; use `load_multi_agent`.
- `AbstractToolExecutor.tool_registry` read-only property on `ToolExecutor`
  exposes the executor's registry for export alignment checks.
- `AbstractToolRegistry.register_tool` is a template method: name validation
  (including the `final_answer` reservation) runs on every registry before
  `_register_tool` stores the tool.
- Demo consolidated into `demos/demo_agent_config_export_load.py`
  (`demo_prompt_config_export.py` removed).
- Single-agent configs export as version `1.1` with nested `prompts.content` /
  `prompts.rendered`; version `1.0` flat prompt files still load. Pre-merge
  exports that still carry `agent_type` must be re-exported (the field is no
  longer accepted on load).
- `agent_type` removed from the wire format (load always builds `SimpleAgent`).
- `resolved_settings.sanitizer` and `streaming` are captured from the planner;
  `tool_dispatch` and `default_model` come from `AppSettings`.
- Worker `description` is persisted on export for deterministic multi-agent diffs.
- `SimpleAgent.max_actions_per_turn` is a public read-only property; planners
  expose the same contract via `BaseTextPlanner.max_actions_per_turn`.
- `OllamaAdapter` validates `host` at construction: only `http`/`https` URLs
  with a hostname are accepted; embedded credentials and scheme-less hosts raise
  `ConfigurationError` immediately rather than failing on first call.
- Config files with a `.json` suffix no longer fall back to YAML parsing when
  JSON decoding fails.
- `resolved_settings.tool_dispatch.max_actions_per_turn` is planner-reported
  (per-agent effective value), not only the global `AppSettings` default.
- `SimpleAgent(max_tool_retries=...)` - documents that retries remain limited
  to `READ_ONLY` / `EXTERNAL_READ` (TIMEOUT / CONNECTION / RATE_LIMIT kinds).
  `EXTERNAL` is never auto-retried: timeouts are outcome-unknown and re-fire
  risks duplicate actuation. Idempotent network tools should declare
  `EXTERNAL_READ`. `MUTATING` stays non-retryable; barrier ordering unchanged.
  Opt-in only (default 0). Per-tool retry-safety declarations remain #133.
- `SimpleReActPlanner` - repairs comma-separated `key=value` `tool_input` blobs
  (for example `host=slow-plc, port=502, timeout_s=0.4`) into structured dicts
  before dispatch for tools with >=2 required schema fields; preserves dotted
  hostnames/IPs and strips nested `key=` prefixes; leaves values as strings for
  Pydantic coercion; refuses repair when fragment coverage is incomplete;
  emits `ToolInputRepairedEvent`; skips repair for `StringInput` tools and
  `final_answer`; mandatory format instructions include a negative packed-field
  example.
- `ReActPlanner` - JSON-first parse with SimpleReAct-style KV resilience fallback
  when local models ignore the JSON contract; applies the same gated comma-KV
  `tool_input` repair on both the JSON and KV paths. Shared JSON load strips
  leading chat role labels (e.g. Ollama ``assistant``) and uses `raw_decode` so
  a trailing sibling object does not fail the turn. Leading JSON (including a
  leading ```json fence with trailing Thought/Action text) wins over trailing
  KV so mixed outputs are not hijacked. `MultiActionReActPlanner` stays strict
  JSON (no KV fallback) but shares role-prefix and leading-fence recovery via
  `load_json_with_degenerate_fallback` (MultiAction has no KV fallback).
- README - install troubleshooting (`pip show fair-llm` verification) and updated
  local-model guidance for 1B parse-retry behavior and KV repair.
- Split planner parse helpers out of `parse_helpers.py` into `kv_repair.py`
  (`repair_mangled_kv_tool_input`, `should_repair_kv_tool_input`,
  `allowed_keys_for_tool`, `filter_tool_input_to_schema`), `simple_react_kv.py`
  (`match_simple_react_kv`, role/label finds), and `json_recovery.py`
  (fence/role/`raw_decode` / `try_load_leading_json_value`). `parse_helpers.py`
  keeps provider/sanitizer settings helpers only. Schema gate shared by
  SimpleReAct and ReAct. Added planner parse-path matrix tests.
  Repair refuses incomplete coverage (no silent field drop), leaves scalars as
  strings, emits `ToolInputRepairedEvent`, gates on >=2 required schema
  fields, and whitelists keys to `model_fields` (JSON dict inputs filtered the
  same way). ReAct KV fallback is start-anchored and emits `PlannerKvFallbackEvent`;
  leading-JSON recovery emits `LeadingJsonRecoveredEvent` only after the value
  is accepted as a plan step (`load_json_with_degenerate_fallback` returns
  retained text and does not emit that event itself). MCP `acall` drops undeclared keys before
  `call_tool`. ReActPlanner re-raises the specific `PlannerParseError` when
  a recovered leading JSON object fails the shape check (it no longer
  claims "not valid JSON"). `KVFinalAnswerStreamFilter(anchored=True)`
  mirrors ReAct KV fallback so a prose-prefixed final-answer echo is not
  streamed, and keeps multi-line `tool_input` bodies the way
  `simple_react_kv_tool_input_remainder` does. Fence and leading-JSON recovery events share `original_length`
  against the raw completion.

### Migration notes (post-1.0 consumers)

- `fair_prompt_optimizer` must drop content-level `tool_instructions` and migrate
  from `save_builder` / `load_builder` to agent config save/load.
- Prefer `from fairlib import ...` for the public verbs (`extract_multi_agent_config`,
  `AgentFactory.read_document`, and related entry points).
- Custom `AbstractChatModel` subclasses must implement `describe_config()` returning
  `ModelDescription`.
- Saved configs no longer include `agent_type` or `model_alias` under
  `resolved_settings.default_model`.

### Removed

- `load_builder` / `save_builder` and the dict prompt store layer
  (`fairlib.core.prompts.store`).
- `load_agent_config` / `load_agent_from_config_dict` free functions; use
  `AgentFactory.read_document` and `AgentFactory.from_document` instead.
- Public `ToolInstruction` export from top-level `fairlib` (planners still import
  from `fairlib.core.prompts.items`).
- `agent_type` from agent config wire format.
- `max_steps` upper bound of 1000 on export (large values are allowed).
- `FinalAnswerTool` (`fairlib.modules.action.tools.builtin_tools.final_answer`):
  the `final_answer` name is reserved by the planner sentinel and rejected by
  tool registries; the unused registerable stub has been removed.
- Demos that drove no real model or duplicated another demo's scenario:
  `demo_synthetic_tool_result.py`, `demo_circuit_breaker.py`, and
  `demo_degenerate_output_sanitizer.py` (no LLM; unit-test material),
  `demo_degraded_response.py` (a scripted FakeProvider stood in for a real
  model), `demo_single_agent_calculator_load_balancer.py` (variant of
  `demo_single_agent_calculator.py`; the load balancer scenario lives in
  `demo_multi_agent_load_balancer.py`), `demo_huggingface_v4.py`
  (documented transformers v4 paths the pinned 5.1.0 environment cannot
  exercise), and `demo_chaos_fault_suite.py` (drove a stub echo agent, no
  real model; the chaos scenarios stay fully exercised by `tests/chaos/`).
- `demos/outputs/calculator_agent.{json,yaml}`: `demo_agent_config_export_load.py`
  writes every file to a scratch directory removed at exit, and
  `demos/outputs/` is gitignored.

## [0.6.1] - 2026-08-10

### Added

- `SimpleAgent(max_tool_retries=0)` - opt-in automatic re-dispatch budget for
  retryable `READ_ONLY` / `EXTERNAL_READ` tool failures within a single planner
  turn; emits `ToolCallRetryEvent` (now exported and traced). Retries are
  suppressed when a trailing `MUTATING` or `EXTERNAL` call in the same turn
  already ran. Constructor-only for this release; centralized
  `tool_dispatch.max_tool_retries` config deferred.
- README install warning for `fair-llm` (PyPI) vs unrelated `fairlib` package
  (docs-only; no runtime import guard).
- `fairlib.__version__` - module-level version string sourced from the
  installed distribution metadata; reports `0.0.0` on an uninstalled source
  tree.
- `SimpleAgent` warns at construction (and on a per-call `arun` override) when
  a `lifecycle_hooks` object registers zero hook points - the silent-inert-hook
  trap where an `apost_tool`-style override never fires. The warning names the
  real method names (`pre_model`, `pre_tool`, `post_tool`).

### Changed

- Wheel metadata now carries a one-line Summary and the README as long
  description (`pyproject.toml` `description`/`readme`).
- README local-model table adds `qwen2.5:14b` (reliable) and the 8B-class
  rows (`llama3:8b`, `llama3.1:8b` - not supported for agent chat; format
  compliance tracks instruction tuning, not parameter count).
- `ToolCallResult` docs state that batch observations are rendered strings and
  how to recover structured output; `SideEffect` docs state that parallel
  dispatch is cooperative and blocking `acall` bodies must hand off to a
  thread (`asyncio.to_thread`) or the parallel group silently runs at
  sequential cost.

## [0.6.0] - 2026-08-04

### Breaking

- Batch-only planner contract + unified dispatch (#113, the task 9.5 D0 reversal).
  One breaking cleanup in the pre-1.0 window; migrate once:
  - **Planner authors:** `plan`/`aplan` now return `Union[FinalAnswer, ToolCallBatch]` - the
    `Tuple[Thought, Action]` arm is gone and a single-action turn is a batch of one
    (`ToolCallBatch(thought=..., actions=(action,))`). Stored memory formats are
    byte-identical (each planner's batch-of-one serialization reproduces its old tuple
    bytes; snapshot-verified). `AbstractPlanner` also formalizes
    `user_input: Optional[str] = None`: `None` is the continuation signal for a mid-run
    follow-up step; the empty-string sentinel is retired, and `SimpleAgent` now rejects
    empty user input with `InvalidAgentInputError`. The vacuous `emits_tool_call_batches`
    capability flag is deleted.
  - **Event subscribers:** `ToolCallPreEvent`/`ToolCallPostEvent.step` now carries the
    agent loop step on EVERY emission (`Optional[int]`; `None` = direct executor drive)
    and the new required `call_index` field carries the call's position within the turn's
    batch. Keys of the form `(step, tool_name)` must become `(step, call_index)` - a turn
    calling the same tool twice used to collide. `ToolBatchScheduledEvent` gains
    `step: Optional[int] = None`, joins the traced event set, and now fires on every
    tool-calling turn (previously only multi-action turns). Tool-event emission is
    executor-owned and opt-in per executor: a custom executor that emits no events
    keeps batch turns fully silent on the bus - the agent does not emit
    Pre/Post pairs or schedules on the executor's behalf.
    Traces recorded before this change bucket batch calls under index-shaped steps;
    cross-version trace comparison shifts accordingly.
  - **Custom executor authors:** `aexecute_batch` is now an ABSTRACT method with no
    default implementation. An executor that implements only `aexecute` (valid in
    0.5.0, where the ABC supplied a sequential fallback) now fails at INSTANTIATION
    with `TypeError`; implement `aexecute_batch` returning one `ToolCallResult` per
    call, in input order, converting per-call failures to failed results. The
    signature also grows keyword-only parameters: `step: Optional[int] = None` (the
    agent loop step for event stamping) plus the `call_indices`/`original_batch_size`
    pair from the lifecycle-hook work (#74) that preserves original turn indices when
    a pre-tool veto filters the batch - existing overrides must add them or the first
    agent dispatch raises `TypeError`. `SimpleAgent` now routes EVERY turn through
    `aexecute_batch`; an executor that raises per-call (previously tolerated on
    single-action turns) now aborts the run - return failed `ToolCallResult`s instead.
    The single-call `aexecute` remains the silent, event-free public primitive.
  - **Hierarchical runner retired:** `HierarchicalAgentRunner` and `ManagerPlanner` are
    removed in favor of the workers-as-tools path (`WorkerAgentTool` +
    `build_worker_manager`, task 9.8) - concurrent fan-out, per-delegation events, one
    agent loop. `load_multi_agent` keeps its name and the `"type": "multi_agent"` config
    schema but returns a fan-out `SimpleAgent` (duck-compatible `arun(str) -> str`);
    `extract_multi_agent_config` recovers workers from the manager's registry. An
    unknown `planner_type` in a config now raises `ConfigurationError` instead of
    silently loading `SimpleReActPlanner`. The ManagerPlanner-era prompt scaffolding
    (`ManagerPromptBuilder`, `DelegationExample`, `StrictFormatInstruction`,
    `EnhancedWorkerInstruction`, `PromptBuilder.add_worker_dict`) is deleted, and
    `demos/demo_branch_full_stack.py` (built on the retired runner) is removed.
  - **App authors:** `SimpleAgent.arun` (and `arun_with_validator`) now rejects empty
    or whitespace-only user input with `InvalidAgentInputError` instead of treating it
    as the continuation sentinel. A REPL loop that forwards raw `input()` must guard
    blank lines (`if not user_input.strip(): continue`) or catch `FairlibError`.

### Changed

- `load_settings()` now raises `ConfigurationError` (not `FileNotFoundError`) for missing, empty, malformed, or schema-invalid YAML files.
- Added `configure_settings(path=...)` to replace the module-level settings singleton read by `resolve_setting()`.
- `ToolInvocationError.wrap` re-labels `tool_name` when wrapping an inner `ToolInvocationError` from a different tool.
- `ToolExecutor` warns when a security manager does not inherit `AbstractSecurityManager`; undeclared-egress policy is skipped but declared targets are still validated.
- `security.allowed_egress` in settings YAML; `SecuritySettings` rejects unknown keys (`extra="forbid"`).
- `SimpleAgent.max_parse_retries` renamed to `max_parse_attempts`.
- `EgressPolicyDeniedError` from `BasicSecurityManager`; executor attaches `tool_name` on `NetworkEgressDeniedError`.
- `ToolInvocationError.classify` handles HTTP 429/503 with `retry_after`; `aexecute` emits tool events when a bus is wired.
- `NetworkEgressDeniedEvent` on egress denials; `ToolCallPostEvent.retryable` removed (read `error.retryable`).
- Full-tree `ruff check` in CI; `ruff==0.15.20` added to `[test]` extra.
- MAL `declared_egress_for_llm()` derives grading-tool egress from the injected adapter.
- **Breaking (install):** `pip install fair-llm` no longer pulls torch/chromadb by default. Use `fair-llm[all]` for the previous full dependency set.

### Added

- Capstone ICS exploitation friction fixes (templates #2 - #10):
  - Top-level `fairlib` exports: `SideEffect`, `ToolOutput`, `TextResult`, `StringInput`.
  - `FAIR_LLM_SETTINGS` env var, `load_settings(path=...)`, and `configure_settings(path=...)` for consumer-owned YAML.
  - Optional install extras: `fair-llm[local]`, `[huggingface]`, `[rag]`, `[all]` - default core install is slim (API/Ollama path).
  - `ToolInvocationError.Kind`, `classify()`, `retryable`, and `retry_after` for tool failure recovery policy.
  - `SideEffect.EXTERNAL_READ` for idempotent network reads (parallel-safe, never cached).
  - `AbstractSecurityManager.validate_network_egress` and `BasicSecurityManager` allowlist.
    WARNING: egress policy validates declared targets only; it is NOT a network sandbox.
    Tools must call `validate_network_egress` inside `acall` for input-derived hosts.
    Default posture permits all egress until an allowlist is configured.
  - `AbstractTool.invoke()` for unit tests matching executor typed-error contract.
  - `SimpleAgent.max_parse_attempts` (default 2).
  - Docs: PyPI `fair-llm` vs `import fairlib`; Ollama + SimpleReActPlanner model matrix in README.

- Stream responses end-to-end (#88): model calls in the agent loop can now be
  consumed via the adapters' `astream` and observed as typed events on the
  agent event bus, so a caller renders tokens as they arrive. Opt-in and
  non-breaking: a new `streaming.enabled` setting (default `false`) plus
  `stream=` constructor overrides on the text planners and `SimpleAgent`
  (each component owns its knob; the planner streams its turn completions,
  the agent streams the validator rewrite). The run's return value is
  identical either way. New frozen events `ModelStreamStartEvent`,
  `ModelStreamChunkEvent` (the incremental delta; excluded from structured
  traces by design), and `ModelStreamEndEvent`, correlated by a
  process-unique `stream_id` with `StreamSource`/`StreamFinishReason`
  enums - all top-level exports. An adapter without streaming support
  (`NotImplementedError` before the first chunk) is replayed as a single
  chunk flagged `simulated=True`; a mid-stream `DegradedResponse` emits
  `finish_reason=degraded`, discards the partial text, and propagates
  typed; cancellation emits `finish_reason=cancelled` and re-raises.
  `KVFinalAnswerStreamFilter` (top-level export, implementing the new
  `AbstractStreamFilter` contract in `fairlib.core.interfaces.streaming`)
  incrementally extracts only the final-answer text of a
  `SimpleReActPlanner` stream for chat surfaces; a JSON-planner filter is
  a named follow-up. Demo: `demos/demo_streaming_agent.py`. The
  HuggingFace adapter's streamers now decode with special tokens
  stripped, matching invoke/ainvoke output - previously a streamed
  completion carried end-of-turn tokens the buffered path did not.
  The dead `llm.streaming_enabled` config flag (declared, defaulted
  `true`, consumed by nothing) is removed in favor of the consumed
  `streaming.enabled`; a YAML that still sets it is ignored harmlessly.
  Migration note for custom planner authors: `SimpleAgent` now passes
  `step=` through `aplan(**kwargs)` on every turn (streaming on or off),
  so a planner implemented without `**kwargs` - accepted by the
  `AbstractPlanner` contract but previously never exercised - now fails
  with a `TypeError`; add `**kwargs` to conform.
- Planner JSON parsing now unwraps a response that is a single markdown-fenced
  block before parsing (`strip_markdown_fence` in the shared parse path used by
  `ReActPlanner` and `MultiActionReActPlanner`). A fenced-but-valid turn that
  previously failed with `PlannerParseError` now parses; the rewrite is audited
  by the new `MarkdownFenceStrippedEvent` (exported from `fairlib.core.events`),
  which fires only when the unwrap contributed to a successful parse. JSON
  embedded in surrounding prose still fails typed.
- `DocumentProcessor.read_file_text` and `DocumentProcessor.load_whole_documents`:
  whole-file counterparts of the RAG-chunking loaders, running the same
  extractor stack but returning one plain-text block per file, for consumers
  that judge documents whole (used by both committee autograder demos).
- `SideEffect`, `OBSERVATION_PREFIX`, and `OBSERVATION_MARKER_KEY` are now top-level
  `fairlib` exports (public-contract surfaces consumers previously deep-imported).
- `tests/modules/agent/conftest.py`: one shared `mock_components`/`build_agent` fixture
  set replaces six near-identical per-file copies (9.5 review finding F6).
- Lifecycle hooks in `SimpleAgent` (#74): optional `lifecycle_hooks` at
  pre-model, pre-tool, and post-tool points where registered hooks may
  observe, modify, or veto actions. Distinct from the event bus
  (observability-only). Hooks run before the optional `action_verifier`;
  use hooks for policy intercept/modify/veto and the verifier for
  deterministic post-dispatch checks on real tool output. New surface:
  `AbstractLifecycleHooks`, `CallableLifecycleHooks`, `HookResult`, hook
  context types, `LifecycleHookEvent`, `LifecycleHookError`. Demo:
  `demos/demo_lifecycle_hooks.py`.
- Post-action verification in `SimpleAgent` (#73): optional `action_verifier`
  runs after successful tool dispatch, emits `ActionVerificationEvent`, and
  appends structured verification feedback to observations when a check fails.
  New surface: `AbstractActionVerifier`, `VerificationContext`,
  `VerificationResult`, `CallableActionVerifier`, `ActionVerificationError`.
  Demo: `demos/demo_action_verifier.py`.
- Parallel worker fan-out via workers-as-tools (#112): `WorkerAgentTool` adapts any
  `BaseAgent` into a typed tool (Pydantic `WorkerSubtaskInput` in, the worker's final
  answer out as `TextResult`, per-worker `SideEffect` declared at wrap time with a
  conservative `EXTERNAL` default), and `build_worker_manager` wires a fan-out manager
  as a plain `SimpleAgent` (`MultiActionReActPlanner` plus `ToolExecutor` over a
  registry of worker tools, one shared event bus). A turn delegating to several
  independent workers is an ordinary `ToolCallBatch`: workers declared `READ_ONLY` run
  concurrently, `MUTATING`/`EXTERNAL` delegations run as sequential barriers, one
  observation commits per delegation in call order, per-delegation tool events fire,
  and the per-turn ceiling and loop guards apply - all inherited from the batch loop
  with no new dispatch code. A manager built this way is itself a `BaseAgent`, so it
  wraps as a worker of an outer manager. The adapter guards the two hazards of
  agents-as-tools: delegations to the same worker instance serialize on a
  per-instance lock (a worker agent is one memory and one loop, not reentrant), and
  a delegation chain reaching the same worker tool twice - a cycle with a fresh step
  budget per level - fails with a typed `ToolInvocationError`. Construction
  validates the input-schema contract (`subtask` required and str, extra fields
  defaulted) with typed errors, warns on a stateful (`stateless=False`) worker, and
  custom schemas fold extra fields into the task text via the `_compose_task` hook.
  Workers-as-tools is the only multi-agent path (`HierarchicalAgentRunner` is
  removed in this same release; see Breaking). New exports: `WorkerAgentTool`,
  `WorkerSubtaskInput`, `build_worker_manager`; demo: `demos/demo_worker_fanout.py`
  (real local model end to end).

### Fixed

- `SimpleAgent` raises `ConfigurationError` at construction when
  `tool_executor` is `None` instead of surfacing an `AttributeError` from
  event-bus binding. The parameter was always annotated as required; an agent
  that uses no tools passes a `ToolExecutor` over an empty `ToolRegistry`.
- `format_report` in `fairlib.utils.autograder_utils` derives `FINAL SCORE`
  from the sum of the itemized `graded_criteria` instead of echoing the
  model-declared `final_score`, which can drift from the model's own breakdown.
  A report whose evaluation is valid JSON but not an object (a bare score)
  now gets a plain error report instead of a misleading `TypeError` detail.
- `ToolExecutor` input normalization parses string `tool_input` with JSON
  `strict=False`: literal control characters inside string values (raw newlines,
  the routine local-model artifact when a delegation payload inlines source code)
  now reach the tool's schema instead of failing validation on the
  control-character rule. Everything else about the parse stays strict.
- `GradeEssayFromRubricTool`/`GradeCodeFromRubricTool` pass `Message` objects to
  `AbstractChatModel.chat` instead of raw role/content dicts; the raw dicts
  crashed the adapter's context-window estimate with an `AttributeError`.
- `format_report` in `fairlib.utils.autograder_utils` unwraps a
  GradeResult-shaped `{"grade": {...}}` payload before validating against
  `FinalGrade`, and converts pathologically nested payloads into a report error
  instead of escaping with a bare `RecursionError`.

## [0.5.0] - 2026-07-08

### Added

- Typed tool registry and tool groups (#41): `ToolRegistry` gains type-keyed lookup - `get(Type)` returns the registered instance of a tool class, `try_get(Type)` returns it or None, and `get_by_name(name)` looks up by registered name - plus named tool groups (`register_group`, `get_group`). Lookups raise the typed `ToolLookupError` hierarchy (`ToolNotFoundError`, `AmbiguousToolError`) instead of returning None or raising `KeyError`. The untyped `get_tool` accessor is removed. **Breaking**: replace `get_tool(name)` with `get_by_name(name)`, and catch `ToolNotFoundError` where a missing tool was previously a `KeyError` or None.
- Synthetic tool results for skipped or resultless calls (#39): when a tool call ends without a real observation - a batch result missing its observation, or a dispatch that returned nothing - the agent synthesizes a failure observation via `fairlib.core.tool_observations.synthetic_tool_observation` so the tool-call / tool-result pairing in history stays balanced (a resultless call reads as a failure, never a silent gap). `asyncio.CancelledError` is re-raised rather than swallowed on the dispatch path.
- Keyed tool_result observations (#111): an optional provider call id threads through the
  turn - `Action.call_id` (new, default None), `ToolCallResult.call_id` (new, default
  None), and `format_observation_for_memory(tool_name, observation, call_id=None)` - so a
  native tool-calling planner can key observations to a provider's `tool_call_id` without
  touching the agent loop. Every observation Message now carries the
  `OBSERVATION_MARKER_KEY` metadata entry, and memory sanitation plus the summarization
  tail walk-back recognize observations STRUCTURALLY by that marker (the legacy
  role=system + "Observation: " prefix remains a recognized key for stored histories), so
  a role="tool" observation is a first-class citizen of long-session summarization. The
  MAL normalizes role="tool" per provider: OpenAI passes a keyed tool message natively
  and degrades an unkeyed one to system text; Anthropic renders a keyed result as a
  user-turn `tool_result` content block and hoists an unkeyed one into the system prompt;
  Ollama, HuggingFace, and the OpenAI-compatible LoadBalancerAdapter always degrade an
  unkeyed tool result to the system-text shape their text-planner prompts teach. A
  turn's several keyed results coalesce into one Anthropic user turn (multiple
  tool_result blocks), and tool_call_id is emitted to a provider ONLY on an outgoing
  role="tool" message - never stamped on the default role="system" observation nor left
  on a degraded one. Text planners that never set a call id are unaffected (prompt bytes
  pinned by the existing snapshots). **Breaking** for planner AUTHORS only: overrides of
  `format_observation_for_memory` must accept the new optional `call_id` parameter and
  should stamp the metadata marker (see the interface contract); no application-facing
  surface changes.

- Shared planner base (#110): the four text planners (`ReActPlanner`, `SimpleReActPlanner`,
  `MultiActionReActPlanner`, `ManagerPlanner`) now subclass one `BaseTextPlanner`
  (`fairlib.modules.planning.base_text_planner`) owning the previously-copied class shell:
  builder property, mandatory-instruction merge (now uniform - the default builders no longer
  bake the mandatory rules; the base merges them on every build), plan/aplan shim, parse
  preamble, and the stored-turn JSON skeleton. At extraction time, prompt bytes for
  `ReActPlanner`, `SimpleReActPlanner`, and `ManagerPlanner` were pinned unchanged by
  snapshot tests, and the multi-action prompt was deliberately slimmed (the snapshots were
  later re-pinned when shipped prompt content was removed - see the Breaking entry under
  Changed). The base also
  memoizes the prepared prompt: the builder is cloned and the tool catalog's Pydantic schemas
  rendered once per (builder, catalog) rather than on every step; the cache invalidates on
  `prompt_builder` or `tool_registry` re-assignment and on any catalog change: a tool or
  worker added, removed, or replaced under the same name (the cache snapshots the entry
  objects and compares by identity). Mutating a tool's or worker's attributes in place is not
  detected - re-assign the registry or builder, or call the planner's
  `invalidate_prompt_cache()`, to force a rebuild (`load_prompts_into_agent` hot-reloading
  does this automatically).
  `ManagerPlanner` moved to `fairlib.modules.planning.manager_planner` (its planner home);
  `from fairlib import ManagerPlanner` keeps working, and the old
  `fairlib.modules.agent.multi_agent_runner` import path is removed - import from the
  package root or the new module. New shared constants: `fairlib.core.message.FINAL_ANSWER_TOOL` and
  `fairlib.core.errors.PLANNER_RAW_OUTPUT_MAX` (one truncation cap for parse-error
  raw_output, enforced in `PlannerParseError.__init__` for EVERY raise site: sites that
  previously attached unlimited raw output now cap at 2000 chars, and deep-nesting errors
  from `safe_json_loads` now carry up to 2000 chars, previously 500).

- Multi-tool turns (#103): a turn can now issue several tool calls. The planner contract gains a
  `ToolCallBatch` arm (a shared `Thought` plus an ordered tuple of `Action`s) alongside the existing
  single `(Thought, Action)` and `FinalAnswer`; `SimpleAgent` normalizes every non-final turn into one
  dispatch body - one action takes the unchanged `aexecute` path, several go through `aexecute_batch` -
  and commits one balanced `Observation` per call in order via the planner-owned
  `format_observation_for_memory`. New `MultiActionReActPlanner` emits 1..N actions from one JSON
  completion, capped by the new `tool_dispatch.max_actions_per_turn` setting (default 16; the true
  per-run tool-call ceiling is `max_steps` times this value). Existing single-action planners are
  unchanged - the new arm is additive, planners declare batch capability via
  `AbstractPlanner.emits_tool_call_batches` (default False), and `HierarchicalAgentRunner` rejects a
  batch-capable manager planner at construction. Native provider tool-calling is the durable producer
  and remains a future task.
- Batch-turn observability contract: when the executor has no bus, the agent emits the per-call
  `ToolCallPreEvent`/`ToolCallPostEvent` pairs itself (pre before dispatch, `step` carrying the call's
  batch index, the observation carrying the same result text the memory commit wraps with the
  planner's `Observation:` marker), so batch turns are never silent. The
  consecutive-error loop guard now counts a turn with any failed call (previously a single success in
  a batch hid persistent failures), and tool-failure observations - schema hint included for a
  validation rejection - are rendered once by `ToolInvocationError.render_observation()`, so memory,
  events, single-call turns, and batch turns all carry identical text. Memory sanitation now keeps a
  contiguous run of observations after an assistant turn (a batch commits N of them); previously only
  the first observation after an assistant message survived. Summarization never splits a turn's
  assistant message from its observation run: the verbatim tail extends backward to the run's head.
- Opt-in hard wall-clock timeout on external MAL calls (#37): every adapter accepts a
  `timeout` parameter (off by default - `None` means no deadline) that, when set, bounds
  provider calls via the transport's native deadline - OpenAI/Anthropic SDK `timeout=`,
  httpx/requests timeouts for Ollama and the load balancer, and transformers' cooperative
  `max_time` plus streamer queue timeouts for local HuggingFace inference. The new
  `Resilience` class in `fairlib.modules.mal.resilience` owns timeout validation and adds an
  `asyncio.wait_for` belt-and-suspenders layer on async paths. A deadline hit raises the typed `DegradedResponse` with
  `Kind.TIMEOUT`. Streams enforce a per-chunk liveness deadline (a stall between chunks
  raises `DegradedResponse(TIMEOUT)`; a healthy stream that keeps producing has no
  aggregate cap, and chunks are delivered as they arrive).
- Per-provider circuit breaker for MAL async calls (#36): OpenAI, Anthropic, and Ollama
  adapters fail fast while a provider is unhealthy. A rolling window counts
  provider-health `DegradedResponse` kinds (connection, timeout, server error,
  rate limit); after the threshold the breaker opens and raises
  `DegradedResponse(CIRCUIT_OPEN)` until cooldown, then allows a single
  half-open probe. Each `Resilience` instance owns its registry; configure via
  the `breaker` settings block (defaults: 5 failures / 60s window / 30s cooldown).
- Opt-in degenerate-output recovery for planner JSON parse failures (#38): when
  `sanitizer.enabled` is true, planners retry parsing on a trimmed copy of the raw
  completion after adjacent exact self-duplication is removed, emit
  `DegenerateOutputTrimmedEvent` for auditability, and leave legitimately parseable
  output untouched. Disabled by default via the `sanitizer` settings block.
- Typed degraded-response signal (#35): adapters raise `DegradedResponse` (subclass of
  `AdapterError`) carrying a nested `Kind` classification and table-driven recovery policy
  (`retryable`, `should_compress`, `retry_after`). Build via `DegradedResponse.classify(exc)`
  or `DegradedResponse.for_kind(kind, message)`. The agent emits `DegradedResponseEvent`
  on its bus for every degraded LLM call.
- Side-effect-aware tool dispatch (#43): `AbstractToolExecutor.aexecute_batch()` and `ToolCallResult`
  schedule a turn's tool calls by their declared `SideEffect` - contiguous `READ_ONLY` calls run
  concurrently (bounded by `ToolDispatchSettings.max_parallel_tools`), while `MUTATING` and `EXTERNAL`
  calls run as sequential barriers; results return in original call order and a failed call is a typed
  result, never an exception across the batch boundary. Emits `ToolBatchScheduledEvent` (with
  `ScheduledGroup`) plus the per-call `ToolCallPreEvent`/`ToolCallPostEvent` pair. New `tool_dispatch`
  config block. The agent loop still dispatches one tool per step; wiring a multi-action planner into
  this primitive is a separate follow-up.
- Structured trace export (#59): `TraceRecorder`, `AgentRunTrace`, and `BaseAgent.arun_with_trace()`
  for append-only, per-turn causal telemetry built on the event bus.
- Response pool / template cycling (#60): `ResponsePool` and `ResponsePoolState` in `fairlib.utils`
  for deterministic fallback phrasing with cursor save/load.
- Checkpoint & resume (#61): `AgentCheckpoint` plus `BaseAgent.save_state()` / `load_state()` for
  lightweight history-position rewind with versioned JSON and legacy migration.
- Per-session registry and crash recovery (#62): `JsonSessionStore`, `SessionRegistry`,
  `SessionStatus`, full-text `search()`, and `recover_interrupted_sessions()` for safe concurrent
  session management.
- RAG improvements (#63): pluggable chunking strategies (`FixedSizeChunker`, `SentenceChunker`,
  `SemanticChunker`), metadata filtering through retrievers/vector stores, and incremental FAISS
  indexing with `mapping.json` persistence.
- Swappable interfaces for wave-1 platform types: `AbstractSessionStore`, `AbstractSessionRegistry`,
  `AbstractSessionRecord`, `AbstractCheckpoint`, `AbstractResponsePool`, `AbstractTraceRecorder`,
  `AbstractAgentRunTrace`, `AbstractTraceEventRecord`, and `AbstractTraceStepRecord`.


### Changed

- Migration note for saved agent configs (#110): configs exported by fair-llm 0.3.6 and
  earlier (including fair_prompt_optimizer outputs) baked each planner's mandatory format
  instructions into the saved `prompts.format_instructions`. The base now merges the
  mandatory rules on every build, so loading such a config renders the mandatory block
  twice (token bloat, no parse breakage). Migration: delete the mandatory-format entries
  from old configs' `format_instructions` before loading, or re-export the config from a
  running agent on this version.
- `BaseTextPlanner.render_system_prompt()` (#110 review follow-up): one call renders the
  complete system prompt a planner sends - application content, merged mandatory format
  instructions, and the tool or worker catalog - the transparency companion to the
  content-vs-contract split below.
- **Breaking** (#110 review follow-up): the shared planner base is `BaseTextPlanner` in
  `fairlib.modules.planning.base_text_planner` (clean break - no shim at any earlier
  name). The name scopes what the class owns: the machinery of getting structure out of
  TEXT completions (mandatory-format merge, parser seam, prompt rendering and cache) -
  the ReAct step vocabulary lives in `core.message` and the reason-act cycle in the
  agent loop, and a future native tool-calling planner will share both without
  subclassing this base. Concrete planner names are unchanged.
- **Breaking** (#110 review follow-up): fairlib ships NO planner prompt content. A
  planner contributes exactly two things to its prompt: the parser-coupled MANDATORY
  format instructions (methods on each planner class, next to the parser they serve,
  un-overridable) and the live tool or worker catalog rendered from the registry. Role
  definitions, workflow guidance, and worked examples are application content, supplied
  via the prompt_builder constructor parameter or property; the default builder is
  empty. Prompt content couples to MODELS, not fairlib versions, so the framework does
  not author it (curated per-model prompt packs are planned as a separate post-v1.0.0
  repository). Validated live: capable models (qwen2.5:14b) run every planner on the
  mandatory contract alone; small local models (llama3:8b) need the application to
  supply a role and a worked example, which restores them (SimpleReActPlanner verified
  green). The mandatory blocks gained three clarifying constraints in the same change
  (Simple: the Action block is exactly two lines; ReAct: the response's first and last
  characters are the JSON braces; Manager: delegate and final_answer are the only valid
  verbs). Migration: construct planners with prompt_builder=<your PromptBuilder> (or
  load_builder(<your file>)); an agent relying on the old shipped defaults can recover
  them by pinning the previous version's JSON content into its own prompt file. New
  `fairlib.core.prompts.store` module owns the serialization round-trip
  (`extract_prompts` / `apply_prompts`, plus file-level `load_builder` /
  `save_builder`); snapshot tests byte-pin each planner's full framework contribution
  (mandatory rules + catalog).
- **Breaking** (#110 review follow-up): `extract_prompts` / `apply_prompts` moved from
  `fairlib.utils.config_manager` to `fairlib.core.prompts.store` (also exported from
  `fairlib.core.prompts`); the planners load prompt files and modules may import only
  core. The agent-level config surface stays behind, using the core store internally
  (that module is itself renamed to `fairlib.modules.agent.factory` - see the entry
  below). Migration: import the two functions from `fairlib.core.prompts`.
- **Breaking** (#110 review follow-up): `apply_prompts` role semantics are now full
  REPLACE. A prompts dict whose `role_definition` is missing, null, or an empty string
  clears the builder's existing role instead of silently preserving it, so the same
  content produces the same builder on a fresh `load_builder` and on the hot-reload and
  factory paths (list sections already behaved this way). Migration: a partial agent
  config that omitted `role_definition` while overriding other prompt sections
  previously kept the planner's shipped default role; it now loads an agent with no
  role definition - carry the full five-key prompts section (`extract_prompts` /
  `save_agent_config` always write it).
- **Breaking** (#110 review follow-up): `fairlib.utils.config_manager` is now
  `fairlib.modules.agent.factory` (clean break - no shim at the old path). What remained
  in it after the prompt round-trip moved to the core store is agent ASSEMBLY -
  constructing planners, registries, executors, memory, and agents from a config file -
  which is layer-3 orchestration work, not a utility, and "factory" names that job where
  "config_manager" hid it. The move also legitimizes its imports of concrete module
  classes at module top instead of hiding them function-locally from the layer check.
  Pure code motion, no behavior change. Migration:
  `from fairlib.modules.agent.factory import save_agent_config, load_agent, ...`.
- **Breaking** (#110 review follow-up): `SimpleReActPlanner` moved to its own module,
  `fairlib.modules.planning.simple_react_planner` (clean break - no re-export from
  `react_planner`). `from fairlib import SimpleReActPlanner` keeps working. Migration
  for direct module imports: `from fairlib.modules.planning.simple_react_planner
  import SimpleReActPlanner`.
- **Breaking** (#110): `safe_json_loads` / `sanitize_json_string` moved from
  `fairlib.utils.json_utils` to `fairlib.core.json_utils`; the old module is removed
  (clean break, no shim). The planners import it at module top since the shared planner
  base, and the layer rule allows modules to import only core - JSON recovery underpins
  the `PlannerParseError` contract, which is a core concern. Migration: import from
  `fairlib.core.json_utils`.
- **Breaking** (#110): mutating a planner's prompt builder IN PLACE after construction no
  longer takes effect on the next plan call - the prepared prompt is cached. Migration:
  re-assign the property (`planner.prompt_builder = builder`) after mutating; assignment
  invalidates the cache. Registering tools or adding workers is detected automatically.
- Planner behavior (#110): the `final_answer` sentinel now matches case-insensitively on
  every planner (previously only `SimpleReActPlanner` did) - a model emitting
  `Final_Answer` finishes cleanly instead of dispatching a nonexistent tool. The
  multi-action default prompt was slimmed: the batching rule is stated once (in the
  mandatory format instructions, with the per-turn ceiling), and one two-tool example is
  kept in slimmed form (its thought text no longer restates the independence rule - the
  mandatory block is the single statement of it); models see a shorter system prompt with
  the same contract.

- **Breaking** (#103): an executor wired to a DIFFERENT event bus than its agent is rejected at
  `SimpleAgent` construction with `ConfigurationError`. Wiring that constructed at 0.3.6 (executor
  given its own bus, agent bus omitted) now fails fast instead of losing batch tool events silently.
  Migration: pass the same bus to both (`SimpleAgent(..., events=bus)` with
  `ToolExecutor(registry, events=bus)`), or omit `events` on the executor.

- **Breaking** (#37): adapter `timeout` validation tightened. `None` (the default) means
  no deadline; zero, negative, and NaN values are rejected at construction with
  `ConfigurationError` (previously `<= 0` silently disabled the wrapper while httpx
  treated `0` as a zero-second budget). Adapter-specific defaults were removed in favor
  of the uniform off-by-default: Ollama previously defaulted to a 60s httpx timeout and
  the load balancer to 1000s per request; both are now unbounded unless a timeout is
  passed explicitly.

- **Breaking** (#35): `stream()`/`astream()` on all MAL adapters now raise `DegradedResponse`
  on provider failure instead of yielding an error-text `Message` chunk into the stream.
  Consumers that render streams (tutor/web UIs) must wrap iteration in `try/except
  DegradedResponse`. Raw provider error prose is no longer spliced into assistant-visible
  chat.

## [0.3.6] - 2026-06-22

The typed effector (tool) contract, plus a standard tool library for agentic file
search and a sandboxed edit-and-run loop. The tool-contract change is breaking;
the standard tools and the prompt-package reorg are additive or backward-compatible.

Migration window note: unlike 0.3.5, downstream consumers are NOT migrated in this
window. Per the v1.0.0 plan, the tutor and web UI stay pinned to their current
version and migrate once against the stable v1.0.0 contract; the stale pin is
accepted, intentional debt until then.

### Changed (breaking)

- The tool contract is now typed end to end. `AbstractTool` replaces the old
  `use(self, tool_input: str) -> str` with `async def acall(self, tool_input: BaseModel) -> ToolOutput`.
  Every tool declares `input_schema` and `output_schema` (Pydantic models), a
  `side_effect` class (`READ_ONLY` / `MUTATING` / `EXTERNAL`), and an optional
  `required_capability`. Tools raise `ToolInvocationError` instead of returning an
  error string. Migration: a custom tool moves its `use` body into `acall`, takes a
  validated input model (not a raw string), returns a `ToolOutput` (use the shared
  `TextResult` for plain text), and declares the four contract attributes. Dispatch
  through `ToolExecutor.aexecute(name, input)` or let `SimpleAgent` drive it; the
  input may be a model, a dict, or a bare string for a single-field tool.
- `ToolExecutor` is async-only: the synchronous `execute()` is removed. Use `await aexecute(...)`.
- `ToolRegistry.register_tool` now raises `ConfigurationError` on a duplicate tool
  name (was a silent overwrite).

### Added

- Standard tool library under `modules/action/tools/builtin_tools/`, each confined to
  a root directory granted at construction, all exported from the top-level `fairlib` API:
  - Read-only agentic search: `ReadFileTool`, `ListDirTool`, `GlobTool`, `GrepTool`.
  - Mutating: `WriteFileTool` (create-only), `EditFileTool` (unique-substring replace),
    and `ShellTool` (commands screened through an injected `AbstractSecurityManager`
    and run with the root as the working directory under a wall-clock timeout).
  - Tools declare `required_capability` (`filesystem.read` / `filesystem.write` /
    `shell.exec`); enforcement arrives with the capability model in a later release.
- Demos: `demos/demo_agentic_search.py` (read-only navigation) and
  `demos/demo_sandboxed_edit_run.py` (read, edit, and run through the sandbox seam).

### Changed

- `core/prompts.py` is now the `core/prompts/` package (`items.py` for prompt item
  types, `builders.py` for `PromptBuilder` / `ManagerPromptBuilder`). All historical
  `from fairlib.core.prompts import ...` names still resolve. `History` moved to
  `core/history.py` and `AgentCapability` to `core/capabilities.py`; both remain
  importable from `fairlib` and `fairlib.core.prompts`, and `History` also from
  `fairlib.modules.memory.history` via a shim. Backward-compatible.

## [0.3.5] - 2026-06-15

Repository hygiene and interface-conformance pass, driven by the chassis analyzer. Breaking
changes are batched here with migration notes; all known consumers migrate in the same window.

### Removed (breaking)

- Deleted app-specific utilities that did not belong in the framework: `utils/WolframGPT.py`,
  `utils/chart_utils.py`, `utils/nuextract.py`, `utils/speech_util.py`, and the Streamlit demos.
  Migration: these were never part of the supported public API; copy them into your own app if needed.

### Changed (breaking)

- Vector stores now honour a single `AbstractVectorStore` contract: `add_documents(List[Document])`
  and `similarity_search(...) -> List[Document]`. `InMemoryVectorStore` and `ChromaDBVectorStore`
  previously took and returned `str`. Migration: pass `Document` objects, or use
  `LongTermMemory.add_document`, which accepts plain text and wraps it for you.
- `InMemoryVectorStore` and `ChromaDBVectorStore` now live in their own modules
  (`memory/vector_inmemory.py`, `memory/vector_chroma.py`). Import them from `fairlib` as before;
  the top-level public API is unchanged.
- `AbstractChatModel.stream()` / `astream()` now return `Iterator[Message]` / `AsyncIterator[Message]`
  (were `Generator` / `AsyncGenerator`); all adapters aligned.
- `KnowledgeBaseQueryTool` now accepts any `AbstractRetriever` (was the concrete `SimpleRetriever`).

### Added

- `ConfigurationError` and `DocumentProcessingError` typed errors in `core/errors.py`, exported
  from the top-level `fairlib` API.
- `FaissVectorStore` is now exported from the top-level `fairlib` public API.

### Fixed

- Replaced every broad `raise ValueError` / `raise Exception` in framework code with a typed
  `FairlibError` subclass.
- Removed all TODO-style markers and dead/unused imports from the framework; deduplicated demos.

## [0.3.4] - 2026-06-11

### Removed (breaking)

- `SummarizingMemory(on_summarize=)` and `arun(on_response_repeat=)` single-subscriber
  callback kwargs (introduced in v0.3.2 / v0.3.3). The event bus is the sole
  observability surface.
  Migration: subscribe on the bus instead -
  `SummarizingMemory(events=bus)` plus `bus.subscribe(MemorySummarizedEvent, cb)`,
  and `agent.events.subscribe(ResponseRepeatEvent, cb)`.
- The `ValueError` base on `PlannerParseError` and `InvalidAgentInputError`. Both are
  now `FairlibError` only.
  Migration: catch `FairlibError` (or the specific subclass), not `ValueError`.

### Added

- `AbstractEventBus` / `AgentEventBus` (`fairlib.core.interfaces.event_bus`,
  `fairlib.core.event_bus`) - multi-subscriber, sync, exact-type event bus:
  `subscribe(event_type, callback) -> SubscriptionHandle`, `unsubscribe(handle)`,
  `emit(event)`. Instance-scoped per agent.
- `EventBusError` (`core/errors.py`, exported top-level) - raised on bus API misuse:
  `subscribe()` with a non-`FairlibEvent` type or `emit()` with a non-`FairlibEvent`
  value. `FairlibError` subclass, per the typed-error rule.
- `SimpleAgent(events=...)` kwarg and `SimpleAgent.events` attribute (defaults to
  a fresh `AgentEventBus`).
- `FairlibEvent` base class plus event payloads (frozen dataclasses, exported
  top-level): `AgentStepEvent`, `PlannerParseErrorEvent`, `ToolCallPreEvent`,
  `ToolCallPostEvent`, `LoopGuardTrippedEvent`.
- Loop guards: `SimpleAgent(repeat_signature_threshold=3, consecutive_error_threshold=3)`
  - detection-only, emit `LoopGuardTrippedEvent`, `0` disables.
- History sanitation in `SummarizingMemory` - orphaned `Observation:` system
  messages are dropped on every history-returning path of `get_history()` /
  `aget_history()` (internal helper, not public API).
- `SummarizingMemory(events=...)` kwarg - routes `MemorySummarizedEvent` to the bus.
- `GuardType`, `SummarizationReason` string enums (exported top-level).

### Changed

- `ResponseRepeatEvent` now emits on `self.events` during `arun(validator=...)`
  retries - the bus replaces the removed `on_response_repeat=` kwarg (see Removed).
- `MemorySummarizedEvent` and `ResponseRepeatEvent` now subclass `FairlibEvent`
  (fields unchanged).
- `LoopGuardTrippedEvent.guard_type` and `MemorySummarizedEvent.reason` are now
  `GuardType` / `SummarizationReason` enums (still `str` subclasses - backward compatible).

### Fixed

- History sanitation now also runs on the all-pinned return path of
  `SummarizingMemory.aget_history()`.
- `ToolCallPreEvent` / `ToolCallPostEvent` tool input is a defensive deep copy.
- `PlannerParseErrorEvent.will_retry` reports `False` on the final step.
- `PlannerParseErrorEvent.raw_output` truncated to 500 chars.
- Event bus logs once when one event type reaches 100 subscribers; `unsubscribe()`
  drops emptied event-type entries.

## [0.3.3] - 2026-05-18

### Added

- `SimpleAgent.arun(user_input, *, validator=None, max_retries=2, on_response_repeat=None, similarity_threshold=0.95)`.
  With `validator=None`, behavior is identical to v0.3.2. With a validator set, the
  final answer is checked and, on rejection, rewritten via a direct `llm.ainvoke`
  call - no planner re-entry, no tool re-run.
- `Verdict` (`fairlib.core.events`) - frozen dataclass (`approved`, `feedback`);
  construct via `Verdict.approve()` / `Verdict.reject(feedback)`.
- `Validator` type alias (`fairlib.modules.agent.simple_agent`) -
  `Callable[[str], Awaitable[Verdict]]`.
- `ResponseRepeatEvent` (`fairlib.core.events`) - frozen dataclass: `previous`,
  `current`, `similarity`, `threshold`, `attempt`.
- `on_response_repeat=` and `similarity_threshold=` kwargs on `arun()` (default 0.95).
- `ValidatorRejectedError`, `ValidatorError` (`core/errors.py`).
- `Verdict`, `ResponseRepeatEvent`, `ValidatorRejectedError`, `ValidatorError`
  exported top-level.

### Changed

- `SimpleAgent.arun` widened with keyword-only params (defaults preserve v0.3.2
  behavior). `BaseAgent.arun` signature unchanged; `HierarchicalAgentRunner` does
  not inherit validator semantics.
- `SimpleAgent` refactor: ReAct cycle extracted to `_arun_loop`; added
  `_normalize_user_input`, `_retry_via_direct_llm`, `_safe_validate` helpers.
- Similarity uses stdlib `difflib.SequenceMatcher.ratio()` (no new dependency).

## [0.3.2] - 2026-05-05

### Added

- `Message.importance: Literal["pinned", "normal"]` (default `"normal"`). Honored
  by `SummarizingMemory`; ignored by `WorkingMemory`.
- `MemorySummarizedEvent` (new `fairlib.core.events` module) - frozen dataclass:
  `dropped`, `kept`, `summary`, `reason`. Exported top-level.
- `SummarizingMemory(on_summarize=...)` kwarg - single-subscriber callback fired
  once per summarization.
- Pinning support in `SummarizingMemory.aget_history()` - pinned messages are
  excluded from summarization input and reinserted in original order.
- 80 percent over-pinning warning (edge-triggered).
- Adapter-failure recovery - on `AdapterError`, returns verbatim history and emits
  the event with `reason="adapter_failure_fallback"`.
- `SimpleAgent.arun(user_input: str | Message)` - now accepts a prebuilt `Message`.
- `InvalidAgentInputError(FairlibError, ValueError)` (`core/errors.py`).

## [0.3.1] - 2026-04-29

### Added

- Structured planner outputs - new abstract method on the planner contract returning
  structured output instead of free-form strings.
- Additional typed error classes in `core/errors.py`, caught and routed by `SimpleAgent`.

### Changed

- Planner output sanitization removed from fairlib (now the implementor's responsibility).
- `SimpleAgent` cleanup - removed two dead member variables (no public API change).
- Demo refactor and adapter invocation naming cleanup.

### Fixed

- Missing `except` branches for new error types in agent / planner conditional chains.
- Lazy reference resolution; removed a dead code reference.

## [0.3.0] - 2026-04-20

### Added

- Retry-on-`PlannerParseError` in `HierarchicalAgentRunner` (corrective message,
  one retry, then degraded response).
- `PlannerParseError` as part of the planner contract.
- Context-window usage warnings on LLM adapters (projected >50% of the window).
- More accurate token-usage estimation on `HuggingFaceAdapter` (real tokenizer when available).
- `top_k` parameter on `KnowledgeBaseQueryTool`.
- `SimpleReActPlanner` - key-value-format planner for smaller / local models.
- Response sanitization for ReAct parse failures.
- `safe_json_loads` (`fairlib.utils.json_utils`).
- Full-test-suite CI stage on PRs and merges to `main`.

### Changed

- `ManagerPlanner` sanitization raises `PlannerParseError` instead of returning a
  placeholder string.
- Docstring / comment cleanup across `fairlib/` (cosmetic; no behavior change).

### Fixed

- Empty tool observations in the ReAct loop.
- Stability issues found in downstream integration testing (retriever / embedder
  state, default planner routing, config mismatches).
- `ManagerPlanner` case-insensitive worker lookup.
- Better error messages on manager delegation failure (includes available workers).

## [0.2.0] and earlier

No changelog was maintained prior to 0.3.0. See `git log` for history.
