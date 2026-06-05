# Changelog

All notable changes to `fair-llm` will be documented in this file.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.4] - 2026-05-26

P1.3 of the implementation arc. Multi-subscriber typed event bus on
`SimpleAgent`, generalizing the v0.3.2 `on_summarize` callback and the
v0.3.3 `on_response_repeat` kwarg into a single observability surface.
Replaces the consumer-side inference of fairlib signals (length deltas,
string-matching fallback messages, response-identity duplicate checks)
with first-class typed events. Bundled with two cheetahclaws Tier-1
inclusions because the bus needs them to be useful in practice:
**dual loop guards in `_arun_loop`** (repeat-signature counter +
consecutive-error counter, each emitting a typed
`LoopGuardTrippedEvent`) and **`sanitize_history` as a standalone pure
function** wired into `SummarizingMemory`. Tutor migration follows in
a coordinated PR on `fair_llm_tutor`.

The API shape is the **callback bus** - multi-subscriber, synchronous,
exact-type dispatch - mirroring the v0.3.2 `SummarizingMemory(on_summarize=)`
contract. The cheetahclaws async-generator variant was considered and
rejected: `await agent.arun(...)` keeps its string-return contract and
existing v0.3.2 / v0.3.3 surfaces are backwards compatible.

### Added - P1.3 multi-subscriber event bus

- **`fairlib.core.interfaces.event_bus.AbstractEventBus`** - ABC for the
  multi-subscriber event bus. `subscribe(event_type, callback) -> SubscriptionHandle`,
  `unsubscribe(handle)`, `emit(event)`. Exposes the contract every consumer
  depends on; concrete implementations never appear in other module signatures
  per the layering rule in `CLAUDE.md`.
- **`fairlib.core.event_bus.AgentEventBus`** - default concrete bus.
  Multi-subscriber, sync, exact-type dispatch, subscriber-exception
  isolation. Instance-scoped - each `SimpleAgent` gets its own bus by
  default; there is no module-global state.
- **`SubscriptionHandle`** - opaque token returned from `subscribe()`. Pass
  back to `unsubscribe()`. `unsubscribe()` is idempotent: calling twice
  or on a handle that was never registered is a no-op.
- **`fairlib.core.events.FairlibEvent`** - base marker class for typed
  event payloads. Existing `MemorySummarizedEvent` (v0.3.2) and
  `ResponseRepeatEvent` (v0.3.3) now inherit from it; their fields are
  unchanged so existing consumers compile against v0.3.4 without edits.
- **`SimpleAgent(events=...)` constructor kwarg** - optional
  `AbstractEventBus` to wire in. When `None`, the agent constructs a
  fresh `AgentEventBus` and assigns it to `self.events`. Two agents that
  should share a trace pass the same bus instance to both; consumers that
  want to bridge memory events to the agent stream pass the same bus to
  `SummarizingMemory(events=)` and `SimpleAgent(events=)`.
- **`SimpleAgent.events: AbstractEventBus`** - the bus the agent emits on.
  Subscribe directly: `agent.events.subscribe(AgentStepEvent, on_step)`.
- **Exact-type dispatch.** A subscriber to a parent event class does NOT
  receive subclass events. Eliminates surprise fires from inheritance;
  consumers subscribe to each leaf type they care about.
- **Subscriber-exception isolation.** Subscriber exceptions are caught at
  `WARNING` with `exc_info` and the next subscriber still runs. A
  misbehaving consumer cannot break the agent loop. Same severity policy
  as v0.3.2 `on_summarize` and v0.3.3 `on_response_repeat`.
- **Snapshot-during-emit.** Subscribers can register or unregister
  mid-dispatch without corrupting the iteration; changes take effect on
  the next emit.
- **`emit()` requires a `FairlibEvent`.** Passing any other value raises
  `TypeError` - the typed-payload contract is enforced at runtime.

### Added - P1.3 typed event payloads on `_arun_loop`

All payloads are frozen dataclasses subclassing `FairlibEvent`. They fire
at known, stable points in `SimpleAgent._arun_loop`; tests in
`tests/modules/agent/test_arun_event_emission.py` pin every event-to-point
mapping.

- **`AgentStepEvent(step, max_steps, history_length)`** - fires once at
  the start of every iteration of the loop, before the planner is called.
  Carries the step's position so consumers can build per-turn traces
  without inspecting framework internals.
- **`PlannerParseErrorEvent(attempt, raw_output, will_retry)`** - fires
  on every `PlannerParseError` caught in the loop. Includes the framework's
  automatic single-retry attempt. `will_retry=False` indicates the typed
  error is about to propagate to the caller.
- **`ToolCallPreEvent(step, tool_name, tool_input)`** - fires immediately
  before tool dispatch. Pairs 1:1 with `ToolCallPostEvent`.
- **`ToolCallPostEvent(step, tool_name, tool_input, succeeded, observation, error)`**
  - fires immediately after dispatch returns or raises. On wrapped
  failures, `error` is the typed `ToolInvocationError` (untyped raises
  from the executor are wrapped uniformly so the event payload's shape
  is independent of executor implementation).
- **`LoopGuardTrippedEvent(guard_type, count, threshold, step)`** - fires
  when a loop guard counter crosses its configured threshold.
  Edge-triggered: fires once per crossing, not on every step that the
  counter holds above threshold. Detection only - the framework does not
  abort; `max_steps` remains the hard ceiling.

### Added - P1.3 dual loop guards

Both guards are detection-only typed signals. `max_steps` remains the
hard backstop; guards fire earlier so consumers can log, alert, or
escalate before the ceiling. Each guard tracks state internally to
`_arun_loop` so guard counters do not leak across `arun()` calls.

- **`SimpleAgent(repeat_signature_threshold=3)`** - fire
  `LoopGuardTrippedEvent(guard_type="repeat_signature")` when the planner
  emits the same `(tool_name, tool_input)` action signature on this many
  consecutive steps. Set to `0` to disable.
- **`SimpleAgent(consecutive_error_threshold=3)`** - fire
  `LoopGuardTrippedEvent(guard_type="consecutive_error")` when this many
  consecutive tool dispatch calls fail. Resets on the first successful
  dispatch. Set to `0` to disable.

### Added - `sanitize_history` (P4.8 Tier-1 inclusion)

- **`fairlib.core.history.sanitize_history(messages: List[Message]) -> List[Message]`**
  - pure function. Drops orphaned `Observation:` system messages - those
  not immediately preceded by an assistant message - and otherwise
  preserves order verbatim. Closes the bug class recorded in the project
  memory `project_react_history_asymmetry` (the 281 -> 0 parse-error
  cascade in the tutor's adversarial-persona regime).
- **`SummarizingMemory.aget_history()` and `.get_history()`** now apply
  `sanitize_history` to their return values. Internal `self.history` is
  not mutated; sanitation is the read-side view. Resume paths that
  reconstruct memory from a checkpoint can call `sanitize_history`
  themselves before handing the list to an agent.

### Added - memory-event bus routing

- **`SummarizingMemory(events=...)` constructor kwarg** - optional
  `AbstractEventBus`. When set, `MemorySummarizedEvent` is emitted on the
  bus in addition to (or instead of) the v0.3.2 `on_summarize` callback.
  Consumers wiring a shared bus pass the same instance to both the
  memory and `SimpleAgent` so memory and agent events surface on one
  stream. Both surfaces firing together is supported: the same frozen
  event reaches every subscriber on both paths.

### Updated - `arun(on_response_repeat=)` now also emits on the bus

The v0.3.3 `on_response_repeat=` kwarg still works - it remains a
one-off subscription scoped to a single `arun()` call. In v0.3.4 the
same `ResponseRepeatEvent` ALSO fires on `self.events` so multi-
subscriber consumers can observe it through the bus without
re-subscribing on every call. Existing v0.3.3 callers compile against
v0.3.4 unchanged.

### Public API additions

- `FairlibEvent`, `AbstractEventBus`, `AgentEventBus`, `SubscriptionHandle`,
  `AgentStepEvent`, `PlannerParseErrorEvent`, `ToolCallPreEvent`,
  `ToolCallPostEvent`, `LoopGuardTrippedEvent` exported at the top level:
  `from fairlib import ...`. All eagerly loaded.
- `GuardType` and `SummarizationReason` (string enums) exported at the top
  level. `LoopGuardTrippedEvent.guard_type` is now a `GuardType` and
  `MemorySummarizedEvent.reason` a `SummarizationReason`, replacing the
  prior `Literal[...]` string annotations. Both subclass `str`, so a
  consumer that matched on the literal values (`"repeat_signature"`,
  `"consecutive_error"`, `"max_history_length_exceeded"`,
  `"adapter_failure_fallback"`) compiles and compares equal unchanged.
- `sanitize_history` importable from `fairlib.core.history` (intentionally
  not top-level - it's a low-level utility for resume paths, not a
  daily-driver consumer surface).

### Hardening (pre-release review)

Fixes folded in from the pre-merge review of this branch, before the
first publish of 0.3.4. No published version is affected.

- **`sanitize_history` now applied on the all-pinned path.** When every
  summarizable message was pinned, `SummarizingMemory.aget_history()`
  returned the verbatim history without sanitizing - the one return path
  that skipped it. An orphaned observation in a fully pinned history could
  reach the planner and reopen the `project_react_history_asymmetry`
  cascade. That path now sanitizes like every other.
- **Tool input on `ToolCallPreEvent` / `ToolCallPostEvent` is a defensive
  deep copy.** The frozen payload blocked field reassignment but not
  in-place mutation of a mutable input; a subscriber could have mutated the
  dict the tool was dispatched with on the next line (and the loop-guard
  signature). Subscribers now receive a copy.
- **`PlannerParseErrorEvent.will_retry` no longer over-promises.** A parse
  error on the final step has no iteration left to retry into; the field
  now reports `False` there instead of `True`. Loop control flow is
  unchanged (`MaxStepsExceeded` still propagates).
- **`PlannerParseErrorEvent.raw_output` is truncated** to 500 characters
  before the event fans out, bounding payload size and exposure of
  verbatim model output to subscribers. The full output remains on the
  raised `PlannerParseError`.
- **`OBSERVATION_PREFIX` is the exact `"Observation: "`** (trailing space),
  matching what `_arun_loop` writes, so a `"Observation:"`-prefixed system
  message without the space is not misclassified as a framework observation.
- **Event-bus subscriber-leak warning.** The bus logs once when a single
  event type accumulates 100 subscribers - the signature of a caller not
  unsubscribing. `unsubscribe()` also drops emptied event-type entries.
- **Subscriber-callback timing contract documented.** `subscribe()` /
  `emit()` docstrings state that callbacks run synchronously on the agent
  loop thread; blocking or I/O work must be offloaded by the callback.

### Design boundary

The bus is the substrate. P3.3 (structured trace export) and P1.4
(`DegradedResponse` typed signal) layer on top of it and will ship as
their own patch bumps. Adapter-internal retries (`backoff` in MAL
adapters) do not yet emit `AdapterRetryEvent` - the adapter contract
would have to widen for that to flow through cleanly, which is a
separate decision not bundled here.

### Migration notes

Consumers that today infer framework state from length deltas, fallback
string matches, or response-identity equality should migrate to
subscriptions. The replacement patterns:

    # Old (consumer-side inference)
    before = len(agent.memory.history)
    response = await agent.arun(...)
    if len(agent.memory.history) < before:
        # summarization happened

    # New (subscription)
    received: list[MemorySummarizedEvent] = []
    agent.events.subscribe(MemorySummarizedEvent, received.append)
    response = await agent.arun(...)
    # received is populated by the framework if summarization happened.

    # Old (response-identity check)
    if response == previous_response:
        flag_duplicate()

    # New (subscription)
    agent.events.subscribe(ResponseRepeatEvent, lambda e: flag_duplicate(e))

The v0.3.3 `on_response_repeat=` kwarg keeps working unchanged. The
v0.3.2 `SummarizingMemory(on_summarize=)` kwarg keeps working unchanged.

### Coordinated pin updates

All three full-control consumer repos must update in the same merge
window:

- `~/fair_llm_tutor/requirements.txt`: `fair-llm==0.3.3` -> `0.3.4`
- `~/fair_llm_tutor_web_ui/api/requirements.txt`: `fair-llm==0.3.3` -> `0.3.4`
- `~/fair_llm_tutor_web_ui/LOCAL_TESTING.txt`: doc text -> `0.3.4`

## [0.3.3] - 2026-05-18

P1.2 of the implementation arc. First-class retry-with-validator on
`SimpleAgent`, replacing the consumer-side retry orchestration the tutor
previously hand-rolled. Tutor migration follows in a coordinated PR on
`fair_llm_tutor`.

This version was rewritten pre-release after a tutor-side eval grid
exposed a regression in the original 0.3.3 design (planner re-entry on
retry produced generic safe wrap-ups that ignored the student's specific
question, costing ~1.0 pedagogy point in judge scores). The shipped
design unifies the entry point and bypasses the planner on retry,
calling `llm.ainvoke` directly with the rejected response shown
ephemerally to the model. Version 0.3.3 was never published to PyPI in
its original form; no external consumer is affected by the redesign.

### Added - P1.2 unified arun() with optional validator

- **`SimpleAgent.arun(user_input, *, validator=None, max_retries=2, on_response_repeat=None, similarity_threshold=0.95)`**
  on `fairlib.modules.agent.simple_agent.SimpleAgent`. The single agent
  entry point. With `validator=None` (default), runs one ReAct cycle and
  returns the final answer - byte-identical to the v0.3.2 contract. With
  `validator=` set, runs the cycle, hands the final answer to the
  validator, and on rejection rewrites via a direct `llm.ainvoke` call
  carrying full history context. The retry does NOT re-enter the
  planner or re-run tools - the contract is "your work was correct,
  only the wrap-up needs to change."
- **Direct-LLM retry prompt shape.** On rejection, `arun()` assembles
  `[Message(role="system", content=self.role_description), *memory.history,
  Message(role="assistant", content=rejected_response),
  Message(role="user", content=f"Your previous response was rejected.
  Reason: {feedback}\n\nKeep the work and reasoning above intact - they
  are correct. Only the way you presented your answer to the user needs
  to change. Address the user directly and apply the rejection reason
  above.")]` and calls
  `self.llm.ainvoke(...)`. The rejected response is shown ephemerally
  for this one call only - never committed to memory. On multi-retry
  sequences, each retry sees only the most recent rejected response,
  not the chain of all prior attempts.
- **Memory contract under the validator path.** User message is
  pre-committed once at the start; intermediate Thought/Action/
  Observation from the first attempt persist as `_arun_loop` runs;
  rejected final answers are NEVER committed; validator feedback
  strings are NEVER committed (ephemeral retry context only); the
  approved final answer is committed via
  `self.planner.format_turn_for_memory(FinalAnswer(text=...))` so the
  next turn's planner sees a history shape consistent with its parser.
- **Cost characteristic.** Worst-case work is one full ReAct cycle plus
  `max_retries` direct LLM calls. Default `max_retries=2` caps total at
  3 attempts (1 ReAct + 2 direct rewrites). Direct retries do not
  invoke tools and do not run multiple planner steps.
- **`Validator`** type alias on `fairlib.modules.agent.simple_agent` -
  `Callable[[str], Awaitable[Verdict]]`. Async; the response string is
  the only argument; extra context is the consumer's closure.
- **`Verdict`** in `fairlib.core.events` - frozen dataclass with
  `approved: bool` and `feedback: str`. Construct via the factory
  classmethods `Verdict.approve()` and `Verdict.reject(feedback)`.
  Identity-free, equality-by-value, `match`-statement compatible. Empty
  `Verdict.reject("")` is allowed; providing actionable feedback is
  recommended.
- **`ValidatorRejectedError(FairlibError)`** in `core/errors.py` - typed
  error raised when `arun(validator=)` exhausts `max_retries` with all
  rejections. Carries `last_response`, `last_feedback`, and
  `attempt_count` so consumers can drive their fallback path
  deterministically. Mirrors the `MaxStepsExceeded` precedent: failures
  raise; the public return contract of `arun()` is for success only.
- **`ValidatorError(FairlibError)`** in `core/errors.py` - typed error
  raised when the consumer-supplied validator itself raises. Original
  exception preserved on `__cause__`. Aborts the retry loop without
  further attempts: a validator that raises is a consumer bug, not a
  signal to retry. `FairlibError` raised from inside a validator (e.g.,
  a nested adapter call) propagates uncaught; the typed-error contract
  takes precedence over wrapping.
- **`ResponseRepeatEvent`** in `fairlib.core.events` - frozen dataclass
  with `previous`, `current`, `similarity`, `threshold`, and `attempt`
  fields. Emitted by `arun()` when consecutive retry responses exceed
  the similarity threshold. Detection-only: the framework does not
  abort the loop; consumers decide. Composable with the P1.3 multi-
  subscriber event-bus design - same callback shape as
  `SummarizingMemory(on_summarize=...)`.
- **`on_response_repeat=` and `similarity_threshold=` kwargs on `arun()`**
  - single-subscriber callback fired exactly once per detected
  near-duplicate retry response, plus a tunable threshold (default
  `0.95`). Sync callback by design; consumers needing async work spawn
  their own task. Subscriber exceptions are caught and logged; a
  misbehaving subscriber cannot break the agent loop. These are arun()
  kwargs, NOT constructor kwargs - callers who don't validate pay no
  state cost. Subscriber-isolation guarantees from v0.3.2 carry over:
  `ResponseRepeatEvent` is frozen, the framework re-reads its own
  canonical state after emit, and the event payload's fields cannot
  be mutated to corrupt subsequent reads.
- **Similarity computation** - uses stdlib
  `difflib.SequenceMatcher.ratio()`. No new dependency. Strategy-pattern
  abstraction deferred until a second consumer needs a different
  distance.
- **`SimpleAgent._normalize_user_input`** private helper - same input
  contract for the no-validator and validator paths. Only `role="user"`
  Messages are accepted; non-user roles raise
  `InvalidAgentInputError`.
- **`SimpleAgent._arun_loop`** private helper - the ReAct cycle is
  factored out of the public `arun()` method. The no-validator path
  calls it with `commit_final_answer=True`; the validator path's first
  attempt calls it with `commit_final_answer=False` so a rejected
  attempt drops the final answer cleanly.
- **`SimpleAgent._retry_via_direct_llm`** private helper - assembles
  the retry message list and calls `llm.ainvoke`. The fixed framing
  ("reasoning above is correct, only the wrap-up needs to change")
  lives in this method; consumers can put domain-specific directives
  in `Verdict.reject(feedback=...)` and have them carried verbatim
  through the user-role feedback message.
- **`SimpleAgent._safe_validate`** private helper - wraps the
  validator call and converts non-`FairlibError` exceptions into
  `ValidatorError`. Keeps the typed-error contract clean.

### Public API additions

- `Verdict`, `ResponseRepeatEvent`, `ValidatorRejectedError`,
  `ValidatorError` exported at the top level: `from fairlib import ...`.
  All four are eagerly loaded.
- `Validator` type alias importable from
  `fairlib.modules.agent.simple_agent`.
- `BaseAgent.arun` signature unchanged from v0.3.2 (string input still
  works). `SimpleAgent.arun` widens with keyword-only parameters that
  default to the v0.3.2 behavior. `HierarchicalAgentRunner` does not
  inherit the validator semantics - validation in a manager + worker
  hierarchy is a separate problem we are not pre-deciding here.

### Design boundary

The validator primitive is for **content-shape rewrites** - safety
gates, format constraints, style enforcement - where the agent's
reasoning and tool observations are acceptable and only the final
presentation needs to change. Validators that require re-planning
(re-running tools, reconsidering intermediate steps) are NOT served
by this primitive; the retry path has no tool access by design. If a
future use case needs re-plan semantics, it should have its own
primitive.

### Migration notes

The tutor's existing `_retry_with_safety_feedback` planner-bypass
disappears in a follow-on tutor PR. The replacement is a single call:

    response = await agent.arun(
        student_msg,
        validator=safety_gate.as_validator(...),
        max_retries=2,
    )

`SafetyGate.as_validator(...)` is a tutor-side helper (not a fairlib
helper) that closes over per-turn context and translates
`SafetyCheckResult` to a `Verdict`. Fairlib intentionally does not name
"safety gate" anywhere - the validator is a generic
`Callable[[str], Awaitable[Verdict]]`.

The `_KNOWN_FALLBACKS` frozenset and `_post_process_fallback_count` in
the tutor stay until P1.4 (`DegradedResponse` typed signal); they
target post-processed responses, which are below fairlib's visibility.

### Coordinated pin updates

All three full-control consumer repos must update in the same merge
window:

- `~/fair_llm_tutor/requirements.txt`: `fair-llm==0.3.2` -> `0.3.3`
- `~/fair_llm_tutor_web_ui/api/requirements.txt`: `fair-llm==0.3.2` -> `0.3.3`
- `~/fair_llm_tutor_web_ui/LOCAL_TESTING.txt`: doc text -> `0.3.3`

## [0.3.2] - 2026-05-05

P1.1 of the implementation arc. Tutor-side migration off the deleted shadow
state (evidence latches, `ConversationStateTool`, `ObjectiveTracker`,
`len(memory)` summarization sniffer) lands in a follow-on PR on
`fair_llm_tutor`.

### Added - P1.1 Memory pinning + summarization events

- **`Message.importance: Literal["pinned", "normal"]`** field on
  `fairlib.core.message.Message`, defaulting to `"normal"`. Pinned messages
  signal to memory implementations that the message must survive
  summarization verbatim. Honored by `SummarizingMemory`; ignored by
  `WorkingMemory` (where simple FIFO trim is the design). Caller-controlled,
  identity-free, serializable.
- **`MemorySummarizedEvent`** in new `fairlib.core.events` module - frozen
  dataclass with `dropped`, `kept`, `summary`, and `reason` fields. Exported
  at the top level: `from fairlib import MemorySummarizedEvent`. The canonical
  observability hook for summarization events; P1.3 will route this same
  payload through a generic event bus on `SimpleAgent`.
- **`SummarizingMemory(on_summarize=...)` constructor kwarg** - optional
  single-subscriber callback fired exactly once per summarization with a
  `MemorySummarizedEvent` payload. Synchronous callback by design; consumers
  that need async work should spawn their own task. Subscriber exceptions are
  caught and logged so a misbehaving consumer cannot break the agent loop.
- **Pinning support in `SummarizingMemory.aget_history()`** - pinned messages
  are excluded from the LLM summarization input and reinserted in their
  original relative order between the kept-first anchor and the new summary
  message. The framework never silently drops pinned messages; if the entire
  summarizable middle is pinned, `aget_history()` returns the verbatim history
  rather than fabricating a summary.
- **80 percent over-pinning warning** - `SummarizingMemory` emits a
  `logger.warning(...)` when pinned message count reaches 80 percent of
  `max_history_length`. Edge-triggered: fires once per crossing transition,
  not on every read or add. Caller still owns context-budget responsibility.
- **Adapter-failure recovery (Phase D)** - when the summarization LLM raises
  `AdapterError`, `aget_history()` returns the verbatim history (no
  compression that round) and emits the event with a placeholder summary
  message and `reason="adapter_failure_fallback"`. Consumers observe the
  failed compression through the typed event rather than inferring it.

### Added - P1.1.1 Caller-controlled user-turn Message

- **`SimpleAgent.arun(user_input: str | Message)`** - `arun` now accepts a
  pre-built `Message` in addition to a plain string. When a `Message` is
  passed, the agent uses it verbatim as the user turn instead of
  constructing a default one, so callers can attach
  `Message.importance="pinned"` or `Message.metadata` before the message
  enters memory. Both fields then flow through `SummarizingMemory.aget_history()`
  unchanged, making the caller's pinning intent the single source of truth.
  Plain-string callers are unaffected; the previous behavior is the default
  branch. `BaseAgent.arun`'s abstract signature widened to match.
- **`InvalidAgentInputError(FairlibError, ValueError)`** in `core/errors.py`
  - typed error raised when a caller hands an agent entry-point a malformed
  input (today: a `Message` with `role != "user"` to `SimpleAgent.arun`).
  Subclasses `ValueError` so legacy `except ValueError` callers keep working,
  same precedent as `PlannerParseError`.

## [0.3.1] - 2026-04-29

Follow-up to 0.3.0 from the `structured-planner-outputs` branch (PR #29).

### Added

- **Structured planner outputs.** Concrete planners now implement a new
  abstract method on the planner contract that returns structured output
  rather than free-form strings, making downstream parsing deterministic.
- **Additional typed error classes** in `core/errors.py`, with
  `SimpleAgent` catching and routing them through its existing event /
  degraded-response surface.

### Changed

- **Planner output sanitization removed from fairlib.** Stripping
  reasoning artefacts from LLM output is the implementor's
  responsibility; fairlib no longer second-guesses the model. Consumers
  that relied on this should sanitize at their boundary.
- **`SimpleAgent` cleanup.** Two member variables that became dead with
  the new error classes were removed. No public API change.
- Demo refactor and adapter invocation naming cleanup.

### Fixed

- Missing `except` branches for new error types in agent / planner
  conditional chains.
- Lazy reference resolution and removal of a dead code reference.

## [0.3.0] - 2026-04-20

First release after the `hugging_face_adapter_hotfix` branch merge.

### Added

- **Retry-on-`PlannerParseError` in `HierarchicalAgentRunner`.** The runner
  now catches `PlannerParseError` from the `ManagerPlanner`, sends a
  corrective system message, and retries once before falling back to a
  degraded response. This matches the contract that `SimpleAgent` already
  had for `SimpleReActPlanner`.
- **`PlannerParseError` as part of the planner contract.** Concrete
  planners now raise this (rather than silently returning a generic
  `FinalAnswer`) when the LLM response contains nothing usable, letting
  the agent or runner drive the retry loop.
- **Context-window usage warnings** on LLM adapters. When a request is
  projected to consume more than 50% of the model's context window, the
  adapter logs a warning, including the system-prompt share of the budget.
- **More accurate token-usage estimation** on `HuggingFaceAdapter`. Uses
  the adapter's real tokenizer when available instead of the default
  `len(text) // 4` heuristic.
- **`top_k` parameter** on `KnowledgeBaseQueryTool`, letting callers tune
  retrieval depth per query.
- **`SimpleReActPlanner`** - a key-value-format planner for smaller or
  local models that struggle with strict JSON.
- **Response sanitization** for ReAct parse failures - strips internal
  reasoning artefacts (Thought chains, raw Action JSON, framework protocol
  keywords) so they cannot leak into user-facing `FinalAnswer` text.
- **JSON utilities** (`fairlib.utils.json_utils.safe_json_loads`) for
  tolerant JSON parsing with a consistent failure mode.
- **Full-test-suite CI stage** triggered on PRs and merges to `main`.

### Changed

- **`ManagerPlanner` sanitization** now raises `PlannerParseError` when
  nothing usable remains after stripping internal reasoning, instead of
  returning a generic placeholder string. The runner catches this and
  drives the retry loop.
- **Docstrings and `#` comments** across `fairlib/` cleaned up: removed
  RST/Markdown decoration (double-backtick code refs, `**bold**`
  emphasis, `====` banner bars) that rendered well in Sphinx but added
  noise in raw source. This is purely cosmetic; no behavior change.

### Fixed

- Empty tool observations in the tutor's ReAct loop.
- Several stability issues surfaced during `fair_llm_tutor` integration
  testing (retriever / embedder state, default planner routing, config
  mismatches).
- `ManagerPlanner` case-insensitive worker lookup - tolerates LLMs that
  emit `safetyguard` when the registered name is `SafetyGuard`.
- Better error messages when manager delegation fails - the error now
  includes the list of available workers so the LLM can recover on the
  next turn.

## [0.2.0] and earlier

No changelog was maintained prior to 0.3.0. See `git log` for history.
