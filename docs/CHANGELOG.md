# Changelog

All notable changes to `fair-llm` will be documented in this file.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

No unreleased changes. P1.2–P1.6 from the implementation arc
(`~/fair_llm/docs/plans/p1-implementation-arc.md`) will accumulate here as
each item is implemented; each ships as its own patch bump rather than as a
bundled arc-close release. The original "single arc-close bump at 0.3.2"
plan was revised on 2026-05-05 to decouple framework patch bumps from tutor
migration timing.

## [0.3.2] — 2026-05-05

P1.1 of the implementation arc. Tutor-side migration off the deleted shadow
state (evidence latches, `ConversationStateTool`, `ObjectiveTracker`,
`len(memory)` summarization sniffer) lands in a follow-on PR on
`fair_llm_tutor`.

### Added — P1.1 Memory pinning + summarization events

- **`Message.importance: Literal["pinned", "normal"]`** field on
  `fairlib.core.message.Message`, defaulting to `"normal"`. Pinned messages
  signal to memory implementations that the message must survive
  summarization verbatim. Honored by `SummarizingMemory`; ignored by
  `WorkingMemory` (where simple FIFO trim is the design). Caller-controlled,
  identity-free, serializable. See ADR-0001.
- **`MemorySummarizedEvent`** in new `fairlib.core.events` module — frozen
  dataclass with `dropped`, `kept`, `summary`, and `reason` fields. Exported
  at the top level: `from fairlib import MemorySummarizedEvent`. The canonical
  observability hook for summarization events; P1.3 will route this same
  payload through a generic event bus on `SimpleAgent`.
- **`SummarizingMemory(on_summarize=...)` constructor kwarg** — optional
  single-subscriber callback fired exactly once per summarization with a
  `MemorySummarizedEvent` payload. Synchronous callback by design; consumers
  that need async work should spawn their own task. Subscriber exceptions are
  caught and logged so a misbehaving consumer cannot break the agent loop.
- **Pinning support in `SummarizingMemory.aget_history()`** — pinned messages
  are excluded from the LLM summarization input and reinserted in their
  original relative order between the kept-first anchor and the new summary
  message. The framework never silently drops pinned messages; if the entire
  summarizable middle is pinned, `aget_history()` returns the verbatim history
  rather than fabricating a summary.
- **80 percent over-pinning warning** — `SummarizingMemory` emits a
  `logger.warning(...)` when pinned message count reaches 80 percent of
  `max_history_length`. Edge-triggered: fires once per crossing transition,
  not on every read or add. Caller still owns context-budget responsibility.
- **Adapter-failure recovery (Phase D)** — when the summarization LLM raises
  `AdapterError`, `aget_history()` returns the verbatim history (no
  compression that round) and emits the event with a placeholder summary
  message and `reason="adapter_failure_fallback"`. Consumers observe the
  failed compression through the typed event rather than inferring it.

### Added — P1.1.1 Caller-controlled user-turn Message

- **`SimpleAgent.arun(user_input: str | Message)`** — `arun` now accepts a
  pre-built `Message` in addition to a plain string. When a `Message` is
  passed, the agent uses it verbatim as the user turn instead of
  constructing a default one, so callers can attach
  `Message.importance="pinned"` or `Message.metadata` before the message
  enters memory. Both fields then flow through `SummarizingMemory.aget_history()`
  unchanged, making the caller's pinning intent the single source of truth.
  Plain-string callers are unaffected; the previous behavior is the default
  branch. `BaseAgent.arun`'s abstract signature widened to match.
- **`InvalidAgentInputError(FairlibError, ValueError)`** in `core/errors.py`
  — typed error raised when a caller hands an agent entry-point a malformed
  input (today: a `Message` with `role != "user"` to `SimpleAgent.arun`).
  Subclasses `ValueError` so legacy `except ValueError` callers keep working,
  same precedent as `PlannerParseError`.

## [0.3.1] — 2026-04-29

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

## [0.3.0] — 2026-04-20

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
- **`SimpleReActPlanner`** — a key-value-format planner for smaller or
  local models that struggle with strict JSON.
- **Response sanitization** for ReAct parse failures — strips internal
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
- `ManagerPlanner` case-insensitive worker lookup — tolerates LLMs that
  emit `safetyguard` when the registered name is `SafetyGuard`.
- Better error messages when manager delegation fails — the error now
  includes the list of available workers so the LLM can recover on the
  next turn.

## [0.2.0] and earlier

No changelog was maintained prior to 0.3.0. See `git log` for history.
