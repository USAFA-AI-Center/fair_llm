# Changelog

All notable changes to `fair-llm` will be documented in this file.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
