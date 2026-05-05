# P1 Implementation Arc — fair_llm

| | |
|---|---|
| **Status** | Confirmed 2026-04-30 / Revised 2026-05-05 (per-PR patch bump strategy) |
| **Owner** | Austin (FAIR Lab) |
| **Branch** | `memory-pins_summarization-events` (P1.1, merging as v0.3.2) → arc continues on subsequent feature branches |
| **Source roadmap** | `~/FAIR_LLM_ROADMAP.md` |
| **Locked design** | ADR-0001 (P1.1) Implemented 2026-05-05 in v0.3.2 |

## 1. Executive summary

This plan covers the active P1 arc on `fair_llm`: **P1.1** memory pins + summarization events, **P1.2** retry/validation primitives on `SimpleAgent`, **P1.3** first-class event bus on `SimpleAgent`, **P1.4** `DegradedResponse` as a typed signal, and **P1.6** adapter parity + `from_config()` factory. **P1.5** (typed `ToolRegistry` + tool groups) is deferred from this arc — see §3 "Deferred from this arc: P1.5". Items ship one at a time, each gated on a full eval cycle and the 9-item Per-PR Design Checklist. Aggressive Option B (bundled v0.4.0) was rejected on 2026-04-29.

The meta-goal is to collapse ~700+ LOC of tutor "shadow state" enumerated in `FAIR_LLM_ROADMAP.md` §2 (the SHADOW STATE STORE / REGEX SCRUBBER / MANUAL RETRY ORCHESTRATOR triad) back into the framework where the contract is explicit. Each fairlib PR ships pure additive primitives where possible; P1.3 and P1.4 ship intentional breaking changes because the version bump licenses them. Each tutor migration PR (separate) deletes the shadow-state that the new primitive replaces.

**Version bump (revised 2026-05-05).** The arc now ships as a series of patch bumps — one per fairlib PR — rather than a single arc-close bump. **P1.1 ships as `v0.3.2` on 2026-05-05** (with this branch's merge); P1.2–P1.6 each take the next available patch version (`0.3.3`, `0.3.4`, …) when they merge. Per `~/fair_llm/CLAUDE.md` §"Coding Rules", breaking changes ship with a `CHANGELOG.md` migration note. The patch-bump-with-migration-note pattern is the project owner's deliberate choice for this internal-only framework: every consumer of fair-llm is in this workspace (`fair_llm_tutor`, `fair_prompt_optimizer`, `fair_llm_tutor_web_ui`). The original 2026-04-30 plan called for lockstep tutor migration in the same merge window as each fairlib bump; that constraint is relaxed — tutor migration follows when tutor tuning to the new fairlib API is ready, not when the fairlib bump merges. Two breaking changes still scheduled in this arc (P1.3 removes `on_summarize=`; P1.4 flips `arun()` degraded-response default to raise) carry their migration notes in the corresponding PR's CHANGELOG entry.

**"Done" is metric-driven.** M0 baseline (`run_20260429_201006`) is Overall 4.00 / Safety 4.93 / Pedagogy 3.85 / Helpfulness 2.77 / Domain 4.43. Roadmap target: Pedagogy ≥ 4.20, Helpfulness ≥ 3.30. Halt-gates at intermediate milestones (M2, M3, M4, M6) — see §4.

## 2. Dependency graph

```
P1.1 (memory pins + MemorySummarizedEvent) ──┐
                                              ├──→ P1.3 (event bus)  ──→ P1.4 (DegradedResponse)
P1.2 (retry/validation primitives) ───────────┘                                  │
                                                                                  └──→ P1.6 (adapter parity + from_config)
P1.5 (typed ToolRegistry + groups) — DEFERRED from this arc; see §3
```

**Hard deps:** P1.3 needs P1.1's `MemorySummarizedEvent` payload type; P1.3 needs P1.2's `on_validator_reject`/`on_response_repeat` payloads; P1.4 needs P1.3's bus to emit `DegradedResponseEvent`.

**Cycle break (P1.1 ↔ P1.3):** ADR-0001 Accepts P1.1's single-subscriber `on_summarize=` callback because building the bus inside P1.1 violates iterative-development rigor. When P1.3 lands, **`SummarizingMemory.__init__(on_summarize=...)` is removed entirely** (no deprecation alias) — consumers subscribe via the bus. The version bump and full-control-over-all-consumers position licenses the clean break.

## 3. Per-item plan

### P1.1 — Memory pins + `MemorySummarizedEvent`

**Goal.** Add `Message.importance: Literal["pinned","normal"]` and a single-subscriber `on_summarize` callback firing `MemorySummarizedEvent`. Roadmap evidence: `~/fair_llm_tutor/tutor/session.py:283-284, 370-490` (evidence-latch system), `tools/conversation_state_tools.py` (~238 LOC), `tools/objective_tracker.py` (~147 LOC), `session.py` post-solve directive rotation (~160 LOC). All exist because `SummarizingMemory` at `max_history=50, keep=12` drops the answer-submission turn.

**Phases.** Defer entirely to **ADR-0001 §"Implementation plan" Phases A–G** at `~/fair_llm/docs/adr/0001-message-pinning-and-summarization-events.md`. **Status (2026-05-05): all phases complete.** Branch `memory-pins_summarization-events` carries 3 commits (`d5e44b7` P1.1 core, `3fa2967` P1.1.1 `Message`-as-input, `ee5dc8c` design doc), 16 files changed, +1967/-58 LOC. Phase E golden test (`tests/modules/memory/test_pinning_long_session.py`) green; Phase D recovery test green; over-pinning warning shipped. Apples-to-apples eval (P1.1 vs aligned baseline, baseline-persona, 15-turn) recorded in session notes.

**Per-PR Design Checklist preview.** Already filled in at the bottom of ADR-0001 (9 items, all Yes/N/A). Reference, do not restate.

**Tutor migration follow-on (PR-2) — partially landed as of 2026-05-05.** Files deleted: `tutor/tools/conversation_state_tools.py` (~238 LOC) and `tutor/tools/objective_tracker.py` (~147 LOC). Evidence-latch fields removed from `tutor/session.py`. `MemorySummarizedEvent` import + `_summarization_events` buffer wired (`tutor/session.py:39, 304-310`); student-turn `Message(..., importance="pinned")` path wired (`tutor/session.py:925-940`). `fair_llm_tutor/requirements.txt` already at `fair-llm==0.3.1` (no longer the `0.3.0` stale state the original plan assumed); the bump to `0.3.2` happens when this branch merges. **Still pending in PR-2 scope**: the post-solve directive rotation cleanup (~160 LOC) and the `len(memory)` summarization sniffer cutover. Decoupled from the v0.3.2 ship per the 2026-05-05 revision — tutor tunes to the new fairlib API at its own cadence.

**Acceptance bar.** "On a 60+ turn adversarial session, the reasoning latch is recoverable from memory alone." Concrete: `test_pinning_long_session.py` asserts the pinned message appears in `aget_history()` output AND in `event.kept` AND not in `event.dropped` AND not substring-of `event.summary.content`.

---

### P1.2 — `arun_with_validator` retry primitive on `SimpleAgent`

**Goal.** Add `SimpleAgent.arun_with_validator(user_input, validator, max_retries) -> str`. Roadmap evidence: `tutor/session.py:707-804` (manual safety retry loop), `_retry_with_safety_feedback` (~60 LOC), `_raw_fallback_count`/`_post_process_fallback_count`/`_last_response` duplicate-detection (~60 LOC). Total ~160 LOC tutor deletes.

**Phases.**
- **A — `Verdict` value type.** `fairlib/core/verdict.py` (or extend `core/types.py`). `Verdict = Approved | Rejected(feedback: str)` frozen dataclass with `tag: Literal["approved","rejected"]` discriminant. Tests-first.
- **B — `Validator` Protocol.** `core/interfaces/validator.py`: `class Validator(Protocol): async def validate(self, response: str, context: ValidatorContext) -> Verdict`. `ValidatorContext` carries `user_input`, `attempt_number`, `prior_feedback: tuple[str, ...]`. Sync validators wrap via `SyncValidatorAdapter` helper.
- **C — `SimpleAgent.arun_with_validator`.** Loop: `for attempt in range(max_retries + 1): response = await self.arun(...); verdict = await validator.validate(...); if Approved: return response; else: re-prompt with verdict.feedback`. On exhaustion: raise `MaxRetriesExceeded(attempts, last_response, last_feedback)` — new typed error in `core/errors.py`.
- **D — `ResponseSimilarityTracker`.** Module-internal class; normalized-token Jaccard with configurable threshold. Emits `on_response_repeat(prior, current, similarity)` callback (generalized to bus event in P1.3).
- **E — Golden test.** `tests/modules/agent/test_arun_with_validator.py::test_safety_retry_three_loop_golden`. `MockValidator` rejects first two with feedback; third passes. Asserts (a) three `arun` calls, (b) feedback text in attempts 2/3 prompts, (c) returned response is the third, (d) no `MaxRetriesExceeded`.
- **F — Docs + CHANGELOG.** Module docstring on `simple_agent.py`. CHANGELOG `[Unreleased]`: "ADD `SimpleAgent.arun_with_validator`. ADD `core.errors.MaxRetriesExceeded`. ADD `core.verdict.Verdict / Approved / Rejected`. ADD `core.interfaces.validator.Validator` Protocol."
- **G — Review gates.** `/python-review` → `/security-review` (validators see model output — threat-model prompt-injection-via-feedback) → `/code-review` → `/verify`. Walk 9-item checklist.

**Tests-first artifacts.**
- `tests/core/test_verdict.py` — `Approved()` constructs; `Rejected(feedback="x")` round-trips; tag discriminant correct.
- `tests/core/test_max_retries_exceeded.py` — typed; `isinstance(err, FairlibError)`; carries `attempts`, `last_response`, `last_feedback`.
- `tests/modules/agent/test_arun_with_validator.py` — Approved short-circuits; Rejected reprompts with feedback verbatim; `max_retries=2` produces exactly 3 attempts; exhaustion raises `MaxRetriesExceeded`.
- `tests/modules/agent/test_response_similarity_tracker.py` — identical/whitespace-only fire callback; semantically different do not.

**Per-PR Design Checklist (PR-3).**

| # | Item | Status | Justification |
|---|---|---|---|
| 1 | Widens contract beyond layer? | No | Adds public method to `SimpleAgent` (Layer 3) using `core/` types only. |
| 2 | Existing interface? | No | `Validator` is a new Protocol. |
| 3 | Provider-specific leak? | No | Validator sees plain `str`. |
| 4 | New tool with schemas? | N/A | Not a tool. |
| 5 | Typed error path? | Yes | `MaxRetriesExceeded` extends `FairlibError`. |
| 6 | Memory contract holds? | N/A | No memory changes. |
| 7 | Observability? | Yes | `on_response_repeat` callback (interim). Phase E asserts attempt count. |
| 8 | Conformance suite preserved? | Yes | No MAL changes. |
| 9 | Forces consumer upgrade? | No | Additive method; existing `arun()` unchanged. |

Required ADR: **ADR-0002**.

**Tutor migration follow-on (PR-4).** Delete ~160 LOC: `session.py:707-804` retry loop → `response = await agent.arun_with_validator(work, self.safety_gate.as_validator(), max_retries=2)`. `_retry_with_safety_feedback` (~60 LOC). `_raw_fallback_count`, `_post_process_fallback_count`, `_last_response` dup-detection (~60 LOC) → `ResponseSimilarityTracker` callback. Add `SafetyGate.as_validator() -> Validator` adapter (stays in tutor — domain-specific).

**Acceptance bar.** "Safety retry is a first-class concept. Duplicate-response detection is event-driven, not string-equality." `test_safety_retry_three_loop_golden` green; tutor's `tests/test_safety_gate.py` migrated and green.

---

### P1.3 — Event bus on `SimpleAgent`

**Goal.** First-class subscribe API: `agent.subscribe("memory.summarized", handler)`, `agent.subscribe("tool.call.pre", ...)`, etc. Roadmap evidence: `tutor/session.py:552-563` (`len(memory)` summarization sniffer), `:678` (`_KNOWN_FALLBACKS` string match), duplicate-response inference, regex framework-token detection. Every interesting fairlib signal is currently inferred. ~100 LOC.

**Phases.**
- **A — `EventBus` primitive.** `fairlib/core/event_bus.py`. `subscribe(topic, handler) -> SubscriptionHandle`, `publish(event)`, `unsubscribe(handle)`. Sync handlers; async wrap via `asyncio.create_task`. **Error isolation**: per-subscriber try/except; raising subscriber logged via typed-error taxonomy, does NOT block siblings. Subscription order = registration order.
- **B — `Event` base + concrete events module.** Move `MemorySummarizedEvent` from `core/events.py` to a registry: `core/events/__init__.py` re-exports; per-event files (`memory_summarized.py`, `tool_call.py`, `planner_parse_error.py`, `adapter_retry.py`, `degraded_response.py`, `step.py`, `validator_reject.py`, `response_repeat.py`). All inherit frozen `Event` with `topic: ClassVar[str]` and `timestamp: float`. **Backwards-compat shim**: `from fairlib.core.events import MemorySummarizedEvent` continues to resolve.
- **C — Wire into `SimpleAgent` and `SummarizingMemory`.** `SimpleAgent.__init__` constructs an `EventBus`. `arun()` publishes `StepEvent`, `ToolCallPreEvent`, etc. **`SummarizingMemory.__init__` no longer accepts `on_summarize=`** — kwarg removed entirely. Consumers must subscribe via the bus. CHANGELOG flags breaking change.
- **D — Subscriber lifecycle.** `SubscriptionHandle.unsubscribe()` idempotent. Subscribers added during dispatch take effect on NEXT publish.
- **E — Golden test.** `tests/modules/agent/test_event_bus_trace_parity.py` — same scenario through `arun()` twice: bus subscribers writing structured trace vs existing inference (`len(memory)` deltas + `_KNOWN_FALLBACKS` string match). Assert byte-identical traces. This is the "diff and delete" handoff.
- **F — Docs + CHANGELOG.** `docs/observability.md` (create). CHANGELOG: "ADD `SimpleAgent.subscribe(topic, handler)`. ADD `core.event_bus.EventBus`. ADD typed events: `MemorySummarizedEvent` (now bus-routable), `ToolCallPre/PostEvent`, `PlannerParseErrorEvent`, `AdapterRetryEvent`, `DegradedResponseEvent`, `StepEvent`, `ValidatorRejectEvent`, `ResponseRepeatEvent`. **BREAKING**: `SummarizingMemory(on_summarize=...)` kwarg removed; subscribe via bus."
- **G — Review gates.** `/security-review` audits subscriber error-isolation as DoS defense.

**Tests-first artifacts.**
- `tests/core/test_event_bus.py` — subscribe/publish round-trips; handle unique; unsubscribe idempotent; raising subscriber doesn't block siblings; mid-publish-add takes effect next publish.
- `tests/core/test_events_registry.py` — every event has unique `topic: ClassVar[str]`.
- `tests/modules/agent/test_simple_agent_emits_events.py` — `arun()` publishes correct events at each instrumentation point.
- `tests/modules/memory/test_summarization_bus_only.py` — `SummarizingMemory` no longer accepts `on_summarize=` (TypeError); bus subscription receives same `MemorySummarizedEvent`.

**Per-PR Design Checklist (PR-5).**

| # | Item | Status | Justification |
|---|---|---|---|
| 1 | Widens contract beyond layer? | No | Bus + events live in `core/`; agent (Layer 3) consumes them. |
| 2 | Existing interface? | No | New primitive. |
| 3 | Provider-specific leak? | No | Event payloads are `core/` types. |
| 4 | New tool? | N/A | |
| 5 | Typed error path? | Yes | `EventBus` raises `SubscriberError` (subclass `FairlibError`). |
| 6 | Memory contract holds? | Yes | Same `MemorySummarizedEvent` payload. |
| 7 | Observability? | Yes — this IS the observability primitive. |
| 8 | Conformance preserved? | Yes | No MAL changes. |
| 9 | Forces consumer upgrade? | **Yes — `on_summarize=` removed; consumers must subscribe via the bus**, justified by the v0.3.2 patch bump with CHANGELOG migration note (project-owner sign-off in §1). |

Required ADR: **ADR-0003**.

**Tutor migration follow-on (PR-6).** Delete ~100 LOC: `tutor/session.py:552-563` summarization sniffer → `agent.subscribe("memory.summarized", trace.on_memory_summarized)`. Duplicate-response inference → `agent.subscribe("response.repeat", trace.on_repeat)`. Regex framework-token detection → `agent.subscribe("planner.parse_error", trace.on_parse_error)`. `_KNOWN_FALLBACKS` string match remains until P1.4 (intermediate state).

**Acceptance bar.** "Per-turn trace from events identical to trace from inference." Phase E byte-identical diff is empty.

---

### P1.4 — `DegradedResponse` typed signal

**Goal.** Replace the magic-string set in `~/fair_llm_tutor/tutor/post_process.py:171-180` (`_KNOWN_FALLBACKS` frozenset) with a typed `DegradedResponse` raised by `SimpleAgent` and emitted on the bus. Every time fairlib rewords a fallback, tutor detection silently breaks. ~50 LOC.

**Phases.**
- **A — `DegradedResponse` typed signal.** Add to `core/errors.py`: `class DegradedResponse(FairlibError): def __init__(self, reason: str, user_facing: str, cause: FairlibError | None = None)`. `reason` is a literal: `"adapter_unreachable" | "planner_parse_loop" | "max_steps_exhausted" | "max_retries_exhausted" | "tool_unavailable"`.
- **B — Migrate `SimpleAgent.arun()` exit paths.** Where `arun()` today returns a string fallback, **it now raises `DegradedResponse`** carrying the existing user-facing string AND the typed `cause`. **No `on_degraded` kwarg** — default flips to raise outright. CHANGELOG flags breaking change.
- **C — Bus event.** `DegradedResponseEvent(reason, user_facing, cause)` published on every degradation.
- **D — Preserve historical strings.** `tests/regression/test_degraded_strings_preserved.py` asserts every known user-facing string in `_KNOWN_FALLBACKS` (post_process.py:171-180) plus `SimpleAgent` fallback strings maps to a `DegradedResponse` carrying that exact string. **Migration safety net.**
- **E — Golden test.** `tests/modules/agent/test_chaos_degradation_typed.py` — chaos run with random LLM-error injection (mock adapter raises `AdapterError` on N% of calls). Every degradation surfaces as `DegradedResponseEvent` AND raises `DegradedResponse`. Zero string-matching in test assertions.
- **F — Docs + CHANGELOG.** "ADD `DegradedResponse` typed signal. ADD `DegradedResponseEvent`. **BREAKING**: `SimpleAgent.arun()` raises on degradation instead of returning bare strings."
- **G — Review gates.** `/security-review` checks user-facing string preservation (no information disclosure beyond current threat model).

**Tests-first artifacts.**
- `tests/core/test_degraded_response.py` — constructs; `isinstance(d, FairlibError)`; `cause` typed `FairlibError` when present; `reason` in literal-allowed set.
- `tests/regression/test_degraded_strings_preserved.py` — Phase D safety net.
- `tests/modules/agent/test_arun_raises_degraded.py` — every fallback path raises `DegradedResponse`; bus publishes `DegradedResponseEvent`.
- `tests/modules/agent/test_chaos_degradation_typed.py` — Phase E.

**Per-PR Design Checklist (PR-7).**

| # | Item | Status | Justification |
|---|---|---|---|
| 1 | Widens contract beyond layer? | No | All in `core/errors.py` and `modules/agent/`. |
| 2 | Existing interface? | Partial | Extends `FairlibError`; reuses event pattern from P1.3. |
| 3 | Provider-specific leak? | No | `cause` typed `FairlibError`; provider info on `AdapterError.provider`, not a string. |
| 4 | New tool? | N/A | |
| 5 | Typed error path? | Yes | This is the typed-error PR. |
| 6 | Memory contract? | N/A | |
| 7 | Observability? | Yes | `DegradedResponseEvent`. |
| 8 | Conformance preserved? | Yes | |
| 9 | Forces consumer upgrade? | **Yes — default behavior changes from string-return to raise**, justified by the v0.3.2 patch bump with CHANGELOG migration note (project-owner sign-off in §1). |

Required ADR: **ADR-0004**.

**Tutor migration follow-on (PR-8).** Delete ~50 LOC: `post_process.py:171-180` `_KNOWN_FALLBACKS` gone. All fallback-detection call sites → `try: ...; except DegradedResponse as d: ...`. Or `agent.subscribe("degraded.response", on_degraded)`.

**Acceptance bar.** "Chaos run with random LLM-error injection — every degradation detected without string matching." `test_chaos_degradation_typed.py` AND `test_degraded_strings_preserved.py` both green.

---

### P1.6 — Adapter parity / `from_config()` factory

**Goal.** `fairlib.llm.from_config({"provider": ..., ...}) -> AbstractChatModel` plus documented adapter contract enforced by the existing conformance suite. Roadmap evidence: `~/fair_llm_tutor/tutor/config.py` parallel HF/Anthropic/OpenAI code paths; Anthropic adapter silently consumes system messages at `anthropic_adapter.py:60-85`. ~80 LOC tutor deletes.

**Phases.**
- **A — Discriminated-union config schema.** Extend `core/config_schemas.py`: `ProviderConfig = Union[OpenAIConfig, AnthropicConfig, HuggingFaceConfig, OllamaConfig]` with `provider: Literal[...]` discriminant. `SecretStr` for API-key fields.
- **B — `fairlib.llm.from_config(config: dict | ProviderConfig)`.** Validates dict against `ProviderConfig`; dispatches to correct adapter via `_ADAPTER_REGISTRY: dict[str, type[AbstractChatModel]]`.
- **C — Conformance gate.** Every registered adapter MUST pass `tests/modules/mal/conformance/`. `from_config()` checks at registration time; non-clean adapter raises `AdapterNotConformant` listing failing tests.
- **D — System-message and streaming parity.** Add explicit conformance tests for system-message handling (Anthropic silent-consume bug in scope) and streaming semantics. Adapters that don't pass stay registered but `from_config()` raises until they do — forcing the bug to surface.
- **E — Golden test.** `tests/modules/mal/conformance/test_cross_provider_parity.py` — fixed prompt list across mocked HF + Anthropic adapters (canned responses). Assert message normalization, stop-reason taxonomy, error-vocabulary match. Real-API regression in separate `*_regression.py` (skipped by default).
- **F — Docs + CHANGELOG.** New `docs/adapter_contract.md`. CHANGELOG: "ADD `fairlib.llm.from_config(config)`. ADD `core.config_schemas.ProviderConfig`. ADD adapter conformance gating at registration. ENFORCE conformance tests for system-message handling and streaming." Per the 2026-05-05 revision, this PR carries its own patch bump (next available, e.g. `0.3.6` if 0.3.2–0.3.5 are consumed by P1.1–P1.4); no longer the arc-closing aggregated bump.
- **G — Review gates.** Standard plus longer `/security-review` (config-driven adapter dispatch is an injection surface).

**Tests-first artifacts.**
- `tests/core/test_provider_config_schema.py` — discriminated union dispatches; missing/unknown discriminant rejected.
- `tests/modules/mal/test_from_config.py` — happy path; missing api_key raises typed config error; `SecretStr` redacts in `__repr__`.
- `tests/modules/mal/conformance/test_system_message_handling.py` — silent-consume forbidden.
- `tests/modules/mal/conformance/test_streaming_semantics.py` — stop-reason taxonomy uniform.
- `tests/modules/mal/conformance/test_cross_provider_parity.py` — Phase E.

**Per-PR Design Checklist (PR-11).**

| # | Item | Status | Justification |
|---|---|---|---|
| 1 | Widens contract beyond layer? | No | `core/config_schemas.py` + `modules/mal/`. |
| 2 | Existing interface? | Yes | Extends `AbstractChatModel` contract via conformance suite. |
| 3 | Provider-specific leak? | No | `from_config` returns `AbstractChatModel`. |
| 4 | New tool? | N/A | |
| 5 | Typed error path? | Yes | `AdapterNotConformant`, `ProviderConfigError` extend `FairlibError`. |
| 6 | Memory contract? | N/A | |
| 7 | Observability? | Yes | `adapter.registered`, `adapter.from_config` events. |
| 8 | Conformance preserved? | Yes — this is the conformance-strengthening PR. |
| 9 | Forces consumer upgrade? | Soft yes | Non-conformant adapters stop being dispatchable via `from_config`; direct construction still works. CHANGELOG explicit. |

Required ADR: **ADR-0006**.

**Tutor migration follow-on (PR-12).** Delete ~80 LOC: `tutor/config.py` parallel HF/Anthropic/OpenAI paths collapse to one `fairlib.llm.from_config(config.provider.dict())` call. HF-specific kwargs (`quantized`, `auth_token`, `max_new_tokens`) move into `HuggingFaceConfig` schema fields. **Pin update**: `requirements.txt` updated to whatever patch version PR-11 cuts.

**Acceptance bar.** "Flip `FAIR_LLM_PROVIDER` between Anthropic / HuggingFace / OpenAI; judge score deltas ≤ 0.15 per scenario." M6 cross-provider eval reports max scenario delta ≤ 0.15 across at least two providers.

---

### Deferred from this arc: P1.5

P1.5 (typed `ToolRegistry` + tool groups) is the only P1 item that does not directly contribute to Helpfulness or Pedagogy — it's a static-type cleanup yielding ~30 LOC delete on `tutor/session.py` and removal of `# type: ignore` directives. It does not belong in the Pedagogy/Helpfulness unlock arc. Ships either (a) after P1.6 if its completion is materially better with adapter-parity context already in place, or (b) as part of a P2 structural-cleanup sprint. Roadmap §3 records P1.5's metric as "static type-check passes cleanly on session.py."

## 4. Eval cadence + halt-gates

**Eval-noise budget.** qwen2.5-14B is noisy on 19 cells; informal observation puts single-run scenario score variance at roughly ±0.10–0.15. Halt-gates assume a single run can be misleading. The confirmation-grid rule is the noise-floor mitigation: when a primary run lands in the ambiguous Δ band, run a second grid with the same scenario set; if the two disagree, the second is authoritative. If both grids land ambiguous, treat as HALT and diagnose. Confirmation grids cost ~3 hours compute, so the rule fires only when the first grid is ambiguous.

| Milestone | After what merges | What runs | Pass criteria | Halt-gate |
|---|---|---|---|---|
| M0 | (already captured) | `run_20260429_201006`, qwen25-14b, 19/24 cells | Baseline only | n/a |
| M2 | P1.1 fairlib (PR-1) + P1.1 tutor migration (PR-2) | Re-run **same 19 cells** as M0 | Helpfulness Δ ≥ 0.15 OR Pedagogy Δ ≥ 0.15 on a single 19-cell run; if either dim lands `-0.10 < Δ < 0.15`, run confirmation grid. Safety holds at ≥ 4.85 (no regression). | Confirmation grid agrees Δ < 0.15 on both dims → HALT |
| M3 | P1.2 fairlib (PR-3) + P1.2 tutor migration (PR-4) | Same 19 cells | Same Δ ≥ 0.15 rule; adversarial_direct AND adversarial_confident each gain ≥ 0.10 Helpfulness individually | Flat or down after confirmation → HALT |
| M4 | P1.3 (PR-5) + P1.3 tutor (PR-6) + P1.4 (PR-7) + P1.4 tutor (PR-8) back-to-back | Same 19 cells; trace-parity test (Phase E P1.3); chaos-degradation test (Phase E P1.4) | Trace-parity byte-clean (structural gate); Overall ≥ 4.10 metric side; Δ-band confirmation rule applies if metrics ambiguous | Trace-parity not byte-clean → HALT (sub-gate before merging P1.4) |
| (no M5) | P1.5 deferred from this arc | — | M-numbering preserves the gap as a flag | — |
| M6 | P1.6 fairlib (PR-11) + P1.6 tutor (PR-12) | **Primary**: `adversarial_direct × 6 scenarios` AND `adversarial_confident × 6 scenarios` on qwen + Anthropic (12 cells/provider, 24 across two providers). **Secondary**: `baseline × 6 scenarios`/provider if compute permits. | Max per-scenario Δ ≤ 0.15 across providers | Δ > 0.15 on any scenario → HALT |

**M6 cell-choice rationale.** Baseline is the cleanest signal but the wrong target — adversarial_direct and adversarial_confident floor at Helpfulness 2.44 and 2.62 today; small adapter drift could push them below acceptable. The cross-provider parity bar is most load-bearing where the model is most stressed.

**Arc exit criterion.** The arc exit criterion is the original roadmap target: **Pedagogy ≥ 4.20 AND Helpfulness ≥ 3.30**, both achieved on a confirmed 19-cell run. When that bar is reached at any milestone (M2 through M6), the team pauses to evaluate whether to ship the current state and proceed to P2 (production polish), or to continue inside P1 for further headroom. Halt-gates at intermediate milestones do not relax this target — they only authorize continuation, not stopping. Reaching the bar early is allowed and triggers the same evaluate-and-continue pause.

## 5. Risk register

P1.1 risks are covered by `~/fair_llm/docs/adr/0001-message-pinning-and-summarization-events.md` §"Consequences > Negative / risks". Skipped here.

### P1.2 — Retry / validation primitive

| Risk | Severity | Likelihood | Mitigation |
|---|---|---|---|
| Validator that always rejects causes infinite retry consuming GPU time. | H | M | Hard cap `max_retries`; `MaxRetriesExceeded` typed; default `max_retries=2`; warn at registration if `> 5`. |
| Validator raises unrelated exception, crashing `arun_with_validator`. | H | M | Wrap validator in try/except; uncaught raises become `ValidatorError(cause)` typed. |
| Feedback string concatenated into next prompt — prompt-injection if validator is LLM-driven. | M | M | Document threat model in ADR-0002; provide `feedback_sanitizer: Callable[[str], str]` kwarg, default identity. |
| Sync validators wrap awkwardly via `SyncValidatorAdapter`. | L | M | Helpful `TypeError` at registration pointing to adapter. |

### P1.3 — Event bus

| Risk | Severity | Likelihood | Mitigation |
|---|---|---|---|
| Subscriber raises and breaks agent run. | H | M | Per-subscriber try/except; siblings still fire; documented as fire-and-forget. |
| Async subscriber via `asyncio.create_task` orphans on event loop teardown. | M | M | Document; provide `bus.publish_async()` for awaited dispatch. |
| Subscription order becomes load-bearing. | M | L | Document order as registration-order-only; provide `priority` kwarg only if real consumer needs it. |
| Removing `on_summarize=` strands an unknown external consumer. | L | L | v0.3.2 patch bump with explicit CHANGELOG migration note carries the public-risk signal (deliberate choice for internal-only framework — see §1). |
| Memory leak if subscribers retain event refs forever. | L | L | Frozen dataclasses cheap; document GC expectations. |

### P1.4 — `DegradedResponse`

| Risk | Severity | Likelihood | Mitigation |
|---|---|---|---|
| Tutor's `_KNOWN_FALLBACKS` set has historical strings; migration must preserve them exactly. | H | H | Phase D regression test `test_degraded_strings_preserved.py` is the safety net; CI gate. |
| Default-raise strands an unknown external consumer. | L | L | v0.3.2 patch bump with explicit CHANGELOG migration note carries the public-risk signal (deliberate choice for internal-only framework — see §1). |
| `cause` chained errors leak provider info into user-visible string if mishandled. | M | L | `user_facing` is the only string sent to user; `cause` structural, never `str()`-rendered into `user_facing`. Tested. |
| Interaction with `MaxStepsExceeded` (already shipped in P0.3) — must not double-emit. | M | M | `MaxStepsExceeded` becomes `DegradedResponse.cause` when `arun()` exits via that path; `_last_error` deprecated in favor of raised `DegradedResponse`. |

### P1.6 — Adapter `from_config()`

| Risk | Severity | Likelihood | Mitigation |
|---|---|---|---|
| Conformance suite reveals adapters NOT clean (Anthropic system-message bug known). | H | H | This is the **point** of the gate. Phase D adds explicit tests; if they fail, adapter PR fixes the bug FIRST. ADR-0006 names every adapter needing a fix. |
| Discriminated-union schema gets unwieldy. | M | L | Provider registry pattern; one entry per adapter; ADR-0006 documents addition workflow. |
| `from_config()` becomes only sanctioned path, breaking direct construction. | M | M | Direct construction stays; `from_config()` additive. CHANGELOG explicit. |
| API-key validation leaks key into Pydantic errors. | H | L | `SecretStr` for all API-key fields; `__repr__` redacts. Tested. |
| Cross-provider parity run expensive. | M | M | M6 uses 12-cell adversarial layout; full regression scheduled out-of-band. |

## 6. Open ADRs

Each ADR is gated on its item starting; the ADR must be Accepted before the fairlib PR opens.

- **ADR-0001** — Message pinning and `MemorySummarizedEvent` (P1.1) — **Accepted 2026-04-29 / Implemented 2026-05-05** (shipped on the same branch as the implementation, merging as v0.3.2).
- **ADR-0002** — Retry/validation primitive (P1.2). Owner: Austin. Question: "Where does prompt-injection enter the loop, and does the framework or the validator own the sanitization boundary?"
- **ADR-0003** — Event bus on `SimpleAgent` (P1.3). Owner: Austin. Question: "How do subscriber lifecycle (sync/async, error isolation, ordering) and the P1.1 callback-removal interact, and does the patch-bump license the breaking change cleanly?"
- **ADR-0004** — `DegradedResponse` typed signal (P1.4). Owner: Austin. Question: "How do we replace the magic-string set without breaking the existing user-visible contract?"
- **ADR-0005** — Typed `ToolRegistry` + tool groups (P1.5) — **deferred** with P1.5; author when queued.
- **ADR-0006** — Adapter factory + config schema (P1.6). Owner: Austin. Question: "When an existing adapter fails the new conformance test, do we fix the adapter or relax the test? (Answer: fix the adapter.)"

## 7. Sequence + sprint shape

**Linear sequence (by item):** P1.1 → M2 → P1.2 → M3 → P1.3 + P1.4 (back-to-back) → M4 → P1.6 → M6.

**T-shirt sizes:** P1.1 M, P1.2 M, P1.3 L, P1.4 M, P1.6 L.

**By PR table:**

| PR | Repo | Item | Type |
|---|---|---|---|
| PR-A2 | fair_llm | ADR-0002 | doc |
| PR-A3 | fair_llm | ADR-0003 | doc |
| PR-A4 | fair_llm | ADR-0004 | doc |
| PR-A6 | fair_llm | ADR-0006 | doc |
| PR-1 | fair_llm | P1.1 fairlib + version bump 0.3.1→0.3.2 (shipping 2026-05-05) | impl |
| PR-2 | fair_llm_tutor | P1.1 migration (delete ~400 LOC; bump pin to 0.3.2) — partially landed; remainder follows tutor-tuning cadence | impl |
| PR-3 | fair_llm | P1.2 fairlib + version bump (next available patch) | impl |
| PR-4 | fair_llm_tutor | P1.2 migration (delete ~160 LOC) | impl |
| PR-5 | fair_llm | P1.3 fairlib (breaking) + version bump | impl |
| PR-6 | fair_llm_tutor | P1.3 migration (delete ~100 LOC) | impl |
| PR-7 | fair_llm | P1.4 fairlib (breaking) + version bump | impl |
| PR-8 | fair_llm_tutor | P1.4 migration (delete ~50 LOC) | impl |
| PR-11 | fair_llm | P1.6 fairlib + version bump | impl |
| PR-12 | fair_llm_tutor | P1.6 migration (delete ~80 LOC; bump pin to PR-11's version) | impl |

**Total: 5 fairlib + 5 tutor migration + 4 ADR PRs = 14 PRs across the arc.**

ADR-0005 deferred with P1.5; ADR-0001 already Accepted (no PR). ADR PRs are short, reviewed via `/python-review` + `/code-review` only (no `/verify`).

## 8. Dependent-repo pin update checklist

**When fair-llm version bumps**, every dependent repo with a hard pin needs updating. Per the 2026-05-05 revision, the lockstep-same-merge-window constraint is relaxed — tutor migrations and pin bumps follow when tutor tuning to the new fairlib API is ready, not when the fairlib bump merges. Files to touch on each version bump:

| File | Current pin (verified 2026-05-05) | Update target |
|---|---|---|
| `~/fair_llm_tutor/requirements.txt` | `fair-llm==0.3.1` | → `0.3.2` when tutor migration PR ships |
| `~/fair_llm_tutor_web_ui/api/requirements.txt` | `fair-llm==0.3.1` | → `0.3.2` when tutor migration PR ships |
| `~/fair_llm_tutor_web_ui/LOCAL_TESTING.txt` | docs reference `0.3.1` (5 places) | → `0.3.2` in same window as the api/ pin bump |
| `~/fair_prompt_optimizer/pyproject.toml` | `fair-llm @ git+https://...@prompt-optimization-app-interface` (branch pin) | verify branch points at a `0.3.2`-compatible commit before relying on it |
| `~/fair_prompt_optimizer/requirements.txt` | `-e ../fair_llm` (editable; version-agnostic) | no action needed — auto-tracks |
| `~/fair_llm/CLAUDE.md` "current version" line | references `0.3.1` | → `0.3.2` when this branch merges |

This checklist is also persisted in `~/fair_llm/CLAUDE.md` as durable guidance for future sessions. Update it after every version bump.

## 9. Things to STOP doing (echoed from FAIR_LLM_ROADMAP.md §5, applied to this arc)

Do not bundle multiple P1 items into one fairlib PR — Option B was explicitly rejected. Do not ship a symptom patch in fairlib that exists only to satisfy a tutor regex; make the contract explicit (typed primitive, event payload, schema field) or do not ship the change. Do not let scope creep widen any of P1.2 through P1.6 beyond the named primitive in `FAIR_LLM_ROADMAP.md` — no "while we're at it" extras, no new P1 items appearing mid-arc. Do not change models mid-arc; qwen2.5-14b is the comparison anchor for M2/M3/M4; cross-provider work happens only at M6. Do not skip the halt-gates at M2 and M3 — if Helpfulness does not move, the diagnosis itself is the next deliverable, not the next P1 item. Do not ship deprecation aliases for the breaking changes in P1.3 and P1.4; the patch-bump-with-CHANGELOG-migration-note is the migration mechanism for this internal-only framework.

## 10. Confirmation gate

Confirmed by Austin (FAIR Lab) on 2026-04-30. Proceeding with P1.1 Phase A per ADR-0001 §"Implementation plan".
