# ADR-0001: Message pinning and `MemorySummarizedEvent`

| | |
|---|---|
| **Status** | Implemented (2026-05-05) |
| **Date** | 2026-04-29 (accepted) / 2026-05-05 (implemented, shipped in v0.3.2) |
| **Branch** | `memory-pins_summarization-events` (merging into `main` as v0.3.2) |
| **Roadmap item** | P1.1 (the "biggest single win") |
| **Author** | Austin (FAIR Lab) |

---

## Context

`SummarizingMemory` (`fairlib/modules/memory/summarization.py`) compresses conversation history into a single LLM-generated summary message when `len(history) > max_history_length`. Pedagogically critical messages — the student's answer-submission turn, the reasoning-given turn, the solve-state transitions — get dropped irrecoverably into the summary blob.

`fair_llm_tutor` reacts to this loss with ~350 LOC of shadow state:

| Tutor surface | LOC | Workaround for |
|---|---|---|
| `_answer_first_seen_turn`, `_reasoning_first_seen_turn`, `_post_solve_turn_count` (`session.py`) | ~80 | Re-deriving "did the student already submit an answer" after summarization drops the evidence |
| `ConversationStateTool` (`tools/conversation_state_tools.py`) | ~238 | Holding solve-state and problem text outside memory because memory will lose them |
| `ObjectiveTracker` (`tools/objective_tracker.py`) | ~147 | Tracking objective demonstration outside memory for the same reason |
| `len(memory.history) before/after` summarization sniffer (`session.py:833-845`) | ~12 | No event fires when summarization happens; consumer infers it from a length delta |

Total cost: roughly 400 LOC of consumer-side workaround for a missing framework primitive — and a maintenance burden every time fairlib's internal compression heuristic changes.

The framework's design principles (`fair_llm/CLAUDE.md` §6 "Memory: pinning + events, not shadow stores") name this exact pattern as the canonical fix.

---

## Decision

Add two coordinated primitives to fairlib core. They are minimal, additive, and backwards-compatible.

### 1. `Message.importance: Literal["pinned", "normal"]`

- New field on `fairlib.core.message.Message`.
- Default `"normal"` — every existing `Message` construction in fairlib and downstream consumers continues to work unchanged.
- Memory implementations are free to honor `"pinned"` semantics as appropriate to their compression strategy.

### 2. `MemorySummarizedEvent` + a callback hook on `SummarizingMemory`

- New dataclass in `fairlib.core.events`:
  ```python
  @dataclass(frozen=True)
  class MemorySummarizedEvent:
      dropped: tuple[Message, ...]   # the messages that were compressed away
      kept: tuple[Message, ...]      # the messages preserved verbatim (first + pinned + recent)
      summary: Message               # the LLM-generated summary message
      reason: str = "max_history_length_exceeded"
  ```
- `SummarizingMemory.__init__(..., on_summarize: Callable[[MemorySummarizedEvent], None] | None = None)` — optional callback, fired exactly once per summarization event, after `self.history` has been mutated to its new state.
- Synchronous callback is intentional — consumers that want async work do their own `asyncio.create_task(...)` from inside the callback. Keeps the framework contract simple.

### 3. `SummarizingMemory` honors pinning

- During `aget_history()`, when the trim is computed, **all messages with `importance="pinned"` in the to-be-summarized slice are excluded from the summary slice and re-inserted into the result in their original positions** between the kept-first and kept-last anchors.
- Pinning is an explicit "this matters" signal from the caller. Callers are responsible for not over-pinning to the point of context-window exhaustion. The framework does not police this.

### 4. Documentation contract

- `Message.importance` is documented as the framework's pinning surface; honored by `SummarizingMemory`, ignored by `WorkingMemory` (where simple FIFO trim is the design), reserved for future memory implementations.
- `MemorySummarizedEvent` is documented as the canonical summarization-event payload — the event-bus work in P1.3 will route this same dataclass through a generic subscription API. P1.1 ships only the direct callback hook.

---

## Consequences

### Positive

- **Tutor deletes ~400 LOC of shadow-state** (delivered in a separate PR; this ADR covers the framework side only).
- **Downstream consumers stop string-matching `"history_summarized"` log lines** — they subscribe to a typed event with structured fields.
- **The 60+ turn adversarial-session acceptance criterion is achievable** (roadmap P1.1): the reasoning latch is recoverable from `memory.get_history()` alone because the answer-submission and reasoning messages are pinned.
- **Cross-provider parity preserved** — pinning is a memory-side concept, agnostic of the LLM adapter.
- **Backwards-compatible** — default values keep existing constructions working; the conformance suite for adapters is untouched.

### Negative / risks

- **Pinning can blow context** — a pathological caller that pins 60 messages defeats summarization. **Mitigation:** documented as caller responsibility; covered by a unit test that asserts pinning is honored and a separate test that asserts the framework does not silently drop pinned messages even when context budget is exceeded (it's the caller's job to manage the budget).
- **The callback hook is single-subscriber** — only one `on_summarize` per `SummarizingMemory` instance. **Mitigation:** intentional minimum. P1.3 (event bus on `SimpleAgent`) generalizes to multi-subscriber. Building the bus inside P1.1 violates "iterative development" from the blueprint and the playbook's "ship one P1 item at a time" rigor.
- **Sync callback in an async method** — `aget_history()` is async; the callback is sync. **Mitigation:** documented and tested. Callbacks that need async work spawn their own task. The alternative (async callback) creates an `await` reorder hazard inside the summarization critical section.
- **A separate `Message.importance` field, not metadata** — could have piggy-backed on `Message.metadata: Dict[str, Any]`. **Rejected:** metadata is opaque; pinning is a load-bearing typed contract. Hiding it in a string-keyed dict is exactly the kind of implicit-contract drift the design principles forbid (`CLAUDE.md` §2 "All public types live in `core/`").

### Alternatives considered and rejected

1. **Build the full event bus in P1.1.** Roadmap P1.3 separates this for a reason — bus design is its own decision (subscriber lifecycle, ordering, error isolation, sync vs. async). Bundling them into P1.1 inflates scope and slows the eval cadence.
2. **Pinning as a method (`memory.pin(message_id)`) instead of a field.** Requires every `Message` to have a stable identity, which they currently do not. Field-on-`Message` is identity-free and trivially serializable.
3. **A new `PinnedMemory` subclass.** Forces the consumer to commit to a concrete class, fights agnosticism. Field-on-`Message` lets every `AbstractMemory` implementation choose its own pinning semantics (or none).
4. **Drop the event entirely; just rely on pinning.** Pinning recovers per-message signal but not the *fact-that-summarization-occurred* signal — the tutor today logs that explicitly because it indicates the model just lost cheap context. The event is cheap to add and removes inference.

---

## Acceptance criteria (the gate before this PR merges)

1. **Unit:** A `Message(content="X", importance="pinned")` survives `SummarizingMemory.aget_history()` verbatim across a forced summarization (history of 60 messages, `max_history_length=50`, `messages_to_keep_at_end=12`). It appears in the returned history at its original position; it does NOT appear in the summary content.
2. **Unit:** When summarization fires, the registered `on_summarize` callback receives a `MemorySummarizedEvent` whose `dropped` excludes pinned messages, whose `kept` includes them, and whose `summary` is the LLM-generated summary message.
3. **Unit:** A `Message` constructed without `importance` defaults to `"normal"`.
4. **Conformance:** All existing `tests/modules/memory/` tests pass without modification (proves backwards-compat).
5. **Golden (the roadmap-named bar):** A simulated 60+ turn adversarial-tutor session pins the student's answer-submission messages. After summarization, the answer-submission messages are reachable in `memory.get_history()` without any `evidence-detector`-style inference.
6. **Per-PR Design Checklist** (`fair_llm/CLAUDE.md`): all 9 items pass; this ADR is the artifact for items 1, 2, 8.

---

## Implementation plan

Each phase is test-first per `tdd-workflow`. No production code lands without a failing test that drives it.

### Phase A — `Message.importance` field (smallest unit)
- A1. Test: `Message(content="x")` → `importance == "normal"`.
- A2. Test: `Message(content="x", importance="pinned").importance == "pinned"`.
- A3. Test: `Message.to_dict()` round-trips `importance`.
- A4. Implement: add the field with default `"normal"`.
- A5. Run full `tests/modules/` suite — must remain green.

### Phase B — `MemorySummarizedEvent` dataclass
- B1. Create `fairlib/core/events.py`.
- B2. Test: `MemorySummarizedEvent(dropped=(...), kept=(...), summary=Message(...))` constructs; is frozen; round-trips via `dataclasses.asdict`.
- B3. Implement.

### Phase C — `SummarizingMemory` honors pinning + emits event
- C1. Test: pinned message in to-be-summarized slice is preserved at its original position in returned history.
- C2. Test: `on_summarize` callback fires once per summarization with correct payload.
- C3. Test: pinned messages are NOT in the LLM summarization input prompt (they don't contribute to the `summarization_content` joined text).
- C4. Test: when summarization does NOT trigger (history short), callback does NOT fire.
- C5. Test: summarization LLM failure does NOT prevent the event from firing (event includes a `summary` with `content="<summarization failed>"` or similar — covered in Phase D recovery).
- C6. Implement: rewrite `aget_history()` to (a) partition pinned vs. summarizable, (b) summarize the summarizable slice only, (c) reconstruct `[first] + pinned-in-position + [summary] + last-N`, (d) fire `on_summarize`.
- C7. Update the half-broken sync `get_history()` to either correctly delegate to the async path or raise a `NotImplementedError` with a clear message — leave that decision for the implementation phase based on what existing callers tolerate. Add a test either way.

### Phase D — Recovery
- D1. Test: if `self.llm.ainvoke(...)` raises `AdapterError`, `aget_history()` returns the verbatim history (no compression that round) and emits the event with a typed `summary` placeholder. The exception is logged via the typed-error taxonomy from P0.3.

### Phase E — The roadmap-named golden test
- E1. New test file `tests/modules/memory/test_pinning_long_session.py`. Constructs a 60-message simulated tutor history. Pins one message at index 8 (an "answer submission"). Runs `aget_history()`. Asserts the pinned message is in the returned history.
- E2. Adds a sibling assertion: the `on_summarize` callback received the event; `event.kept` contains the pinned message; `event.dropped` does not.

### Phase F — Documentation + CHANGELOG
- F1. Update `fairlib/core/message.py` docstring to document `importance`.
- F2. Update `fairlib/modules/memory/summarization.py` module docstring to describe pinning + the callback contract.
- F3. Add a CHANGELOG entry under `[Unreleased]` flagging the additive primitive (no behavior change for existing callers).

### Phase G — Pre-merge gate (review skills)
- G1. `/python-review` on the diff.
- G2. `/security-review` — pinning is consumer-controlled metadata that survives summarization. **Resolved (2026-04-29):** the framework logs a warning via `logger.warning(...)` when the count of pinned messages in `self.history` exceeds 80% of `max_history_length`. This makes over-pinning visible without changing behavior; the caller still owns context-budget responsibility. Covered by a unit test in Phase C.
- G3. `/code-review` on the branch.
- G4. `/verify` as the merge gate.

### Out of scope for P1.1 (deferred to later roadmap items)
- Full event bus on `SimpleAgent` (P1.3).
- Tutor-side migration off `ConversationStateTool` / `ObjectiveTracker` / evidence latches (separate PR after this lands).
- Memory-decay / forgetting policies (blueprint §3.2.5; future).
- Structured per-topic summary slots (roadmap P1.1 marks this as "optional"; defer).

---

## Per-PR Design Checklist preview (`fair_llm/CLAUDE.md`)

| # | Item | Status under this design |
|---|---|---|
| 1 | Widens any module's contract beyond its layer? | **No** — all changes confined to `core/` (Layer 1-adjacent) and `modules/memory/` (Layer 2). No imports added to higher layers. |
| 2 | Could be done by implementing an existing interface? | **No** — `AbstractMemory` already exists and is implemented; we're adding to a concrete class without changing the interface. The new `MemorySummarizedEvent` is a value type, not an interface. |
| 3 | Provider-specific type leaks past `modules/mal/`? | **No** — pinning and events are provider-agnostic. |
| 4 | New tool with `input_schema` / `output_schema` / sandboxed exec? | **N/A** — no new tool. |
| 5 | New error path: typed, event-emitting, isinstance-catchable? | **Yes** — Phase D's recovery uses `AdapterError` from `core/errors.py`. |
| 6 | Memory pinning + `MemorySummarizedEvent` contract holds for 60+ turn session? | **Yes** — Phase E is the named golden test. |
| 7 | Adds observability for the new behavior? | **Yes** — `on_summarize` callback IS the observability hook. |
| 8 | Preserves adapter conformance suite? | **Yes** — no MAL changes; suite untouched. |
| 9 | Forces consumers to upgrade? | **No** — additive, backwards-compatible. Default `importance="normal"` and optional `on_summarize` callback. |

---

## Skills applied during this design

| Skill | Applied to | Result captured in |
|---|---|---|
| `architecture-decision-records` | This entire document | `docs/adr/0001-*.md` |
| `agent-harness-construction` (action space, observation contract, recovery) | `SummarizingMemory`'s new surface | "Decision" §3 + Phase D |
| `iterative-retrieval` (progressive context refinement) | `MemorySummarizedEvent.dropped` is the refinement handle for consumers that want fine-grained recovery | "Decision" §2 |
| `tdd-workflow` | Implementation plan A1–E2 are tests-first | "Implementation plan" |
| `documentation-lookup` | Not yet — will invoke if any external API surface is touched (none expected for P1.1) | n/a |

---

## Sign-off

- [x] User approves this ADR (Status → Accepted) — 2026-04-29
- [x] Implementation complete (Phases A–G) — 2026-05-04. Branch `memory-pins_summarization-events` carries 3 commits (`d5e44b7` P1.1 core, `3fa2967` P1.1.1 `Message`-as-input, `ee5dc8c` design doc), 16 files changed, +1967/-58 LOC. All acceptance criteria met (see `tests/modules/memory/test_pinning_long_session.py` golden test).
- [x] On merge: Status → Implemented (v0.3.2, 2026-05-05). Apples-to-apples eval (P1.1 vs aligned baseline, baseline-persona, 15-turn) reported in session notes; ship-with-tutor-tuning-deferred is a deliberate decoupling choice — see `~/fair_llm/docs/plans/p1-implementation-arc.md` §1 revision note.
