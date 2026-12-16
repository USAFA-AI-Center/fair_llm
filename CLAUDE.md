# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status: legacy record

This repo is a legacy record. fairlib was retired as the lab's agent framework on 2026-12-16 (the user: "we are no longer using fairlib"). It is not the backbone of agent inference; that runs on the usafa.ai Reasoning Hub (`~/CLAUDE.md`). The lab's future is the three usafa.ai products (Reasoning Hub, Knowledge Base, Forge), and the Reasoning Hub is the most important product. Do no new work here unless the user names this repo for it. The rules below govern only changes made inside this repo. They bind no other repo, and a rule that reaches outside it (the pin checklist under Backwards compatibility) applies only when the user names the other repo.

## Project Overview

fair_llm is fairlib, the agent framework the USAFA Falcon AI Research (FAIR) Lab built. It provides a modular, multi-agent AI framework with provider-agnostic LLM adapters, ReAct planning, RAG-backed memory, tool execution, and MCP support.

Its consumers (`fair_llm_tutor`, `fair_prompt_optimizer`, `fair_llm_tutor_web_ui`) are legacy records too. A change inside this repo is still held to the bar "perfect."

## Design Principles (binding)

These rules come from `docs/Agentic System Design Blueprint.pdf` and are non-negotiable. Every PR is held to them. They override convenience, they override "small consistent" patches, and they take priority over the Python-style rules below.

### 0. Interface first - the interfaces are the product

`core/interfaces/` is what fairlib is: the starting point an adopter extends. Downstream repos, the open-source reader, and every future backend see fairlib through those contracts, and they must be bullet-proof.

**The main question: would an adopter ever need to make a custom version of this?** If yes, it is an interface. If no, it is a concrete class fairlib owns, which adopters use or subscribe to (`ToolExecutor`, `ToolRegistry`, `AgentEventBus`).

- **An interface is a starting point.** The question is about the concept and it looks forward, so nothing is removed from an interface, or kept from becoming one, because fairlib does not use it yet. `AbstractCommunicator` declares a shared message channel that fairlib has no backend for today; it stays, because that backend is coming. Today's callers and implementation counts are evidence about a contract's shape, never a verdict on whether it should exist.
- **An interface holds only the contract:** abstract members and declared attributes. A default body may only refuse with a typed error or return a constant. No dataclass, enum, Pydantic model, concrete class, constant, helper or private name lives in `core/interfaces/`; value types live in `core/` and the interface imports them.
- **The framework does the repeated work.** Work every implementation would repeat belongs to the concrete component that drives the interface, as `ToolExecutor` drives `AbstractTool`. Implementing only the abstract members gives a safe, observable component.
- **Contracts are async.** Everything that can be async is async, and a sync caller calls the async method. There are no sync twins.
- **One operation with no state is a callable** the seam takes (`ActionVerifier`), not a class.
- **A docstring states what an implementer must do,** not how a shipped class behaves.
- **Conformance is the promise.** Every interface ships a suite that tests only the contract, against minimal partners. A concrete owner is the harness, and a suite may use it. A shipped implementation of an interface is not a partner, except that each suite's last row runs through the real `SimpleAgent`. A matrix test runs shipped and minimal components together.
- **No hidden narrowing.** A member is required, or declared the way `ModelCapabilities` declares support, so fairlib refuses a bad pairing at wiring time.
- **No privileged access.** fairlib's concrete classes reach a component only through its contract: no `getattr` of a member, private names, or checks for shipped types.

These rules bind every change.

The first act of any change, before a plan and before a line of code, is to open the interfaces the change touches and answer three questions in writing (in the plan, then again in the review):

1. **Is this already handled?** An existing interface member, a declaration attribute on the contract (`side_effect`, `required_capability`, `network_egress`, `isolation`), a settings-driven policy, or a hook the executor or the manager already calls. If yes: implement, declare, or configure. Do not add.
2. **Does an interface need to extend?** A capability every implementation must be able to answer. If yes: it goes on the interface in `core/interfaces/` FIRST, with a docstring that states the contract, a conformance check, and either no body (abstract, where each implementation must decide) or a default that refuses or returns a constant (where the member is optional), never one that degrades. The concrete class comes after, never before.
3. **Is this so specific it belongs to one concrete implementation only?** Then it stays private to that module, behind the interface, and nothing about it reaches the public surface. The test: if a second adopter writing their own implementation would have to write the same thing, it is not implementation detail - it belongs to the concrete component that drives the interface.

Then write **the adopter's path**: the code an adopter writes to use the feature, in the plan, before the design is accepted. It may consist only of implementing an interface, declaring on a contract, configuring settings, or passing a component to a seam that already exists. If it makes the adopter name framework plumbing (an entry point, a runner, a wire protocol, a manager method), the design is wrong: policy belongs to the component that owns it (the manager decides, the executor dispatches, the tool declares) and plumbing belongs to fairlib. A change whose adopter's path fails this test is "fits with restructuring" before any line-level review.

The lesson this rule records: the first cut of the bounded-run seam (task 14 S1, PR #234, 2026-09-22) put the policy and the mechanism inside one tool, so every adopter would have had to write a child entry point and call the runner themselves. Reading the executor's and the tool's interfaces first, and writing the adopter's path, would have caught it in the plan.

### 1. Agnosticism - the MAL is the only place a provider exists

- **No module outside `modules/mal/` may know which provider is in use.** All LLM and multimodal access flows through `core/chat_model.py:ChatModel`, which drives a `core/interfaces/model_adapter.py:AbstractModelAdapter`. Provider-specific types (Anthropic content blocks, OpenAI `tool_calls`, HuggingFace tensors) never cross the MAL boundary.
- New capabilities require a **field of the `ModelCapabilities` record the adapter declares**, never an `isinstance(adapter, OpenAIAdapter)` branch in a higher layer.
- The same agent must run across providers with judge-score deltas <= 0.15 per scenario (the cross-provider parity bar).

### 2. Interface-driven, layered design

Layers run bottom-up; lower layers MUST NOT import from higher ones:

| Layer | Code |
|---|---|
| 1. Model Interface | `modules/mal/` |
| 2. Core Agent Capabilities | `modules/memory/`, `modules/action/`, `modules/mcp/`, `modules/security/` |
| 3. Cognitive & Orchestration | `modules/planning/`, `modules/agent/`, `modules/communication/`, `modules/orchestration/` |
| 4. Application/Tooling | downstream consumers (not in this repo) |

- **Interfaces exist for what adopters replace; everything else is a concrete class fairlib owns.** A signature names the interface where one exists and the concrete class where none does (`ToolExecutor`, `AgentEventBus`). Value types are named directly.
- Adding a backend (vector store, embedder, planner strategy) means implementing the interface, not modifying any caller.
- Cross-cutting concerns (security, observability) wire through events, not direct calls into other layers.

### 3. Security-first, not security-bolted-on

- Every `AbstractTool` registered with `ToolRegistry` is a potential attack surface. Tools that exec code, touch the filesystem, or make network calls MUST declare it on the contract (`side_effect`, `network_egress`, `isolation`, `exec_isolation`, `path_grants`), and `ToolExecutor` routes them through `SecurityManager` and its workspace (`LocalWorkspace` in `modules/security/`: sandboxing, allowlist, resource limits).
- Prompt-injection is an architectural defect, not a content issue - tool input always passes through input validation (the `SecurityManager`'s `InputScreen`), and user turns and tool results pass through it when the adopter configures `input_screen=` (hardening is opt-in, off by default). Indirect injection (via RAG documents, MCP responses, tool outputs) is in scope.
- Audit logging on every tool invocation and every degraded response. Principle of least privilege everywhere.

### 4. Observability by design

- Every `SimpleAgent` step emits typed events from `core/events.py` (`AgentStepEvent`, `ToolCallPreEvent` / `ToolCallPostEvent`, `ToolCallRetryEvent`, `PlannerParseErrorEvent`, `MemorySummarizedEvent`, `DegradedResponseEvent`, `LoopGuardTrippedEvent`, and the rest of the `FairlibEvent` family) through `core/event_bus.py:AgentEventBus.subscribe`. Consumers **subscribe**; they do not infer state by `len(memory)` deltas or string-matching fallback messages.
- Errors are typed (`core/errors.py` is the taxonomy; headline types are `FairlibError`, `PlannerParseError`, `AdapterError` and its `DegradedResponse`, `ToolInvocationError`, `ToolInputValidationError`, `ConfigurationError`, `InvalidAgentInputError`, `MaxStepsExceeded` - read the file for the full set). A failure crossing a fairlib boundary is a `FairlibError` subclass, never a broad built-in - see the typed-error policy under Coding Rules for the exact line.
- A failed run must be reproducible from its trace and the build that ran it, or from the trace alone when capture is on. Capture is off by default because it carries user data, and it works on every adapter. The request digest shows a mismatch.

### 5. Standardized tool contract

- Every `AbstractTool` declares `input_schema` and `output_schema` as Pydantic models. `ToolExecutor` validates `tool_input` against the schema before dispatch.
- Tool descriptions presented to the LLM are auto-generated from the schema (`PromptBuilder.render_tool_catalog()`). Hand-written tool prompts drift - they are forbidden in production paths.
- Tool failures raise `ToolInvocationError` carrying `tool_name`, never silent string returns. Returns are deterministic where possible.

### 6. Memory: pinning + events, not shadow stores

- Short-term memory is the session's `SessionLog` (in process, or over an `AbstractSessionStore`), compacted by a `Compactor`; long-term memory lives behind the separate `AbstractLongTermMemory`; retrieval lives behind `AbstractVectorStore` and `AbstractRetriever`.
- `Message.importance: Literal["pinned","normal"]` - a pinned message's group survives compaction verbatim. `MemorySummarizedEvent(compactor_id, cause, dropped, messages)` fires on every compaction `SessionLog.compact` records so consumers can recover signal from the event, not from re-inference.
- Vector backends are pluggable; nothing in `modules/memory/` may hardcode `chromadb.` or `faiss.` symbols outside the adapter file.

### 7. Reliability primitives belong in fairlib

- `SimpleAgent.arun(user_input, validator=..., max_retries=..., action_verifier=..., lifecycle_hooks=..., similarity_threshold=...)` is the supported retry and verification surface. Manual retry loops in consumers are a smell - they signal a missing fairlib primitive.
- Loop detection, response-similarity, and degraded-response signaling are first-class events, not consumer-side heuristics.

### 8. Centralized configuration

- One source of truth: `config/settings.yml` -> Pydantic `core/config_schemas.py` -> `AppSettings` singleton.
- Adapter kwargs MUST be expressible in config. No provider-specific positional argument bypasses the schema.

### 9. Simplicity for pedagogy

fairlib is taught: cadets read its source, and its demos are teaching code. Every member the framework keeps is one more thing a student must learn and the public contract must keep, so simplicity is a design requirement, not a style preference.

- A field, keyword, setting, export-record key or class switch that nothing reads is removed in the change that leaves it unread. It is not kept "documented as unread", and it is not given a new meaning to keep it alive.
- That rule stops at `core/interfaces/`. A member of an interface is judged by the main question (Design Principle 0), not by today's callers.
- A wire-document key is retired through the document's existing retired-key rule (dropped from the older versions, refused at the current one), never through a new compatibility shim.
- Of two designs that both fit, the one with fewer concepts on the adopter's path wins.
- Every implementation is written in as few lines as it can be. Code that serves the design (a contract, its conformance suite, a driver that does the repeated work) is welcome however much it adds; avoidable lines are not. Reuse an existing helper, bench, driver or guard before writing another, parametrize repeated test cases instead of copying them, and never duplicate refusal, guard or test-row plumbing. Fewer lines never buys a clever construct: in demos the plain-construct rule wins. A review flags avoidable lines as a finding.
- Planning and review sweep the records, captures, keywords and class attributes a change touches for members it leaves unread, and list each one.

### 10. Prompting is a symptom - examine fairlib's context before adding prompt text

fairlib builds most of what a model reads: the planner prompt, the tool catalog, the observations and the framing around them. When a demo or a consumer only works after its prompt grows, stop adding prompt text. Examine the context fairlib actually gives the model under the minimal user prompt, then decide which of two things is true:

1. The user's prompt is missing something only the application knows: its task, or a domain fact it chose to state. Improve the demo prompt and keep iterating.
2. fairlib's context is insufficient or malformed. It leaves out a fact about fairlib's own behavior, frames an observation ambiguously, or renders something wrong. Search fairlib for the cause and fix it there (a refactor or a bug fix), so every adopter gets the fix, and delete the prompt sentences that worked around it.

- Read the exact context, not a guess at it. A `ChatModel` built with `capture_rendered_prompt=True` publishes the rendered prompt on `ModelRequestEvent.rendered` (and in the trace), on every adapter; dump the requests of a failing run.
- The test for a prompt sentence: one that explains how to read fairlib (an observation, a verification, a hook, a tool result) points to case 2. One about the user's task is case 1.
- Planning and delegated work apply this rule. An agent allowed to tune a demo prompt stops after two rounds that add sentences, classifies the failure with the rendered context, and reports instead of tuning further.

The lesson this rule records: the action-verifier demo (2026-10-26) needed role sentences saying that a successful edit stands even when verification rejects it, and that a rejected result does not count. Both explained fairlib's rejection framing, which said neither.

### 11. Demos are written as an adopter - a demo that will not fit is a design question, never a patch

A demo is written the way an adopter writes against fairlib: it implements, declares, configures and passes components to the seams fairlib already has. fairlib core code is never patched to make a demo work: no special case, flag, branch, message string or tweak aimed at one demo, one model or one output.

- If a demo cannot be written cleanly because of the underlying code, that is the signal to stop and think about the design: open the interfaces it touches (Principle 0), write the adopter's path, classify the failure (Principle 10), and change the design so every adopter gets the fix.
- A fairlib change whose only justification is one demo is a review finding. A design question that cannot be settled is logged with its analysis, not patched around.

## Commands

**ALWAYS activate the venv first.** Every Python invocation in this repo (`python`, `pytest`, `pip`, `ruff`, `bandit`, `compileall`) MUST run inside the repo venv, `.venv/`. Running with system Python is the wrong environment - the attempt is wasted. Either activate (`source .venv/bin/activate`) or invoke the venv binary directly (e.g. `.venv/bin/pytest`).

Commits and pushes are the maintainer's. Two skills permit Claude to commit, and the commit message carries no Claude attribution either way: no `Co-Authored-By`, no `Claude-Session`, no trailer of any kind.
- review-loop, on the maintainer's own PR branch.
- workplan-task, on the task branch it creates, once the maintainer has approved the plan.

Both may push their own feature branch to origin. Claude never pushes `main` and never opens or merges a PR.

```bash
source .venv/bin/activate

# Install (editable with test extras)
pip install -e ".[test]"

# Run all unit tests (tests that need API keys or a GPU are skipif-gated inside
# the adapter test files and skip on their own; there is no ignore list)
pytest tests/ -v

# Run a specific module's tests
pytest tests/modules/memory/ -v
pytest tests/modules/mal/ -v
pytest tests/modules/agent/ -v

# Build check
python -m compileall -q fairlib/

# Architectural gate (chassis) - must report total 0; chassis is a sibling checkout at ../chassis
(cd ../chassis/engine && ../.venv/bin/python -m chassis_engine dump ../../fair_llm --profile fairlib --what violations)

# Style
ruff check fairlib tests demos && ruff format --check fairlib tests demos

# With coverage
pytest tests/ --cov=fairlib --cov-report=term-missing
```

## Architecture

### Package Structure - `fairlib/`

Generated from disk on 2026-11-08; `core/` lists its public modules, `modules/` lists its packages (sub-packages in parentheses).

```
fairlib/
|-- __init__.py          # Public API via PEP 562 lazy imports (the primary user-facing surface)
|-- config/          # settings.yml - runtime config (API keys, model aliases, RAG, security, limits)
|-- core/            # public types, interfaces, errors, events - everything modules/ implements
|   |-- interfaces/
|   |-- prompts/
|   |-- agent_config.py
|   |-- authorization.py
|   |-- bounded_dispatch.py
|   |-- bounded_io.py
|   |-- bounded_request.py
|   |-- budget.py
|   |-- capability_bag.py
|   |-- chat_model.py
|   |-- config.py
|   |-- config_schemas.py
|   |-- construction.py
|   |-- errors.py
|   |-- event_bus.py
|   |-- events.py
|   |-- file_cost_ledger.py
|   |-- file_session_store.py
|   |-- generation_options.py
|   |-- grounding.py
|   |-- json_utils.py
|   |-- lifecycle_hooks.py
|   |-- limits.py
|   |-- log.py
|   |-- loop_lock.py
|   |-- managed_workspace.py
|   |-- mcp_specs.py
|   |-- message.py
|   |-- metadata_filter.py
|   |-- model_events.py
|   |-- model_invocation.py
|   |-- model_options.py
|   |-- optional_deps.py
|   |-- persistence.py
|   |-- posix_file_lock.py
|   |-- safe_files.py
|   |-- sandbox.py
|   |-- sandbox_worker.py
|   |-- security_context.py
|   |-- security_manager.py
|   |-- session_log.py
|   |-- session_records.py
|   |-- session_registry.py
|   |-- session_store_checks.py
|   |-- sqlite_session_store.py
|   |-- streaming.py
|   |-- stream_run.py
|   |-- text_hygiene.py
|   |-- tool_declarations.py
|   |-- tool_executor.py
|   |-- tool_input_schema.py
|   |-- tool_observations.py
|   |-- tool_registry.py
|   |-- trace.py
|   |-- types.py
|   |-- vector_checks.py
|   |-- version.py
|   `-- work_queue.py
|-- modules/         # concrete implementations, one package per capability
|   |-- action/  (tools)
|   |-- agent/
|   |-- communication/
|   |-- mal/
|   |-- mcp/  (client, server)
|   |-- memory/
|   |-- orchestration/
|   |-- planning/
|   `-- security/  (selftest_probes)
|-- conformance/     # one conformance suite per interface, check_conformance (shipped proving instruments)
|-- evaluation/      # evaluate an agent on its tasks, and a chat model under load
`-- utils/           # chunkers, document processing, response pool
```

### Key Patterns

- **Provider-agnostic LLM access** via adapters in `modules/mal/` - all implement `AbstractModelAdapter` and run under `ChatModel`
- **Multi-agent orchestration** via workers-as-tools: `WorkerAgentTool` + `build_worker_manager` fan out delegations through the SimpleAgent batch loop
- **RAG pipeline**: embedder -> vector store (ChromaDB or FAISS) -> retriever (with optional reranking)
- **Tool system**: `AbstractTool` -> `ToolRegistry` -> `ToolExecutor`, with MCP support via a `ToolSource` (`MCPToolSource`) passed to `ToolRegistry.add_source`
- **Config**: single `settings.yml` loaded at import time into Pydantic `AppSettings` singleton

### Key Dependencies

- Python >=3.11 (CI uses 3.12)
- LLM providers: `openai`, `anthropic`, `google-genai`, `torch`+`transformers`+`huggingface-hub`
- Vector stores: `chromadb`, `faiss-cpu`
- Embeddings: `sentence-transformers`
- MCP: `mcp`

## Coding Rules

**Architectural (binding, derived from Design Principles above):**

- **No layer violations.** A grep of `from fairlib.modules.mal` in `modules/agent/` (or any layer-3 module) is a review block. Use `ChatModel` (`core/chat_model.py`) instead. Chassis (`profiles/fairlib.toml`) models core/modules/utils/config only, not the sub-layers, so that rule is enforced in review, not by the tool.
- **All public types live in `core/`.** Contracts live in `core/interfaces/` and value types in `core/*.py`. `modules/*` exports concrete implementations only.
- **Errors are typed.** A failure that crosses a fairlib boundary raises a `FairlibError` subclass, so callers can route recovery by type. The line is *specific vs vague*: a built-in is acceptable only when it names a concrete external condition a caller catches by type; a broad catch-all that hides what went wrong is not. The **only** built-ins permitted are:
  - `ImportError` - an optional-dependency guard (`X is not installed`).
  - filesystem `OSError`s - `FileNotFoundError`, `PermissionError`, `IsADirectoryError`, `NotADirectoryError`, `FileExistsError`.
  - `NotImplementedError` - an abstract-method stub.
  - `StopIteration` / `StopAsyncIteration` - the iterator protocol (and `KeyError` only inside a real `__getitem__`/`Mapping`).
  - `MemoryError` - re-raising a memory exhaustion the code under test hit (the pytest driver in `modules/security/code_drivers.py`), so the bounded worker reports its memory bound.

  A caught raw exception (one that is not a fairlib error type) from a plugin, a provider SDK, or a tool is not trusted to describe itself: classify it with `exact_isinstance` (`core/limits.py`), never the builtin `isinstance` (which consults the object's `__class__`), and render it with `exception_text` / `exception_type_name`, never a raw `str(exc)` or `f"{exc}"`. Text a cap measures goes through `exact_str` / `bounded` for the same reason. An object whose real type is a `FairlibError` subclass is trusted to carry fairlib's fields whoever constructed it; a plugin that subclasses a fairlib error type with a property that raises has a defect of its own (ADR-0013).

  Everything else is a typed error. In particular: **network failures** (`ConnectionError`, `TimeoutError`) are `AdapterError` (provider-tagged, the contract the load balancer fails over on), not raw - a raw network error in the MAL is a defect. `RuntimeError`/`ValueError`/`KeyError`/`AttributeError`/`TypeError` are never raised as signals; use `ConfigurationError`, `InvalidAgentInputError`, `PlannerParseError`, etc. An LLM-parse failure is a `PlannerParseError` (it carries `raw_output` and drives the retry loop), not a `KeyError`. Chassis enforces this via `error.untyped_raise` (`[quality] requireTypedErrors` + `allowedRaises` in `profiles/fairlib.toml`); a green run means every raise is either a project error or one of the permitted built-ins above.
- **No silent fallbacks.** A degraded response is a typed error (`DegradedResponse`, built with `DegradedResponse.classify(exc)` or `DegradedResponse.for_kind(kind, message)`), whose `kind` sets its recovery policy (`retryable`, `should_compress`) - catchable by `isinstance`, emitted as an event.
- **Tool I/O is Pydantic.** Raw dicts crossing the planner->tool boundary are forbidden.
- **Adapter tests are the contract.** The per-adapter suites under `tests/modules/mal/test_*_adapter.py` and the shared conformance runs under `tests/modules/mal/conformance/` (every shipped adapter through `fairlib.conformance.model_adapters` on a recording fake transport) define the behavior every adapter must show - when you add an adapter, you make them green; you do not rewrite them.
- **Backwards compatibility - full-control workspace.** All known consumers of fair-llm live in this workspace: `fair_llm_tutor`, `fair_prompt_optimizer`, `fair_llm_tutor_web_ui`. Breaking changes ship as **patch bumps with a `CHANGELOG.md` migration note** (no semver minor required for an internal-only framework with full-control consumer migration). **When the version bumps, every dependent repo's pin must update in the same merge window.** Canonical checklist of files to touch:

| File | Notes |
|---|---|
| `../fair_llm_tutor/requirements.txt` | hard pin `fair-llm==X.Y.Z` |
| `../fair_llm_tutor_web_ui/api/requirements.txt` | hard pin `fair-llm==X.Y.Z` |
| `../fair_llm_tutor_web_ui/LOCAL_TESTING.txt` | doc text mentions the pin version; update on every bump |
| `../fair_prompt_optimizer/pyproject.toml` | git+branch pin `@prompt-optimization-app-interface`; that branch no longer exists on origin - the pin is dead and is re-pinned at the post-1.0 migration |
| `../fair_prompt_optimizer/requirements.txt` | `-e ../fair_llm` editable; auto-tracks, no action needed |
| `CLAUDE.md` (this file, the table above) | self-reference; update after the version is cut |

  Stale pins are technical debt; do not introduce them - with one deliberate exception during v1.0.0 stabilization (below). The current version on disk is `1.2.0`, the stable public contract (see `pyproject.toml` and the `[1.2.0]` entry of `docs/CHANGELOG.md`). The "same merge window" pin rule above is SUSPENDED for the consumers until v1.0.0: dependent-repo pins are intentionally stale at `fair-llm==0.3.3` and are NOT flipped per intermediate bump (intermediate 0.6.x cuts do NOT change them). The tutor and web UI are frozen against fairlib and migrate ONCE against the stable v1.0.0 public contract; `fair_prompt_optimizer` likewise migrates post-1.0. Resume same-merge-window pin updates after v1.0.0 is cut.

**Style and tooling:**

- Follow PEP 8; use type annotations on all function signatures.
- **Demos never contain `assert`.** A demo under `demos/` is a teaching artifact: an end-to-end run against a real language model that exhibits one fairlib capability and lets the output speak for itself. An `assert` makes it read as a unit test. Print what happened instead; a claim that needs verifying belongs in `tests/`. Demos also never carry a model-free or scripted-only mode switch. The `py-guard` hook blocks `assert` in `demos/`.
- Format with `ruff format`; lint and sort imports with `ruff check`.
- `pytest` for tests; mark async tests with `@pytest.mark.asyncio`.
- Tests that need an API key or a GPU are gated with `pytest.mark.skipif` inside the adapter test files (`tests/modules/mal/test_*_adapter.py`) and skip on their own; never gate them behind an ignore list.
- New LLM adapters implement `AbstractModelAdapter` from `core/interfaces/model_adapter.py` and run under `ChatModel(adapter)`.
- New tools implement `AbstractTool` from `core/interfaces/tools.py` and register with `ToolRegistry`.
- Config changes use Pydantic schemas in `core/config_schemas.py`.
- Never hardcode API keys - use `settings.yml` or `.env` via `python-dotenv`.

## Per-PR Design Checklist

The first question is always the high-level one, before any item below and before any line of review: does this logically fit (name the existing abstraction and whether the change builds on it, beside it, or around it), is this a patch or a design (what real limitation does it answer), and is this actually the best way to implement it under the Design Principles (name the simplest implementation that still fits). A new class or serializer earns its place only with a second implementation or a consumer typed against it, and a new interface earns its place by the main question of Design Principle 0; a second implementation of a seam fairlib already has (PromptBuilder and the prompts store, the factory export, the MAL capability record (`ModelCapabilities`), the registries, the event and error taxonomies, AppSettings) is a review block, not a nit.

Then walk through every item:

- [ ] Interface first: would an adopter ever need a custom version (if not, a concrete class)? Which `core/interfaces/` contract was read before the design, and which of the three answers applies - already handled (implement / declare / configure), extend the interface (contract first, docstring, conformance check, abstract or refusing default), or private to one implementation (nothing at the public surface)? Does anything but contract land in `core/interfaces/`?
- [ ] Adopter's path: written in the plan, and made only of implement / declare / configure / pass a component to an existing seam? Does it name any framework plumbing?
- [ ] Fewest lines: is each new function, test and doc written in as few lines as it can be, reusing an existing helper, bench, driver or guard, and are repeated test cases parametrized rather than copied?
- [ ] Does this widen any module's contract beyond its layer's responsibility?
- [ ] Could this be done by implementing an existing interface instead of adding a new one?
- [ ] Does any provider-specific type leak past `modules/mal/`?
- [ ] If this is a new tool: does it have `input_schema`, `output_schema`, deterministic returns, and a sandboxed exec path if it touches the filesystem or network?
- [ ] If this is a new error path: is it typed, event-emitting, and catchable by `isinstance`?
- [ ] If this changes memory behavior: does the pinning + `MemorySummarizedEvent` contract still hold for a 60+ turn session?
- [ ] Does this add observability (typed events) for the new behavior, or does it leave consumers to infer state?
- [ ] Does this preserve the adapter test suites and the shipped conformance suites (one per interface)?
- [ ] If this breaks an existing surface: is the old surface replaced outright, with a CHANGELOG note? Through v1.0.0 nothing is kept for backwards compatibility: no shim, alias or deprecation window.

A "no" on any item without an explicit, captured-via-`architecture-decision-records` rationale is a review block.

## How Code Enters the Framework

No change reaches `main` without clearing four gates, in order, before the maintainer's own review and approval:

1. Interface first - open the `core/interfaces/` ABCs the change touches and answer the three questions of Design Principle 0 (already handled / extend / private), then write the adopter's path. This is the first act of planning and the first act of review, and it is re-asked of every class, helper, or attribute a later round adds.
2. Design fit - the high-level question first (does it logically fit, is it a patch or a design, is it the best implementation under the Design Principles), then the Per-PR Design Checklist above with merge-base evidence. A non-fit verdict is settled with the maintainer before any line-level work.
3. The four-stage review gate - a diff review, a branch-wide quality pass, a security pass on the attack surface, and a green verification run (compile, `ruff check` and `ruff format --check` clean on the whole tree, unit suite in the venv, every touched demo run for real against a live model, chassis `total 0`). Every stage's findings are fixed or ADR-waived before the next.
4. The shipped-source hygiene scrub - a mechanical, not by-eye, sweep of every Python file the diff touches across `fairlib/`, `tests/`, AND `demos/`, blocking on new debt: (a) no internal reference numbers in comments or docstrings (issue/PR numbers, ADR/CWE ids, workplan task numbers, review-round finding ids - see the Comment & Docstring Style rule below); (b) ASCII only (no em/en-dashes, emojis, smart quotes, arrows, box-drawing); (c) no RST/Markdown in docstrings. It is a hard gate row alongside lint, format, and chassis. Committed docs are the carve-out. New debt is never provenance-waived; a hit present unchanged at the merge base is pre-existing and out of scope for the PR.

Lint, format, chassis, and the hygiene scrub are hard rows: any new hit is new debt the change introduced, a should-fix at minimum, and blocks the round regardless of the rest.

## Comment & Docstring Style

Write docstrings and `#` comments as plain prose. Do not use RST or Markdown syntax inside source-code comments. It renders well in Sphinx but looks like noise in the raw file:

- No double-backtick RST code refs (write `PlannerParseError`, not the double-backtick RST form).
- No single-asterisk emphasis (`*empty*`) or double-asterisk bold (`**Note:**`).
- No `===` / `---` heading bars or decorative banners inside docstrings.
- Keep docstrings short and declarative. Reference class and function names in plain prose; the reader can Go-to-Definition.
- Write plain sentences that read fast: one fact per sentence, subject then verb then object, everyday words. Never wedge a clause between a verb and its object; split it into a second sentence. Bad: "It adds the project's instructions, which live in the application and on no disk, to every model request." Good: "It adds the project's instructions to every model request. The instructions live in the application, not on disk." Avoid stiff words ("afresh", "on no disk") and vague subjects ("a provider the demo writes"). Be concise: state the one point and stop; cut a trailing clause that adds a second or obvious idea. Bad: "Write your own session store by implementing AbstractSessionStore, then run agents on it." Good: "Write your own session store by implementing AbstractSessionStore." A review flags an interrupted, hard-to-parse or padded sentence as a finding.
- Markdown is fine in Markdown files (`README.md`, `CLAUDE.md`, `docs/**/*.md`). The rule applies only to Python source.

- ASCII only. Use only characters on a standard US keyboard in code comments, docstrings, and the prose of reference docs (this file, `docs/CHANGELOG.md`). No em/en-dashes (write ` - `), smart quotes (write `'` and `"`), arrows (write `->`), emojis, or decorative box-drawing bars. They are an AI-authorship tell and a reviewer cannot type them. Carve-out: a character that is the subject of the line, not decoration, stays - unicode test fixtures, the math parser's input symbols, sample data, and architecture-tree diagrams.
- No internal reference numbers in Python comments or docstrings. Issue and PR numbers (`#47`), ADR and CWE ids (`ADR-0013`, `CWE-22`), workplan task numbers (`task 31`), and review-round finding ids (`B-3`, `S-21`, `r5:`) are session-local or tracker-local: they mean nothing to a future reader of the committed tree and are an authorship tell. Keep the substance of the line and drop the reference - a test docstring reads `"""Bare AbstractAgent workers run under the child bag."""`, never `"""B-13: ..."""` or `"""... (#47)."""`. The place for an issue link is the commit message or the CHANGELOG. Carve-out: committed docs (`docs/`, `docs/CHANGELOG.md`, `README.md`, `CLAUDE.md`) MAY cite issue and PR numbers - that is where history lives; the rule is about Python source only. This rule applies to `fairlib/`, `tests/`, and `demos/` alike (PR #167 shipped `#47`/`#65` in a test and a demo docstring through nine review rounds because the old sweeps only looked at `fairlib/`).
- When a comment cites a design principle from this file, name the rule in a line or two (e.g. "cross-cutting concerns wire through events, not direct calls"). Do not restate the section or add a banner; the reader can open this file.

## Python Standards

This project follows the Python standards in the lab plugin's `fair:python-patterns` and `fair:python-testing` skills:

- **Coding style**: PEP 8, type annotations, immutable data structures (`@dataclass(frozen=True)`, `NamedTuple`), `ruff` formatting and import sorting. See `fair:python-patterns`.
- **Testing**: pytest with `pytest.mark` categorization, coverage via `pytest --cov`. See `fair:python-testing`.
- **Security**: secrets via environment variables / `python-dotenv`, static analysis with `bandit -r fairlib/`.
