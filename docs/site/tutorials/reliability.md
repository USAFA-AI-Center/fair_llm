<!-- guide: ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", sections "Enforcing Structure: Reliable JSON Output and Pydantic Validation", "Technical Implementation: The Validator Demo"; ch08 "The Crucible - Pre-Execution Plan Validation", section "The Validator Seam"; ch02 "Under the Hood - How a fairlib Agent Thinks and Acts", section "The ``Magic'' Revealed: Deconstructing the Key-Value Format Rules"; addendum "Addendum: The Agent's Cognitive Data Pipeline", section "A Final Debugging Perspective"; ch13 "Installing fairlib and Running the Demos", sections "What Each Demo Family Needs", "Structured Output and Evaluation Demos", "demo_arun_validator.py"; code from demos/reliability/demo_arun_validator.py, demos/reliability/demo_parse_error_recovery.py, demos/reliability/demo_tool_retry.py -->

# Reliability

A model's reply is not always right, and a tool does not always answer.
fairlib holds a run to a rule with primitives the agent owns, so your code writes no retry loop.
This tutorial reads three demos from `demos/reliability/`.
The first holds every final answer to a JSON schema with a validator on `arun`.
The second shows a reply that breaks the planner's format, corrected and retried.
The third shows a flaky tool that the agent retries by itself.
The table after them lists the folder's five other demos.
In the [learning path](index.md) reliability comes after retrieval, before evaluation.
The [Events and errors](../concepts/events.md#the-errors-a-run-raises) page lists what a run raises, and [Validate and retry](../how-to/validate-and-retry.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_arun_validator.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_parse_error_recovery.py` | `local` | a GPU with about 4 GB | `Qwen/Qwen2.5-1.5B-Instruct` |
| `demo_tool_retry.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_action_verifier.py` | `local` | two GPUs, about 60 GB in total | `qwen3-coder-30b` |
| `demo_circuit_breaker.py` | none | Ollama on `localhost:11434` | `llama3.1:8b` |
| `demo_error_routing.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_lifecycle_hooks.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_loop_guard.py` | `local` | a GPU with about 4 GB | `Qwen/Qwen2.5-1.5B-Instruct` |

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.
The parse-error and loop-guard demos use a small model on purpose: it shows the habit each primitive guards against.

## Hold every answer to a schema

A math help-desk agent must answer with JSON that fits a Pydantic schema.
The script defines the schema, states its shape in the agent's role, and passes a validator to `SimpleAgent.arun`.
The validator parses each final answer with the schema.
It rejects an answer that does not fit and returns the schema's error as feedback.
In serious applications, the model's job is often to return structured data that another system can trust.

<!-- fmt: off -->

```python title="demos/reliability/demo_arun_validator.py"
--8<-- "demos/reliability/demo_arun_validator.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/reliability/demo_arun_validator.py
```

### What to look for

- **The validator.** `answer_schema_policy` is an async callable: the answer's text in, a `Verdict` out. `Verdict.reject` carries the schema's error, and the model reads that feedback verbatim. Each rejected draft prints as a `[policy]` line.
- **The rewrite.** A rejected answer is rewritten by a direct model call. The calculator work already done is kept, and the tools do not run again. `max_retries=2` allows two rewrites, three attempts in all.
- **The approved answer.** `show_answer` parses the approved answer into `HelpDeskAnswer` and prints it as indented JSON.
- **Stalled rewrites.** 10 / 0 has no float value, so no rewrite can fit the schema. `notice_stuck_rewrites` prints a `[repeat]` line for each `ResponseRepeatEvent`. The event fires when two consecutive rewrites are at least as alike as `similarity_threshold`, here 0.8.
- **The fallback.** When every attempt is rejected, `arun` raises `ValidatorRejectedError`. The demo prints its `attempt_count` and `last_feedback` as the fallback line. The fallback is yours: fairlib never puts a placeholder in its place.
- **A validator that raises.** `unguarded_schema_policy` leaves out the `try`/`except`, so a draft that does not parse makes it raise. `arun` treats that as a bug in the validator. It ends the run at once with `ValidatorError`, with no rewrite, and the `ValidationError` is on `__cause__`.
- **Your own questions.** After the built-in runs, the demo reads questions from the console. Type `exit` to quit.

## A broken reply is corrected and retried

The planner asks the model for a reply in a fixed format and reads it strictly.
A reply that breaks the format raises `PlannerParseError`, and the agent sends the model a correction and asks again.
A small model asked to explain photosynthesis answers in one plain sentence, with none of the key-value lines.
The demo asks the same question twice: once with the default of two attempts, and once with one.

<!-- fmt: off -->

```python title="demos/reliability/demo_parse_error_recovery.py"
--8<-- "demos/reliability/demo_parse_error_recovery.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/reliability/demo_parse_error_recovery.py
```

### What to look for

- **The text path.** `build_agent` builds the planner with `reply_format=ReplyFormat.KEY_VALUE` and `constrained_decoding=False`. The constrained path would force valid JSON, so no parse error could occur there.
- **The broken reply.** `show_parse_error` prints each `PlannerParseErrorEvent`: its `attempt`, its `will_retry` and the `raw_output` the planner could not read.
- **The correction.** In run 1, `will_retry` is `True`. The demo prints the message of `agent.transcript.messages` whose provenance is `Provenance.CORRECTION`. It holds the agent's frame and the error's message, which states the reply block the format requires. Then the model answers.
- **The attempts run out.** Run 2 builds the agent with `max_parse_attempts=1`. The same reply prints with `will_retry=False`, and `arun` raises `PlannerParseError`.
- **The default.** `max_parse_attempts=None` reads the setting `agent.max_parse_attempts`, 2 by default, counting the first. A retry needs a step left, so `max_steps` sits above it.

## A flaky tool is retried by the agent

An order-status tool reads a busy database.
Its first two calls raise a `ToolInvocationError` of kind `TIMEOUT`, and the third answers.
The agent is built with `max_tool_retries=2`, so it re-dispatches the failed call itself.

<!-- fmt: off -->

```python title="demos/reliability/demo_tool_retry.py"
--8<-- "demos/reliability/demo_tool_retry.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/reliability/demo_tool_retry.py
```

### What to look for

- **A typed, retryable failure.** `OrderStatusTool.acall` raises `ToolInvocationError(..., kind=ToolInvocationError.Kind.TIMEOUT, retry_after=0.5)` while `self.calls` is at most `BUSY_CALLS`. The kind makes the failure retryable, and `retry_after` is the back-off the agent waits.
- **Who may be retried.** The tool declares `SideEffect.READ_ONLY`. The agent retries a `READ_ONLY` or `EXTERNAL_READ` call only, within one turn.
- **Three attempts.** `show_attempt` prints each `ToolCallPostEvent`: two timeouts, then the order's status. `show_retry` prints each `ToolCallRetryEvent` before a re-dispatch, with its attempt number, the budget and the back-off.
- **What the model reads.** The model reads only the result of the call that succeeded, and its final answer is built from the status.
- **The setting.** The shipped setting `tool_dispatch.max_tool_retries` is 0. The `max_tool_retries=` keyword overrides it for this agent.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_action_verifier.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/reliability/demo_action_verifier.py) | `SimpleAgent(action_verifier=...)` checks every successful tool call, here the file an edit left on disk. `VerificationContext` brings the call's typed output, and `VerificationResult` approves or rejects it. `arun(action_verifier=...)` sets a verifier for one run. `ActionVerificationEvent` reports each decision, and a verifier that raises ends the run with `ActionVerificationError`. |
| [`demo_circuit_breaker.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/reliability/demo_circuit_breaker.py) | The `breaker.enabled`, `breaker.failure_threshold` and `breaker.cooldown_seconds` settings give a `ChatModel` a circuit breaker. `BreakerStateChangeEvent` reports each state change. A 5xx answer is `DegradedResponse.Kind.SERVER_ERROR`, and a call an open breaker refuses is `DegradedResponse.Kind.CIRCUIT_OPEN`. |
| [`demo_error_routing.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/reliability/demo_error_routing.py) | Every failure out of `arun` is a `FairlibError`, so one `except` clause catches them all. `DegradedResponse.kind` names what went wrong, such as `CONNECTION` or `TIMEOUT`. `ChatModel(..., timeout=..., max_retries=...)` sets each call's deadline and resends, and `ModelRetryEvent` reports each resend. `InvalidAgentInputError` refuses a `Message` whose role is not user. |
| [`demo_lifecycle_hooks.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/reliability/demo_lifecycle_hooks.py) | `LifecycleHooks(pre_model=..., post_tool=...)` is passed as `SimpleAgent(lifecycle_hooks=...)`. A `HookVeto` ends the run before the model is called, and an `ObservationRewrite` replaces the observation the model reads. An `Authorizer` answers `Allow(arguments=...)` or `Deny`. A `Perception` rewrites the user turn before it is stored. |
| [`demo_loop_guard.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/reliability/demo_loop_guard.py) | `SimpleAgent(repeated_call_threshold=2)` sets how many times one call, with the same input and the same result, is made before the loop guard trips. `LoopGuardTrippedEvent` reports the trip, and a note in the session log tells the model the call is not new. With `agent.loop_guard.stop_on_trip` on, the first trip raises `LoopGuardStoppedError`. |

## Try this next

1. In the validator demo, add a field to `HelpDeskAnswer`, such as `units: str`, and leave the role unchanged. The validator rejects every draft without it, and its feedback names the missing field.
2. In the tool-retry demo, set `BUSY_CALLS = 3`. The budget of 2 retries then runs out. The failed call is a result, not an exception, so the model reads the failure as its observation.
3. In the parse-error demo, build the planner with `ReplyFormat.JSON_ACTION`, the default format, and keep `constrained_decoding=False` as the demo sets it. Compare how often the small model breaks each format on the text path.
