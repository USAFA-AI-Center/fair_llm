<!-- guide: addendum "Addendum: The Agent's Cognitive Data Pipeline", section "A Final Debugging Perspective"; ch12 "The Horizon - Present Power and Future Potential", section "What fairlib Leaves to Your Deployment"; ch13 "Installing fairlib and Running the Demos", sections "The Package and Its Demos", "What Each Demo Family Needs"; code from demos/usage_telemetry/demo_usage_telemetry.py, demos/usage_telemetry/demo_agent_usage_telemetry.py, demos/usage_telemetry/demo_token_cost_budgeting.py -->

# Usage and cost

A model reply can carry a `Usage` record: its token counts, its duration, the model and why it stopped.
This tutorial reads three demos.
The first reads that record on two plain model calls.
The second reads it for every model call of an agent run, and shows what a cut-off reply does to the run.
The third holds a run to a spending ceiling with a `CostBudget`.
In the [learning path](index.md) this page follows evaluation: once an agent works, you measure what it costs.
The [Events and errors](../concepts/events.md) page lists the events of a model call, and [Track usage and cost](../how-to/track-usage-and-cost.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_usage_telemetry.py` | none | Ollama on `localhost:11434` | `qwen3-vl-instruct-16k` |
| `demo_agent_usage_telemetry.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_token_cost_budgeting.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_custom_cost_ledger.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## The usage on a reply

This demo makes one call through a `ChatModel` over `OllamaAdapter`.
Then it asks the same question with an output budget of two tokens, so the model is cut off.
It reads the `Usage` record on each reply, then routes each reply on its stop reason.

<!-- fmt: off -->

```python title="demos/usage_telemetry/demo_usage_telemetry.py"
--8<-- "demos/usage_telemetry/demo_usage_telemetry.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/usage_telemetry/demo_usage_telemetry.py
```

### What to look for

- **The record.** `show` prints each field of `reply.usage`: the prompt and completion tokens, the total duration, the model and the stop reason. A backend that reports no usage leaves `usage` as `None`, and `show` says so.
- **A cut-off reply.** `model.ainvoke(..., max_tokens=2)` sets a budget for that one call. The first reply's `done_reason` is `DoneReason.STOP`, and the second reply's is `DoneReason.LENGTH`. `raw_done_reason` keeps the provider's own word beside it.
- **Routing by member.** The last loop compares `done_reason is DoneReason.STOP` and `done_reason is DoneReason.LENGTH`. It never reads the provider's word. So the same code reads the stop reason of every adapter.

## The usage of every call in a run

An agent run makes one model call or more.
`ModelInvocationEvent` fires once per call, with the call's token counts, stop reason, outcome and duration, never its content.
This demo asks one `SimpleAgent` the same question three times, each time under a different output budget.

<!-- fmt: off -->

```python title="demos/usage_telemetry/demo_agent_usage_telemetry.py"
--8<-- "demos/usage_telemetry/demo_agent_usage_telemetry.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/usage_telemetry/demo_agent_usage_telemetry.py
```

### What to look for

- **One block per model call.** `describe` is subscribed to `ModelInvocationEvent`. It prints the provider and model, the outcome and the duration fairlib measured. Then it prints the tokens, the stop reason and the provider's own duration, or a line saying the backend did not report one. A reply cut off by its budget still has the outcome `completed`. A call that raised has the outcome `failed`, and `describe` prints its error type.
- **Runs that compare.** `await agent.session_log.reset()` empties the session log before each later run. So every run sends the same prompt, and the token counts compare directly.
- **The same answer, one token short.** The `calls` list keeps every event. `main()` reads the `completion_tokens` of the first run's last reply and subtracts one. The second run passes that as `generation_options={"max_tokens": ...}` to `arun`, with no change to the model or the agent. The model writes the same answer but has no room left to end it, so the call stops on `length`. The agent cannot tell a whole answer from a cut one. It returns the answer, and `report_truncated` prints the `TruncatedFinalAnswerEvent` with the step, the token count and the text.
- **The length retry.** The third run allows 40 tokens, so the reply is cut mid-answer. The planner reads the final answer as one JSON object, and a cut object does not parse. `settings_overlay(LENGTH_RETRY_POLICY)` turns on the length-retry policy for this run only. `report_parse_error` prints the `PlannerParseErrorEvent` with `truncated=True` and `retry_max_tokens`. That budget is the old one raised by the step and held to the ceiling, 120 here. The next call runs with it, stops on its own, and `arun` returns the whole answer.

## Hold a run to a budget

A `CostBudget` prices each model call before it runs.
It refuses a call whose estimate would cross a ceiling, with `BudgetExceededError`.
This demo sets a session ceiling and a day ceiling that let one call through and refuse the second.
Then it shows a second budget that reads the same day's spend, and a cap on calls to `EXTERNAL` tools.

<!-- fmt: off -->

```python title="demos/usage_telemetry/demo_token_cost_budgeting.py"
--8<-- "demos/usage_telemetry/demo_token_cost_budgeting.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/usage_telemetry/demo_token_cost_budgeting.py
```

### What to look for

- **The pricing.** `CostRates` holds a price per prompt token and per completion token. The budget prices every estimate and every settled call with it. `await budget.estimate_call_usd(llm, [Message.user(QUESTION)])` prints the estimate of the question alone.
- **The first call settles.** `build_agent` passes the budget as `SimpleAgent(budget=...)`. After the first answer, `main()` prices the call's `Usage` with `await budget.cost_usd(usage)`. Then it prints `session_spent_usd` and `await budget.day_spent_usd()`. The day total lives in a `FileCostLedger`, a JSON file in a temporary folder.
- **The second call is refused.** The session ceiling is checked first, so the refusal names it. `report_refusal` prints the scope, the limit and the spend so far. It also prints the estimate of the refused call, which covers the whole prompt the model would have read. `report_exceeded` prints the `BudgetExceededEvent` that the budget publishes the first time a ceiling is crossed.
- **A second budget on the same ledger.** `CostBudget.from_settings()` builds a budget from the `limits.budget.*` settings, set here with `settings_overlay`. Another process would build its budget the same way. Its session has spent nothing, but its day spend is read from the ledger file. So its first call is refused on scope `day`.
- **A cap on EXTERNAL calls.** `PingTool` declares `side_effect = SideEffect.EXTERNAL`. `SecurityManager(LocalWorkspace(), external_call_ceiling=1)` lets one such call run. `get_external_tool_count()` reports 1 after it, and the second `aexecute` raises `BudgetExceededError` on scope `external_tool`.
- **Routing by scope.** `report_refusal` branches on the `BudgetScope` member of each refusal: `SESSION`, `DAY` or `EXTERNAL_TOOL`.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_custom_cost_ledger.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/usage_telemetry/demo_custom_cost_ledger.py) | A cost ledger of your own: `SqliteCostLedger` implements `AbstractCostLedger` (`spent`, `reserve` and `apply`, where `reserve` is one atomic check and add). `CostLedgerCase` and `check_conformance` prove it. A `Pricing` callable prices a `Usage` by the model's name. `cost_budget_scope` charges a model call made outside an agent run, `ainvoke` and `astream` alike. |

## Try this next

1. In the usage demo, raise `max_tokens=2` until the second reply's `done_reason` reads `DoneReason.STOP`.
2. In the agent demo, run the third question without `settings_overlay`. The policy is off, so the retry runs at the same budget and the run ends on `PlannerParseError`.
3. In the budget demo, raise `CEILING_USD` above the cost of two calls. The second call then answers.
