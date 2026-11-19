<!-- guide: addendum "Addendum: The Agent's Cognitive Data Pipeline", section "A Final Debugging Perspective"; ch12 "The Horizon - Present Power and Future Potential", section "What fairlib Leaves to Your Deployment" -->

# How to track usage and cost

Track usage when you pay per token, or when a run must not spend past a limit.
Every model call reports its token counts, and a `CostBudget` refuses a call that would cross a ceiling.

## 1. Read the tokens of each call

`ModelInvocationEvent` fires once per model call.
It reports the call's duration and token usage, never its content:

```python
from fairlib import ModelInvocationEvent


def show_call(event: ModelInvocationEvent) -> None:
    usage = event.usage
    if usage is not None:  # (1)!
        print(
            f"{event.model_name}: {usage.prompt_tokens} in, "
            f"{usage.completion_tokens} out, {usage.done_reason}, "
            f"{event.duration_ms:.0f} ms"
        )


agent.events.subscribe(ModelInvocationEvent, show_call)
```

1.  A call that failed may carry no usage.

## 2. Notice a cut-off reply

`usage.done_reason` is a `DoneReason` member, the same on every provider.
`DoneReason.STOP` means the model ended its answer.
`DoneReason.LENGTH` means the output budget ran out:

```python
from fairlib import DoneReason

if usage.done_reason is DoneReason.LENGTH:
    print("The reply was cut off.")
```

With the shipped settings, the agent returns an answer whose call stopped on `LENGTH`, and publishes `TruncatedFinalAnswerEvent`.

## 3. Cap the spend with a budget

A `CostBudget` holds the ceilings and the prices.
Pass it to the agent as `budget=`:

```python
from fairlib import CostBudget, CostRates, FileCostLedger, SimpleAgent

budget = CostBudget(
    session_usd_ceiling=0.50,  # (1)!
    day_usd_ceiling=5.00,  # (2)!
    pricing=CostRates(usd_per_prompt_token=0.000002, usd_per_completion_token=0.000008),
    ledger=FileCostLedger("./data/day_ledger.json"),
    estimated_completion_tokens=256,  # (3)!
)
agent = SimpleAgent(llm, planner, tool_executor=executor, budget=budget)
```

1.  What this budget may spend, across every run of the agent.
2.  What one UTC day may spend.
    Every budget on the same ledger file shares it.
3.  The completion tokens assumed when the budget estimates a call before it runs.

Before each call, the budget adds the call's estimate to what is spent.
A call that would cross a ceiling is refused before it is sent.
After the call, the budget settles the spend from the tokens the call reported.
A ceiling of 0, the default, is no limit.

## 4. Catch a refused call

The refusal is a `BudgetExceededError`.
Its `scope` names the ceiling it hit:

```python
from fairlib import BudgetExceededError

try:
    print(await agent.arun("Reply with exactly the word ok."))
except BudgetExceededError as exc:
    print(f"refused on {exc.scope.value}: {exc.observed:.6f} of {exc.limit} USD spent")
```

A `BudgetExceededEvent` fires on the agent's bus the first time a ceiling is crossed.

## The result

When a call's estimate would cross the session ceiling, `arun` raises before the call is sent.
The refused call costs nothing.
The handler prints the scope, `session`, with the spend so far and the ceiling.
`budget.session_spent_usd` and `await budget.day_spent_usd()` read the totals at any time.

??? note "Set the budget in settings"
    The `limits.budget` block of `settings.yml` holds the same values: `session_usd_ceiling`, `day_usd_ceiling`, `usd_per_prompt_token`, `usd_per_completion_token`, `estimated_completion_tokens` and `day_ledger_path`.
    `CostBudget.from_settings()` builds a budget from them.
    The security manager reads `max_external_calls` from the same block.
    `SecurityManager.from_settings` turns it into a cap on the `EXTERNAL` and `EXTERNAL_READ` tool calls of one run.

## See also

- Concept: [Events and errors](../concepts/events.md#the-events-of-each-stage).
- Demos in `demos/usage_telemetry/`:
    - [`demo_usage_telemetry.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/usage_telemetry/demo_usage_telemetry.py): the usage on a reply, ended by the model and then cut off;
    - [`demo_agent_usage_telemetry.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/usage_telemetry/demo_agent_usage_telemetry.py): each call's telemetry during a run, and what a `LENGTH` stop does to it;
    - [`demo_token_cost_budgeting.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/usage_telemetry/demo_token_cost_budgeting.py): a session ceiling, a shared day ceiling and an external-call cap;
    - [`demo_custom_cost_ledger.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/usage_telemetry/demo_custom_cost_ledger.py): a ledger of your own, proved and shared by two budgets.
- Guide: chapter "Addendum: The Agent's Cognitive Data Pipeline", section "A Final Debugging Perspective".
