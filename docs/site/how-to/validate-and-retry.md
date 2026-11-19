<!-- guide: ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", section "Technical Implementation: The Validator Demo"; ch08 "The Crucible - Pre-Execution Plan Validation", sections "What fairlib Ships and What You Build", "The Validator Seam"; addendum "Addendum: The Agent's Cognitive Data Pipeline", section "A Final Debugging Perspective" -->

# How to validate and retry

Validate when an answer or an action must meet a rule your code can check, such as a schema or a limit.
fairlib owns the retry: a rejected answer is rewritten and a flaky tool is re-dispatched, so your code writes no retry loop.

## 1. Write a validator

A validator is an async callable.
It takes the final answer's text and returns a `Verdict`:

```python
from pydantic import BaseModel, Field, ValidationError

from fairlib import Verdict


class HelpDeskAnswer(BaseModel):
    expression: str = Field(description="The arithmetic that was evaluated.")
    result: float = Field(description="The value of the expression.")


async def answer_schema(response: str) -> Verdict:
    try:
        HelpDeskAnswer.model_validate_json(response.strip())
    except ValidationError as exc:
        return Verdict.reject(f"Validation error: {exc.errors()[0]['msg']}.")
    return Verdict.approve()
```

The feedback of `Verdict.reject` reaches the model verbatim.
State the answer's shape in the agent's role too, so the first draft has a chance.

## 2. Pass it to arun

```python
from fairlib import DraftRejectedEvent, ValidatorRejectedError


def show_rejection(event: DraftRejectedEvent) -> None:
    print(f"attempt {event.attempt} rejected: {event.feedback}")


agent.events.subscribe(DraftRejectedEvent, show_rejection)
try:
    print(await agent.arun("What is 45 * 11?", validator=answer_schema, max_retries=2))
except ValidatorRejectedError as exc:  # (1)!
    print(f"gave up after {exc.attempt_count} attempts: {exc.last_feedback}")
```

1.  Every attempt was rejected.
    The fallback is yours.
    `exc.last_response` holds the last draft.

A direct model call rewrites a rejected answer from the feedback, and the tools do not run again.
`max_retries` defaults to 2, three attempts in all.

## 3. Check what each tool call did

An action verifier runs after every successful tool call.
It receives a `VerificationContext` with the call's typed `output`, and returns a `VerificationResult`:

```python
from fairlib import CalculatorResult, VerificationContext, VerificationResult


async def no_negative(context: VerificationContext) -> VerificationResult:
    output = context.output
    if isinstance(output, CalculatorResult) and output.value < 0:
        return VerificationResult.reject("A price difference is never negative.")
    return VerificationResult.approve()


agent = SimpleAgent(llm, planner, tool_executor=executor, action_verifier=no_negative)
```

A rejection joins the observation the model reads.
The call's effect stands, so the model is told to undo or correct it with another call.
`arun(action_verifier=...)` sets a verifier for one run only.
A verifier that raises ends the run with `ActionVerificationError`.

## 4. Retry a flaky tool

A tool that fails for a passing reason raises `ToolInvocationError` with a retryable kind: `TIMEOUT`, `CONNECTION` or `RATE_LIMIT`.
`retry_after` is the back-off it suggests:

```python
raise ToolInvocationError(
    "The order database is busy.",
    tool_name=self.name,
    kind=ToolInvocationError.Kind.TIMEOUT,
    retry_after=0.5,
)
```

Build the agent with a retry budget:

```python
agent = SimpleAgent(llm, planner, tool_executor=executor, max_tool_retries=2)
```

The agent re-dispatches a `READ_ONLY` or `EXTERNAL_READ` call that fails this way, up to 2 times in one turn.
It publishes a `ToolCallRetryEvent` before each retry.
The shipped setting `tool_dispatch.max_tool_retries` is 0.

## The result

A first draft in plain prose fails the schema and is rewritten:

```text
attempt 1 rejected: Validation error: Invalid JSON: trailing characters at line 1 column 4.
{"expression": "45 * 11", "result": 495}
```

A verifier's rejection reaches the model inside the tool's observation:

```text
The result of '20 - 35' is -15

Verification failed: tool 'simple_calculator' ran, and any change it made stands, but the application rejected its result.
Reason: A price difference is never negative.
Undo or correct it with another tool call before you answer; the rejected result is not an answer.
```

## See also

- Concept: [Events and errors](../concepts/events.md#the-errors-a-run-raises), which lists what a run raises and how a broken reply is retried, and [The agent loop](../concepts/agent-loop.md).
- Demos in `demos/reliability/`:
    - [`demo_arun_validator.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/reliability/demo_arun_validator.py): every answer held to a JSON schema;
    - [`demo_action_verifier.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/reliability/demo_action_verifier.py): a verifier that checks the file an edit left on disk;
    - [`demo_tool_retry.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/reliability/demo_tool_retry.py): a flaky tool retried by the agent;
    - the folder also shows parse-error recovery, the loop guard, error routing, a circuit breaker and lifecycle hooks.
- Guide: chapter "The Crucible - Pre-Execution Plan Validation", section "The Validator Seam"; chapter "Advanced Capabilities - From Single Agents to Collaborative Systems", section "Enforcing Structure: Reliable JSON Output and Pydantic Validation".
