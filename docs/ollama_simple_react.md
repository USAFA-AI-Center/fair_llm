# Ollama models and SimpleReActPlanner

Reference documentation for capstone friction issue #7: which local Ollama models work with `SimpleReActPlanner`, and how to tune the parse-attempt budget on `SimpleAgent`. The Python block below is a copy-paste wiring example (not executable code in this file).

`SimpleReActPlanner` uses a simplified key-value response format intended for smaller local models that struggle with strict JSON. The agent loop allows a limited number of consecutive `PlannerParseError` failures before propagating the error to the caller (default: 2 attempts, configurable via `SimpleAgent(max_parse_attempts=...)`). `max_parse_attempts` is the total parse tries before abort (not a count of retries after success).

## Known-good models (informal matrix)

| Model | Typical outcome with SimpleReActPlanner |
|-------|----------------------------------------|
| `llama3.2` (3B) | Usually completes turns; occasional malformed KV fields (e.g. stuffing `host=...` into a single field) |
| `llama3.2:1b` | Often fails after 2 parse attempts on chat-path runs |
| `deepseek-r1:7b` | Generally usable when Ollama serves the model reliably |

## Recommendations

1. Prefer **3B+** models for interactive agent chat with `SimpleReActPlanner`.
2. Use **`ReActPlanner` (JSON)** with cloud models (GPT-4, Claude) when format compliance is critical.
3. Increase `max_parse_attempts` on `SimpleAgent` if you accept longer re-prompt loops on tiny models.
4. Tool-only smoke tests (`tool.acall` / `tool.invoke` / executor path) do not exercise planner compliance — validate chat separately.

## Example

```python
from fairlib import OllamaAdapter, SimpleAgent, SimpleReActPlanner
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.memory.base import WorkingMemory

registry = ToolRegistry()
llm = OllamaAdapter(model_name="llama3.2")

agent = SimpleAgent(
    llm=llm,
    planner=SimpleReActPlanner(llm=llm, tool_registry=registry),
    tool_executor=ToolExecutor(registry),
    memory=WorkingMemory(),
    max_parse_attempts=3,
)
```
