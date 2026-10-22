<!-- <NOT_REVIEWED> -->
# Grid diff

A cell regresses when its successes fall by more than 1 task(s), or its parse retries rise by more than 3 at equal successes. An incomplete cell never gates.

| route | planner | success before | success after | retries before | retries after | steps before | steps after | verdict |
|---|---|---|---|---|---|---|---|---|
| gemini-flash | multi_action | 24 | 24 | 0 | 0 | 61 | 59 | ok |
| gemini-flash | react | 24 | - | 1 | - | 68 | - | MISSING |
| gemini-flash | simple_react | 24 | - | 0 | - | 68 | - | MISSING |
| hf-gemma3-12b | multi_action | 21 | 21 | 0 | 2 | 64 | 70 | ok |
| hf-gemma3-12b | react | 20 | - | 0 | - | 69 | - | MISSING |
| hf-gemma3-12b | simple_react | 22 | - | 3 | - | 79 | - | MISSING |
| hf-qwen25-14b | multi_action | 22 | 23 | 1 | 1 | 64 | 71 | ok |
| hf-qwen25-14b | react | 23 | - | 0 | - | 67 | - | MISSING |
| hf-qwen25-14b | simple_react | 21 | - | 11 | - | 73 | - | MISSING |
| hf-qwen25-7b | multi_action | 19 | 22 | 6 | 1 | 69 | 66 | ok |
| hf-qwen25-7b | react | 21 | - | 5 | - | 80 | - | MISSING |
| hf-qwen25-7b | simple_react | 17 | - | 6 | - | 66 | - | MISSING |
| ollama-llama31-8b | multi_action | 20 | 21 | 5 | 5 | 85 | 101 | ok |
| ollama-llama31-8b | react | 15 | - | 0 | - | 109 | - | MISSING |
| ollama-llama31-8b | simple_react | 17 | - | 7 | - | 132 | - | MISSING |
| ollama-qwen25-14b | multi_action | 22 | 21 | 1 | 1 | 59 | 63 | ok |
| ollama-qwen25-14b | react | 23 | - | 0 | - | 71 | - | MISSING |
| ollama-qwen25-14b | simple_react | 21 | - | 8 | - | 78 | - | MISSING |

The Ollama rows of this table compare a run whose Ollama residency was not logged (RESIDENCY-UNVERIFIED, before) with a run whose placement is shown bad (VOID, after); they are not evidence. Clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
