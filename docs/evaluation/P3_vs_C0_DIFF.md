<!-- <NOT_REVIEWED> -->
# Grid diff

A cell regresses when its successes fall by more than 1 task(s), or its parse retries rise by more than 3 at equal successes. An incomplete cell never gates.

| route | planner | success before | success after | retries before | retries after | steps before | steps after | verdict |
|---|---|---|---|---|---|---|---|---|
| gemini-flash | multi_action | 24 | 24 | 0 | 0 | 61 | 58 | ok |
| gemini-flash | react | 24 | 24 | 1 | 0 | 68 | 67 | ok |
| gemini-flash | simple_react | 24 | 24 | 0 | 1 | 68 | 68 | ok |
| hf-gemma3-12b | multi_action | 21 | 19 | 0 | 6 | 64 | 68 | REGRESSED |
| hf-gemma3-12b | react | 20 | 21 | 0 | 0 | 69 | 72 | ok |
| hf-gemma3-12b | simple_react | 22 | 21 | 3 | 3 | 79 | 72 | ok |
| hf-qwen25-14b | multi_action | 22 | 23 | 1 | 3 | 64 | 67 | ok |
| hf-qwen25-14b | react | 23 | 22 | 0 | 0 | 67 | 71 | ok |
| hf-qwen25-14b | simple_react | 21 | 21 | 11 | 4 | 73 | 78 | ok |
| hf-qwen25-7b | multi_action | 19 | 20 | 6 | 1 | 69 | 68 | ok |
| hf-qwen25-7b | react | 21 | 20 | 5 | 1 | 80 | 78 | ok |
| hf-qwen25-7b | simple_react | 17 | 17 | 6 | 7 | 66 | 75 | ok |
| ollama-llama31-8b | multi_action | 20 | 16 | 5 | 4 | 85 | 115 | REGRESSED |
| ollama-llama31-8b | react | 15 | 17 | 0 | 3 | 109 | 117 | ok |
| ollama-llama31-8b | simple_react | 17 | 16 | 7 | 4 | 132 | 102 | ok |
| ollama-qwen25-14b | multi_action | 22 | 23 | 1 | 5 | 59 | 70 | ok |
| ollama-qwen25-14b | react | 23 | 22 | 0 | 0 | 71 | 70 | ok |
| ollama-qwen25-14b | simple_react | 21 | 21 | 8 | 6 | 78 | 75 | ok |

The Ollama rows of this table come from a run whose Ollama residency was not logged (RESIDENCY-UNVERIFIED); they are not evidence. Clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
