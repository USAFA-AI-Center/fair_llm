<!-- <NOT_REVIEWED> -->
# Grid diff

A cell regresses when its successes fall by more than 1 task(s), or its parse retries rise by more than 3 at equal successes. An incomplete cell never gates.

| route | planner | success before | success after | retries before | retries after | steps before | steps after | verdict |
|---|---|---|---|---|---|---|---|---|
| gemini-flash | multi_action | 0 | 24 | 0 | 0 | 48 | 61 | ok |
| gemini-flash | react | 0 | 24 | 0 | 1 | 48 | 68 | ok |
| gemini-flash | simple_react | 24 | 24 | 1 | 0 | 68 | 68 | ok |
| hf-gemma3-12b | multi_action | 0 | 21 | 24 | 0 | 72 | 65 | ok |
| hf-gemma3-12b | react | 0 | 20 | 24 | 0 | 72 | 69 | ok |
| hf-gemma3-12b | simple_react | 0 | 23 | 27 | 3 | 75 | 72 | ok |
| hf-qwen25-14b | multi_action | 23 | 22 | 1 | 1 | 62 | 64 | ok |
| hf-qwen25-14b | react | 23 | 23 | 0 | 0 | 68 | 67 | ok |
| hf-qwen25-14b | simple_react | 22 | 21 | 10 | 11 | 83 | 73 | ok |
| hf-qwen25-7b | multi_action | 20 | 19 | 6 | 6 | 68 | 70 | ok |
| hf-qwen25-7b | react | 21 | 21 | 5 | 5 | 72 | 79 | ok |
| hf-qwen25-7b | simple_react | 16 | 17 | 6 | 6 | 74 | 66 | ok |
| ollama-llama31-8b | multi_action | 14 | 17 | 7 | 5 | 106 | 97 | ok |
| ollama-llama31-8b | react | 16 | 18 | 0 | 0 | 74 | 89 | ok |
| ollama-llama31-8b | simple_react | 15 | 19 | 4 | 5 | 80 | 106 | ok |
| ollama-qwen25-14b | multi_action | 20 | 22 | 1 | 1 | 59 | 59 | ok |
| ollama-qwen25-14b | react | 21 | 23 | 0 | 0 | 76 | 71 | ok |
| ollama-qwen25-14b | simple_react | 23 | 22 | 8 | 8 | 86 | 76 | ok |

The Ollama rows of this table come from a run whose Ollama residency was not logged (RESIDENCY-UNVERIFIED); they are not evidence. The S1 pair re-measured on clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
