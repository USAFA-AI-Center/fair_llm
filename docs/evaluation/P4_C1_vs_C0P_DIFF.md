<!-- <NOT_REVIEWED> -->
# Grid diff

A cell regresses when its successes fall by more than 1 task(s), or its parse retries rise by more than 3 at equal successes. An incomplete cell never gates.

| route | planner | success before | success after | retries before | retries after | steps before | steps after | verdict |
|---|---|---|---|---|---|---|---|---|
| gemini-flash | multi_action | 24 | 19 | 0 | 7 | 57 | 67 | REGRESSED |
| gemini-flash | react | 24 | 24 | 0 | 1 | 66 | 66 | ok |
| gemini-flash | simple_react | 23 | 24 | 6 | 5 | 72 | 71 | ok |
| hf-gemma3-12b | multi_action | 20 | 19 | 1 | 5 | 64 | 69 | ok |
| hf-gemma3-12b | react | 21 | 19 | 0 | 0 | 72 | 75 | REGRESSED |
| hf-gemma3-12b | simple_react | 21 | 22 | 2 | 3 | 76 | 74 | ok |
| hf-qwen25-14b | multi_action | 23 | 23 | 1 | 2 | 67 | 64 | ok |
| hf-qwen25-14b | react | 23 | 23 | 0 | 0 | 65 | 63 | ok |
| hf-qwen25-14b | simple_react | 22 | 22 | 3 | 2 | 79 | 73 | ok |
| hf-qwen25-7b | multi_action | 21 | 20 | 5 | 6 | 74 | 72 | ok |
| hf-qwen25-7b | react | 19 | 22 | 0 | 1 | 79 | 74 | ok |
| hf-qwen25-7b | simple_react | 17 | 15 | 6 | 7 | 66 | 64 | REGRESSED |
| ollama-llama31-8b | multi_action | 20 | 18 | 4 | 4 | 85 | 105 | REGRESSED |
| ollama-llama31-8b | react | 18 | 12 | 1 | 5 | 87 | 109 | REGRESSED |
| ollama-llama31-8b | simple_react | 17 | 19 | 8 | 8 | 95 | 108 | ok |
| ollama-qwen25-14b | multi_action | 21 | 23 | 2 | 2 | 63 | 61 | ok |
| ollama-qwen25-14b | react | 23 | 22 | 0 | 0 | 67 | 68 | ok |
| ollama-qwen25-14b | simple_react | 20 | 18 | 7 | 9 | 70 | 68 | REGRESSED |

The Ollama rows of this table come from a run whose Ollama routes started while HF routes held the GPUs, so their placement is shown bad (VOID); they are not evidence. Clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
