<!-- <NOT_REVIEWED> -->
# Grid diff

A cell regresses when its successes fall by more than 1 task(s), or its parse retries rise by more than 3 at equal successes. An incomplete cell never gates.

| route | planner | success before | success after | retries before | retries after | steps before | steps after | verdict |
|---|---|---|---|---|---|---|---|---|
| gemini-flash | multi_action | 24 | 24 | 1 | 0 | 60 | 59 | ok |
| gemini-flash | react | 24 | 24 | 0 | 1 | 67 | 67 | ok |
| gemini-flash | simple_react | 24 | 24 | 1 | 0 | 68 | 66 | ok |
| hf-gemma3-12b | multi_action | 20 | 22 | 2 | 0 | 69 | 66 | ok |
| hf-gemma3-12b | react | 21 | 20 | 0 | 0 | 72 | 69 | ok |
| hf-gemma3-12b | simple_react | 21 | 20 | 3 | 0 | 72 | 69 | ok |
| hf-qwen25-14b | multi_action | 23 | 22 | 1 | 0 | 71 | 63 | ok |
| hf-qwen25-14b | react | 22 | 23 | 0 | 0 | 71 | 69 | ok |
| hf-qwen25-14b | simple_react | 21 | 23 | 4 | 0 | 78 | 69 | ok |
| hf-qwen25-7b | multi_action | 22 | 21 | 1 | 0 | 66 | 65 | ok |
| hf-qwen25-7b | react | 20 | 19 | 1 | 0 | 78 | 76 | ok |
| hf-qwen25-7b | simple_react | 17 | 19 | 7 | 0 | 75 | 76 | ok |
| ollama-llama31-8b | multi_action | 18 | 20 | 5 | 0 | 92 | 119 | ok |
| ollama-llama31-8b | react | 17 | 19 | 3 | 0 | 112 | 100 | ok |
| ollama-llama31-8b | simple_react | 15 | 16 | 6 | 0 | 120 | 111 | ok |
| ollama-qwen25-14b | multi_action | 22 | 23 | 1 | 0 | 65 | 59 | ok |
| ollama-qwen25-14b | react | 22 | 22 | 0 | 0 | 68 | 68 | ok |
| ollama-qwen25-14b | simple_react | 21 | 22 | 5 | 0 | 74 | 68 | ok |

The Ollama rows of this table come from a run whose Ollama routes started while HF routes held the GPUs, so their placement is shown bad (VOID); they are not evidence. Clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
