<!-- <NOT_REVIEWED> -->
# merge C2: 2763c8fa vs 7f4756d9

A cell regresses when its successes fall by more than 1 task(s), or its parse retries rise by more than 3 at equal successes. An incomplete cell never gates.

| route | planner | success before | success after | retries before | retries after | steps before | steps after | verdict |
|---|---|---|---|---|---|---|---|---|
| gemini-flash | multi_action | 19 | 20 | 12 | 16 | 72 | 76 | ok |
| gemini-flash | react | 24 | 24 | 5 | 7 | 71 | 73 | ok |
| gemini-flash | simple_react | 24 | 24 | 5 | 4 | 72 | 70 | ok |
| hf-gemma3-12b | multi_action | 0 | 0 | 24 | 24 | 48 | 48 | ok |
| hf-gemma3-12b | react | 1 | 1 | 24 | 24 | 49 | 49 | ok |
| hf-gemma3-12b | simple_react | 21 | 21 | 3 | 3 | 72 | 72 | ok |
| hf-qwen25-14b | multi_action | 23 | 23 | 3 | 3 | 66 | 66 | ok |
| hf-qwen25-14b | react | 23 | 23 | 1 | 1 | 64 | 64 | ok |
| hf-qwen25-14b | simple_react | 22 | 22 | 5 | 5 | 73 | 73 | ok |
| hf-qwen25-7b | multi_action | 17 | 17 | 11 | 11 | 79 | 79 | ok |
| hf-qwen25-7b | react | 18 | 18 | 19 | 19 | 108 | 109 | ok |
| hf-qwen25-7b | simple_react | 12 | 11 | 10 | 10 | 68 | 66 | ok |
| ollama-llama31-8b | multi_action | 19 | 18 | 6 | 6 | 111 | 105 | ok |
| ollama-llama31-8b | react | 14 | 14 | 10 | 10 | 109 | 109 | ok |
| ollama-llama31-8b | simple_react | 16 | 16 | 8 | 8 | 108 | 108 | ok |
| ollama-qwen25-14b | multi_action | 23 | 23 | 6 | 6 | 68 | 68 | ok |
| ollama-qwen25-14b | react | 22 | 22 | 0 | 0 | 68 | 68 | ok |
| ollama-qwen25-14b | simple_react | 20 | 20 | 9 | 9 | 73 | 73 | ok |

rows: 18
regressed_or_missing: 0
incomplete: 0
PASS

HF and Gemini rows from isolated run roots (control 7f4756d9, head 2763c8fa, one UTC date 2026-10-04); Ollama rows from two clean resident repetitions per cell read as the worse whole repetition (docs/evaluation/item9_2026-10-03.md, Ollama placement). fairlib at the PR head differs from 2763c8fa only in docstrings.
