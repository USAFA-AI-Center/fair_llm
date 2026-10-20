<!-- <NOT_REVIEWED> -->
# merge C0: 2763c8fa vs 7f4756d9

A cell regresses when its successes fall by more than 1 task(s), or its parse retries rise by more than 3 at equal successes. An incomplete cell never gates.

| route | planner | success before | success after | retries before | retries after | steps before | steps after | verdict |
|---|---|---|---|---|---|---|---|---|
| gemini-flash | multi_action | 24 | 24 | 0 | 0 | 58 | 58 | ok |
| gemini-flash | react | 24 | 24 | 0 | 1 | 65 | 67 | ok |
| gemini-flash | simple_react | 24 | 24 | 0 | 0 | 66 | 66 | ok |
| hf-gemma3-12b | multi_action | 22 | 22 | 0 | 0 | 66 | 66 | ok |
| hf-gemma3-12b | react | 20 | 20 | 0 | 0 | 69 | 69 | ok |
| hf-gemma3-12b | simple_react | 20 | 20 | 0 | 0 | 69 | 69 | ok |
| hf-qwen25-14b | multi_action | 22 | 22 | 0 | 0 | 63 | 63 | ok |
| hf-qwen25-14b | react | 23 | 23 | 0 | 0 | 69 | 69 | ok |
| hf-qwen25-14b | simple_react | 23 | 23 | 0 | 0 | 69 | 69 | ok |
| hf-qwen25-7b | multi_action | 21 | 20 | 0 | 0 | 65 | 68 | ok |
| hf-qwen25-7b | react | 19 | 19 | 0 | 0 | 76 | 76 | ok |
| hf-qwen25-7b | simple_react | 19 | 19 | 0 | 0 | 76 | 76 | ok |
| ollama-llama31-8b | multi_action | 20 | 19 | 0 | 0 | 102 | 107 | ok |
| ollama-llama31-8b | react | 17 | 17 | 0 | 0 | 123 | 123 | ok |
| ollama-llama31-8b | simple_react | 17 | 17 | 0 | 0 | 108 | 117 | ok |
| ollama-qwen25-14b | multi_action | 23 | 23 | 0 | 0 | 59 | 59 | ok |
| ollama-qwen25-14b | react | 22 | 22 | 0 | 0 | 68 | 68 | ok |
| ollama-qwen25-14b | simple_react | 22 | 22 | 0 | 0 | 68 | 68 | ok |

rows: 18
regressed_or_missing: 0
incomplete: 0
PASS

HF and Gemini rows from isolated run roots (control 7f4756d9, head 2763c8fa, one UTC date 2026-10-04); Ollama rows from two clean resident repetitions per cell read as the worse whole repetition (docs/evaluation/item9_2026-10-03.md, Ollama placement). fairlib at the PR head differs from 2763c8fa only in docstrings.
