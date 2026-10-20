<!-- <NOT_REVIEWED> -->
# Grid summary

A cell run more than once is shown by its worse repetition. Gaps are tasks that ended on an operational provider failure (rate limit, timeout, connection, server error, quota, auth, open circuit); they are excluded from every other column. A cell with more than 3 gaps is incomplete.

| condition | route | planner | reps | success | gaps | first-attempt parse failure rate | parse retries | truncated | repaired | refused | tool errors | steps | calls | batch sizes (max) | failed tasks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | gemini-flash | multi_action | 2 | 24/24 | 0 | 0.00 (0/59) | 0 | 0 | 0 | 0 | 4 | 59 | 59 | 3 | - |
| C0 | hf-gemma3-12b | multi_action | 1 | 21/24 | 0 | 0.03 (2/70) | 2 | 0 | 0 | 0 | 4 | 70 | 70 | 3 | T03, T10, T24 |
| C0 | hf-qwen25-14b | multi_action | 1 | 23/24 | 0 | 0.01 (1/71) | 1 | 0 | 0 | 0 | 8 | 71 | 71 | 3 | T03 |
| C0 | hf-qwen25-7b | multi_action | 1 | 22/24 | 0 | 0.02 (1/66) | 1 | 0 | 0 | 2 | 7 | 66 | 66 | 3 | T03, T20 |
| C0 | ollama-llama31-8b | multi_action | 1 | 21/24 | 0 | 0.06 (6/101) | 5 | 0 | 0 | 0 | 16 | 101 | 101 | 3 | T03, T20, T21 |
| C0 | ollama-qwen25-14b | multi_action | 1 | 21/24 | 0 | 0.02 (1/63) | 1 | 0 | 0 | 2 | 7 | 63 | 63 | 3 | T03, T20, T24 |

The Ollama rows of this table come from a run whose Ollama routes started while HF routes held the GPUs, so their placement is shown bad (VOID); they are not evidence. Clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
