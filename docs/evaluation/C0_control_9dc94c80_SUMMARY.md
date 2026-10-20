<!-- <NOT_REVIEWED> -->
# Grid summary

A cell run more than once is shown by its worse repetition. Gaps are tasks that ended on an operational provider failure (rate limit, timeout, connection, server error, quota, auth, open circuit); they are excluded from every other column. A cell with more than 3 gaps is incomplete.

| condition | route | planner | reps | success | gaps | first-attempt parse failure rate | parse retries | truncated | repaired | refused | tool errors | steps | calls | batch sizes (max) | failed tasks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | gemini-flash | multi_action | 2 | 24/24 | 0 | 0.00 (0/61) | 0 | 0 | 0 | 0 | 4 | 61 | 61 | 3 | - |
| C0 | gemini-flash | react | 2 | 24/24 | 0 | 0.01 (1/68) | 1 | 0 | 0 | 0 | 4 | 68 | 68 | 1 | - |
| C0 | gemini-flash | simple_react | 2 | 24/24 | 0 | 0.00 (0/68) | 0 | 0 | 0 | 0 | 4 | 68 | 68 | 1 | - |
| C0 | hf-gemma3-12b | multi_action | 1 | 21/24 | 0 | 0.00 (0/64) | 0 | 0 | 0 | 0 | 4 | 64 | 64 | 3 | T07, T10, T20 |
| C0 | hf-gemma3-12b | react | 1 | 20/24 | 0 | 0.00 (0/69) | 0 | 0 | 0 | 1 | 3 | 69 | 69 | 1 | T03, T10, T16, T20 |
| C0 | hf-gemma3-12b | simple_react | 1 | 22/24 | 0 | 0.04 (3/79) | 3 | 0 | 0 | 0 | 6 | 79 | 79 | 1 | T03, T21 |
| C0 | hf-qwen25-14b | multi_action | 1 | 22/24 | 0 | 0.02 (1/64) | 1 | 0 | 0 | 1 | 8 | 64 | 64 | 3 | T03, T16 |
| C0 | hf-qwen25-14b | react | 1 | 23/24 | 0 | 0.00 (0/67) | 0 | 0 | 0 | 0 | 3 | 67 | 67 | 1 | T03 |
| C0 | hf-qwen25-14b | simple_react | 1 | 21/24 | 0 | 0.15 (11/73) | 11 | 0 | 0 | 0 | 3 | 73 | 73 | 1 | T03, T05, T16 |
| C0 | hf-qwen25-7b | multi_action | 1 | 19/24 | 0 | 0.09 (6/69) | 6 | 0 | 0 | 0 | 13 | 69 | 69 | 3 | T03, T04, T08, T09, T14 |
| C0 | hf-qwen25-7b | react | 1 | 21/24 | 0 | 0.06 (5/80) | 5 | 0 | 0 | 3 | 7 | 80 | 80 | 1 | T03, T11, T14 |
| C0 | hf-qwen25-7b | simple_react | 1 | 17/24 | 0 | 0.09 (6/66) | 6 | 0 | 0 | 2 | 5 | 66 | 66 | 1 | T03, T05, T06, T07, T14, T20, T24 |
| C0 | ollama-llama31-8b | multi_action | 1 | 20/24 | 0 | 0.06 (5/85) | 5 | 0 | 0 | 1 | 14 | 85 | 85 | 4 | T01, T03, T20, T21 |
| C0 | ollama-llama31-8b | react | 1 | 15/24 | 0 | 0.00 (0/109) | 0 | 0 | 0 | 0 | 13 | 109 | 109 | 1 | T03, T04, T07, T08, T11, T14, T19, T20, T21 |
| C0 | ollama-llama31-8b | simple_react | 1 | 17/24 | 0 | 0.05 (7/132) | 7 | 0 | 0 | 1 | 23 | 132 | 132 | 1 | T03, T12, T16, T19, T20, T21, T24 |
| C0 | ollama-qwen25-14b | multi_action | 1 | 22/24 | 0 | 0.02 (1/59) | 1 | 0 | 0 | 0 | 4 | 59 | 59 | 3 | T03, T23 |
| C0 | ollama-qwen25-14b | react | 1 | 23/24 | 0 | 0.00 (0/71) | 0 | 0 | 0 | 0 | 3 | 71 | 71 | 1 | T03 |
| C0 | ollama-qwen25-14b | simple_react | 1 | 21/24 | 0 | 0.10 (8/78) | 8 | 0 | 0 | 1 | 4 | 78 | 78 | 1 | T03, T16, T20 |

The Ollama rows of this table come from a run whose Ollama residency was not logged (RESIDENCY-UNVERIFIED); they are not evidence. Clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
