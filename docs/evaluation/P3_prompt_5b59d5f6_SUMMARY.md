<!-- <NOT_REVIEWED> -->
# Grid summary

A cell run more than once is shown by its worse repetition. Gaps are tasks that ended on an operational provider failure (rate limit, timeout, connection, server error, quota, auth, open circuit); they are excluded from every other column. A cell with more than 3 gaps is incomplete.

| condition | route | planner | reps | success | gaps | first-attempt parse failure rate | parse retries | truncated | repaired | refused | tool errors | steps | calls | batch sizes (max) | failed tasks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | gemini-flash | multi_action | 2 | 24/24 | 0 | 0.00 (0/58) | 0 | 0 | 0 | 0 | 3 | 58 | 58 | 3 | - |
| C0 | gemini-flash | react | 2 | 24/24 | 0 | 0.00 (0/67) | 0 | 0 | 0 | 0 | 4 | 67 | 67 | 1 | - |
| C0 | gemini-flash | simple_react | 2 | 24/24 | 0 | 0.01 (1/68) | 1 | 0 | 0 | 0 | 3 | 68 | 68 | 1 | - |
| C0 | hf-gemma3-12b | multi_action | 1 | 19/24 | 0 | 0.09 (6/68) | 6 | 0 | 0 | 0 | 3 | 68 | 68 | 3 | T03, T05, T10, T20, T24 |
| C0 | hf-gemma3-12b | react | 1 | 21/24 | 0 | 0.00 (0/72) | 0 | 0 | 0 | 1 | 5 | 72 | 72 | 1 | T03, T16, T20 |
| C0 | hf-gemma3-12b | simple_react | 1 | 21/24 | 0 | 0.04 (3/72) | 3 | 0 | 0 | 0 | 5 | 72 | 72 | 1 | T03, T08, T20 |
| C0 | hf-qwen25-14b | multi_action | 1 | 23/24 | 0 | 0.04 (3/67) | 3 | 0 | 0 | 0 | 7 | 67 | 67 | 3 | T03 |
| C0 | hf-qwen25-14b | react | 1 | 22/24 | 0 | 0.00 (0/71) | 0 | 0 | 0 | 0 | 4 | 71 | 71 | 1 | T03, T20 |
| C0 | hf-qwen25-14b | simple_react | 1 | 21/24 | 0 | 0.05 (4/78) | 4 | 0 | 0 | 2 | 3 | 78 | 78 | 1 | T03, T16, T20 |
| C0 | hf-qwen25-7b | multi_action | 1 | 20/24 | 0 | 0.01 (1/68) | 1 | 0 | 0 | 3 | 12 | 68 | 68 | 3 | T03, T07, T12, T20 |
| C0 | hf-qwen25-7b | react | 1 | 20/24 | 0 | 0.01 (1/78) | 1 | 0 | 0 | 4 | 9 | 78 | 78 | 1 | T03, T04, T20, T22 |
| C0 | hf-qwen25-7b | simple_react | 1 | 17/24 | 0 | 0.09 (7/75) | 7 | 0 | 0 | 0 | 4 | 75 | 75 | 1 | T03, T05, T06, T07, T09, T16, T20 |
| C0 | ollama-llama31-8b | multi_action | 1 | 16/24 | 0 | 0.03 (4/115) | 4 | 1 | 0 | 0 | 21 | 115 | 115 | 3 | T02, T03, T07, T09, T18, T19, T20, T24 |
| C0 | ollama-llama31-8b | react | 1 | 17/24 | 0 | 0.03 (3/117) | 3 | 0 | 0 | 1 | 10 | 117 | 117 | 1 | T03, T04, T07, T16, T20, T21, T24 |
| C0 | ollama-llama31-8b | simple_react | 1 | 16/24 | 0 | 0.04 (4/102) | 4 | 0 | 0 | 3 | 13 | 102 | 102 | 1 | T03, T11, T12, T19, T20, T21, T22, T24 |
| C0 | ollama-qwen25-14b | multi_action | 1 | 23/24 | 0 | 0.07 (5/70) | 5 | 0 | 0 | 0 | 7 | 70 | 70 | 3 | T03 |
| C0 | ollama-qwen25-14b | react | 1 | 22/24 | 0 | 0.00 (0/70) | 0 | 0 | 0 | 0 | 3 | 70 | 70 | 1 | T03, T20 |
| C0 | ollama-qwen25-14b | simple_react | 1 | 21/24 | 0 | 0.08 (6/75) | 6 | 0 | 0 | 2 | 4 | 75 | 75 | 1 | T03, T16, T20 |

The Ollama rows of this table come from a run whose Ollama residency was not logged (RESIDENCY-UNVERIFIED); they are not evidence. Clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
