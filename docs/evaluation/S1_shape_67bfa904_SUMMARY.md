<!-- <NOT_REVIEWED> -->
# Grid summary

A cell run more than once is shown by its worse repetition. Gaps are tasks that ended on an operational provider failure (rate limit, timeout, connection, server error, quota, auth, open circuit); they are excluded from every other column. A cell with more than 3 gaps is incomplete.

| condition | route | planner | reps | success | gaps | first-attempt parse failure rate | parse retries | truncated | repaired | refused | tool errors | steps | calls | batch sizes (max) | failed tasks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | gemini-flash | multi_action | 2 | 24/24 | 0 | 0.00 (0/61) | 0 | 0 | 0 | 0 | 4 | 61 | 61 | 3 | - |
| C0 | gemini-flash | react | 2 | 24/24 | 0 | 0.01 (1/68) | 1 | 0 | 0 | 0 | 4 | 68 | 68 | 1 | - |
| C0 | gemini-flash | simple_react | 2 | 24/24 | 0 | 0.00 (0/68) | 0 | 0 | 0 | 0 | 4 | 68 | 68 | 1 | - |
| C0 | hf-gemma3-12b | multi_action | 1 | 21/24 | 0 | 0.00 (0/65) | 0 | 0 | 0 | 0 | 4 | 65 | 65 | 3 | T07, T10, T20 |
| C0 | hf-gemma3-12b | react | 1 | 20/24 | 0 | 0.00 (0/69) | 0 | 0 | 0 | 1 | 3 | 69 | 69 | 1 | T03, T10, T16, T20 |
| C0 | hf-gemma3-12b | simple_react | 1 | 23/24 | 0 | 0.04 (3/72) | 3 | 0 | 0 | 0 | 4 | 72 | 72 | 1 | T03 |
| C0 | hf-qwen25-14b | multi_action | 1 | 22/24 | 0 | 0.02 (1/64) | 1 | 0 | 0 | 1 | 8 | 64 | 64 | 3 | T03, T16 |
| C0 | hf-qwen25-14b | react | 1 | 23/24 | 0 | 0.00 (0/67) | 0 | 0 | 0 | 0 | 3 | 67 | 67 | 1 | T03 |
| C0 | hf-qwen25-14b | simple_react | 1 | 21/24 | 0 | 0.15 (11/73) | 11 | 0 | 0 | 0 | 3 | 73 | 73 | 1 | T03, T05, T16 |
| C0 | hf-qwen25-7b | multi_action | 1 | 19/24 | 0 | 0.09 (6/70) | 6 | 0 | 0 | 0 | 14 | 70 | 70 | 3 | T03, T04, T08, T09, T14 |
| C0 | hf-qwen25-7b | react | 1 | 21/24 | 0 | 0.06 (5/79) | 5 | 0 | 0 | 3 | 7 | 79 | 79 | 1 | T03, T11, T14 |
| C0 | hf-qwen25-7b | simple_react | 1 | 17/24 | 0 | 0.09 (6/66) | 6 | 0 | 0 | 2 | 5 | 66 | 66 | 1 | T03, T05, T06, T07, T14, T20, T24 |
| C0 | ollama-llama31-8b | multi_action | 1 | 17/24 | 0 | 0.05 (5/97) | 5 | 0 | 0 | 1 | 15 | 97 | 97 | 3 | T01, T03, T06, T08, T12, T20, T21 |
| C0 | ollama-llama31-8b | react | 1 | 18/24 | 0 | 0.00 (0/89) | 0 | 0 | 0 | 0 | 7 | 89 | 89 | 1 | T03, T04, T07, T11, T20, T21 |
| C0 | ollama-llama31-8b | simple_react | 1 | 19/24 | 0 | 0.05 (5/106) | 5 | 0 | 0 | 2 | 10 | 106 | 106 | 1 | T03, T19, T20, T21, T22 |
| C0 | ollama-qwen25-14b | multi_action | 1 | 22/24 | 0 | 0.02 (1/59) | 1 | 0 | 0 | 0 | 5 | 59 | 59 | 3 | T03, T23 |
| C0 | ollama-qwen25-14b | react | 1 | 23/24 | 0 | 0.00 (0/71) | 0 | 0 | 0 | 0 | 3 | 71 | 71 | 1 | T03 |
| C0 | ollama-qwen25-14b | simple_react | 1 | 22/24 | 0 | 0.11 (8/76) | 8 | 0 | 0 | 0 | 4 | 76 | 76 | 1 | T03, T16 |

The Ollama rows of this table come from a run whose Ollama residency was not logged (RESIDENCY-UNVERIFIED); they are not evidence. The S1 pair re-measured on clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
