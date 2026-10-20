<!-- <NOT_REVIEWED> -->
# Grid summary

A cell run more than once is shown by its worse repetition. Gaps are tasks that ended on an operational provider failure (rate limit, timeout, connection, server error, quota, auth, open circuit); they are excluded from every other column. A cell with more than 3 gaps is incomplete.

| condition | route | planner | reps | success | gaps | first-attempt parse failure rate | parse retries | truncated | repaired | refused | tool errors | steps | calls | batch sizes (max) | failed tasks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | gemini-flash | multi_action | 2 | 0/24 | 0 | 0.00 (0/48) | 0 | 0 | 0 | 0 | 3 | 48 | 48 | 3 | T01, T02, T03, T04, T05, T06, T07, T08, T09, T10, T11, T12, T13, T14, T15, T16, T17, T18, T19, T20, T21, T22, T23, T24 |
| C0 | gemini-flash | react | 2 | 0/24 | 0 | 0.00 (0/48) | 0 | 0 | 0 | 0 | 3 | 48 | 48 | 1 | T01, T02, T03, T04, T05, T06, T07, T08, T09, T10, T11, T12, T13, T14, T15, T16, T17, T18, T19, T20, T21, T22, T23, T24 |
| C0 | gemini-flash | simple_react | 2 | 24/24 | 0 | 0.01 (1/68) | 1 | 0 | 0 | 0 | 4 | 68 | 68 | 1 | - |
| C0 | hf-gemma3-12b | multi_action | 1 | 0/24 | 0 | 0.33 (24/72) | 24 | 0 | 0 | 0 | 3 | 72 | 72 | 3 | T01, T02, T03, T04, T05, T06, T07, T08, T09, T10, T11, T12, T13, T14, T15, T16, T17, T18, T19, T20, T21, T22, T23, T24 |
| C0 | hf-gemma3-12b | react | 1 | 0/24 | 0 | 0.33 (24/72) | 24 | 0 | 0 | 0 | 2 | 72 | 72 | 1 | T01, T02, T03, T04, T05, T06, T07, T08, T09, T10, T11, T12, T13, T14, T15, T16, T17, T18, T19, T20, T21, T22, T23, T24 |
| C0 | hf-gemma3-12b | simple_react | 1 | 0/24 | 0 | 0.36 (27/75) | 27 | 0 | 0 | 0 | 3 | 75 | 75 | 1 | T01, T02, T03, T04, T05, T06, T07, T08, T09, T10, T11, T12, T13, T14, T15, T16, T17, T18, T19, T20, T21, T22, T23, T24 |
| C0 | hf-qwen25-14b | multi_action | 1 | 23/24 | 0 | 0.02 (1/62) | 1 | 0 | 0 | 0 | 7 | 62 | 62 | 3 | T03 |
| C0 | hf-qwen25-14b | react | 1 | 23/24 | 0 | 0.00 (0/68) | 0 | 0 | 0 | 0 | 3 | 68 | 68 | 1 | T03 |
| C0 | hf-qwen25-14b | simple_react | 1 | 22/24 | 0 | 0.12 (10/83) | 10 | 0 | 0 | 0 | 11 | 83 | 83 | 1 | T03, T22 |
| C0 | hf-qwen25-7b | multi_action | 1 | 20/24 | 0 | 0.09 (6/68) | 6 | 0 | 0 | 0 | 12 | 68 | 68 | 3 | T07, T08, T09, T14 |
| C0 | hf-qwen25-7b | react | 1 | 21/24 | 0 | 0.07 (5/72) | 5 | 0 | 0 | 0 | 4 | 72 | 72 | 1 | T01, T03, T14 |
| C0 | hf-qwen25-7b | simple_react | 1 | 16/24 | 0 | 0.08 (6/74) | 6 | 0 | 0 | 1 | 5 | 74 | 74 | 1 | T03, T06, T07, T09, T14, T16, T19, T20 |
| C0 | ollama-llama31-8b | multi_action | 1 | 14/24 | 0 | 0.07 (7/106) | 7 | 0 | 0 | 0 | 34 | 106 | 106 | 7 | T01, T03, T05, T10, T12, T14, T17, T20, T21, T24 |
| C0 | ollama-llama31-8b | react | 1 | 16/24 | 0 | 0.00 (0/74) | 0 | 0 | 0 | 0 | 8 | 74 | 74 | 1 | T03, T04, T07, T12, T13, T14, T20, T22 |
| C0 | ollama-llama31-8b | simple_react | 1 | 15/24 | 0 | 0.05 (4/80) | 4 | 0 | 0 | 0 | 6 | 80 | 80 | 1 | T01, T03, T15, T16, T19, T20, T21, T22, T24 |
| C0 | ollama-qwen25-14b | multi_action | 1 | 20/24 | 0 | 0.02 (1/59) | 1 | 0 | 0 | 0 | 5 | 59 | 59 | 3 | T03, T16, T20, T23 |
| C0 | ollama-qwen25-14b | react | 1 | 21/24 | 0 | 0.00 (0/76) | 0 | 0 | 0 | 12 | 3 | 76 | 76 | 1 | T03, T07, T20 |
| C0 | ollama-qwen25-14b | simple_react | 1 | 23/24 | 0 | 0.09 (8/86) | 8 | 0 | 0 | 0 | 4 | 86 | 86 | 1 | T20 |

The Ollama rows of this table come from a run whose Ollama residency was not logged (RESIDENCY-UNVERIFIED); they are not evidence. The S1 pair re-measured on clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
