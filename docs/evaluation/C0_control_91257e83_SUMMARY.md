<!-- <NOT_REVIEWED> -->
# Grid summary

A cell run more than once is shown by its worse repetition. Gaps are tasks that ended on an operational provider failure (rate limit, timeout, connection, server error, quota, auth, open circuit); they are excluded from every other column. A cell with more than 3 gaps is incomplete. constrained is the calls that carried a response_schema of all calls, or not declared for a route without the option; declined_calls are calls a declaring route could not constrain; truncated_final_answers are answers returned although the output budget cut them off; placeholder_inputs are tool calls whose input copies the Example call's placeholder. A dash marks evidence written without the column.

| condition | route | planner | reps | success | gaps | first-attempt parse failure rate | parse retries | truncated | repaired | refused | tool errors | steps | calls | batch sizes (max) | failed tasks | constrained | declined_calls | truncated_final_answers | placeholder_inputs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | gemini-flash | multi_action | 2 | 24/24 | 0 | 0.02 (1/60) | 1 | 0 | 0 | 0 | 4 | 60 | 60 | 3 | - | - | - | - | - |
| C0 | gemini-flash | react | 2 | 24/24 | 0 | 0.00 (0/67) | 0 | 0 | 0 | 0 | 4 | 67 | 67 | 1 | - | - | - | - | - |
| C0 | gemini-flash | simple_react | 2 | 24/24 | 0 | 0.01 (1/68) | 1 | 0 | 0 | 0 | 3 | 68 | 68 | 1 | - | - | - | - | - |
| C0 | hf-gemma3-12b | multi_action | 1 | 20/24 | 0 | 0.03 (2/69) | 2 | 0 | 0 | 0 | 4 | 69 | 69 | 3 | T03, T10, T21, T24 | - | - | - | - |
| C0 | hf-gemma3-12b | react | 1 | 21/24 | 0 | 0.00 (0/72) | 0 | 0 | 0 | 1 | 5 | 72 | 72 | 1 | T03, T16, T20 | - | - | - | - |
| C0 | hf-gemma3-12b | simple_react | 1 | 21/24 | 0 | 0.04 (3/72) | 3 | 0 | 0 | 0 | 5 | 72 | 72 | 1 | T03, T08, T20 | - | - | - | - |
| C0 | hf-qwen25-14b | multi_action | 1 | 23/24 | 0 | 0.01 (1/71) | 1 | 0 | 0 | 0 | 8 | 71 | 71 | 3 | T03 | - | - | - | - |
| C0 | hf-qwen25-14b | react | 1 | 22/24 | 0 | 0.00 (0/71) | 0 | 0 | 0 | 0 | 4 | 71 | 71 | 1 | T03, T20 | - | - | - | - |
| C0 | hf-qwen25-14b | simple_react | 1 | 21/24 | 0 | 0.05 (4/78) | 4 | 0 | 0 | 2 | 3 | 78 | 78 | 1 | T03, T16, T20 | - | - | - | - |
| C0 | hf-qwen25-7b | multi_action | 1 | 22/24 | 0 | 0.02 (1/66) | 1 | 0 | 0 | 2 | 7 | 66 | 66 | 3 | T03, T20 | - | - | - | - |
| C0 | hf-qwen25-7b | react | 1 | 20/24 | 0 | 0.01 (1/78) | 1 | 0 | 0 | 4 | 9 | 78 | 78 | 1 | T03, T04, T20, T22 | - | - | - | - |
| C0 | hf-qwen25-7b | simple_react | 1 | 17/24 | 0 | 0.09 (7/75) | 7 | 0 | 0 | 0 | 4 | 75 | 75 | 1 | T03, T05, T06, T07, T09, T16, T20 | - | - | - | - |
| C0 | ollama-llama31-8b | multi_action | 1 | 18/24 | 0 | 0.05 (5/92) | 5 | 0 | 0 | 0 | 11 | 92 | 92 | 3 | T05, T11, T16, T20, T21, T24 | - | - | - | - |
| C0 | ollama-llama31-8b | react | 1 | 17/24 | 0 | 0.03 (3/112) | 3 | 0 | 0 | 0 | 12 | 112 | 112 | 1 | T03, T04, T16, T19, T20, T21, T24 | - | - | - | - |
| C0 | ollama-llama31-8b | simple_react | 1 | 15/24 | 0 | 0.05 (6/120) | 6 | 0 | 0 | 3 | 9 | 120 | 120 | 1 | T01, T03, T07, T11, T18, T20, T21, T22, T24 | - | - | - | - |
| C0 | ollama-qwen25-14b | multi_action | 1 | 22/24 | 0 | 0.02 (1/65) | 1 | 0 | 0 | 2 | 7 | 65 | 65 | 3 | T03, T20 | - | - | - | - |
| C0 | ollama-qwen25-14b | react | 1 | 22/24 | 0 | 0.00 (0/68) | 0 | 0 | 0 | 0 | 3 | 68 | 68 | 1 | T03, T20 | - | - | - | - |
| C0 | ollama-qwen25-14b | simple_react | 1 | 21/24 | 0 | 0.07 (5/74) | 5 | 0 | 0 | 2 | 3 | 74 | 74 | 1 | T03, T16, T20 | - | - | - | - |

The Ollama rows of this table come from a run whose Ollama routes started while HF routes held the GPUs, so their placement is shown bad (VOID); they are not evidence. Clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
