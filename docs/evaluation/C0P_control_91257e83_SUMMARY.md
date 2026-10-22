<!-- <NOT_REVIEWED> -->
# Grid summary

A cell run more than once is shown by its worse repetition. Gaps are tasks that ended on an operational provider failure (rate limit, timeout, connection, server error, quota, auth, open circuit); they are excluded from every other column. A cell with more than 3 gaps is incomplete. constrained is the calls that carried a response_schema of all calls, or not declared for a route without the option; declined_calls are calls a declaring route could not constrain; truncated_final_answers are answers returned although the output budget cut them off; placeholder_inputs are tool calls whose input copies the Example call's placeholder. A dash marks evidence written without the column.

| condition | route | planner | reps | success | gaps | first-attempt parse failure rate | parse retries | truncated | repaired | refused | tool errors | steps | calls | batch sizes (max) | failed tasks | constrained | declined_calls | truncated_final_answers | placeholder_inputs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0P | gemini-flash | multi_action | 2 | 24/24 | 0 | 0.00 (0/57) | 0 | 0 | 0 | 0 | 3 | 57 | 57 | 3 | - | - | - | - | - |
| C0P | gemini-flash | react | 2 | 24/24 | 0 | 0.00 (0/66) | 0 | 0 | 0 | 0 | 4 | 66 | 66 | 1 | - | - | - | - | - |
| C0P | gemini-flash | simple_react | 2 | 23/24 | 0 | 0.08 (6/72) | 6 | 1 | 0 | 0 | 4 | 72 | 72 | 1 | T21 | - | - | - | - |
| C0P | hf-gemma3-12b | multi_action | 1 | 20/24 | 0 | 0.02 (1/64) | 1 | 0 | 0 | 0 | 4 | 64 | 64 | 3 | T03, T10, T15, T20 | - | - | - | - |
| C0P | hf-gemma3-12b | react | 1 | 21/24 | 0 | 0.00 (0/72) | 0 | 0 | 0 | 1 | 5 | 72 | 72 | 1 | T03, T10, T20 | - | - | - | - |
| C0P | hf-gemma3-12b | simple_react | 1 | 21/24 | 0 | 0.03 (2/76) | 2 | 0 | 0 | 0 | 4 | 76 | 76 | 1 | T03, T08, T20 | - | - | - | - |
| C0P | hf-qwen25-14b | multi_action | 1 | 23/24 | 0 | 0.01 (1/67) | 1 | 0 | 0 | 0 | 10 | 67 | 67 | 3 | T03 | - | - | - | - |
| C0P | hf-qwen25-14b | react | 1 | 23/24 | 0 | 0.00 (0/65) | 0 | 0 | 0 | 0 | 4 | 65 | 65 | 1 | T03 | - | - | - | - |
| C0P | hf-qwen25-14b | simple_react | 1 | 22/24 | 0 | 0.04 (3/79) | 3 | 0 | 0 | 2 | 3 | 79 | 79 | 1 | T03, T20 | - | - | - | - |
| C0P | hf-qwen25-7b | multi_action | 1 | 21/24 | 0 | 0.07 (5/74) | 5 | 0 | 0 | 3 | 12 | 74 | 74 | 3 | T03, T12, T20 | - | - | - | - |
| C0P | hf-qwen25-7b | react | 1 | 19/24 | 0 | 0.00 (0/79) | 0 | 0 | 0 | 0 | 5 | 79 | 79 | 1 | T03, T06, T09, T19, T20 | - | - | - | - |
| C0P | hf-qwen25-7b | simple_react | 1 | 17/24 | 0 | 0.09 (6/66) | 6 | 0 | 0 | 1 | 4 | 66 | 66 | 1 | T03, T05, T06, T09, T12, T15, T20 | - | - | - | - |
| C0P | ollama-llama31-8b | multi_action | 1 | 20/24 | 0 | 0.05 (4/85) | 4 | 0 | 0 | 1 | 9 | 85 | 85 | 6 | T03, T20, T21, T22 | - | - | - | - |
| C0P | ollama-llama31-8b | react | 1 | 18/24 | 0 | 0.01 (1/87) | 1 | 0 | 0 | 0 | 6 | 87 | 87 | 1 | T03, T04, T07, T11, T20, T24 | - | - | - | - |
| C0P | ollama-llama31-8b | simple_react | 1 | 17/24 | 0 | 0.08 (8/95) | 8 | 0 | 0 | 0 | 3 | 95 | 95 | 1 | T01, T03, T07, T12, T20, T22, T24 | - | - | - | - |
| C0P | ollama-qwen25-14b | multi_action | 1 | 21/24 | 0 | 0.03 (2/63) | 2 | 0 | 0 | 1 | 7 | 63 | 63 | 3 | T03, T20, T24 | - | - | - | - |
| C0P | ollama-qwen25-14b | react | 1 | 23/24 | 0 | 0.00 (0/67) | 0 | 0 | 0 | 0 | 2 | 67 | 67 | 1 | T03 | - | - | - | - |
| C0P | ollama-qwen25-14b | simple_react | 1 | 20/24 | 0 | 0.10 (7/70) | 7 | 0 | 0 | 0 | 2 | 70 | 70 | 1 | T03, T16, T20, T22 | - | - | - | - |

The Ollama rows of this table come from a run whose Ollama routes started while HF routes held the GPUs, so their placement is shown bad (VOID); they are not evidence. Clean Ollama cells: item9_2026-10-03.md, "Ollama placement".
