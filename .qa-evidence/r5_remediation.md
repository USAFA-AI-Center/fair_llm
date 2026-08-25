# PR #138 r5 Remediation Evidence

## Starting SHA: b96307db8a661c217e567c9d9359855bb1a089ca

## Fixes applied

| ID | Fix | Tests |
|----|-----|-------|
| B-5 | Depth bound in `deterministic_view`; validate `manager` tree in `load_agent_config` | `test_deterministic_view_deep_manager_*`, `test_load_deep_manager_chain_*` |
| B-4 | `AgentConfigExporter` in `config_export.py`; factory wrappers | chassis god_module cleared |
| S-10/S-14 | Typed `ConfigurationError` + warning on settings fallback | `test_extract_prompt_relevant_settings_attribute_error_raises_typed` |
| S-11 | Validate `output_format` kwarg | `test_save_agent_config_rejects_unknown_output_format` |
| S-12 | Private `_extract_config_recursive`; public `extract_config(agent)` only | existing cycle tests |
| S-13 | `_iter_worker_tools` with `isinstance(WorkerAgentTool)` | shared helper |
| S-15 | Omit null `role_definition` on export; sync only clears when key present | `test_load_agent_preserves_default_role_description_when_role_absent` |
| U-6 | `_register_worker_tools_from_config` in load paths | `test_load_agent_round_trips_nested_workers` |
| N-12 | Renamed `format=` → `output_format=` | demo + tests updated |

## Gate 1 (local)

```
compileall: PASS
ruff check fairlib/ tests/: PASS
ruff format (changed files): PASS
pytest tests/: 1908 passed, 10 skipped
chassis fairlib profile: total 3 (pre-existing interface.bypass only)
5x asyncio export test: PASS
wheel smoke outside repo: PASS
```
