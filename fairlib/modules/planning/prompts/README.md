# Planner prompt files

Each JSON file here is the default prompt content for one fairlib text
planner, in the prompt-store format (`fairlib.core.prompts.store`):

| File | Planner |
|---|---|
| `react_planner.json` | `ReActPlanner` (strict JSON, powerful models) |
| `simple_react_planner.json` | `SimpleReActPlanner` (key-value, small/local models) |
| `multi_action_planner.json` | `MultiActionReActPlanner` (JSON, N actions per turn) |
| `manager_planner.json` | `ManagerPlanner` (delegation) |

The keys map 1:1 to `PromptBuilder` fields:

- `role_definition` - who the agent is, one string
- `format_instructions` - list of instruction blocks (reasoning workflow, style)
- `examples` - list of worked examples the model imitates
- `tool_instructions` / `worker_instructions` - fixed catalog lines (usually
  empty here; the live tool/worker catalog is rendered from the registry at
  build time)
- `fairlib_version` - provenance stamp of the release that generated the file;
  ignored by the loader

To see the COMPLETE prompt a planner sends - these files plus the mandatory
format instructions plus the rendered tool or worker catalog - call
`planner.render_system_prompt()`. The byte-pinned reference renders live
under `tests/modules/planning/snapshots/`.

## What is deliberately NOT in these files

Each planner's MANDATORY format instructions (the response-format contract its
parser depends on) live in code, in the planner's `_mandatory_instructions`
method, and are merged ahead of any builder content on every build - for these
defaults and for your custom prompts alike. That split is the safety boundary:
everything in these files can be rewritten freely without breaking parsing;
the parser contract cannot be customized away.

## Writing your own

1. Get a starting file and edit the text (keep the JSON shape). With a repo
   checkout, copy a shipped file from this directory. With an installed
   fairlib (pip), export the default from a constructed planner instead -
   site-packages may be zipped or read-only:

   ```python
   from fairlib.core.prompts import save_builder

   save_builder(planner.prompt_builder, "my_prompts.json")
   ```
2. Load it:

```python
from fairlib.core.prompts import load_builder

planner.prompt_builder = load_builder("my_prompts.json")
```

Or hand it to the planner at construction, the recommended shape for
applications: `SimpleReActPlanner(llm, registry, prompt_builder=load_builder(
"my_prompts.json"))`. `demos/demo_agent_config_export_load.py` opens with the
two equivalent ways to create the content - programmatically in Python and
from a committed file - and proves they load identically.

Assigning through the property also invalidates the planner's prepared-prompt
cache, so the change takes effect on the next plan call. To start from a
running agent's current prompts instead, `save_builder(planner.prompt_builder,
"my_prompts.json")`, edit, and load it back - or hot-reload a full agent
config with `fairlib.utils.config_manager.load_prompts_into_agent`. The same
schema is what `fair_prompt_optimizer` reads and writes, so optimized prompts
flow back in through the identical path.

Snapshot tests under `tests/modules/planning/snapshots/` pin the exact bytes
these defaults render to; if you change a shipped file, those tests will show
you the full prompt diff.

Forward-compatibility note: before v1.0.0, `format_instructions` entries may
gain optional names (so single instructions can be overridden or targeted by
per-model overlays). Files in today's shape - plain strings - will keep
loading unchanged.
