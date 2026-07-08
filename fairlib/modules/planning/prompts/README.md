# Planner prompt files

Each JSON file here is the default prompt content for one fairlib text
planner, in the prompt-store format (`fairlib.core.prompts.store`).

A scoping note before the details: you do not author prompts in this format.
Prompts are written in Python - construct a `PromptBuilder`, set its fields,
hand it to the planner at construction (`SimpleReActPlanner(llm, registry,
prompt_builder=builder)`). The JSON format is the SERIALIZATION layer: it is
how these shipped defaults live as readable data instead of string literals
in planner classes, how agent configs export and load
(`fairlib.modules.agent.config_manager`), and how optimized prompts flow back from
`fair_prompt_optimizer`. The files table:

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

## Customizing a planner's prompts

Write the content in Python and inject it at construction:

```python
from fairlib.core.prompts import PromptBuilder
from fairlib.core.prompts.items import Example, FormatInstruction, RoleDefinition

builder = PromptBuilder()
builder.role_definition = RoleDefinition("You are ...")
builder.format_instructions.append(FormatInstruction("When solving ..."))
builder.examples.append(Example("User: ...\nThought: ..."))

planner = SimpleReActPlanner(llm, registry, prompt_builder=builder)
```

That is the whole authoring story. `demos/demo_agent_config_export_load.py`
builds a working agent this way.

## When the files come in

The prompt-store functions round-trip a `PromptBuilder` through the JSON
format when prompt content needs to move as data rather than code:

- Export a running planner's content to edit or share:
  `save_builder(planner.prompt_builder, "my_prompts.json")` (also the way to
  get a starting file on a pip install, where site-packages may be zipped or
  read-only; with a repo checkout, copying a shipped file works too).
- Bring a file back: `planner.prompt_builder = load_builder("my_prompts.json")`.
  Assignment through the property invalidates the planner's prepared-prompt
  cache, so the change takes effect on the next plan call - mid-session
  hot-swap, no reconstruction.
- Full agent configs (prompts included) export and hot-reload through
  `fairlib.modules.agent.config_manager`; the same schema is what
  `fair_prompt_optimizer` reads and writes, so optimized prompts flow back
  in through the identical path.

Snapshot tests under `tests/modules/planning/snapshots/` pin the exact bytes
these defaults render to; if you change a shipped file, those tests will show
you the full prompt diff.

Forward-compatibility note: before v1.0.0, `format_instructions` entries may
gain optional names (so single instructions can be overridden or targeted by
per-model overlays). Files in today's shape - plain strings - will keep
loading unchanged.
