# docs/gen_reference.py
"""Add the API reference pages for the names fairlib exports.

MkDocs runs this hook during the site build. It reads fairlib.__all__ with
griffe, so no optional extra has to be installed. Each name goes to the first
group that holds the module fairlib imports it from. The hook adds one page per
group under reference/, and mkdocstrings renders the docstrings on each page.
"""

from collections import defaultdict

import griffe
from mkdocs.config.defaults import MkDocsConfig
from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File, Files

# Each page slug maps to its title and the module prefixes under fairlib it holds.
GROUPS = {
    "interfaces": ("Interfaces", ("core.interfaces",)),
    "agents": (
        "Agents and planner",
        ("modules.agent", "modules.planning", "core.agent_config", "core.lifecycle"),
    ),
    "prompts": ("Prompts", ("core.prompts",)),
    "tools": (
        "Tools and MCP",
        ("modules.action", "modules.mcp", "core.mcp_specs", "core.tool_"),
    ),
    "models": (
        "Models",
        ("modules.mal", "core.chat_model", "core.model_events", "core.generation"),
    ),
    "usage": ("Usage and cost", ("core.budget", "core.file_cost_ledger")),
    "memory": (
        "Memory and retrieval",
        ("modules.memory", "core.grounding", "core.metadata", "core.vector"),
    ),
    "sessions": ("Sessions", ("core.session", "core.file_session", "core.sqlite")),
    "events": ("Events and traces", ("core.events", "core.event_bus", "core.trace")),
    "errors": ("Errors", ("core.errors", "core.optional_deps")),
    "security": (
        "Security",
        (
            "modules.security",
            "core.security_manager",
            "core.sandbox",
            "core.managed_workspace",
            "core.authorization",
            "core.capability_bag",
            "core.bounded_dispatch",
        ),
    ),
    "orchestration": (
        "Orchestration and communication",
        ("modules.orchestration", "modules.communication", "core.work_queue"),
    ),
    "types": ("Messages and types", ("core.message", "core.types")),
    "configuration": ("Configuration", ("core.config", "core.version")),
    "conformance": ("Conformance", ("conformance",)),
    "evaluation": ("Evaluation", ("evaluation",)),
    "utilities": ("Utilities", ("utils", "core.persistence")),
}


def on_files(files: Files, config: MkDocsConfig) -> Files:
    """Add one reference page per group to the files of the site."""
    fairlib = griffe.load("fairlib", resolve_aliases=False)
    pages: defaultdict[str, list[str]] = defaultdict(list)
    for name in fairlib.exports:
        path = fairlib[str(name)].target_path
        module = path.removeprefix("fairlib.").rpartition(".")[0]
        groups = (slug for slug, (_, mods) in GROUPS.items() if module.startswith(mods))
        slug = next(groups, None)
        if slug is None:
            raise PluginError(f"docs/gen_reference.py: no group holds fairlib.{module}")
        pages[slug].append(path)
    for slug, (title, _) in GROUPS.items():
        content = f"# {title}\n\nEvery name on this page imports from `fairlib`.\n"
        content += "".join(f"\n::: {path}\n" for path in pages[slug])
        files.append(File.generated(config, f"reference/{slug}.md", content=content))
    return files
