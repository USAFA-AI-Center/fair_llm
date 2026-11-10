# <NOT_REVIEWED>
# tests/modules/security/secure_configuration_helpers.py
"""Test-tree copy of the documented default-deny agent builder.

Demos keep their own teaching copy; tests and doc pins use this module so
tests never import demos (chassis test.demo_dependency). The demo copy is
pinned by reading demos/security/demo_secure_configuration.py as text (not importing
it) and comparing its build_secure_agent body to this helper.
"""

from fairlib import (
    CapabilityBag,
    ChatModel,
    LocalWorkspace,
    ReActPlanner,
    SecurityManager,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
)


def build_secure_agent(
    llm: ChatModel,
    registry: ToolRegistry,
    *,
    grants: CapabilityBag = CapabilityBag(),
) -> SimpleAgent:
    """Enable capability enforcement with no grants unless explicitly supplied."""
    security = SecurityManager(LocalWorkspace(), capability_bag=grants)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, stream=False),
        tool_executor=ToolExecutor(registry, security_manager=security),
        max_steps=3,
    )


# Exact second python code fence on docs/SECURITY.md (narrow grant example).
# Keep in sync with that page; the pin test compares them byte-for-byte and
# also compile()/exec()s the fence against the live fairlib surface.
DOCUMENTED_NARROW_CONFIGURATION = """\
from pathlib import Path

from fairlib import ReadFileTool, ToolRegistry

root = Path("workspace").resolve()
registry = ToolRegistry()
registry.register_tool(ReadFileTool(root=root))
agent = build_secure_agent(
    llm,
    registry,
    grants=CapabilityBag.from_grants(
        tools=["read_file"],
        path_prefixes=[str(root / "public")],
        hosts=[],
        models=["approved-model"],
    ),
)
"""
