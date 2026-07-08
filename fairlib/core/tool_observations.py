"""Format synthetic tool observations when dispatch is skipped or denied.

Stateless string transforms stay as module functions (see core/prompts/schema_render).
"""


def synthetic_tool_observation(tool_name: str, reason: str) -> str:
    """Return a stable observation string for a tool call that did not produce a real result."""
    return (
        f"Tool '{tool_name}' did not complete successfully ({reason}). "
        "This synthetic result preserves the tool-call / tool-result pairing in history."
    )
