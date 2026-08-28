"""Synthetic tool observation text for calls that were skipped or denied before dispatch."""


def synthetic_tool_observation(tool_name: str, reason: str) -> str:
    """Return the observation string that keeps call/result pairing intact when a tool never ran."""
    return (
        f"Tool '{tool_name}' did not complete successfully ({reason}). "
        "This synthetic result preserves the tool-call / tool-result pairing in history."
    )
