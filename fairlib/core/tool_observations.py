# <NOT_REVIEWED>
"""Observation text for a tool call that has no result to show the model."""


def synthetic_tool_observation(tool_name: str, reason: str, *, dispatched: bool) -> str:
    """Return the observation for a tool call that produced no usable result.

    The text says whether the tool ran, why there is no result, that none
    exists, and that the model may not state one, so a model reading it
    reports the missing result instead of inventing one. dispatched is
    False when the tool never ran (a pre-tool veto) and True when it ran
    but its result is withheld or missing (a post-tool veto, an output
    that did not render). The caller bounds reason; the rest is fixed text.
    """
    if dispatched:
        head = f"Tool '{tool_name}' gave no result: {reason}."
    else:
        head = f"Tool '{tool_name}' did not run: {reason}."
    return f"{head} There is no result from it; do not state or guess one."
