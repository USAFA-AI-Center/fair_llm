# <NOT_REVIEWED>
"""Fixed observation text for a tool call whose result the model cannot use."""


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


def rejected_tool_observation(tool_name: str, observation: str, feedback: str) -> str:
    """Return the observation for a tool call whose result the application rejected.

    The tool's own observation comes first, then text saying the tool ran
    and any change it made stands, that the application rejected its
    result and why, and that the model undoes or corrects it with another
    tool call before it answers, because the rejected result is not an
    answer. A model reading it neither redoes a change that took effect nor
    reports the rejected result. The caller bounds feedback; the rest is
    fixed text.
    """
    return (
        f"{observation}\n\n"
        f"Verification failed: tool '{tool_name}' ran, and any change it made "
        "stands, but the application rejected its result.\n"
        f"Reason: {feedback}\n"
        "Undo or correct it with another tool call before you answer; the "
        "rejected result is not an answer."
    )
