# <NOT_REVIEWED>
"""Fixed text the agent gives the model about tool calls and contributed context.

The text for a call whose result the model cannot use, the text for a call
whose result the input screen withheld, the text for a context provider's
message the input screen withheld, and the note for a call that repeats an
earlier call of the task with the same result.
"""

from typing import Sequence

from fairlib.core.message import quoted_tool_name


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


def withheld_tool_observation(tool_name: str) -> str:
    """Return the observation for a tool call whose result the input screen withheld.

    The call reached its tool, so the text says it ran and any effect it had
    stands; it is not a refusal, and the same call is not refused again. The
    result itself is not shown, and neither is the screen's reason. A loop
    that screens an observation through ToolExecutor.screen_text gives the
    model this text on a rejection.
    """
    return (
        f"The call to tool '{tool_name}' ran, but its result is withheld: it holds "
        "text the security screen does not allow."
    )


def withheld_context(provider_id: str) -> str:
    """Return the text that stands for a context provider's message the input screen withheld.

    The message itself is not shown, and neither is the screen's reason. A
    loop that screens a contribution through ToolExecutor.screen_text gives
    the model this text, stamped Provenance.CONTEXT, on a rejection.
    """
    return (
        f"Context from '{provider_id}' for this request is withheld: it holds "
        "text the security screen does not allow."
    )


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


def repeated_call_note(tool_names: Sequence[str]) -> str:
    """Return the note for a turn whose calls repeat earlier calls of the task.

    A repeated call is one whose tool, input and result equal a call made
    earlier in the same run. The note holds one fixed sentence per repeated
    call, in call order, one per line, so a model reading it sees that the
    call and its result are not new. The tool's own observation is never
    changed; the note is its own turn. Each name is written as
    quoted_tool_name writes it, since a name the registry did not resolve is
    model text.
    """
    return "\n".join(
        f"Your call to {quoted_tool_name(name)} with this same input was "
        "already made earlier in this task, and it gave this same result."
        for name in tool_names
    )
