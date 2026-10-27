# <NOT_REVIEWED>
"""What a tool failure shows the model when its bounded run reached a bound."""

from fairlib.core.errors import ResourceExhaustedError
from fairlib.core.sandbox import Bound


def test_the_observation_prints_the_partial_output():
    error = ResourceExhaustedError(
        "Tool 't' raised: the wall",
        bound=Bound.WALL,
        limit=1.0,
        tool_name="t",
        stdout="the partial answer",
        stderr="a warning line",
    )
    text = error.render_observation()
    assert "the partial answer" in text
    assert "a warning line" in text
    assert "the partial answer" not in str(error)


def test_a_rejection_keeps_the_observation_and_says_the_change_stands():
    from fairlib.core.tool_observations import rejected_tool_observation

    text = rejected_tool_observation(
        "edit_file", "Edited settings.json (147 bytes)", "the port must be 80"
    )
    assert text == (
        "Edited settings.json (147 bytes)\n\n"
        "Verification failed: tool 'edit_file' ran, and any change it made "
        "stands, but the application rejected its result.\n"
        "Reason: the port must be 80\n"
        "Undo or correct it with another tool call before you answer; the "
        "rejected result is not an answer."
    )
