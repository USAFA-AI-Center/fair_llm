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
