# <NOT_REVIEWED>
# tests/utils/test_response_pool.py
"""ResponsePool cycles its templates in order and carries its cursor as state."""

from fairlib.utils.response_pool import ResponsePool


def test_response_pool_cycles_deterministically_and_renders():
    pool = ResponsePool(["First {name}", "Second {name}"])

    assert pool.render(name="A") == "First A"
    assert pool.render(name="B") == "Second B"
    assert pool.render(name="C") == "First C"

    state = pool.state()
    other = ResponsePool(["First {name}", "Second {name}"])
    other.load_state(state)
    assert other.render(name="D") == pool.render(name="D")
