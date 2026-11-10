# <NOT_REVIEWED>
# tests/core/test_identity_marks.py
"""Objects marked by identity while they live."""

from __future__ import annotations

import gc
import weakref

from fairlib.core._identity_marks import IdentityMarks
from fairlib.core.errors import ConfigurationError


def test_a_marked_object_is_held_and_an_equal_one_is_not() -> None:
    marks = IdentityMarks()
    marked = ConfigurationError("refused")
    marks.mark(marked)
    assert marks.holds(marked)
    assert not marks.holds(ConfigurationError("refused"))
    assert not marks.holds(None)


def test_a_mark_leaves_when_its_object_is_collected() -> None:
    marks = IdentityMarks()
    for _ in range(50):
        marks.mark(ConfigurationError("refused"))
    gc.collect()
    assert len(marks) == 0


def test_a_mark_does_not_keep_its_object_alive() -> None:
    marks = IdentityMarks()
    marked = ConfigurationError("refused")
    marks.mark(marked)
    alive = weakref.ref(marked)
    del marked
    gc.collect()
    assert alive() is None
    assert len(marks) == 0
