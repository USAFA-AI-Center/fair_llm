# <NOT_REVIEWED>
# tests/core/test_link_loop_refusal.py
"""resolved_unless_looped answers None for a link loop on every Python."""

from pathlib import Path

import pytest

from fairlib.core.safe_files import resolved_unless_looped


def _two_links(root: Path) -> str:
    (root / "first").symlink_to(root / "second")
    (root / "second").symlink_to(root / "first")
    return "first"


def test_the_helper_answers_none_for_a_link_loop(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    assert resolved_unless_looped(root / _two_links(root)) is None


def test_a_loop_formed_after_the_look_is_none_as_well(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Below Python 3.13 resolve raises RuntimeError on a loop, and an agent's
    # own tools can form one between the look and the resolve.
    def raises_like_an_older_python(self: Path, strict: bool = False) -> Path:
        raise RuntimeError(f"Symlink loop from {str(self)!r}")

    monkeypatch.setattr(Path, "resolve", raises_like_an_older_python)
    assert resolved_unless_looped(tmp_path / "file.txt") is None
