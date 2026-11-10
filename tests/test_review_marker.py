# <NOT_REVIEWED>
# tests/test_review_marker.py
"""The helper byte pins read a file through, and the row that retires it."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pytest

from tests.modules.planning import test_planner_prompt_snapshots as snapshots
from tests.review_marker import without_review_marker

ROOT = Path(__file__).resolve().parents[1]
TOKENS = ("NOT_REVIEWED", "REVIEWED_APPROVED", "NEEDS_WORK", "DELETE")
FIXTURES = ROOT / "fairlib" / "evaluation" / "fixtures"


def _hash_marker(token: str = "NOT_REVIEWED") -> str:
    return "# <" + token + ">\n"


def _html_marker(token: str = "NOT_REVIEWED") -> str:
    return "<!-- <" + token + "> -->\n"


def _pinned_files() -> List[Path]:
    """Every file a byte pin reads through the helper."""
    data = FIXTURES / "data"
    return [
        *(data / name for name in ("x.csv", "y.csv", "z.csv", "prices.csv")),
        data / "words.txt",
        *sorted((FIXTURES / "logs").glob("*.log")),
        *sorted((ROOT / "tests/modules/planning/snapshots").glob("*.txt")),
        ROOT / "build-constraints.txt",
        ROOT / "CODE_OF_CONDUCT.md",
        ROOT / "LICENSE.md",
        ROOT / "tests" / "raw_exception_exemptions.txt",
    ]


def _files_holding_a_marker(paths: Iterable[Path]) -> List[Path]:
    return [
        path
        for path in paths
        if (text := path.read_text(encoding="utf-8")) != without_review_marker(text)
    ]


@pytest.mark.parametrize("token", TOKENS)
@pytest.mark.parametrize("marker", (_hash_marker, _html_marker))
def test_a_marker_on_line_one_is_removed(marker, token: str) -> None:
    assert without_review_marker(marker(token) + "body\n") == "body\n"
    assert without_review_marker(marker(token)) == ""


@pytest.mark.parametrize(
    "text",
    (
        "",
        "body\n",
        "body\n" + _hash_marker(),
        "body\n" + _html_marker(),
        "\n" + _hash_marker(),
        _hash_marker().rstrip("\n"),
        _html_marker().rstrip("\n"),
        _hash_marker().rstrip("\n") + " and more\n",
        _html_marker().rstrip("\n") + " and more\n",
        _hash_marker().rstrip("\n") + "\r\n",
        " " + _hash_marker(),
        "# " + _html_marker(),
        _hash_marker("REVIEWED"),
        _html_marker("REVIEWED"),
        _hash_marker("not_reviewed"),
        "<!-- " + _hash_marker().removeprefix("# "),
    ),
    ids=(
        "empty",
        "no_marker",
        "hash_marker_on_line_two",
        "html_marker_on_line_two",
        "blank_line_one",
        "hash_marker_without_a_newline",
        "html_marker_without_a_newline",
        "hash_marker_with_trailing_text",
        "html_marker_with_trailing_text",
        "carriage_return",
        "leading_space",
        "both_syntaxes",
        "hash_unknown_token",
        "html_unknown_token",
        "lower_case_token",
        "unclosed_html",
    ),
)
def test_anything_else_comes_back_unchanged(text: str) -> None:
    assert without_review_marker(text) == text


@pytest.mark.parametrize(
    "first, second",
    (
        (_hash_marker(), _hash_marker()),
        (_html_marker(), _hash_marker("DELETE")),
    ),
)
def test_a_second_marker_stays(first: str, second: str) -> None:
    assert without_review_marker(first + second + "body\n") == second + "body\n"


def test_writing_a_snapshot_keeps_the_marker_line_it_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(snapshots, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(snapshots, "WRITE_MODE", True)
    (tmp_path / "held.txt").write_text(_html_marker("NEEDS_WORK") + "old\n")
    (tmp_path / "plain.txt").write_text("old\n")

    snapshots._check("held", "new\n")
    snapshots._check("plain", "new\n")
    snapshots._check("fresh", "new\n")

    assert (tmp_path / "held.txt").read_text() == _html_marker("NEEDS_WORK") + "new\n"
    assert (tmp_path / "plain.txt").read_text() == "new\n"
    assert (tmp_path / "fresh.txt").read_text() == "new\n"


def test_a_file_counts_as_holding_a_marker_only_on_line_one(tmp_path: Path) -> None:
    held = tmp_path / "held.txt"
    held.write_text(_hash_marker() + "body\n")
    plain = tmp_path / "plain.txt"
    plain.write_text("body\n" + _hash_marker())
    assert _files_holding_a_marker((held, plain)) == [held]


def test_the_pins_read_exact_bytes_again_once_the_markers_are_gone() -> None:
    assert _files_holding_a_marker(_pinned_files()), (
        "no pinned file holds a review marker, so the review device has ended: "
        "delete tests/review_marker.py, its calls in the byte pins, this test file "
        "and the -I in the qa-integrity recipe of the Makefile with its pin in "
        "tests/test_ci_policy.py, so that the pins read exact bytes again"
    )
