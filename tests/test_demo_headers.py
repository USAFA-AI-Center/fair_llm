# <NOT_REVIEWED>
# tests/test_demo_headers.py
"""Every demo opens with the same header, so a reader finds the same parts in each.

A runnable demo's module docstring is a one-line summary followed by the
sections Overview, Teaches, You will see, Prerequisites and Run, in that order.
A helper module that is not run on its own has the summary, Overview and Used
by, and no Run. Section headings sit at column 0 of the docstring and their
content is indented. Line 1 of a demo is its review marker, line 2 its path and
line 3 opens the docstring.

Each test below checks one rule on every file under demos/ and names the file
and the rule when it fails.
"""

import ast
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMOS_DIR = REPO_ROOT / "demos"

RUNNABLE_SECTIONS = (
    "Overview:",
    "Teaches:",
    "You will see:",
    "Prerequisites:",
    "Run:",
)
HELPER_SECTIONS = ("Overview:", "Used by:")
KNOWN_HEADINGS = frozenset(RUNNABLE_SECTIONS + HELPER_SECTIONS)

# Each allowed Prerequisites label with its place in the order. Model and
# Models share a place: a demo names one model or several.
PREREQUISITE_ORDER = {
    "Packages": 0,
    "Hardware": 1,
    "Sandbox": 2,
    "Services": 3,
    "Keys": 4,
    "Model": 5,
    "Models": 5,
}

BULLET_PREFIX = "    - "
CONTINUATION_INDENT = " " * 8
CONTENT_INDENT = " " * 4


@dataclass(frozen=True)
class Header:
    """One demo's parsed module docstring.

    docstring_line is the source line the docstring opens on, or None when the
    module has no docstring. lines are the docstring's text lines, and
    sections maps each column-0 heading to the lines under it.
    """

    rel: str
    docstring_line: Optional[int]
    lines: Tuple[str, ...]
    headings: Tuple[str, ...]
    sections: Dict[str, Tuple[str, ...]]
    has_main_guard: bool


def _demo_files() -> List[Path]:
    """Every Python file under demos/, in a stable order."""
    return sorted(DEMOS_DIR.rglob("*.py"))


def _demo_ids() -> List[str]:
    return [path.relative_to(REPO_ROOT).as_posix() for path in _demo_files()]


def _is_main_guard(node: ast.stmt) -> bool:
    """True for a top-level if __name__ == "__main__" block."""
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    test = node.test
    if not (isinstance(test.left, ast.Name) and test.left.id == "__name__"):
        return False
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    right = test.comparators[0]
    return isinstance(right, ast.Constant) and right.value == "__main__"


@functools.lru_cache(maxsize=None)
def _header(rel: str) -> Header:
    """Parse the module docstring of the demo at rel into its sections."""
    source = (REPO_ROOT / rel).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel)
    has_main_guard = any(_is_main_guard(node) for node in tree.body)
    first = tree.body[0] if tree.body else None
    if not (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return Header(rel, None, (), (), {}, has_main_guard)
    text = first.value.value
    if text.startswith("\n"):
        text = text[1:]
    lines = tuple(text.rstrip().split("\n"))
    headings: List[str] = []
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for line in lines[1:]:
        if line in KNOWN_HEADINGS:
            current = line
            headings.append(line)
            sections.setdefault(line, [])
        elif current is not None:
            sections[current].append(line)
    return Header(
        rel,
        first.lineno,
        lines,
        tuple(headings),
        {name: tuple(body) for name, body in sections.items()},
        has_main_guard,
    )


def _bullets(body: Tuple[str, ...]) -> List[List[str]]:
    """Group a section's lines into bullets: a bullet line and its wrapped lines.

    Lines before the first bullet are returned as their own group, so a caller
    can report them.
    """
    groups: List[List[str]] = []
    for line in body:
        if not line.strip():
            continue
        if line.startswith(BULLET_PREFIX) or not groups:
            groups.append([line])
        else:
            groups[-1].append(line)
    return groups


def _is_runnable(header: Header) -> bool:
    return header.headings == RUNNABLE_SECTIONS


def test_demos_are_found():
    """The demos folder holds the files the checks below run over."""
    assert _demo_files(), f"no Python files found under {DEMOS_DIR}"


@pytest.mark.parametrize("rel", _demo_ids())
def test_line_three_opens_the_module_docstring(rel):
    """The docstring exists and opens right under the marker and path lines."""
    header = _header(rel)
    assert header.docstring_line is not None, f"{rel}: has no module docstring"
    assert header.docstring_line == 3, (
        f"{rel}: the module docstring opens on line {header.docstring_line}, "
        "not line 3; nothing may sit between the path comment and the docstring"
    )


@pytest.mark.parametrize("rel", _demo_ids())
def test_the_first_docstring_line_is_a_one_line_summary(rel):
    """The summary is one unindented line followed by a blank line."""
    header = _header(rel)
    assert header.lines, f"{rel}: has no module docstring"
    summary = header.lines[0]
    assert summary.strip(), f"{rel}: the docstring's first line is empty"
    assert summary == summary.lstrip(), (
        f"{rel}: the summary line is indented: {summary!r}"
    )
    assert summary not in KNOWN_HEADINGS, (
        f"{rel}: the docstring starts with the heading {summary!r}, not a summary"
    )
    assert len(header.lines) == 1 or not header.lines[1].strip(), (
        f"{rel}: the summary is not one line; it runs on to {header.lines[1]!r}"
    )


@pytest.mark.parametrize("rel", _demo_ids())
def test_section_content_is_indented(rel):
    """After the summary, every column-0 line is a known section heading."""
    header = _header(rel)
    stray = [
        line
        for line in header.lines[1:]
        if line.strip()
        and line not in KNOWN_HEADINGS
        and not line.startswith(CONTENT_INDENT)
    ]
    assert not stray, (
        f"{rel}: lines outside a heading are not indented 4 spaces "
        f"(a misspelled heading reads this way): {stray}"
    )


@pytest.mark.parametrize("rel", _demo_ids())
def test_the_sections_are_the_runnable_or_the_helper_sequence(rel):
    """The headings are exactly one of the two approved sequences."""
    header = _header(rel)
    assert header.headings in (RUNNABLE_SECTIONS, HELPER_SECTIONS), (
        f"{rel}: the section headings are {list(header.headings)}; a runnable "
        f"demo has {list(RUNNABLE_SECTIONS)} and a helper module has "
        f"{list(HELPER_SECTIONS)}"
    )


@pytest.mark.parametrize("rel", _demo_ids())
def test_a_file_without_a_main_guard_is_a_helper(rel):
    """A module that cannot run on its own carries the helper sections."""
    header = _header(rel)
    if header.has_main_guard:
        return
    assert header.headings == HELPER_SECTIONS, (
        f'{rel}: has no if __name__ == "__main__" block, so it is a helper and '
        f"its headings must be {list(HELPER_SECTIONS)}, not {list(header.headings)}"
    )


@pytest.mark.parametrize("rel", _demo_ids())
def test_run_names_the_file_itself(rel):
    """The Run command of a runnable demo is python on that demo's own path."""
    header = _header(rel)
    if not _is_runnable(header):
        return
    commands = [line.strip() for line in header.sections["Run:"] if line.strip()]
    assert commands, f"{rel}: the Run section is empty"
    expected = f"python {rel}"
    command = commands[0]
    assert command == expected or command.startswith(expected + " "), (
        f"{rel}: the Run command is {command!r}; it must be {expected!r}, "
        "plus any required flags"
    )


@pytest.mark.parametrize("rel", _demo_ids())
def test_prerequisite_labels_are_allowed_and_in_order(rel):
    """Prerequisites bullets use only the allowed labels, in the allowed order."""
    header = _header(rel)
    if not _is_runnable(header):
        return
    labels = []
    for bullet in _bullets(header.sections["Prerequisites:"]):
        first = bullet[0]
        assert first.startswith(BULLET_PREFIX) and ": " in first, (
            f"{rel}: the Prerequisites line {first!r} is not a "
            "'    - Label: text' bullet"
        )
        label = first[len(BULLET_PREFIX) :].split(": ", 1)[0]
        assert label in PREREQUISITE_ORDER, (
            f"{rel}: the Prerequisites label {label!r} is not one of "
            f"{list(PREREQUISITE_ORDER)}"
        )
        labels.append(label)
    places = [PREREQUISITE_ORDER[label] for label in labels]
    assert places == sorted(set(places)) and len(places) == len(set(places)), (
        f"{rel}: the Prerequisites labels {labels} are repeated or out of order; "
        f"the order is {list(PREREQUISITE_ORDER)}"
    )


@pytest.mark.parametrize("rel", _demo_ids())
def test_packages_starts_with_pip_install(rel):
    """The first Prerequisites bullet is Packages, and it is a pip install line."""
    header = _header(rel)
    if not _is_runnable(header):
        return
    bullets = _bullets(header.sections["Prerequisites:"])
    assert bullets, f"{rel}: the Prerequisites section is empty"
    prefix = BULLET_PREFIX + "Packages: "
    assert bullets[0][0].startswith(prefix), (
        f"{rel}: the first Prerequisites bullet is {bullets[0][0]!r}, not Packages"
    )
    packages = bullets[0][0][len(prefix) :]
    assert packages.startswith("pip install "), (
        f"{rel}: Packages reads {packages!r}; it must start with 'pip install'"
    )


@pytest.mark.parametrize("rel", _demo_ids())
@pytest.mark.parametrize("section", ["Teaches:", "Prerequisites:"])
def test_bullets_are_wrapped_at_eight_spaces_and_end_without_a_period(rel, section):
    """Teaches and Prerequisites bullets wrap at 8 spaces and end with no period."""
    header = _header(rel)
    if not _is_runnable(header):
        return
    for bullet in _bullets(header.sections[section]):
        assert bullet[0].startswith(BULLET_PREFIX), (
            f"{rel}: {section} holds {bullet[0]!r}, which is not a "
            "'    - Label: text' bullet"
        )
        for wrapped in bullet[1:]:
            assert wrapped.startswith(CONTINUATION_INDENT), (
                f"{rel}: a wrapped {section} line is not indented 8 spaces: {wrapped!r}"
            )
        assert not bullet[-1].rstrip().endswith("."), (
            f"{rel}: the {section} bullet {bullet[0].strip()!r} ends with a period"
        )
