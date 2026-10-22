# <NOT_REVIEWED>
"""Shipped tool descriptions never name an input field the schema lacks.

A model copies what the description shows. The rendered catalog lists a
tool's real input fields and an example call; a description that names a
different field, or writes a command signature with placeholder argument
names, is copied as field names and every call then fails validation.

Two checks. Every shipped tool's description may name a field only as a
field the input schema declares ("the timeout field"). Placeholder
arguments inside a command string are values, not phrases, so no general
rule can tell them from real content (x, 0 and 2 are legitimate arguments);
the calculus tool, whose description shows command strings, is checked
against its own grammar instead: every command it shows is complete, uses
no name but its own variable, and computes.
"""

import ast
import re
from typing import Iterator, List

import pytest

from fairlib.modules.action.tools.advanced_calculus_tool import (
    _CONSTANTS,
    _FUNCTIONS,
    AdvancedCalculusTool,
)
from tests.modules.action.tools.test_shipped_tools_conform import CASES

# "the timeout field", "this tool's timeout field", "its path field": the
# phrasing a description uses to point the model at an input field.
_FIELD_PHRASE = re.compile(r"\b(?:the|this tool's|its)\s+([A-Za-z_]\w*)\s+field\b")


@pytest.mark.parametrize("key", sorted(CASES))
def test_description_names_only_declared_fields(key, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tool = CASES[key](tmp_path).tool
    declared = set(tool.input_schema.model_fields)
    named = set(_FIELD_PHRASE.findall(tool.description))
    assert named <= declared, (
        f"{tool.name} description names field(s) {sorted(named - declared)} "
        f"that its input schema does not declare ({sorted(declared)})."
    )


def _commands(text: str) -> Iterator[str]:
    """Every derivative(...) or integral(...) call written in text."""
    for match in re.finditer(r"\b(?:derivative|integral)\(", text):
        depth = 0
        for end in range(match.end() - 1, len(text)):
            if text[end] == "(":
                depth += 1
            elif text[end] == ")":
                depth -= 1
                if depth == 0:
                    yield text[match.start() : end + 1]
                    break


def _free_names(node: ast.AST) -> List[str]:
    """Names in an expression that are neither called functions nor constants."""
    called = {
        id(call.func)
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    }
    return [
        name.id
        for name in ast.walk(node)
        if isinstance(name, ast.Name)
        and id(name) not in called
        and name.id not in _CONSTANTS
    ]


def test_calculus_description_names_its_field():
    tool = AdvancedCalculusTool()
    (field,) = tool.input_schema.model_fields
    assert re.search(rf"\b{field}\b", tool.description)


def test_calculus_description_shows_only_complete_commands():
    tool = AdvancedCalculusTool()
    commands = list(_commands(tool.description))
    kinds = {command.split("(", 1)[0] for command in commands}
    assert kinds == {"derivative", "integral"}
    assert any(len(ast.parse(c, mode="eval").body.args) == 4 for c in commands), (
        "the description shows no definite integral"
    )
    for command in commands:
        call = ast.parse(command, mode="eval").body
        assert isinstance(call, ast.Call)
        variable = call.args[1]
        assert isinstance(variable, ast.Name), command
        # A placeholder such as expr, a or b is a name the command does not
        # bind: the model reads it as a slot to fill, and fills a field.
        stray = [
            name
            for arg in call.args
            for name in _free_names(arg)
            if name != variable.id and name not in _FUNCTIONS
        ]
        assert not stray, f"{command} uses placeholder name(s) {stray}"
        result = tool._compute(command)
        assert not result.lower().startswith("error"), (command, result)
