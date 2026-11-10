# <NOT_REVIEWED>
# tests/modules/action/tools/test_tool_descriptions.py
"""Shipped tool descriptions never name an input field the schema lacks.

A model copies what the description shows. The rendered catalog lists a
tool's real input fields and an example call; a description that names a
different field is copied as a field name and every call then fails
validation. So every shipped tool's description may name a field only as a
field the input schema declares ("the timeout field").
"""

import re

import pytest

from tests.modules.action.tools.test_shipped_tools_conform import CASES

# "the timeout field", "this tool's timeout field", "its path field": the
# phrasing a description uses to point the model at an input field.
_FIELD_PHRASE = re.compile(r"\b(?:the|this tool's|its)\s+([A-Za-z_]\w*)\s+field\b")


@pytest.mark.parametrize("key", sorted(CASES))
def test_description_names_only_declared_fields(key, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tool = CASES[key](tmp_path).make()
    declared = set(tool.input_schema.model_fields)
    named = set(_FIELD_PHRASE.findall(tool.description))
    assert named <= declared, (
        f"{tool.name} description names field(s) {sorted(named - declared)} "
        f"that its input schema does not declare ({sorted(declared)})."
    )
