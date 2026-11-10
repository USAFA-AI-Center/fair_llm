# <NOT_REVIEWED>
# tests/core/test_prompts_package_imports.py
import pytest

from fairlib.core.prompts import (
    Example,
    FormatInstruction,
    PromptBuilder,
    PromptItem,
    RoleDefinition,
    ToolInstruction,
)


def test_prompts_package_preserves_legacy_public_import_surface():
    assert issubclass(RoleDefinition, PromptItem)
    assert issubclass(ToolInstruction, PromptItem)
    assert issubclass(FormatInstruction, PromptItem)
    assert issubclass(Example, PromptItem)
    assert PromptBuilder.__name__ == "PromptBuilder"


def test_prompt_package_star_import_uses_expected_all():
    namespace = {}
    exec("from fairlib.core.prompts import *", namespace)
    for name in [
        "PromptBuilder",
        "PromptItem",
        "RoleDefinition",
        "ToolInstruction",
        "FormatInstruction",
        "Example",
    ]:
        assert name in namespace


def test_the_date_helper_is_not_exported():
    import fairlib.core.prompts as prompts

    assert "DateContextMixin" not in prompts.__all__
    with pytest.raises(ImportError):
        exec("from fairlib.core.prompts import DateContextMixin", {})
    with pytest.raises(ImportError):
        exec("from fairlib.core.prompts.items import DateContextMixin", {})


def test_the_rag_prompts_module_is_gone():
    import importlib.util

    assert importlib.util.find_spec("fairlib.utils.rag_prompts") is None
