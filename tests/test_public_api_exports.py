# <NOT_REVIEWED>
"""Top-level fairlib re-exports for tool extension primitives and agent config."""

import ast
from pathlib import Path

import pytest

from fairlib import (
    AgentFactory,
    MissingExtraError,
    ModelDescription,
    NetworkEgressDeniedError,
    PromptsReloadedEvent,
    SideEffect,
    StringInput,
    TextResult,
    ToolInvocationError,
    ToolOutput,
    configure_settings,
    deterministic_view,
    extract_config,
    extract_multi_agent_config,
    load_agent,
    load_multi_agent,
    load_prompts_into_agent,
    load_settings,
    save_agent_config,
    save_multi_agent_config,
)

pytestmark = pytest.mark.slim


def test_tool_primitives_importable_from_fairlib() -> None:
    assert SideEffect.READ_ONLY.value == "read_only"
    assert SideEffect.EXTERNAL_READ.value == "external_read"
    assert issubclass(TextResult, ToolOutput)
    assert StringInput.__name__ == "StringInput"
    assert issubclass(NetworkEgressDeniedError, ToolInvocationError)
    assert callable(configure_settings)
    assert callable(load_settings)


def test_version_importable_from_fairlib() -> None:
    import importlib.metadata

    import fairlib

    assert isinstance(fairlib.__version__, str)
    assert fairlib.__version__
    assert "__version__" in fairlib.__all__
    assert fairlib.__version__ == importlib.metadata.version("fair-llm")


def test_grounding_types_importable_from_fairlib() -> None:
    from fairlib import (
        CitationCheckStatus,
        CitationVerificationError,
        CitationVerifier,
        GroundedContextBuilder,
        extract_citations,
    )

    assert CitationCheckStatus.VERIFIED.value == "verified"
    assert callable(extract_citations)
    assert GroundedContextBuilder is not None
    assert CitationVerifier is not None
    assert issubclass(CitationVerificationError, Exception)


# The exports whose module needs an extra at import, by the extra it names.
_EXTRA_GATED_EXPORTS = {
    "FaissVectorStore": "rag",
    "AdvancedCalculusTool": "math",
    "DocumentProcessor": "documents",
}


def test_all_public_names_resolve_via_getattr() -> None:
    """Every export resolves; on an install without its extra, a gated one fails typed."""
    import fairlib

    for name in fairlib.__all__:
        if name not in _EXTRA_GATED_EXPORTS:
            assert getattr(fairlib, name) is not None
            continue
        try:
            value = getattr(fairlib, name)
        except MissingExtraError as exc:
            assert exc.extra == _EXTRA_GATED_EXPORTS[name], name
        else:
            assert value is not None


def test_a_star_import_needs_the_extras_of_the_gated_exports() -> None:
    """A star import resolves every name in fairlib.__all__, so it succeeds
    only where every gated export's extra is installed (fair-llm[all] covers
    them) and otherwise fails typed, naming an extra."""
    import subprocess
    import sys

    import fairlib

    absent = set()
    for name, extra in _EXTRA_GATED_EXPORTS.items():
        try:
            getattr(fairlib, name)
        except MissingExtraError:
            absent.add(extra)
    done = subprocess.run(
        [sys.executable, "-c", "from fairlib import *"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if not absent:
        assert done.returncode == 0, done.stderr[-2000:]
        return
    assert done.returncode != 0
    tail = done.stderr[-2000:]
    assert "MissingExtraError" in tail, tail
    assert any(f"fair-llm[{extra}]" in tail for extra in absent), tail


def test_lazy_map_keys_have_type_checking_imports() -> None:
    import fairlib

    init_path = Path(fairlib.__file__).with_name("__init__.py")
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"):
            continue
        for sub in node.body:
            if isinstance(sub, ast.ImportFrom):
                for alias in sub.names:
                    imported.add(alias.asname or alias.name)
            elif isinstance(sub, ast.Import):
                for alias in sub.names:
                    imported.add(alias.asname or alias.name)
    missing = sorted(set(fairlib._LAZY_LOAD_MAP) - imported)
    assert not missing, f"Missing TYPE_CHECKING imports: {missing}"


def test_all_is_the_lazy_map_plus_the_eager_imports() -> None:
    import fairlib

    init_path = Path(fairlib.__file__).with_name("__init__.py")
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    eager: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "fairlib"
        ):
            eager.update(alias.asname or alias.name for alias in node.names)
    lazy = set(fairlib._LAZY_LOAD_MAP)
    assert not lazy & eager, f"Names both lazy and eager: {sorted(lazy & eager)}"
    exported = set(fairlib.__all__)
    assert exported == lazy | eager, (
        f"Listed but never bound: {sorted(exported - (lazy | eager))}; "
        f"bound but not listed: {sorted((lazy | eager) - exported)}"
    )


def test_conformance_suite_importable_from_fairlib() -> None:
    from fairlib import (
        CHAT_MODEL_CHECKS,
        TOOL_CHECKS,
        CallDeadlineError,
        ChatModelConformanceCase,
        CheckStatus,
        ConformanceFinding,
        ConformanceReport,
        ResetHookError,
        ToolConformanceCase,
        acheck_chat_model_conformance,
        acheck_tool_conformance,
        check_chat_model_conformance,
        check_tool_conformance,
    )

    assert CheckStatus.SKIPPED.value == "skipped"
    assert callable(check_tool_conformance)
    assert callable(acheck_tool_conformance)
    assert callable(check_chat_model_conformance)
    assert callable(acheck_chat_model_conformance)
    assert ChatModelConformanceCase is not None
    assert len(TOOL_CHECKS) == 19
    assert len(CHAT_MODEL_CHECKS) == 34
    assert ToolConformanceCase is not None
    assert ConformanceFinding is not None
    assert ConformanceReport is not None
    assert issubclass(CallDeadlineError, Exception)
    assert issubclass(ResetHookError, Exception)


def test_agent_config_verbs_importable_from_fairlib() -> None:
    assert callable(save_agent_config)
    assert callable(load_agent)
    assert callable(load_prompts_into_agent)
    assert callable(save_multi_agent_config)
    assert callable(load_multi_agent)
    assert callable(extract_config)
    assert callable(extract_multi_agent_config)
    assert callable(deterministic_view)
    assert AgentFactory is not None
    assert ModelDescription is not None
    assert PromptsReloadedEvent is not None


def test_every_fairlib_event_is_importable_from_fairlib() -> None:
    """Each FairlibEvent subclass in core.events is a top-level export a subscriber can name."""
    import inspect

    import fairlib
    from fairlib.core import events

    declared = {
        name
        for name, value in vars(events).items()
        if inspect.isclass(value)
        and issubclass(value, events.FairlibEvent)
        and value.__module__ == events.__name__
    }
    assert declared - set(fairlib.__all__) == set()


# Readers fairlib does not define, with their events and modules:
# each name is absent from the package root, its lazy map, core.events and
# the run trace's event list, and each module does not import.
_REMOVED_EVENTS = (
    "ToolInputRepairedEvent",
    "PlannerKvFallbackEvent",
    "LeadingJsonRecoveredEvent",
    "MarkdownFenceStrippedEvent",
    "DegenerateOutputTrimmedEvent",
)
_REMOVED_MODULES = (
    "fairlib.modules.planning.kv_repair",
    "fairlib.modules.planning.json_recovery",
    "fairlib.modules.mal.degenerate_output",
)


@pytest.mark.parametrize("name", _REMOVED_EVENTS)
def test_a_removed_reader_event_is_named_nowhere(name: str) -> None:
    import fairlib
    from fairlib.core import events, trace

    assert name not in fairlib.__all__
    assert name not in fairlib._LAZY_LOAD_MAP
    assert not hasattr(events, name)
    assert name not in events.__all__
    assert name not in {cls.__name__ for cls in trace._TRACE_EVENT_TYPES}


@pytest.mark.parametrize("module", _REMOVED_MODULES)
def test_a_removed_reader_module_does_not_import(module: str) -> None:
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


def test_the_kv_stream_filter_and_kv_matchers_take_no_anchored_keyword() -> None:
    import inspect

    from fairlib.modules.planning.simple_react_kv import (
        match_simple_react_kv,
        simple_react_kv_tool_input_remainder,
    )
    from fairlib.modules.planning.streaming import KVFinalAnswerStreamFilter

    for callable_ in (
        KVFinalAnswerStreamFilter,
        match_simple_react_kv,
        simple_react_kv_tool_input_remainder,
    ):
        assert "anchored" not in inspect.signature(callable_).parameters


def test_the_sanitizer_lever_is_removed_from_every_surface() -> None:
    from fairlib.core import agent_config, config_schemas
    from fairlib.core.prompts.models import PromptCapture
    from fairlib.modules.planning import parse_helpers

    assert "SanitizerRecord" not in agent_config.__all__
    assert not hasattr(agent_config, "SanitizerRecord")
    assert "sanitizer" not in agent_config.ResolvedSettings.model_fields
    assert "sanitizer_enabled" not in PromptCapture.model_fields
    assert not hasattr(config_schemas, "SanitizerSettings")
    assert "sanitizer" not in config_schemas.AppSettings.model_fields
    assert "max_event_text_chars" not in config_schemas.PlannerLimits.model_fields
    assert not hasattr(parse_helpers, "sanitizer_enabled_from_settings")


def test_the_tool_input_text_classifier_is_removed() -> None:
    from fairlib.core.prompts import schema_render

    for name in (
        "read_tool_input_text",
        "ToolInputShape",
        "ToolInputText",
        "identifier_end",
        "field_pair_head",
        "FIELD_KEY_PADDING",
        "FIELD_PAIR_SIGNS",
    ):
        assert name not in schema_render.__all__, name
        assert not hasattr(schema_render, name), name


def test_the_escape_mix_family_and_the_literal_reader_are_removed() -> None:
    from fairlib.core import json_utils

    for name in (
        "EscapeMix",
        "NO_ESCAPE_MIX",
        "MIXED_ESCAPES_MESSAGE",
        "JsonPath",
        "read_json_value",
        "json_string_literal_text",
    ):
        assert not hasattr(json_utils, name), name
