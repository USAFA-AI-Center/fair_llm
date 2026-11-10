# <NOT_REVIEWED>
# tests/test_public_api_exports.py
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
    import fairlib
    from fairlib import (
        CitationCheckStatus,
        CitationVerificationError,
        CitationVerifier,
        GroundedContextBuilder,
        escape_grounding_delimiters,
        extract_citations,
        numbered_sources,
    )

    assert CitationCheckStatus.VERIFIED.value == "verified"
    assert callable(extract_citations)
    assert callable(numbered_sources)
    assert callable(escape_grounding_delimiters)
    assert GroundedContextBuilder is not None
    assert not hasattr(fairlib, "AbstractGroundedContextBuilder")
    assert CitationVerifier is not None
    assert issubclass(CitationVerificationError, Exception)


# The exports whose module needs an extra at import, by the extra it names.
_EXTRA_GATED_EXPORTS = {
    "FaissVectorStore": "rag",
    "AdvancedCalculusTool": "math",
    "CalculusResult": "math",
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


def _fairlib_module_names() -> list[str]:
    """Every importable module under the fairlib package, by its dotted name."""
    import fairlib

    root = Path(fairlib.__file__).parent
    names = []
    for path in sorted(root.rglob("*.py")):
        if path.name == "__main__.py":
            continue
        parts = list(path.relative_to(root.parent).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.append(".".join(parts))
    return names


def test_every_module_all_resolves_at_runtime() -> None:
    """Each name a fairlib module lists in __all__ is bound when the module
    runs, not only under TYPE_CHECKING; a module or a name whose optional
    extra is absent is skipped."""
    import importlib

    unbound = []
    for module_name in _fairlib_module_names():
        try:
            module = importlib.import_module(module_name)
        except MissingExtraError:
            continue
        for name in getattr(module, "__all__", ()):
            try:
                getattr(module, name)
            except MissingExtraError:
                continue
            except AttributeError:
                unbound.append(f"{module_name}.{name}")
    assert unbound == []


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


def test_the_mcp_specs_and_the_chunking_protocol_load_without_their_extras() -> None:
    """An adopter builds MCP prompt and resource specs, and a chunker of their
    own, on the base install: resolving them imports neither the mcp package,
    the MCP server module, nor numpy or torch."""
    import subprocess
    import sys

    probe = (
        "import sys, fairlib\n"
        "names = ('MCPPromptArgument', 'MCPPromptSpec', 'MCPResourceSpec', "
        "'Chunker', 'TextExtractor')\n"
        "for name in names:\n"
        "    getattr(fairlib, name)\n"
        "heavy = ('mcp', 'fairlib.modules.mcp', 'numpy', 'torch')\n"
        "print(sorted(m for m in heavy if m in sys.modules))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[]", done.stdout


def test_conformance_suite_importable_from_fairlib() -> None:
    from fairlib import (
        CheckStatus,
        ConformanceCase,
        ConformanceFinding,
        ConformanceReport,
        ToolCase,
        VectorStoreCase,
        WorkspaceCase,
        check_conformance,
    )

    assert CheckStatus.NOT_OBSERVED.value == "not_observed"
    assert callable(check_conformance)
    assert ConformanceCase is not None
    assert VectorStoreCase is not None
    assert WorkspaceCase is not None
    assert ToolCase is not None
    assert ConformanceFinding is not None
    assert ConformanceReport is not None


def test_agent_config_verbs_importable_from_fairlib() -> None:
    assert callable(save_agent_config)
    assert callable(load_agent)
    assert callable(load_prompts_into_agent)
    assert callable(save_multi_agent_config)
    assert callable(load_multi_agent)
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

    from fairlib.modules.planning.key_value_reply import match_key_value_reply
    from fairlib.modules.planning.streaming import KVFinalAnswerStreamFilter

    for callable_ in (KVFinalAnswerStreamFilter, match_key_value_reply):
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


def test_reply_format_is_defined_with_react_planner() -> None:
    import fairlib
    from fairlib.core import types
    from fairlib.modules.planning.react_planner import ReplyFormat

    assert fairlib.ReplyFormat is ReplyFormat
    assert ReplyFormat.__module__ == "fairlib.modules.planning.react_planner"
    assert not hasattr(types, "ReplyFormat")


def test_no_core_module_names_reply_format() -> None:
    from pathlib import Path

    import fairlib

    core = Path(fairlib.__file__).parent / "core"
    naming = [
        str(path.relative_to(core))
        for path in sorted(core.rglob("*.py"))
        if "ReplyFormat" in path.read_text(encoding="utf-8")
    ]
    assert naming == []


def test_core_events_does_not_list_reply_format() -> None:
    from fairlib.core import events

    assert "ReplyFormat" not in events.__all__


def test_the_key_value_labels_are_in_contract_order() -> None:
    from fairlib.modules.planning.key_value_reply import KEY_VALUE_LABELS

    assert KEY_VALUE_LABELS == ("Thought:", "Action:", "tool_name:", "tool_input:")


def test_the_key_value_labels_and_their_fold_belong_to_the_key_value_module() -> None:
    from fairlib.core import types
    from fairlib.modules.planning import key_value_reply, streaming

    for name in ("KEY_VALUE_LABELS", "fold_label_case", "_ASCII_FOLD"):
        assert not hasattr(types, name)
    module = "fairlib.modules.planning.key_value_reply"
    assert key_value_reply.fold_label_case.__module__ == module
    assert streaming.fold_label_case is key_value_reply.fold_label_case
    assert streaming.KEY_VALUE_LABELS is key_value_reply.KEY_VALUE_LABELS
    assert not hasattr(key_value_reply, "SIMPLE_REACT_KV_LABELS")


def test_prompt_entry_is_a_root_name() -> None:
    import fairlib
    from fairlib.core.prompts.models import PromptEntry

    assert fairlib.PromptEntry is PromptEntry
    assert "PromptEntry" in fairlib.__all__


# One ReAct planner: the removed planner classes and their modules.
_REMOVED_PLANNERS = (
    "SimpleReActPlanner",
    "MultiActionReActPlanner",
    "BaseTextPlanner",
)
_REMOVED_PLANNER_MODULES = (
    "fairlib.modules.planning.base_text_planner",
    "fairlib.modules.planning.simple_react_planner",
    "fairlib.modules.planning.multi_action_planner",
)


@pytest.mark.parametrize("name", _REMOVED_PLANNERS)
def test_a_removed_planner_is_named_nowhere_in_fairlib(name: str) -> None:
    import fairlib

    assert name not in fairlib.__all__
    assert name not in fairlib._LAZY_LOAD_MAP
    assert not hasattr(fairlib, name)
    root = Path(fairlib.__file__).parent
    sources = [*root.rglob("*.py"), *root.rglob("*.yml")]
    naming = [str(path) for path in sources if name in path.read_text("utf-8")]
    assert naming == []


@pytest.mark.parametrize("module", _REMOVED_PLANNER_MODULES)
def test_a_removed_planner_module_is_gone(module: str) -> None:
    import importlib.util

    assert importlib.util.find_spec(module) is None


def test_the_one_react_planner_is_exported_from_its_module() -> None:
    import fairlib
    from fairlib.modules.planning import react_planner

    assert fairlib.ReActPlanner is react_planner.ReActPlanner
    assert "ReActPlanner" in fairlib.__all__


# Plumbing fairlib's own modules use; not part of the package root.
_PLUMBING_NAMES = (
    "current_generation_options",
    "MCPClient",
    "MCPToolAdapter",
    "JsonFinalAnswerStreamFilter",
    "KVFinalAnswerStreamFilter",
    "CallDeadlineError",
    "attenuate",
    "CircuitBreakerRegistry",
    "BreakerState",
)


@pytest.mark.parametrize("name", _PLUMBING_NAMES)
def test_a_plumbing_name_is_not_exported_from_the_root(name: str) -> None:
    import fairlib

    assert name not in fairlib.__all__
    assert name not in fairlib._LAZY_LOAD_MAP
    assert not hasattr(fairlib, name)


def test_the_workspace_seam_is_importable_from_fairlib() -> None:
    import fairlib
    from fairlib.core import sandbox
    from fairlib.core.interfaces.workspace import AbstractWorkspace
    from fairlib.modules.security.local_workspace import LocalWorkspace

    assert fairlib.AbstractWorkspace is AbstractWorkspace
    assert fairlib.LocalWorkspace is LocalWorkspace
    for name in ("Isolation", "ExecConfinement", "ExecResult"):
        assert name in fairlib.__all__
        assert getattr(fairlib, name) is getattr(sandbox, name)
    for name in ("AbstractWorkspace", "LocalWorkspace"):
        assert name in fairlib.__all__


def test_every_run_event_is_importable_from_fairlib() -> None:
    """A trace names each run event by its class, and a reader imports it from the root."""
    import fairlib
    from fairlib.core import events

    for name in ("AgentRunStartEvent", "AgentRunEndEvent", "DraftRejectedEvent"):
        assert name in fairlib.__all__
        assert getattr(fairlib, name) is getattr(events, name)
