# <NOT_REVIEWED>
"""The slim install: optional packages fail typed, naming the extra to install."""

import importlib
import importlib.util
import inspect
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import fairlib.modules.mal as mal_pkg
from fairlib.core.optional_deps import MissingExtraError, missing_extra_error

pytestmark = pytest.mark.slim


@pytest.fixture
def restore_sys_modules() -> Iterator[None]:
    """Restore the adapter and torch after tests that re-import it with torch
    blocked.

    The adapter is imported for real first, so torch and transformers load
    with torch present: transformers decides once per process whether
    PyTorch exists, and a first import under a blocked torch leaves it
    answering no for every later test. Teardown removes only a blocked
    torch entry, never a torch the process really imported: a package
    dropped from sys.modules while its submodules stay loaded runs its
    initialization again on the next import.
    """
    adapter_key = "fairlib.modules.mal.huggingface_adapter"
    importlib.import_module(adapter_key)
    saved_adapter = sys.modules.get(adapter_key)
    saved_pkg_attr = getattr(mal_pkg, "huggingface_adapter", None)
    saved_torch = sys.modules.get("torch")
    yield
    if saved_adapter is None:
        sys.modules.pop(adapter_key, None)
    else:
        sys.modules[adapter_key] = saved_adapter
    if saved_pkg_attr is None:
        if hasattr(mal_pkg, "huggingface_adapter"):
            delattr(mal_pkg, "huggingface_adapter")
    else:
        setattr(mal_pkg, "huggingface_adapter", saved_pkg_attr)
    if saved_torch is not None:
        sys.modules["torch"] = saved_torch
    elif "torch" in sys.modules and sys.modules["torch"] is None:
        del sys.modules["torch"]


def test_fairlib_core_imports_without_torch() -> None:
    import fairlib

    assert fairlib.__name__ == "fairlib"
    assert hasattr(fairlib, "SimpleAgent")
    assert hasattr(fairlib, "load_settings")


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is not None,
    reason="torch is installed; guard path covered by test_huggingface_adapter_reports_missing_extra",
)
def test_fairlib_top_level_does_not_require_torch() -> None:
    import fairlib

    assert hasattr(fairlib, "SimpleAgent")


def test_huggingface_adapter_reports_missing_extra(
    monkeypatch: pytest.MonkeyPatch, restore_sys_modules: None
) -> None:
    monkeypatch.delitem(
        sys.modules, "fairlib.modules.mal.huggingface_adapter", raising=False
    )
    monkeypatch.setitem(sys.modules, "torch", None)
    mod = importlib.import_module("fairlib.modules.mal.huggingface_adapter")
    assert mod.TORCH_INSTALLED is False


def test_huggingface_adapter_construct_names_local_extra(
    monkeypatch: pytest.MonkeyPatch, restore_sys_modules: None
) -> None:
    monkeypatch.delitem(
        sys.modules, "fairlib.modules.mal.huggingface_adapter", raising=False
    )
    monkeypatch.setitem(sys.modules, "torch", None)
    mod = importlib.import_module("fairlib.modules.mal.huggingface_adapter")
    with pytest.raises(ImportError, match="fair-llm\\[local\\]"):
        mod.HuggingFaceAdapter()


def test_restore_sys_modules_restores_package_attribute(
    monkeypatch: pytest.MonkeyPatch,
    restore_sys_modules: None,
) -> None:
    adapter_key = "fairlib.modules.mal.huggingface_adapter"
    monkeypatch.delitem(sys.modules, adapter_key, raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)
    poisoned = importlib.import_module(adapter_key)
    assert poisoned.TORCH_INSTALLED is False
    assert mal_pkg.huggingface_adapter.TORCH_INSTALLED is False


def test_restore_sys_modules_restores_torch_installed(
    monkeypatch: pytest.MonkeyPatch,
    restore_sys_modules: None,
) -> None:
    adapter_key = "fairlib.modules.mal.huggingface_adapter"
    saved_torch = sys.modules.get("torch")
    monkeypatch.delitem(sys.modules, adapter_key, raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)
    mod = importlib.import_module(adapter_key)
    assert mod.TORCH_INSTALLED is False
    sys.modules.pop(adapter_key, None)
    if saved_torch is None:
        sys.modules.pop("torch", None)
    else:
        sys.modules["torch"] = saved_torch
    restored = importlib.import_module(adapter_key)
    # The fixture loaded the real torch when it is installed, so the restored
    # adapter sees exactly whether torch can be imported here.
    assert restored.TORCH_INSTALLED is (importlib.util.find_spec("torch") is not None)
    assert sys.modules.get("torch") is saved_torch


@pytest.fixture
def evict() -> Iterator[Callable[..., None]]:
    """Drop modules so the next import runs them again; teardown restores them.

    Each module is imported for real first, so its parent packages and its
    own imports are loaded with every dependency present and only the module
    itself runs again under a blocked one. Teardown puts back the module and
    its parent package attribute, so a copy imported under a blocked
    dependency never outlives the test, whether its import succeeded or
    failed.
    """
    saved: dict = {}

    def run(*modules: str) -> None:
        for name in modules:
            try:
                importlib.import_module(name)
            except MissingExtraError:
                pass
            parent = sys.modules.get(name.rpartition(".")[0])
            child = name.rpartition(".")[2]
            saved.setdefault(
                name, (sys.modules.get(name), parent, getattr(parent, child, None))
            )
            sys.modules.pop(name, None)
            if parent is not None and hasattr(parent, child):
                delattr(parent, child)

    yield run
    for name, (module, parent, attribute) in reversed(list(saved.items())):
        child = name.rpartition(".")[2]
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module
        if parent is None:
            continue
        if attribute is not None:
            setattr(parent, child, attribute)
        elif hasattr(parent, child):
            delattr(parent, child)


def _needs(*modules: str) -> pytest.MarkDecorator:
    """Skip a row unless the modules the processor guards before its own are installed."""
    absent = [name for name in modules if importlib.util.find_spec(name) is None]
    return pytest.mark.skipif(
        bool(absent), reason=f"guarded earlier and not installed: {absent}"
    )


def _block(monkeypatch: pytest.MonkeyPatch, *packages: str) -> None:
    """Make each package unimportable for the test, as on an install without it.

    Its loaded submodules are blocked too: an import of a cached submodule
    never consults the parent package.
    """
    for package in packages:
        loaded = [name for name in sys.modules if name.startswith(package + ".")]
        for name in [package, *loaded]:
            monkeypatch.setitem(sys.modules, name, None)


def _assert_names(exc: MissingExtraError, extra: object, package: object) -> None:
    assert exc.extra == extra
    assert exc.package == package
    if extra is not None:
        assert f"fair-llm[{extra}]" in str(exc)


class TestMissingExtraErrorFields:
    """MissingExtraError carries the extra and the package as read-only fields."""

    def test_the_fields_are_the_ones_named(self) -> None:
        with pytest.raises(MissingExtraError) as caught:
            missing_extra_error(purpose="Thing", extra="rag", package="faiss-cpu")
        _assert_names(caught.value, "rag", "faiss-cpu")
        assert isinstance(caught.value, ImportError)

    def test_a_guard_naming_neither_leaves_both_none(self) -> None:
        with pytest.raises(MissingExtraError) as caught:
            missing_extra_error(purpose="Thing")
        _assert_names(caught.value, None, None)
        assert "pip install fair-llm" in str(caught.value)

    def test_the_install_command_comes_from_the_extra_alone(self) -> None:
        """The advice in the message cannot name another install than the
        extra field does."""
        assert set(inspect.signature(missing_extra_error).parameters) == {
            "purpose",
            "package",
            "extra",
        }
        with pytest.raises(MissingExtraError) as caught:
            missing_extra_error(purpose="Thing", extra="rag", package="numpy")
        assert str(caught.value).endswith("Install with: pip install 'fair-llm[rag]'")

    @pytest.mark.parametrize("field", ["extra", "package"])
    def test_the_fields_are_read_only(self, field: str) -> None:
        exc = MissingExtraError("text", extra="rag", package="numpy")
        with pytest.raises(AttributeError):
            setattr(exc, field, "other")

    def test_it_is_exported_from_fairlib(self) -> None:
        import fairlib

        assert "MissingExtraError" in fairlib.__all__
        assert fairlib.MissingExtraError is MissingExtraError


def _mcp_config() -> Any:
    from fairlib.core.config_schemas import MCPServerConfig

    return MCPServerConfig(name="server", command="true")


def _tool_executor() -> Any:
    from fairlib.modules.action.executor import ToolExecutor
    from fairlib.modules.action.tools.registry import ToolRegistry
    from fairlib.modules.security.basic_security_manager import BasicSecurityManager

    return ToolExecutor(ToolRegistry(), BasicSecurityManager())


# (module, packages made unimportable, construction, extra, package)
_CONSTRUCTED = [
    pytest.param(
        "fairlib.modules.mal.openai_adapter",
        ("openai",),
        lambda module: module.OpenAIAdapter(api_key="key"),
        "openai",
        "openai",
        id="openai",
    ),
    pytest.param(
        "fairlib.modules.mal.anthropic_adapter",
        ("anthropic",),
        lambda module: module.AnthropicAdapter(api_key="key"),
        "anthropic",
        "anthropic",
        id="anthropic",
    ),
    pytest.param(
        "fairlib.modules.mal.gemini_adapter",
        ("google",),
        lambda module: module.GeminiAdapter(api_key="key"),
        "gemini",
        "google-genai",
        id="gemini",
    ),
    pytest.param(
        "fairlib.modules.mcp.client.mcp_client",
        ("mcp",),
        lambda module: module.MCPClient(_mcp_config()),
        "mcp",
        "mcp",
        id="mcp-client",
    ),
    pytest.param(
        "fairlib.modules.mcp.server.mcp_server",
        ("mcp",),
        lambda module: module.MCPServer(_tool_executor()),
        "mcp",
        "mcp",
        id="mcp-server",
    ),
]


@pytest.mark.parametrize("module_name,blocked,construct,extra,package", _CONSTRUCTED)
def test_constructing_without_the_package_names_the_extra(
    monkeypatch: pytest.MonkeyPatch,
    evict: Callable[..., None],
    module_name: str,
    blocked: tuple,
    construct: Callable[[Any], Any],
    extra: str,
    package: str,
) -> None:
    evict(module_name)
    _block(monkeypatch, *blocked)
    module = importlib.import_module(module_name)
    with pytest.raises(MissingExtraError) as caught:
        construct(module)
    _assert_names(caught.value, extra, package)


def test_ollama_without_httpx_names_the_base_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fairlib.modules.mal import local_llama_adapter

    monkeypatch.setattr(local_llama_adapter, "HTTPX_INSTALLED", False)
    with pytest.raises(MissingExtraError) as caught:
        local_llama_adapter.OllamaAdapter()
    _assert_names(caught.value, None, "httpx")
    assert "Install with: pip install fair-llm" in str(caught.value)


# (modules re-imported, packages made unimportable, extra, package)
_IMPORTED = [
    pytest.param(
        ("fairlib.modules.memory.vector_faiss",),
        ("numpy",),
        "rag",
        "numpy",
        id="faiss-numpy",
    ),
    pytest.param(
        ("fairlib.modules.action.tools.advanced_calculus_tool",),
        ("sympy",),
        "math",
        "sympy",
        id="calculus-sympy",
    ),
    pytest.param(
        ("fairlib.utils.document_processor",),
        ("PIL",),
        "documents",
        "pillow",
        id="documents-pillow",
    ),
    pytest.param(
        ("fairlib.utils.document_processor",),
        ("docx",),
        "documents",
        "python-docx",
        id="documents-docx",
        marks=_needs("PIL"),
    ),
    pytest.param(
        ("fairlib.utils.document_processor",),
        ("pandas",),
        "documents",
        "pandas",
        id="documents-pandas",
        marks=_needs("PIL", "docx"),
    ),
    pytest.param(
        ("fairlib.utils.document_processor",),
        ("pptx",),
        "documents",
        "python-pptx",
        id="documents-pptx",
        marks=_needs("PIL", "docx", "pandas"),
    ),
]


@pytest.mark.parametrize("modules,blocked,extra,package", _IMPORTED)
def test_importing_without_the_package_names_the_extra(
    monkeypatch: pytest.MonkeyPatch,
    evict: Callable[..., None],
    modules: tuple,
    blocked: tuple,
    extra: str,
    package: str,
) -> None:
    evict(*modules)
    _block(monkeypatch, *blocked)
    with pytest.raises(MissingExtraError) as caught:
        importlib.import_module(modules[-1])
    _assert_names(caught.value, extra, package)


def test_the_evaluation_grid_imports_without_sympy_and_its_calculus_tool_names_math(
    monkeypatch: pytest.MonkeyPatch, evict: Callable[..., None], tmp_path: Any
) -> None:
    evict(
        "fairlib.modules.action.tools.advanced_calculus_tool",
        "fairlib.evaluation.composition",
    )
    _block(monkeypatch, "sympy")
    composition = importlib.import_module("fairlib.evaluation.composition")
    with pytest.raises(MissingExtraError) as caught:
        composition._TOOLS["advanced_calculus_tool"](tmp_path)
    _assert_names(caught.value, "math", "sympy")


def test_the_agent_factory_imports_without_sympy_and_its_calculus_tool_names_math(
    monkeypatch: pytest.MonkeyPatch, evict: Callable[..., None]
) -> None:
    """The default tool map names the calculus tool without importing it; a
    file that names it is refused with the math extra when SymPy is absent."""
    evict(
        "fairlib.modules.action.tools.advanced_calculus_tool",
        "fairlib.modules.agent.factory",
    )
    _block(monkeypatch, "sympy")
    factory_module = importlib.import_module("fairlib.modules.agent.factory")
    factory = factory_module.AgentFactory()
    assert "AdvancedCalculusTool" in factory.tool_classes
    assert factory._build_tool_registry(["SafeCalculatorTool"]).get_all_tools()
    with pytest.raises(MissingExtraError) as caught:
        factory._build_tool_registry(["AdvancedCalculusTool"])
    _assert_names(caught.value, "math", "sympy")


# (export, its module, packages made unimportable, extra)
_LAZY = [
    pytest.param(
        "FaissVectorStore",
        "fairlib.modules.memory.vector_faiss",
        ("numpy",),
        "rag",
        id="FaissVectorStore",
    ),
    pytest.param(
        "AdvancedCalculusTool",
        "fairlib.modules.action.tools.advanced_calculus_tool",
        ("sympy",),
        "math",
        id="AdvancedCalculusTool",
    ),
    pytest.param(
        "CalculusResult",
        "fairlib.modules.action.tools.advanced_calculus_tool",
        ("sympy",),
        "math",
        id="CalculusResult",
    ),
    pytest.param(
        "DocumentProcessor",
        "fairlib.utils.document_processor",
        ("PIL",),
        "documents",
        id="DocumentProcessor",
    ),
]


@pytest.mark.parametrize("export,module_name,blocked,extra", _LAZY)
def test_a_lazy_export_keeps_the_missing_extra_error(
    monkeypatch: pytest.MonkeyPatch,
    evict: Callable[..., None],
    export: str,
    module_name: str,
    blocked: tuple,
    extra: str,
) -> None:
    import fairlib

    monkeypatch.setitem(vars(fairlib), export, vars(fairlib).get(export))
    del vars(fairlib)[export]
    evict(module_name)
    _block(monkeypatch, *blocked)
    with pytest.raises(MissingExtraError) as caught:
        getattr(fairlib, export)
    assert caught.value.extra == extra
    assert "check the path" not in str(caught.value)


_ROOT = Path(__file__).resolve().parents[1]
_HF_ROWS = [
    "tests/test_optional_install.py::test_huggingface_adapter_reports_missing_extra",
    "tests/test_optional_install.py::"
    "test_huggingface_adapter_construct_names_local_extra",
    "tests/test_optional_install.py::"
    "test_restore_sys_modules_restores_package_attribute",
    "tests/test_optional_install.py::test_restore_sys_modules_restores_torch_installed",
]


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("transformers") is None,
    reason="the order only matters where torch and transformers are installed",
)
def test_the_blocked_torch_rows_leave_torch_and_transformers_working() -> None:
    """Run first in a fresh process, the rows that block torch leave the real
    torch loaded once and transformers still seeing it, so the adapter's own
    tests that follow them in the same process pass."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:xdist",
            *_HF_ROWS,
            "tests/modules/mal/test_huggingface_adapter.py::TestFormatPrompt",
        ],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stdout[-3000:]
    assert " failed" not in done.stdout
