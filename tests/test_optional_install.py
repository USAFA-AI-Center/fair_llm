"""Slim core install does not require torch at import time."""

import importlib
import importlib.util
import sys
from typing import Iterator

import pytest

import fairlib.modules.mal as mal_pkg


@pytest.fixture
def restore_sys_modules() -> Iterator[None]:
    """Restore adapter and torch entries after tests that re-import with stubs."""
    adapter_key = "fairlib.modules.mal.huggingface_adapter"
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
    if saved_torch is None:
        sys.modules.pop("torch", None)
    else:
        sys.modules["torch"] = saved_torch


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
) -> None:
    from fairlib.modules.mal import huggingface_adapter

    adapter_key = "fairlib.modules.mal.huggingface_adapter"
    saved_adapter = sys.modules.get(adapter_key)
    saved_pkg_attr = getattr(mal_pkg, "huggingface_adapter", None)
    saved_torch = sys.modules.get("torch")
    before = huggingface_adapter.TORCH_INSTALLED
    try:
        monkeypatch.delitem(sys.modules, adapter_key, raising=False)
        monkeypatch.setitem(sys.modules, "torch", None)
        poisoned = importlib.import_module(adapter_key)
        assert poisoned.TORCH_INSTALLED is False
        assert mal_pkg.huggingface_adapter.TORCH_INSTALLED is False
    finally:
        if saved_adapter is None:
            sys.modules.pop(adapter_key, None)
        else:
            sys.modules[adapter_key] = saved_adapter
        if saved_pkg_attr is None:
            if hasattr(mal_pkg, "huggingface_adapter"):
                delattr(mal_pkg, "huggingface_adapter")
        else:
            setattr(mal_pkg, "huggingface_adapter", saved_pkg_attr)
        if saved_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch
    assert mal_pkg.huggingface_adapter.TORCH_INSTALLED is before
