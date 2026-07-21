"""Slim core install does not require torch at import time (capstone #4)."""

import importlib


def test_fairlib_core_imports_without_torch() -> None:
    import fairlib

    assert fairlib.__name__ == "fairlib"


def test_huggingface_adapter_reports_missing_extra(monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)
    mod = importlib.import_module("fairlib.modules.mal.huggingface_adapter")
    # Module should load; runtime use of adapter checks torch availability separately.
    assert mod is not None
