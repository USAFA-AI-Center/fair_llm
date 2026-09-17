"""Regression: security-relevant dependency floors stay above advisory ranges."""

from pathlib import Path

import tomllib

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _deps() -> list[str]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    deps = list(data["project"]["dependencies"])
    for extra in data["project"].get("optional-dependencies", {}).values():
        deps.extend(extra)
    return deps


def test_security_dependency_floors():
    deps = {d.split("==", 1)[0]: d for d in _deps() if "==" in d}
    assert deps["urllib3"].split("==", 1)[1] >= "2.6.0"
    assert deps["aiohttp"].split("==", 1)[1] >= "3.14.3"
    assert deps["transformers"].split("==", 1)[1] >= "5.3.0"
