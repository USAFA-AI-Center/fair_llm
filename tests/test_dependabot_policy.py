"""Regression: Dependabot config stays parseable and covers real ecosystems."""

from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]


def test_dependabot_yml_version_and_ecosystems() -> None:
    path = ROOT / ".github" / "dependabot.yml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["version"] == 2
    ecosystems = {u["package-ecosystem"] for u in data["updates"]}
    assert ecosystems == {"pip", "github-actions"}
    for update in data["updates"]:
        assert update["directory"] == "/"
        assert update["open-pull-requests-limit"] >= 1
        assert "dependencies" in update.get("labels", [])


def test_manifests_match_monitored_ecosystems() -> None:
    """Found-vs-monitored: only ecosystems we claim to cover must exist."""
    assert (ROOT / "pyproject.toml").is_file()
    assert (ROOT / ".github" / "workflows").is_dir()
    # Explicitly absent — do not add Dependabot entries for these without manifests.
    assert not (ROOT / "package.json").exists()
    assert not list(ROOT.glob("Dockerfile*"))
    assert not (ROOT / ".pre-commit-config.yaml").exists()


def test_pip_audit_ignore_baseline_nonempty() -> None:
    path = ROOT / "security" / "pip-audit-ignore.txt"
    ids = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(ids) >= 1
    assert all(id_.startswith(("CVE-", "GHSA-", "PYSEC-")) for id_ in ids)
