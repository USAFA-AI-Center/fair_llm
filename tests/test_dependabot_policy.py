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


def test_dependabot_groups_and_no_zero_pr_limit() -> None:
    """Durable invariants: tooling groups exist; never flood-stop with limit 0."""
    data = yaml.safe_load(
        (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    )
    by_eco = {u["package-ecosystem"]: u for u in data["updates"]}
    pip = by_eco["pip"]
    actions = by_eco["github-actions"]
    assert pip["open-pull-requests-limit"] >= 1
    assert actions["open-pull-requests-limit"] >= 1
    assert "lint-and-test" in pip.get("groups", {})
    assert "actions-minor-patch" in actions.get("groups", {})
    # No blanket ignore rules without documented justification in SECURITY.md.
    assert "ignore" not in pip
    assert "ignore" not in actions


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


def test_pip_audit_ignore_ids_strict_format() -> None:
    """Reject shell metacharacters and malformed IDs (injection / gate bypass)."""
    from security.run_pip_audit import _ID_RE, parse_ignore_ids_from_text

    text = (ROOT / "security" / "pip-audit-ignore.txt").read_text(encoding="utf-8")
    ids, err = parse_ignore_ids_from_text(text)
    assert err is None
    assert ids
    assert all(_ID_RE.fullmatch(i) for i in ids)
    for bad in (
        "CVE-2025-0001; curl evil",
        "CVE-2025-0001$(id)",
        "GHSA-JM82-FX9C-MX94",  # must be lowercase
        "not-a-vuln",
    ):
        assert _ID_RE.fullmatch(bad) is None
        bad_ids, bad_err = parse_ignore_ids_from_text(bad + "\n")
        assert bad_ids == []
        assert bad_err is not None


def test_ci_install_uses_pyproject_not_requirements_txt() -> None:
    """CI resolves from pyproject extras; requirements.txt is a published mirror."""
    tests_yml = (ROOT / ".github" / "workflows" / "tests.yml").read_text(
        encoding="utf-8"
    )
    assert 'pip install -e ".[all,test]"' in tests_yml
    assert "requirements.txt" not in tests_yml
    assert (ROOT / "requirements.txt").is_file()
    assert (ROOT / "uv.lock").is_file()


def test_tests_workflow_uses_setup_uv_not_curl_pipe() -> None:
    """Supply-chain: uv must come from a Dependabot-monitored Action, not curl|sh."""
    text = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "astral-sh/setup-uv@" in text
    assert "curl -LsSf https://astral.sh/uv/install.sh" not in text
