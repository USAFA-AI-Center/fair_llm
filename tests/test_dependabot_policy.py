"""Regression: Dependabot config stays parseable and covers real ecosystems."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_dependabot_yml_version_and_ecosystems() -> None:
    path = ROOT / ".github" / "dependabot.yml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["version"] == 2
    ecosystems = {u["package-ecosystem"] for u in data["updates"]}
    assert ecosystems == {"uv", "github-actions"}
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
    uv = by_eco["uv"]
    actions = by_eco["github-actions"]
    assert uv["open-pull-requests-limit"] >= 1
    assert actions["open-pull-requests-limit"] >= 1
    assert "lint-and-test" in uv.get("groups", {})
    assert "actions-minor-patch" in actions.get("groups", {})
    # No blanket ignore rules without documented justification in SECURITY.md.
    assert "ignore" not in uv
    assert "ignore" not in actions


def test_declared_ecosystems_have_manifests() -> None:
    """Every Dependabot ecosystem we declare must have a matching manifest."""
    data = yaml.safe_load(
        (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    )
    ecosystems = {u["package-ecosystem"] for u in data["updates"]}
    if "uv" in ecosystems:
        assert (ROOT / "pyproject.toml").is_file()
        assert (ROOT / "uv.lock").is_file()
    if "github-actions" in ecosystems:
        assert (ROOT / ".github" / "workflows").is_dir()
    if "pip" in ecosystems:
        assert (ROOT / "pyproject.toml").is_file() or (
            ROOT / "requirements.txt"
        ).is_file()
    if "docker" in ecosystems:
        assert list(ROOT.glob("Dockerfile*")) or list(ROOT.glob("**/Dockerfile*"))
    if "npm" in ecosystems:
        assert (ROOT / "package.json").is_file()


def test_pip_audit_ignore_baseline_format() -> None:
    """Baseline may be empty after debt is cleared; IDs must stay well-formed."""
    path = ROOT / "security" / "pip-audit-ignore.txt"
    text = path.read_text(encoding="utf-8")
    from security.run_pip_audit import _ID_RE, parse_ignore_ids_from_text

    ids, err = parse_ignore_ids_from_text(text)
    assert err is None
    assert all(_ID_RE.fullmatch(i) for i in ids)
    # Review-by date must remain in the file header while debt exists or not.
    assert "Review by:" in text or "review by:" in text.lower()


def test_pip_audit_ignore_ids_strict_format() -> None:
    """Reject shell metacharacters and malformed IDs (injection / gate bypass)."""
    from security.run_pip_audit import _ID_RE, parse_ignore_ids_from_text

    text = (ROOT / "security" / "pip-audit-ignore.txt").read_text(encoding="utf-8")
    ids, err = parse_ignore_ids_from_text(text)
    assert err is None
    assert all(_ID_RE.fullmatch(i) for i in ids)
    # Attribution comments after the ID are allowed.
    ok_ids, ok_err = parse_ignore_ids_from_text("CVE-2025-66034  # fonttools==4.58.5\n")
    assert ok_err is None
    assert ok_ids == ["CVE-2025-66034"]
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


def test_tests_workflow_uses_make_not_curl_pipe() -> None:
    """CI calls make recipes; uv must not come from curl|sh."""
    text = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "make qa PYTHON=" in text
    assert "make package-smoke" in text
    assert "make qa-integrity" in text
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        body = path.read_text(encoding="utf-8")
        assert "curl -LsSf https://astral.sh/uv/install.sh" not in body
        assert "curl | sh" not in body
        assert "curl|sh" not in body
