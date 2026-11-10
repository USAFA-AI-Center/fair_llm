# <NOT_REVIEWED>
# tests/test_ci_policy.py
"""CI and security policy: the workflows, the Makefile gates, the pip-audit
baseline, the Semgrep rules and the Action pins hold the shape they are
reviewed in."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _makefile_recipe(makefile: str, target: str) -> str:
    """Return one Make recipe block (target line through next blank line)."""
    start = makefile.index(f"{target}:")
    rest = makefile[start:]
    end = rest.find("\n\n")
    return rest if end < 0 else rest[:end]


def test_pip_audit_ignore_baseline_format() -> None:
    """Baseline may be empty after debt is cleared; IDs must stay well-formed."""
    path = ROOT / "scripts" / "pip-audit-ignore.txt"
    text = path.read_text(encoding="utf-8-sig")
    from scripts.pip_audit_baseline import _ID_RE, parse_ignore_ids_from_text

    ids, err = parse_ignore_ids_from_text(text)
    assert err is None
    assert all(_ID_RE.fullmatch(i) for i in ids)
    assert "review by:" in text.lower()


def test_pip_audit_ignore_ids_strict_format() -> None:
    """Reject shell metacharacters, duplicates, and malformed IDs."""
    from scripts.pip_audit_baseline import _ID_RE, parse_ignore_ids_from_text

    text = (ROOT / "scripts" / "pip-audit-ignore.txt").read_text(encoding="utf-8-sig")
    ids, err = parse_ignore_ids_from_text(text)
    assert err is None
    assert all(_ID_RE.fullmatch(i) for i in ids)
    ok_ids, ok_err = parse_ignore_ids_from_text("CVE-2025-66034  # fonttools==4.58.5\n")
    assert ok_err is None
    assert ok_ids == ["CVE-2025-66034"]
    dup_ids, dup_err = parse_ignore_ids_from_text(
        "CVE-2025-66034\nCVE-2025-66034  # again\n"
    )
    assert dup_ids == []
    assert dup_err is not None and "duplicate" in dup_err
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


def test_ci_installs_from_the_lock_not_requirements_txt() -> None:
    """CI installs uv.lock with uv sync; requirements.txt is generated, not installed."""
    tests_yml = (ROOT / ".github" / "workflows" / "tests.yml").read_text(
        encoding="utf-8"
    )
    assert "uv sync --frozen --extra all --extra test" in tests_yml
    assert 'pip install -e ".[all,test]"' not in tests_yml
    assert "pip install -r requirements.txt" not in tests_yml
    assert "-r requirements.txt" not in tests_yml
    assert (ROOT / "requirements.txt").is_file()
    assert (ROOT / "uv.lock").is_file()
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "requirements:" in makefile
    integrity = _makefile_recipe(makefile, "qa-integrity")
    assert "if [" not in integrity
    assert "set -e;" in integrity
    assert "diff -u -I '^#' requirements.txt" in integrity
    assert (
        r"diff -u -I '^# <\(NOT_REVIEWED\|REVIEWED_APPROVED\|NEEDS_WORK\|DELETE\)>$$' "
        "build-constraints.txt"
    ) in integrity


_DRIFT_STUB = """\
import os
import sys

args = sys.argv[1:]
if "-o" in args:
    target = args[args.index("-o") + 1]
    name = "BC_OUT" if "build-constraints" in args else "REQ_OUT"
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(os.environ[name])
"""


@pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")
@pytest.mark.parametrize(
    ("requirements", "constraints", "refused"),
    [
        ("a==1\n", "b==1\n", False),
        ("a==2\n", "b==1\n", True),
        ("a==1\n", "b==2\n", True),
    ],
)
def test_qa_integrity_refuses_either_drifted_export(
    tmp_path: Path, requirements: str, constraints: str, refused: bool
) -> None:
    """make qa-integrity fails when either generated file differs from what
    the lock exports, whichever of the two drift rows sees the difference."""
    (tmp_path / "requirements.txt").write_text("a==1\n", encoding="utf-8")
    (tmp_path / "build-constraints.txt").write_text("b==1\n", encoding="utf-8")
    stub = tmp_path / "stub.py"
    stub.write_text(_DRIFT_STUB, encoding="utf-8")
    command = f"{sys.executable} {stub}"
    result = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-f",
            str(ROOT / "Makefile"),
            "qa-integrity",
            f"UV={command}",
            f"PYTHON={command}",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "REQ_OUT": requirements,
            "BC_OUT": constraints,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode != 0) is refused, result.stdout + result.stderr


def test_tests_workflow_uses_make_not_curl_pipe() -> None:
    """CI calls make recipes; BASE_SHA uses one dollar; no curl|sh for uv."""
    text = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert 'BASE_SHA="$BASE_SHA"' in text
    assert "$$BASE_SHA" not in text
    assert "make qa PYTHON=.venv/bin/python" in text
    assert "make package-smoke" in text
    assert re.search(
        r"^\s*run: make qa-integrity PYTHON=\.venv/bin/python\s*$", text, re.MULTILINE
    )
    for path in (ROOT / "Makefile", *(ROOT / ".github" / "workflows").glob("*.yml")):
        assert "CHECK_REQUIREMENTS_DRIFT" not in path.read_text(encoding="utf-8"), path
    assert "fetch-depth: 0" in text
    security = (ROOT / ".github" / "workflows" / "security.yml").read_text(
        encoding="utf-8"
    )
    assert "make qa-gitleaks" in security or "qa-gitleaks" in security
    assert "install-security-cli" in security
    assert "pip_audit_baseline.py" in security
    assert 'BASE_SHA="$BASE_SHA"' in security
    assert "$$BASE_SHA" not in security
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        body = path.read_text(encoding="utf-8")
        assert "curl -LsSf https://astral.sh/uv/install.sh" not in body
        assert "curl | sh" not in body
        assert "curl|sh" not in body


def test_semgrep_workflow_least_privilege_and_blocking() -> None:
    """Semgrep workflow exists, read-only, no pull_request_target / continue-on-error."""
    path = ROOT / ".github" / "workflows" / "semgrep.yml"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert data["permissions"]["contents"] == "read"
    assert "pull_request_target" not in text
    assert "continue-on-error" not in text
    assert "make qa-semgrep" in text
    assert (ROOT / ".semgrep.yml").is_file()


def test_security_workflows_no_continue_on_error() -> None:
    """Correctness/security workflows must not swallow failures."""
    for name in ("tests.yml", "security.yml", "semgrep.yml", "dependency-review.yml"):
        body = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        assert "continue-on-error" not in body
        assert "pull_request_target" not in body


def test_codeowners_covers_control_plane() -> None:
    text = (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    assert ".github/workflows/" in text
    assert "scripts/pip-audit-ignore.txt" in text
    assert ".semgrep.yml" in text
    assert ".semgrepignore" in text
    assert ".gitleaks.toml" in text


def test_semgrep_avoid_eval_does_not_exclude_simple_calculator() -> None:
    """Dead exclude would blind avoid-eval on the AST-walker calculator."""
    data = yaml.safe_load((ROOT / ".semgrep.yml").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in data["rules"]}
    rule = by_id["fairlib.avoid-eval"]
    excludes = (rule.get("paths") or {}).get("exclude") or []
    assert (
        "fairlib/modules/action/tools/builtin_tools/simple_calculator.py"
        not in excludes
    )
    # Load-bearing excludes remain on sister rules.
    exec_ex = by_id["fairlib.avoid-exec"]["paths"]["exclude"]
    assert [path for path in exec_ex if path.startswith("fairlib/")] == []
    assert "tests/modules/security/test_secure_configuration.py" in exec_ex


def test_install_security_cli_dest_arg_beats_env() -> None:
    """Positional DEST wins over inherited DEST env."""
    text = (ROOT / "scripts" / "install_security_cli.sh").read_text(encoding="utf-8")
    assert 'DEST="${1:-${DEST:-.tools/bin}}"' in text
    assert 'DEST="${DEST:-${1:-.tools/bin}}"' not in text


def test_tests_workflow_jobs_have_explicit_names() -> None:
    """Pin required-check names via job name: fields."""
    data = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    )
    for job_id in ("unit-tests", "slim-install-tests", "package-smoke"):
        assert data["jobs"][job_id]["name"] == job_id


def test_gitleaks_no_git_sources_cover_readme_and_lock() -> None:
    """Local no-git scan must include README / requirements / uv.lock."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    block = _makefile_recipe(makefile, "qa-gitleaks")
    assert "README.md" in block
    assert "requirements.txt" in block
    assert "uv.lock" in block


def test_qa_integrity_does_not_duplicate_pip_check() -> None:
    """pip check lives on make qa once; integrity owns lock/drift."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    qa_block = _makefile_recipe(makefile, "qa")
    integrity = _makefile_recipe(makefile, "qa-integrity")
    assert "pip check" in qa_block
    assert "pip check" not in integrity
    assert "lock --check" in integrity
    assert makefile.count("pip check") == 1


def test_pip_audit_ignore_entries_all_carry_an_expiry() -> None:
    """Every committed suppression names the date it must be re-reviewed by."""
    from scripts.pip_audit_baseline import parse_ignore_ids_from_text

    text = (ROOT / "scripts" / "pip-audit-ignore.txt").read_text(encoding="utf-8-sig")
    ids, err = parse_ignore_ids_from_text(text, require_expiry=True)
    assert err is None
    assert ids


def test_pip_audit_ignore_expiry_is_enforced() -> None:
    """A passed expires= date and a missing one are both refused by the gate."""
    from datetime import date

    from scripts.pip_audit_baseline import parse_ignore_ids_from_text

    line = "CVE-2025-66034  # fonttools==4.58.5  expires=2026-01-31\n"
    ids, err = parse_ignore_ids_from_text(line, today=date(2026, 1, 31))
    assert err is None and ids == ["CVE-2025-66034"]
    ids, err = parse_ignore_ids_from_text(line, today=date(2026, 2, 1))
    assert ids == [] and err is not None and "expired" in err
    ids, err = parse_ignore_ids_from_text(
        "CVE-2025-66034  # fonttools==4.58.5\n", require_expiry=True
    )
    assert ids == [] and err is not None and "expires=" in err
    ids, err = parse_ignore_ids_from_text(
        "CVE-2025-66034  # expires=2026-13-40\n", today=date(2026, 1, 1)
    )
    assert ids == [] and err is not None and "invalid expires" in err


def test_semgrep_yaml_rule_allows_only_safe_loaders() -> None:
    """A Loader= argument passes the yaml rule only when it names a safe loader."""
    data = yaml.safe_load((ROOT / ".semgrep.yml").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in data["rules"]}
    patterns = by_id["fairlib.yaml-unsafe-load"]["patterns"]
    allowed = [p["pattern-not"] for p in patterns if "pattern-not" in p]
    assert "yaml.load(..., Loader=...)" not in allowed
    assert allowed
    for pattern in allowed:
        assert "SafeLoader" in pattern


def test_gitleaks_scans_full_history_on_manual_dispatch() -> None:
    """A manual security run scans every commit, not an empty HEAD..HEAD range."""
    security = (ROOT / ".github" / "workflows" / "security.yml").read_text(
        encoding="utf-8"
    )
    assert "GITLEAKS_FULL_HISTORY" in security
    assert "workflow_dispatch" in security
    block = _makefile_recipe(
        (ROOT / "Makefile").read_text(encoding="utf-8"), "qa-gitleaks"
    )
    assert "GITLEAKS_FULL_HISTORY" in block


def test_ruff_gates_the_whole_tree() -> None:
    """qa-fast lints and format-checks every tracked Python and Markdown code block."""
    block = _makefile_recipe((ROOT / "Makefile").read_text(encoding="utf-8"), "qa-fast")
    assert "$(RUFF) check ." in block
    assert "$(RUFF) format --check ." in block


def test_install_security_cli_resolves_dest_without_cdpath() -> None:
    """A CDPATH in the environment cannot redirect the install directory."""
    text = (ROOT / "scripts" / "install_security_cli.sh").read_text(encoding="utf-8")
    assert 'DEST="$(CDPATH= cd -- "$DEST" && pwd)"' in text


def test_qa_step_label_names_the_type_gate() -> None:
    """The CI step that runs make qa says it includes the type check."""
    data = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    )
    names = [step.get("name", "") for step in data["jobs"]["unit-tests"]["steps"]]
    assert any(name.startswith("make qa (") and "types" in name for name in names)


def test_package_smoke_checks_the_evaluation_data_ships() -> None:
    """The wheel carries the evaluation fixtures and routes the grid reads."""
    block = _makefile_recipe(
        (ROOT / "Makefile").read_text(encoding="utf-8"), "package-smoke"
    )
    assert "fairlib/evaluation/fixtures/data/prices.csv" in block
    assert "fairlib/evaluation/routes.yml" in block
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"fairlib.evaluation" = ["fixtures/**/*"]' in pyproject


def _escape_suite_imports() -> set[str]:
    """Each file under tests/ that importing the escape suite runs, read with ast."""
    closure: set[str] = set()
    waiting = ["tests/modules/security/test_isolation_escape.py"]
    while waiting:
        relative = waiting.pop()
        if relative in closure:
            continue
        closure.add(relative)
        package = relative.split("/")[:-1]
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                named = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                anchor = package[: len(package) - node.level + 1] if node.level else []
                base = ".".join(anchor + ([node.module] if node.module else []))
                named = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            else:
                continue
            for name in named:
                parts = name.split(".")
                if parts[0] != "tests":
                    continue
                for depth in range(1, len(parts) + 1):
                    stem = "/".join(parts[:depth])
                    for candidate in (f"{stem}/__init__.py", f"{stem}.py"):
                        if (ROOT / candidate).is_file():
                            waiting.append(candidate)
    return closure


def _escape_suite_copies(makefile: str) -> set[str]:
    """The files the package-smoke recipe copies beside the installed wheel."""
    block = _makefile_recipe(makefile, "package-smoke")
    loop = re.search(r"for copied in (.*?); do", block, flags=re.DOTALL)
    assert loop is not None, "package-smoke names no list of files to copy"
    return set(re.findall(r"tests/[\w/]+\.py", loop.group(1)))


def test_package_smoke_copies_what_the_escape_suite_imports() -> None:
    """A helper the recipe leaves behind fails collection on a runner alone, so the
    suite's import closure is held against the copied list here."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert _escape_suite_copies(makefile) == _escape_suite_imports()
    block = _makefile_recipe(makefile, "package-smoke")
    assert "not from the wheel" in block
    assert "sed " not in block


def test_pip_audit_ignore_expiry_must_be_one_well_formed_date() -> None:
    """A malformed expires= is refused as invalid, and a second one is refused."""
    from datetime import date

    from scripts.pip_audit_baseline import parse_ignore_ids_from_text

    for line in (
        "CVE-2025-66034  # expires=2026-1-5\n",
        "CVE-2025-66034  # expires=soon\n",
        "CVE-2025-66034  # expires=\n",
    ):
        ids, err = parse_ignore_ids_from_text(
            line, today=date(2026, 1, 1), require_expiry=True
        )
        assert ids == [] and err is not None and "invalid expires" in err, line
    ids, err = parse_ignore_ids_from_text(
        "CVE-2025-66034  # expires=2026-02-01 expires=2027-02-01\n",
        today=date(2026, 1, 1),
    )
    assert ids == [] and err is not None and "more than one expires" in err


def _audit(*vulns: tuple[str, tuple[str, ...]]) -> dict:
    return {
        "dependencies": [
            {
                "name": "pkg",
                "version": "1.0",
                "vulns": [
                    {"id": vid, "aliases": list(aliases), "fix_versions": []}
                    for vid, aliases in vulns
                ],
            },
            {"name": "clean", "version": "2.0", "vulns": []},
        ]
    }


def test_pip_audit_verdict_reports_unignored_findings_and_stale_ids() -> None:
    """A finding no id or alias covers fails; an ignore id nothing reports is stale."""
    from scripts.pip_audit_baseline import audit_verdict

    report = _audit(
        ("PYSEC-2026-1", ("CVE-2026-1111",)),
        ("GHSA-aaaa-bbbb-cccc", ()),
    )
    unignored, stale = audit_verdict(report, ["CVE-2026-1111", "PYSEC-2025-9"])
    assert [(u["package"], u["id"]) for u in unignored] == [
        ("pkg", "GHSA-aaaa-bbbb-cccc")
    ]
    assert stale == ["PYSEC-2025-9"]
    assert audit_verdict(report, ["PYSEC-2026-1", "GHSA-aaaa-bbbb-cccc"]) == ([], [])


def test_pip_audit_verdict_refuses_a_report_it_cannot_read() -> None:
    from scripts.pip_audit_baseline import AuditReportError, audit_verdict

    for bad in ({}, {"dependencies": "x"}, {"dependencies": [{"vulns": [{}]}]}):
        with pytest.raises(AuditReportError):
            audit_verdict(bad, [])


def test_semgrep_yaml_rule_covers_every_unsafe_loader_entry_point() -> None:
    """unsafe_load, full_load and the *_all forms are flagged like a bare load."""
    data = yaml.safe_load((ROOT / ".semgrep.yml").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in data["rules"]}
    patterns = by_id["fairlib.yaml-unsafe-load"]["patterns"]
    either = [p["pattern-either"] for p in patterns if "pattern-either" in p]
    assert len(either) == 1
    flagged = {p["pattern"] for p in either[0]}
    for call in (
        "yaml.load(...)",
        "yaml.load_all(...)",
        "yaml.unsafe_load(...)",
        "yaml.unsafe_load_all(...)",
        "yaml.full_load(...)",
        "yaml.full_load_all(...)",
    ):
        assert call in flagged


def test_the_standalone_security_row_is_a_make_target() -> None:
    """qa-standalone runs the security tests under a managed interpreter and locked deps."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "STANDALONE_PYTHON ?= 3.13" in makefile
    block = _makefile_recipe(makefile, "qa-standalone")
    assert "git ls-files -co --exclude-standard" in block
    assert "UV_PYTHON_INSTALL_DIR" not in block
    assert "$(UV) python install $(STANDALONE_PYTHON)" in block
    assert "--python-preference only-managed" in block
    assert (
        "$(UV) export --locked --extra openai --extra test --no-emit-project" in block
    )
    assert "-m pytest tests/modules/security " in block
    assert "tests/core/test_sandbox_worker.py" in block
    assert "tests/core/test_sandbox_protocol.py" in block
    assert "-q -p no:cacheprovider" in block
    assert "trap" in block
    deep = _makefile_recipe(makefile, "qa-deep")
    assert "qa-standalone" in deep
    phony = makefile[makefile.index(".PHONY:") :].split("\n\n", 1)[0]
    assert "qa-standalone" in phony


def test_the_standalone_row_installs_every_extra_it_pins() -> None:
    """qa-standalone installs exactly the extras whose uv.lock versions it
    exports as constraints, and they include the openai extra, because the
    secure-configuration rows drive a real OpenAIAdapter."""
    block = _makefile_recipe(
        (ROOT / "Makefile").read_text(encoding="utf-8"), "qa-standalone"
    )
    export = re.search(r"\$\(UV\) export --locked((?: --extra [a-z]+)+) ", block)
    assert export, block
    pinned = set(re.findall(r"--extra ([a-z]+)", export.group(1)))
    install = re.search(r'"\$\$tmpdir/src\[([a-z,]+)\]"', block)
    assert install, block
    assert set(install.group(1).split(",")) == pinned
    assert {"openai", "test"} <= pinned


def test_the_workflow_runs_the_standalone_row() -> None:
    """A standalone-security job runs make qa-standalone with the setup-uv uv
    and installs nothing with pip. That every job running uv sets up the
    locked uv is held for all workflows in tests/test_release_metadata.py."""
    data = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    )
    job = data["jobs"]["standalone-security"]
    assert job["name"] == "standalone-security"
    runs = [step.get("run", "") for step in job["steps"]]
    assert not any("pip install" in run for run in runs), runs
    assert any(run.startswith("make qa-standalone UV=uv") for run in runs), runs


def test_the_locked_installs_check_the_lock_hashes() -> None:
    """The constraints that pin the slim job and make qa-standalone to uv.lock
    carry the lock's hashes, and the install checks them."""
    tests_yml = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    )
    slim = "\n".join(
        step.get("run", "") for step in tests_yml["jobs"]["slim-install-tests"]["steps"]
    )
    standalone = _makefile_recipe(
        (ROOT / "Makefile").read_text(encoding="utf-8"), "qa-standalone"
    )
    for name, block in (("slim-install-tests", slim), ("qa-standalone", standalone)):
        assert "export --frozen" in block or "export --locked" in block, name
        assert "--no-hashes" not in block, name
        assert "--no-verify-hashes" not in block, name
        # One command: continuation lines joined, then split at ; && and newlines,
        # so a -c of some other command (python -c) does not count.
        commands = re.split(r";|&&|\n", re.sub(r"\\\n\s*", " ", block))
        assert any(
            re.search(r"(?:\buv|\$\(UV\)) pip install\b.*\s-c\s", command)
            for command in commands
        ), name


_USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)(.*)$")


def test_every_action_is_pinned_by_commit_sha() -> None:
    """Each uses: names a full 40-hex commit and a version comment on its line."""
    seen = 0
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = _USES.match(line)
            if match is None:
                continue
            seen += 1
            where = f"{path.name}:{number}"
            target, rest = match.groups()
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", target), where
            assert re.fullmatch(r"\s+# v\d+(\.\d+){0,2}", rest), where
    assert seen


def test_every_python_file_names_its_own_path_under_its_review_marker() -> None:
    """A moved file whose path comment was not updated fails here."""
    tracked = subprocess.run(
        ["git", "ls-files", "*.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    wrong = []
    for name in tracked:
        lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        at = 2 if lines[0].startswith("#!") else 1
        if lines[at : at + 1] != [f"# {name}"]:
            wrong.append(name)
    assert wrong == []
