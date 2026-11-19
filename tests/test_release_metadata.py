# tests/test_release_metadata.py
"""The supported Python range is stated once and agrees everywhere it appears.

pyproject's requires-python, its classifiers and the lock's requires-python
line name the same interpreters: 3.11 through 3.14, with no upper cap on
requires-python (a cap makes an installer fall back to an older release
instead of failing clearly).
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]

SUPPORTED = ("3.11", "3.12", "3.13", "3.14")
REQUIRES_PYTHON = ">=3.11"

SWITCHABLE_RUNNER = "${{ fromJSON(vars.CI_RUNS_ON || '\"ubuntu-24.04\"') }}"
HOSTED_ONLY = {"publish.yml"}


def _pyproject() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def test_requires_python_is_the_floor_with_no_cap() -> None:
    stated = _pyproject()["project"]["requires-python"]
    assert stated == REQUIRES_PYTHON
    specifier = SpecifierSet(stated)
    assert all(f"{minor}.0" in specifier for minor in SUPPORTED)
    assert "3.10.12" not in specifier


def test_the_classifiers_name_each_supported_python() -> None:
    classifiers = _pyproject()["project"]["classifiers"]
    minors = sorted(
        match.group(1)
        for classifier in classifiers
        if (
            match := re.fullmatch(
                r"Programming Language :: Python :: (3\.\d+)", classifier
            )
        )
    )
    assert tuple(minors) == SUPPORTED
    assert "Programming Language :: Python :: 3 :: Only" in classifiers


def test_no_license_classifier_beside_the_license_expression() -> None:
    project = _pyproject()["project"]
    assert project["license"] == "MIT"
    assert not [c for c in project["classifiers"] if c.startswith("License ::")]


def test_the_lock_records_the_same_requires_python() -> None:
    with (ROOT / "uv.lock").open("rb") as handle:
        locked = tomllib.load(handle)["requires-python"]
    assert SpecifierSet(locked) == SpecifierSet(REQUIRES_PYTHON)


def test_the_tool_targets_are_the_floor() -> None:
    tool = _pyproject()["tool"]
    assert tool["ruff"]["target-version"] == "py311"
    assert tool["pyright"]["pythonVersion"] == "3.11"


# The CI shape: the full matrix on pull requests to main and on pushes to
# main, the light floor-and-ceiling pair on pushes to any other branch.

LIGHT = (SUPPORTED[0], SUPPORTED[-1])
MATRIX_JOBS = ("unit-tests", "slim-install-tests", "package-smoke")
FULL_ONLY_JOBS = ("extra", "resolution", "standalone-security")
SLIM_TEST_FILES = ("tests/test_optional_install.py", "tests/test_public_api_exports.py")


def _events() -> dict[str, dict]:
    from tests.github_expressions import github_context

    return {
        "pull request to main": github_context(
            "pull_request", "refs/pull/7/merge", pull_request=7
        ),
        "push to main": github_context("push", "refs/heads/main"),
        "push to a branch": github_context("push", "refs/heads/257-a-branch"),
        "manual run on main": github_context("workflow_dispatch", "refs/heads/main"),
    }


def _steps(job: dict) -> list[str]:
    return [step.get("run", "") for step in job["steps"]]


def test_the_expression_reader_follows_github_semantics() -> None:
    from tests.github_expressions import evaluate, render

    context = {"github": {"ref": "refs/heads/Main", "number": 0, "name": "x"}}
    assert evaluate("${{ github.ref == 'refs/heads/main' }}", context) is True
    assert evaluate("${{ github.number || 'fallback' }}", context) == "fallback"
    assert evaluate("${{ github.name && 'kept' || 'other' }}", context) == "kept"
    assert evaluate("${{ github.missing && 'kept' }}", context) is None
    assert evaluate("${{ !(github.name != 'x') }}", context) is True
    assert evaluate("${{ fromJSON('[\"3.11\"]') }}", context) == ["3.11"]
    assert render("a-${{ github.name }}-${{ github.missing }}", context) == "a-x-"


def test_the_tests_workflow_runs_on_pull_requests_to_main_and_branch_pushes() -> None:
    from tests.github_expressions import workflow

    on = workflow("tests.yml")["on"]
    assert set(on) == {"pull_request", "push", "workflow_dispatch"}
    assert on["pull_request"]["branches"] == ["main"]
    assert on["push"] == {"branches": ["**"]}


def test_no_tag_runs_the_tests_workflow() -> None:
    from tests.github_expressions import workflow

    push = workflow("tests.yml")["on"]["push"]
    assert "tags" not in push and "tags-ignore" not in push


@pytest.mark.parametrize("job", MATRIX_JOBS)
def test_the_matrix_is_full_except_on_a_branch_push(job: str) -> None:
    from tests.github_expressions import evaluate, workflow

    strategy = workflow("tests.yml")["jobs"][job]["strategy"]
    assert strategy["fail-fast"] is False
    for event, context in _events().items():
        expected = LIGHT if event == "push to a branch" else SUPPORTED
        pythons = evaluate(strategy["matrix"]["python-version"], context)
        assert tuple(pythons) == expected, event


def test_the_light_pair_is_the_floor_and_the_ceiling() -> None:
    assert LIGHT == ("3.11", "3.14")


@pytest.mark.parametrize("job", FULL_ONLY_JOBS)
def test_the_full_only_jobs_skip_a_branch_push(job: str) -> None:
    from tests.github_expressions import evaluate, truthy, workflow

    condition = workflow("tests.yml")["jobs"][job]["if"]
    for event, context in _events().items():
        runs = truthy(evaluate(f"${{{{ {condition} }}}}", context))
        assert runs is (event != "push to a branch"), event


def test_the_per_extra_job_covers_every_extra_on_one_python() -> None:
    from tests.github_expressions import workflow

    job = workflow("tests.yml")["jobs"]["extra"]
    rows = job["strategy"]["matrix"]["include"]
    declared = set(_pyproject()["project"]["optional-dependencies"])
    assert {row["extra"] for row in rows} == declared - {"all", "huggingface", "test"}
    assert {str(row["python-version"]) for row in rows} == {"3.12"}
    for row in rows:
        paths = row["tests"].split()
        assert paths, row["extra"]
        assert all((ROOT / path).exists() for path in paths), row["extra"]
    runs = _steps(job)
    assert any(
        'uv sync --frozen --extra "${{ matrix.extra }}" --extra test' in run
        for run in runs
    )
    assert any(
        'scripts/import_walk.py --require "${{ matrix.extra }}"' in run for run in runs
    )
    assert any("${{ matrix.tests }}" in run for run in runs)


def test_the_resolution_legs_are_lowest_on_the_floor_and_highest_on_the_ceiling() -> (
    None
):
    from tests.github_expressions import workflow

    job = workflow("tests.yml")["jobs"]["resolution"]
    rows = [
        (str(row["python-version"]), row["resolution"])
        for row in job["strategy"]["matrix"]["include"]
    ]
    assert rows == [(SUPPORTED[0], "lowest-direct"), (SUPPORTED[-1], "highest")]
    runs = "\n".join(_steps(job))
    assert (
        'uv pip install --python .venv/bin/python --resolution "${{ matrix.resolution }}"'
        in runs
    )
    assert '-e ".[all,test]"' in runs
    assert "uv sync" not in runs
    assert '-m "not serial"' in runs and "-m serial" in runs


@pytest.mark.parametrize("job", ("unit-tests", "package-smoke"))
def test_the_matrix_jobs_install_from_the_lock(job: str) -> None:
    from tests.github_expressions import workflow

    runs = "\n".join(_steps(workflow("tests.yml")["jobs"][job]))
    assert "uv sync --frozen" in runs
    assert "pip install -e" not in runs


def test_the_slim_job_installs_the_base_and_pytest_alone() -> None:
    from tests.github_expressions import workflow

    runs = "\n".join(_steps(workflow("tests.yml")["jobs"]["slim-install-tests"]))
    assert "uv export --frozen --extra test --no-emit-project" in runs
    assert "-e . pytest" in runs
    assert ".[" not in runs and "uv sync" not in runs
    for module in ("numpy", "PIL", "sympy", "openai"):
        assert f"'{module}'" in runs
    assert "make " not in runs
    command = next(line for line in runs.splitlines() if "-m pytest -m slim" in line)
    assert tuple(command.split()[-len(SLIM_TEST_FILES) :]) == SLIM_TEST_FILES


def test_the_slim_files_are_exactly_the_files_marked_slim() -> None:
    marked = sorted(
        str(path.relative_to(ROOT))
        for path in (ROOT / "tests").rglob("test_*.py")
        if "pytestmark = pytest.mark.slim"
        in path.read_text(encoding="utf-8").splitlines()
    )
    assert tuple(marked) == SLIM_TEST_FILES
    markers = _pyproject()["tool"]["pytest"]["ini_options"]["markers"]
    assert any(marker.startswith("slim:") for marker in markers)


def test_every_job_runs_on_the_pinned_runner() -> None:
    from tests.github_expressions import workflow, workflow_names

    for name in workflow_names():
        allowed = (
            {"ubuntu-24.04"}
            if name in HOSTED_ONLY
            else {"ubuntu-24.04", SWITCHABLE_RUNNER}
        )
        for job_id, job in workflow(name)["jobs"].items():
            assert job["runs-on"] in allowed, (name, job_id)


def test_every_workflow_concurrency_group_is_its_own_and_only_supersedes() -> None:
    """A pull request run and a run for a push to a branch other than main are
    cancelled by the next one; a run for main, a tag or a manual run never is,
    so every commit on main keeps a completed run."""
    from tests.github_expressions import (
        evaluate,
        github_context,
        render,
        truthy,
        workflow,
        workflow_names,
    )

    sha = "c" * 40
    for name in workflow_names():
        data = workflow(name)
        concurrency = data["concurrency"]
        title = data["name"]
        cases = {
            "pull request": (
                github_context(
                    "pull_request",
                    "refs/pull/7/merge",
                    workflow_name=title,
                    sha=sha,
                    pull_request=7,
                ),
                True,
            ),
            "push to main": (
                github_context("push", "refs/heads/main", workflow_name=title, sha=sha),
                False,
            ),
            "push to a branch": (
                github_context("push", "refs/heads/x", workflow_name=title, sha=sha),
                True,
            ),
            "tag": (
                github_context(
                    "push", "refs/tags/v1.0.0", workflow_name=title, sha=sha
                ),
                False,
            ),
            "manual run": (
                github_context(
                    "workflow_dispatch", "refs/heads/main", workflow_name=title, sha=sha
                ),
                False,
            ),
        }
        for case, (context, cancels) in cases.items():
            group = render(concurrency["group"], context)
            cancel = truthy(evaluate(concurrency["cancel-in-progress"], context))
            assert group.startswith(f"{title}-{context['github']['ref']}-"), (
                name,
                case,
            )
            assert cancel is cancels, (name, case)
            if case == "pull request":
                assert group.endswith("-7"), (name, case)
            elif not cancels:
                assert group.endswith(sha), (name, case)


# The README, which PyPI renders as the project page, states the same range,
# names every extra and describes the base install as the base declares it.

PYPI_PAGE = "https://pypi.org/project/fair-llm/"


def _readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def _readme_section(heading: str) -> str:
    text = _readme()
    start = text.index(heading)
    following = re.search(r"^#{1,4} ", text[start + len(heading) :], re.MULTILINE)
    end = start + len(heading) + following.start() if following else len(text)
    return text[start:end]


def _requirement_name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement)
    assert match, requirement
    return match.group(0).lower()


def test_the_readme_prerequisite_names_each_supported_python() -> None:
    prerequisites = _readme_section("### 1\\. Prerequisites")
    lines = [line for line in prerequisites.splitlines() if "Python 3." in line]
    assert len(lines) == 1, lines
    assert tuple(re.findall(r"3\.\d+", lines[0])) == SUPPORTED


def test_the_readme_names_no_python_outside_the_range() -> None:
    text = _readme()
    assert not re.search(r"Python 3\.\d+\s*\+|\b3\.\d+\+", text)
    mentioned = set(re.findall(r"Python (3\.\d+)", text))
    assert mentioned <= set(SUPPORTED), mentioned


def test_the_readme_installs_every_extra() -> None:
    extras = set(_pyproject()["project"]["optional-dependencies"]) - {"test"}
    install = _readme_section("#### Use fairlib in a project")
    named = set(re.findall(r'pip install "fair-llm\[([a-z]+)\]"', install))
    assert extras - {"huggingface"} <= named, extras - named
    assert named <= extras, named - extras
    assert re.search(r"^pip install fair-llm\s", install, re.MULTILINE)
    table = [line for line in install.splitlines() if line.startswith("| `")]
    rows: set[str] = set()
    for line in table:
        match = re.match(r"\| `([a-z]+)`", line)
        assert match is not None, line
        rows.add(match.group(1))
    assert rows == extras, rows ^ extras


def test_the_readme_base_install_is_the_declared_base() -> None:
    install = _readme_section("#### Use fairlib in a project")
    paragraph = next(
        line for line in install.splitlines() if line.startswith("The base install")
    )
    sentence = paragraph.split(". ")[0]
    base = {_requirement_name(r) for r in _pyproject()["project"]["dependencies"]}
    assert set(re.findall(r"`([a-z][a-z0-9-]*)`", sentence)) == base


def test_the_readme_names_the_stability_promise_without_a_relative_link() -> None:
    """PyPI renders the README and cannot resolve a relative link, so the policy
    and every other repository file are named by path; only absolute links and
    in-page anchors are links."""
    from tests.test_community_files import _targets

    readme = _readme()
    assert "docs/VERSIONING.md" in readme
    assert "](docs/VERSIONING.md)" not in readme
    relative = sorted(
        target
        for target in _targets(readme)
        if not re.match(r"[a-z][a-z0-9+.-]*:", target, re.IGNORECASE)
        and not target.startswith("#")
    )
    assert not relative, relative


def test_the_project_urls_are_public_pages() -> None:
    urls = _pyproject()["project"]["urls"]
    assert set(urls.values()) == {PYPI_PAGE}, urls


def test_the_license_is_the_mit_text_in_ascii() -> None:
    text = (ROOT / "LICENSE.md").read_text(encoding="utf-8")
    assert text.isascii()
    lines = [line for line in text.splitlines() if line.strip()]
    assert lines[0] == "MIT License"
    assert lines[1].startswith("Copyright ")
    assert "United States Air Force Academy" in lines[1]
    assert 'associated documentation files (the "Software")' in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in text


def test_every_demo_install_line_names_declared_extras() -> None:
    """A demo tells its reader to install fair-llm, with the extras it needs
    when it needs any, never a bare package an extra provides; every extra it
    names is declared."""
    extras = set(_pyproject()["project"]["optional-dependencies"]) - {"test"}
    lines = []
    for path in sorted((ROOT / "demos").rglob("*.py")):
        for line in re.findall(r"pip install [^\n]*", path.read_text(encoding="utf-8")):
            lines.append((path.relative_to(ROOT).as_posix(), line))
    assert lines
    for name, line in lines:
        package = re.search(r"fair-llm(?:\[([a-z,]+)\])?", line)
        assert package, (name, line)
        if package.group(1):
            assert set(package.group(1).split(",")) <= extras, (name, line)


def test_the_source_distribution_carries_the_files_the_readme_names() -> None:
    """The README names these files by path as shipped in the source
    distribution; MANIFEST.in includes each of them."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "in the source distribution" in readme
    shipped = _shipped_files()
    for name in (
        "SECURITY.md",
        "CONTRIBUTING.md",
        "CODE_OF_CONDUCT.md",
        "docs/VERSIONING.md",
        "docs/SECURITY.md",
        "docs/THREAT_MODEL.md",
        "docs/design/0001-capability-enforcement-default.md",
    ):
        assert re.search(rf"(?<![\w/.-]){re.escape(name)}(?![\w/-])", readme), name
        assert name in shipped, name
    for name in shipped:
        assert (ROOT / name).is_file(), name


def test_no_checkout_leaves_the_token_in_the_git_config() -> None:
    """Every checkout sets persist-credentials false, so no later step (a
    dependency's build script, a test) can read the job token from .git/config."""
    from tests.github_expressions import workflow, workflow_names

    checkouts = 0
    for name in workflow_names():
        for job_id, job in workflow(name)["jobs"].items():
            for step in job["steps"]:
                if not step.get("uses", "").startswith("actions/checkout@"):
                    continue
                checkouts += 1
                options = step.get("with", {})
                assert options.get("persist-credentials") is False, (name, job_id)
    assert checkouts >= 8


def _shipped_files() -> set[str]:
    """The repository files the source distribution carries beside the package:
    the readme and the license files pyproject names, and every MANIFEST.in
    include (the manifest holds include lines only, so this list is whole)."""
    project = _pyproject()["project"]
    shipped = {project["readme"], *project["license-files"], "pyproject.toml"}
    for line in (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        directive, _, name = line.strip().partition(" ")
        assert directive == "include" and name and " " not in name.strip(), line
        shipped.add(name.strip())
    return shipped


def test_every_relative_link_in_a_shipped_document_resolves_in_the_sdist() -> None:
    """A link in a shipped Markdown file names another shipped file, so the
    source distribution holds no dangling link; a file not worth shipping is
    named by its path in plain text instead."""
    import posixpath

    from tests.test_community_files import _targets

    shipped = _shipped_files()
    documents = sorted(name for name in shipped if name.endswith(".md"))
    assert {"SECURITY.md", "CONTRIBUTING.md", "docs/VERSIONING.md"} <= set(documents)
    for name in documents:
        assert (ROOT / name).is_file(), name
        text = (ROOT / name).read_text(encoding="utf-8")
        for target in sorted(_targets(text)):
            if re.match(r"[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):
                continue
            path = target.split("#", 1)[0]
            if not path:
                continue
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
            assert resolved in shipped, (name, target)


def _extras_with(package: str) -> set[str]:
    """The fair-llm extras whose closure, through fair-llm[...] references,
    declares package."""
    declared = _pyproject()["project"]["optional-dependencies"]

    def closure(extra: str, seen: frozenset[str] = frozenset()) -> set[str]:
        names: set[str] = set()
        for requirement in declared[extra]:
            nested = re.match(r"fair-llm\[([a-z,]+)\]", requirement)
            if nested is None:
                names.add(_requirement_name(requirement))
                continue
            for name in nested.group(1).split(","):
                if name not in seen:
                    names |= closure(name, seen | {extra})
        return names

    return {extra for extra in declared if package in closure(extra)}


def _make_rules() -> dict[str, tuple[list[str], str]]:
    """Each Makefile target with its prerequisites and its recipe text."""
    rules: dict[str, tuple[list[str], str]] = {}
    lines = (ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines):
        rule = re.match(r"^([A-Za-z0-9_.-]+):(?!=)(.*)$", line)
        if rule is None or rule.group(1).startswith("."):
            continue
        recipe = []
        for following in lines[number + 1 :]:
            if not following.startswith("\t"):
                break
            recipe.append(following)
        rules[rule.group(1)] = (rule.group(2).split(), "\n".join(recipe))
    return rules


def _text_runs_uv(text: str) -> bool:
    """Whether shell text calls uv itself or runs a repository script that runs
    the uv module."""
    if re.search(
        r"(?:^|[\s;&|(])uv(?:\s|$)|UV=uv|-m\s+uv\b|\$\(UV\)", text, re.MULTILINE
    ):
        return True
    for script in re.findall(r"scripts/[\w-]+\.py", text):
        source = (ROOT / script).read_text(encoding="utf-8")
        if re.search(r"\"-m\",\s*\"uv\"|-m uv\b", source):
            return True
    return False


def _runs_uv(run: str) -> bool:
    """Whether a run block calls uv: the command or the module, a repository
    script that runs the uv module, or a make target whose recipe, or the
    recipe of any prerequisite it pulls in, does one of those."""
    if _text_runs_uv(run):
        return True
    rules = _make_rules()

    def target_runs_uv(target: str, seen: frozenset[str]) -> bool:
        if target in seen or target not in rules:
            return False
        prerequisites, recipe = rules[target]
        return _text_runs_uv(recipe) or any(
            target_runs_uv(name, seen | {target}) for name in prerequisites
        )

    for line in run.splitlines():
        command = re.match(r"\s*make\s+(.*)", line)
        if command is None:
            continue
        for target in command.group(1).split():
            if "=" not in target and target_runs_uv(target, frozenset()):
                return True
    return False


def test_the_uv_detector_follows_make_prerequisites_and_scripts() -> None:
    """A make target runs uv when its recipe, a script its recipe runs, or a
    prerequisite does; the command counts at the very end of a block too."""
    assert _runs_uv("make qa-deep")
    assert _runs_uv("make qa-security")
    assert _runs_uv("make qa-integrity PYTHON=.venv/bin/python")
    assert _runs_uv("python scripts/pip_audit_baseline.py")
    assert _runs_uv("set -e\nuv")
    assert not _runs_uv("make qa-gitleaks qa-actionlint BASE_SHA=x")
    # make qa lints, type-checks and runs pytest: no step of it calls uv.
    assert not _runs_uv("make qa PYTHON=.venv/bin/python")
    assert not _runs_uv("make qa-semgrep PYTHON=python")


def test_the_uv_detector_sees_the_module_form() -> None:
    """The module form counts where uv is not a separate word, as at the end
    of a quoted command."""
    assert _runs_uv("python -m uv sync")
    assert _runs_uv('sh -c "python -m uv"')
    assert not _runs_uv('sh -c "python -m uvicorn"')


def test_the_uv_detector_ends_on_a_prerequisite_cycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cycle of make prerequisites ends; it runs uv only when a recipe on it does."""
    import tests.test_release_metadata as module

    rules = {"a": (["b"], "\techo a"), "b": (["a"], "\techo b")}
    monkeypatch.setattr(module, "_make_rules", lambda: rules)
    assert module._runs_uv("make a") is False
    rules["c"] = (["a", "d"], "\techo c")
    rules["d"] = (["c"], "\t$(UV) sync")
    rules["a"] = (["b", "c"], "\techo a")
    assert module._runs_uv("make a") is True


def test_no_job_resolves_uv_with_pip_and_every_uv_job_installs_the_locked_one() -> None:
    """No workflow installs uv, or an extra that declares it, with pip; every
    job that runs uv in any form, directly, through make or through a script,
    sets up the version uv.lock records with the SHA-pinned setup-uv step."""
    from tests.github_expressions import workflow, workflow_names

    uv_extras = _extras_with("uv")
    assert "test" in uv_extras
    for name in workflow_names():
        for job_id, job in workflow(name)["jobs"].items():
            runs = "\n".join(step.get("run", "") for step in job["steps"])
            # No install names uv. A uv pip install of the uv-bearing extras is
            # uv itself resolving (the resolution legs test the declared ranges
            # that way); a plain pip install of them is what is refused.
            for line in re.findall(r"pip install[^\n]*", runs):
                assert not re.search(r"\buv\b", line), (name, job_id, line)
            for line in re.findall(r"(?<!uv )pip install[^\n]*", runs):
                for extras in re.findall(r"\.\[([a-z,]+)\]", line):
                    assert not set(extras.split(",")) & uv_extras, (name, job_id, line)
            if not _runs_uv(runs):
                continue
            setup = [
                step
                for step in job["steps"]
                if step.get("uses", "").startswith("astral-sh/setup-uv@")
            ]
            assert len(setup) == 1, (name, job_id)
            assert setup[0]["with"]["version-file"] == "uv.lock", (name, job_id)


def _readme_tree() -> list[str]:
    """The repository paths the README's folder tree names, relative to the
    root, directories ending in a slash."""
    section = _readme_section("## Folder Structure")
    block = section.split("```", 2)[1]
    lines = [line for line in block.splitlines() if line.strip()]
    assert lines[0] == "fair_llm/", lines[0]
    stack: list[str] = []
    paths = []
    for line in lines[1:]:
        entry = re.match(r"^((?:[|` ]   )*)[|`]-- (.+)$", line)
        assert entry, line
        depth = len(entry.group(1)) // 4
        name = re.split(r"\s{2,}|\s\(", entry.group(2).rstrip(), maxsplit=1)[0]
        stack[depth:] = [name]
        assert all(part.endswith("/") for part in stack[:-1]), line
        paths.append("".join(stack))
    return paths


def test_every_entry_in_the_readme_folder_tree_exists() -> None:
    """The folder tree names files and directories that exist, each with its kind."""
    paths = _readme_tree()
    assert "fairlib/__init__.py" in paths
    assert "docs/A Guide to the FAIR Agentic Framework.pdf" in paths
    for path in paths:
        target = ROOT / path.rstrip("/")
        if path.endswith("/"):
            assert target.is_dir(), path
        else:
            assert target.is_file(), path
