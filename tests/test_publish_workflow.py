# <NOT_REVIEWED>
# tests/test_publish_workflow.py
"""The release workflow builds and checks the distribution once, on a tag.

It holds no publish job: nothing in it can reach PyPI. Its guards refuse a
tag that is not annotated, not on main, not the package version, or whose
commit has no successful push-to-main Tests run; it builds the sdist and the
wheel once with a hash-pinned build backend, smokes and checks those same
files, and uploads them as one artifact.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.github_expressions import workflow

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / ".github" / "workflows" / "publish.yml"
BUILD = "uv build --build-constraints build-constraints.txt --require-hashes"


def _text() -> str:
    return PATH.read_text(encoding="utf-8")


def _steps() -> list[dict]:
    return workflow("publish.yml")["jobs"]["build"]["steps"]


def _index(fragment: str) -> int:
    """The position of the one step whose run or uses holds fragment."""
    found = [
        number
        for number, step in enumerate(_steps())
        if fragment in step.get("run", "") or fragment in step.get("uses", "")
    ]
    assert len(found) == 1, fragment
    return found[0]


def _makefile_recipe(target: str) -> str:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    start = makefile.index(f"\n{target}:") + 1
    rest = makefile[start:]
    end = rest.find("\n\n")
    return rest if end < 0 else rest[:end]


def test_only_a_version_tag_runs_it() -> None:
    assert workflow("publish.yml")["on"] == {"push": {"tags": ["v*"]}}


def test_the_token_reads_and_nothing_more() -> None:
    data = workflow("publish.yml")
    assert data["permissions"] == {}
    assert list(data["jobs"]) == ["build"]
    assert data["jobs"]["build"]["permissions"] == {
        "contents": "read",
        "actions": "read",
    }


def test_nothing_in_it_can_publish() -> None:
    text = _text()
    assert "id-token" not in text
    assert "environment" not in text
    assert "pypi-publish" not in text
    assert "twine upload" not in text
    assert "uv publish" not in text
    assert "secrets." not in text
    for job in workflow("publish.yml")["jobs"].values():
        assert "environment" not in job


def test_no_cache_is_read_or_written() -> None:
    assert "actions/cache" not in _text()
    for step in _steps():
        uses = step.get("uses", "")
        options = step.get("with", {})
        if uses.startswith("actions/setup-python@"):
            assert "cache" not in options
        if uses.startswith("astral-sh/setup-uv@"):
            assert options.get("enable-cache") is False
            assert options.get("version-file") == "uv.lock"


def test_the_tag_is_annotated_on_main_and_names_the_version() -> None:
    runs = "\n".join(step.get("run", "") for step in _steps())
    assert 'fetch --no-tags --force origin "+refs/tags/${TAG}:refs/tags/${TAG}"' in runs
    assert 'test "$(git cat-file -t "refs/tags/${TAG}")" = tag' in runs
    assert 'git merge-base --is-ancestor "$GITHUB_SHA" origin/main' in runs
    assert 'scripts/release_checks.py tag-version "$TAG"' in runs


def test_ci_green_reads_the_push_to_main_tests_run_for_the_tagged_commit() -> None:
    step = _steps()[_index("release_checks.py ci-green")]
    run = step["run"]
    assert "actions/workflows/tests.yml/runs" in run
    for query in ('head_sha="$GITHUB_SHA"', "event=push", "branch=main"):
        assert query in run
    assert 'release_checks.py ci-green "$GITHUB_SHA"' in run
    assert step["env"]["GH_TOKEN"] == "${{ github.token }}"


def test_it_builds_once_with_the_hashed_backend() -> None:
    text = _text()
    assert text.count("uv build") == 1
    assert f"{BUILD} --out-dir dist" in text
    assert "python -m build" not in text
    assert "make qa-integrity PYTHON=.venv/bin/python" in text


def test_the_same_files_are_smoked_then_uploaded_as_one_artifact() -> None:
    build = _index("uv build")
    smoke = _index("make package-smoke DIST=dist PYTHON=.venv/bin/python")
    upload = _index("actions/upload-artifact@")
    assert build < smoke < upload
    options = _steps()[upload]["with"]
    assert options["path"] == "dist/"
    assert options["if-no-files-found"] == "error"
    assert len([s for s in _steps() if "upload-artifact" in s.get("uses", "")]) == 1


@pytest.mark.parametrize(
    "guard",
    [
        "git cat-file -t",
        "git merge-base --is-ancestor",
        "release_checks.py tag-version",
        "release_checks.py ci-green",
        "make qa-integrity",
    ],
)
def test_every_guard_runs_before_the_build(guard: str) -> None:
    assert _index(guard) < _index("uv build")


def test_package_smoke_takes_the_dist_or_builds_it_hashed() -> None:
    block = _makefile_recipe("package-smoke")
    assert 'if [ -n "$(DIST)" ]' in block
    assert (
        "$(UV) build --build-constraints build-constraints.txt --require-hashes"
        in block
    )
    assert "-m build" not in block
    assert "twine check --strict" in block
    assert 'set -- "$$dist"/*.tar.gz;' in block
    assert 'venv-sdist/bin/pip" install -q "$$sdist"' in block
    assert '"$$py" -m twine check --strict "$$whl" "$$sdist"' in block


def test_qa_integrity_checks_the_build_constraints() -> None:
    block = _makefile_recipe("qa-integrity")
    assert "release_checks.py build-constraints" in block
    assert "build-constraints.txt" in block
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "\nbuild-constraints:" in makefile


def test_twine_checks_and_the_build_frontend_is_not_a_test_tool() -> None:
    import tomllib

    with (ROOT / "pyproject.toml").open("rb") as handle:
        test_extra = tomllib.load(handle)["project"]["optional-dependencies"]["test"]
    names = {re.split(r"[<>=!~\[; ]", requirement)[0] for requirement in test_extra}
    assert "twine" in names
    assert "build" not in names


def test_the_tag_and_main_fetches_carry_the_job_token_for_that_step_alone() -> None:
    """The checkout keeps no credential, so the step that fetches the tag and
    main passes the read-only job token in its own environment."""
    step = _steps()[_index("git cat-file -t")]
    assert step["env"]["GH_TOKEN"] == "${{ github.token }}"
    fetches = [
        line
        for line in step["run"].splitlines()
        if "git " in line and " fetch " in line
    ]
    assert len(fetches) == 2, fetches
    assert all('-c "http.extraheader=$auth"' in line for line in fetches), fetches
    checkout = _steps()[_index("actions/checkout@")]
    assert checkout["with"]["persist-credentials"] is False
