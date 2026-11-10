# <NOT_REVIEWED>
# tests/test_community_files.py
"""The public community, policy and license files exist, are ASCII, and carry
only approved links and addresses.

Every absolute link and every email address in these files is on an
allowlist of approved public ones; a relative link names a file in the
repository. The allowlist names what may appear, never what may not, so this
file publishes nothing it guards.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from tests.review_marker import without_review_marker

ROOT = Path(__file__).resolve().parents[1]

CONTACT = "austin.w@ardentinc.com"
PYPI_PAGE = "https://pypi.org/project/fair-llm/"
# The Contributor Covenant's own attribution links, kept verbatim with its text.
COVENANT_LINKS = frozenset(
    {
        "https://www.contributor-covenant.org",
        "https://www.contributor-covenant.org/version/2/1/code_of_conduct.html",
        "https://www.contributor-covenant.org/faq",
        "https://www.contributor-covenant.org/translations",
        "https://github.com/mozilla/diversity",
    }
)
ALLOWED_URLS = frozenset({PYPI_PAGE}) | COVENANT_LINKS
ALLOWED_EMAILS = frozenset({CONTACT})

PUBLIC_FILES = (
    "README.md",
    "LICENSE.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "docs/VERSIONING.md",
    "docs/QA_AND_DEPENDENCIES.md",
    "docs/CHANGELOG.md",
    "docs/SECURITY.md",
    "docs/THREAT_MODEL.md",
    "docs/design/0001-capability-enforcement-default.md",
    ".github/pull_request_template.md",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/feature_request.md",
    ".github/ISSUE_TEMPLATE/config.yml",
)

_MARKDOWN_LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_REFERENCE_LINK = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
_BARE_URL = re.compile(r"[a-z][a-z0-9+.-]*://[^\s)\]>\"'`]+", re.IGNORECASE)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _targets(text: str) -> set[str]:
    found = set(_MARKDOWN_LINK.findall(text)) | set(_REFERENCE_LINK.findall(text))
    found |= {url.rstrip(".,;:") for url in _BARE_URL.findall(text)}
    return found


@pytest.mark.parametrize("name", PUBLIC_FILES)
def test_the_file_exists_and_is_ascii(name: str) -> None:
    path = ROOT / name
    assert path.is_file(), name
    text = path.read_text(encoding="utf-8")
    assert text.strip(), name
    offenders = sorted({ch for ch in text if not ch.isascii()})
    assert not offenders, (name, offenders)


@pytest.mark.parametrize("name", PUBLIC_FILES)
def test_every_link_is_approved_or_names_a_repository_file(name: str) -> None:
    for target in sorted(_targets(_text(name))):
        if re.match(r"[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):
            if target.lower().startswith("mailto:"):
                assert target[len("mailto:") :] in ALLOWED_EMAILS, (name, target)
            else:
                assert target in ALLOWED_URLS, (name, target)
            continue
        path = target.split("#", 1)[0]
        if not path:
            continue
        resolved = ((ROOT / name).parent / path).resolve()
        assert resolved.is_relative_to(ROOT), (name, target)
        assert resolved.exists(), (name, target)


@pytest.mark.parametrize("name", PUBLIC_FILES)
def test_every_email_address_is_approved(name: str) -> None:
    found = set(_EMAIL.findall(_text(name)))
    assert found <= ALLOWED_EMAILS, (name, sorted(found - ALLOWED_EMAILS))


def test_the_project_urls_are_approved() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        urls = tomllib.load(handle)["project"]["urls"]
    assert set(urls.values()) <= ALLOWED_URLS, urls


def test_the_contact_is_named_where_reports_go() -> None:
    for name in ("README.md", "SECURITY.md", "CODE_OF_CONDUCT.md"):
        assert CONTACT in _text(name), name


def _headings(text: str) -> list[str]:
    return [
        line.lstrip("#").strip()
        for line in text.splitlines()
        if re.match(r"#{2,3} ", line)
    ]


def test_contributing_carries_the_design_checklist_and_the_conformance_rules() -> None:
    text = _text("CONTRIBUTING.md")
    headings = _headings(text)
    for heading in (
        "Interface first",
        "Per-PR design checklist",
        "Conformance suites",
        "Checks you run",
        "Checks the maintainer runs",
        "Sign your work (DCO)",
    ):
        assert heading in headings, heading
    checklist = text.split("## Per-PR design checklist", 1)[1].split("\n## ", 1)[0]
    assert len(re.findall(r"^- \[ \] ", checklist, re.MULTILINE)) >= 10
    conformance = text.split("## Conformance suites", 1)[1].split("\n## ", 1)[0]
    for name in (
        "ToolCase",
        "check_conformance",
        "VectorStoreCase",
        "WorkspaceCase",
        "MinimalWorkspace",
        "tests/modules/mal/conformance/",
    ):
        assert name in conformance, name
    assert "Signed-off-by:" in text
    assert "Developer Certificate of Origin" in text


def test_the_code_of_conduct_is_the_contributor_covenant_2_1() -> None:
    text = without_review_marker(_text("CODE_OF_CONDUCT.md"))
    assert text.startswith("# Contributor Covenant Code of Conduct\n")
    assert "[INSERT CONTACT METHOD]" not in text
    assert "version 2.1" in text
    for heading in (
        "Our Pledge",
        "Our Standards",
        "Enforcement Responsibilities",
        "Scope",
        "Enforcement",
        "Enforcement Guidelines",
        "Attribution",
    ):
        assert heading in _headings(text), heading


def test_the_versioning_policy_names_the_stable_surface_and_the_windows() -> None:
    text = _text("docs/VERSIONING.md")
    for phrase in (
        "Semantic Versioning 2.0.0",
        "fairlib.__all__",
        "fairlib/core/interfaces/",
        "refusing default",
        "two minor releases",
        "six months",
        "DeprecationWarning",
        "end of life",
    ):
        assert phrase in text, phrase


def test_the_security_policy_says_how_to_report() -> None:
    headings = _headings(_text("SECURITY.md"))
    for heading in (
        "Supported versions",
        "Reporting a vulnerability",
        "What to include",
        "What happens next",
        "Scope",
    ):
        assert heading in headings, heading


def test_the_pull_request_template_says_pull_request() -> None:
    text = _text(".github/pull_request_template.md")
    assert not re.search(r"\bMRs?\b", text)
    assert "make qa" in text
    assert "maintainer" in text.lower()


# A host written without a scheme (github.com/org/repo, www.example.net) is a
# link too: renderers turn some into links, and every reader can follow one.
# Once the approved links and addresses are taken out of a file, no host name
# is left in it. A host is a dotted name under a public or an internal-network
# suffix (a subdomain after a dot included), an IPv4 literal, localhost, or a
# name with a port. A file name with its line (foo.py:42) is not a host, nor is
# a name under the reserved example and invalid suffixes, which never resolve.
_FILE_SUFFIXES = "py|pyi|md|txt|yml|yaml|toml|json|lock|cfg|ini|sh|log|csv"
_HOST = re.compile(
    r"(?<![\w@])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+"
    r"(?:com|org|net|io|edu|gov|mil|dev|ai|us|uk|info|biz"
    r"|local|internal|corp|lan|home|intranet)\b"
    r"|(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])"
    r"|\blocalhost\b"
    r"|(?<![\w@./-])(?:"
    r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9-]+)*"
    rf"\.(?!(?:example|invalid|test|{_FILE_SUFFIXES}):)[a-z][a-z0-9-]*:\d{{2,5}}"
    r"|[a-z][a-z0-9-]*:\d{3,5}"
    r")(?![\w.])",
    re.IGNORECASE,
)


@pytest.mark.parametrize(
    ("text", "is_host"),
    [
        ("github.com/org/repo", True),
        ("www.example.net", True),
        ("db.corp.example.com", True),
        (".corp.example.com", True),
        ("gpu-box.lan", True),
        ("nas.home", True),
        ("wiki.intranet", True),
        ("x.internal", True),
        ("build.local", True),
        ("10.1.2.3", True),
        ("localhost", True),
        ("ollama:11434", True),
        ("proxy.lab:80", True),
        ("foo.py", False),
        ("foo.py:42", False),
        ("uv.lock", False),
        ("pyproject.toml", False),
        ("Makefile", False),
        ("settings.yml", False),
        ("fair-llm 0.6.4", False),
        ("2.0.0.post1", False),
        ("1.2.3.4.5", False),
        ("fairlib.core.interfaces", False),
        ("tick:30", False),
        ("conformance.invalid:443", False),
        ("reports.example:443", False),
    ],
)
def test_the_host_pattern_sees_internal_names_and_skips_file_names(
    text: str, is_host: bool
) -> None:
    assert bool(_HOST.search(text)) is is_host, (text, _HOST.findall(text))


def _without_approved(text: str) -> str:
    for approved in sorted(ALLOWED_URLS | ALLOWED_EMAILS, key=len, reverse=True):
        text = text.replace(approved, " ")
    return text


@pytest.mark.parametrize("name", PUBLIC_FILES)
def test_every_host_name_is_in_an_approved_link_or_address(name: str) -> None:
    found = {m.group(0) for m in _HOST.finditer(_without_approved(_text(name)))}
    assert not found, (name, sorted(found))


# Files a public document names by path without linking them: a reader of the
# public page opens them next, so they carry no address or host name either.
NAMED_FILES = (
    "Makefile",
    "scripts/pip-audit-ignore.txt",
)


def _names_path(text: str, name: str) -> bool:
    """Whether text names the repository path as a path: in a code span of its
    own or as a link target, not as a word inside prose (Makefiles)."""
    path = re.escape(name)
    return bool(re.search(rf"`{path}`|\]\((?:\.\./)*{path}\)", text))


@pytest.mark.parametrize(
    ("text", "named"),
    [
        ("the Makefiles run", False),
        ("see docs/Makefile.md for more", False),
        ("the recipes in the `Makefile`", True),
        ("the [recipes](../../Makefile)", True),
    ],
)
def test_a_path_is_named_only_as_a_path(text: str, named: bool) -> None:
    assert _names_path(text, "Makefile") is named, text


def test_every_named_file_is_named_in_a_public_file() -> None:
    public = "\n".join(_text(name) for name in PUBLIC_FILES)
    for name in NAMED_FILES:
        assert _names_path(public, name), name


@pytest.mark.parametrize("name", NAMED_FILES)
def test_a_named_file_carries_no_address_or_host_name(name: str) -> None:
    text = _without_approved(_text(name))
    assert not set(_EMAIL.findall(text)), name
    found = {m.group(0) for m in _HOST.finditer(text)}
    assert not found, (name, sorted(found))


def test_the_versioning_policy_states_the_python_window_and_the_floors() -> None:
    """The Python rule names the add window and the end-of-life drop, the
    dependency rule says a floor is for compatibility and the lock is the
    secure set, and the interface classes are imported from the top level."""
    text = " ".join(_text("docs/VERSIONING.md").split())
    for phrase in (
        "no later than three months after its final release",
        "dropped only after its end of life, in a minor release",
        "a compatibility floor, not a security floor",
        "The secure set is `uv.lock`",
        "No release lowers an upper bound below a version a previous 1.x release accepted",
        "Every public name, interfaces included, is imported from the top level",
        "the abstract base classes in `fairlib/core/interfaces/` that `fairlib.__all__` names",
        "needs `fair-llm[all]`",
    ):
        assert phrase in text, phrase
    assert "every CPython version that is not past its end of life" not in text
    assert "never narrows a range" not in text
    assert "imported from their own" not in text
