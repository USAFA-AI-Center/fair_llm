# tests/test_dependency_declarations.py
"""The declared dependency set matches what fairlib imports.

Two rules, read from pyproject.toml without installing anything: packages
fairlib never imports are not declared as runtime dependencies, and every
third-party module fairlib imports resolves to a declared distribution
(runtime or an optional extra). Transitive exact pins are not required to be
imported; ranges and transitive pins are a separate concern.
"""

from __future__ import annotations

import ast
import importlib.metadata
import re
import sys
import tomllib
from pathlib import Path
from typing import Dict, Iterator, Set

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]

# Import names that differ from their distribution name.
IMPORT_TO_DISTRIBUTION: Dict[str, str] = {
    "PIL": "pillow",
    "docx": "python-docx",
    "faiss": "faiss-cpu",
    # pydantic_core ships with pydantic, which pins its exact version.
    "pydantic_core": "pydantic",
    "google": "google-genai",
    "pptx": "python-pptx",
    "yaml": "pyyaml",
}

# Distributions fairlib does not import; they are not runtime dependencies.
UNDECLARED_RUNTIME = (
    "beautifulsoup4",
    "bs4",
    "matplotlib",
    "pypdf",
    "pypdf2",
    "python-dotenv",
    "typer",
)


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_name(requirement: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    assert match is not None, requirement
    return _normalize(match.group(1))


def _project() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]


def _runtime_names() -> Set[str]:
    return {_requirement_name(r) for r in _project()["dependencies"]}


def _declared_names() -> Set[str]:
    names = set(_runtime_names())
    for requirements in _project()["optional-dependencies"].values():
        for requirement in requirements:
            name = _requirement_name(requirement)
            if name != "fair-llm":
                names.add(name)
    return names


def _third_party_imports() -> Iterator[tuple[str, Path]]:
    stdlib = set(sys.stdlib_module_names)
    for path in sorted((ROOT / "fairlib").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top in stdlib or top == "fairlib":
                    continue
                yield top, path


@pytest.mark.parametrize("name", UNDECLARED_RUNTIME)
def test_unused_distribution_is_not_a_runtime_dependency(name: str) -> None:
    assert _normalize(name) not in _runtime_names()


def test_matplotlib_is_a_test_dependency() -> None:
    test_extra = {
        _requirement_name(r) for r in _project()["optional-dependencies"]["test"]
    }
    assert "matplotlib" in test_extra


def test_every_fairlib_import_resolves_to_a_declared_distribution() -> None:
    declared = _declared_names()
    missing = sorted(
        {
            f"{top} ({path.relative_to(ROOT)})"
            for top, path in _third_party_imports()
            if _normalize(IMPORT_TO_DISTRIBUTION.get(top, top)) not in declared
        }
    )
    assert missing == []


def test_the_import_walk_sees_third_party_modules() -> None:
    tops = {top for top, _ in _third_party_imports()}
    assert {"pydantic", "yaml", "numpy"} <= tops


# The ruled lightweight base: what fairlib's always-loaded core imports.
BASE = {"httpx", "pydantic", "pyyaml"}

# The ruled extras: one per optional backend, an alias, the union and the tools.
EXTRAS = {
    "openai",
    "anthropic",
    "gemini",
    "local",
    "huggingface",
    "grammar",
    "rag",
    "documents",
    "mcp",
    "math",
    "code",
    "all",
    "test",
    "docs",
}

# The tooling extras: the test suite and the documentation site, not backends.
TOOLING_EXTRAS = {"test", "docs"}

# The only upper bounds: next-major caps on the provider SDKs and transformers,
# mcp below the 2.x line the suite fails on, and the majors of the two packages
# whose own major is the contract.
CAPS = {
    "openai": "<4",
    "google-genai": "<3",
    "anthropic": "<2",
    "transformers": "<6",
    "mcp": "<2",
    "pydantic": "<3",
    "httpx": "<1",
}

# The floors: the lowest version the suite was proven on (a lowest-direct
# resolution run through the suite), never a guess below it.
FLOORS = {
    "httpx": "0.28.1",
    "pydantic": "2.12",
    "pyyaml": "6.0",
    "openai": "1.60",
    "anthropic": "1.0",
    "google-genai": "1.50.1",
    "sympy": "1.13.1",
    "pytest": "9.1.1",
    "numpy": "1.26",
    "pandas": "2.2",
    "pillow": "10.4",
    "python-docx": "1.1",
    "python-pptx": "1.0",
    "openpyxl": "3.1",
    "packaging": "23.0",
    "torch": "2.6",
    "transformers": "5.6",
    "accelerate": "1.0",
    "chromadb": "1.5.3",
    "faiss-cpu": "1.9",
    "sentence-transformers": "5.2",
    "pdf2image": "1.17",
    "pdfplumber": "0.11",
    "pytesseract": "0.3.10",
    "mcp": "1.30",
    "xgrammar": "0.2.0",
}

# The formatter and the type checker stay exact: the gate compares their output.
EXACT_TOOLS = {"ruff", "pyright"}


def _requirements() -> Iterator[tuple[str, str]]:
    """(extra or "", requirement) for the base and every extra, self-references left out."""
    for requirement in _project()["dependencies"]:
        yield "", requirement
    for extra, requirements in _project()["optional-dependencies"].items():
        for requirement in requirements:
            if _requirement_name(requirement) != "fair-llm":
                yield extra, requirement


def _specifier(requirement: str) -> SpecifierSet:
    return Requirement(requirement).specifier


def _extra_closure(extra: str) -> Set[str]:
    """The distribution names an extra installs, through the extras it names."""
    names: Set[str] = set()
    for requirement in _project()["optional-dependencies"][extra]:
        parsed = Requirement(requirement)
        if _normalize(parsed.name) == "fair-llm":
            for inner in parsed.extras:
                names |= _extra_closure(inner)
        else:
            names.add(_normalize(parsed.name))
    return names


def _guards() -> Iterator[tuple[Path, object, object]]:
    """(file, extra, package) of every missing_extra_error call in fairlib."""
    for path in sorted((ROOT / "fairlib").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if getattr(node.func, "id", None) != "missing_extra_error":
                continue
            values = {
                keyword.arg: keyword.value.value
                for keyword in node.keywords
                if isinstance(keyword.value, ast.Constant)
            }
            yield path, values.get("extra"), values.get("package")


def test_the_runtime_set_is_the_lightweight_base() -> None:
    assert _runtime_names() == BASE


def test_the_base_is_what_the_core_imports() -> None:
    core = {
        _normalize(IMPORT_TO_DISTRIBUTION.get(top, top))
        for top, path in _third_party_imports()
        if path.is_relative_to(ROOT / "fairlib" / "core")
    }
    assert core == BASE


def test_the_extras_are_the_ruled_ones() -> None:
    assert set(_project()["optional-dependencies"]) == EXTRAS


def test_all_installs_every_backend_extra() -> None:
    backends = EXTRAS - TOOLING_EXTRAS - {"all", "huggingface"}
    everything = set().union(*(_extra_closure(extra) for extra in backends))
    assert _extra_closure("all") == everything


def test_every_guard_names_an_extra_that_installs_its_package() -> None:
    wrong = []
    for path, extra, package in _guards():
        assert isinstance(package, str), path
        names = {_normalize(name.strip()) for name in package.split(",")}
        provided = _extra_closure(str(extra))
        if not names <= provided:
            wrong.append(
                f"{path.relative_to(ROOT)}: {extra} does not install {package}"
            )
    assert wrong == []


def test_no_requirement_outside_the_tools_is_an_exact_pin() -> None:
    pinned = [
        requirement
        for extra, requirement in _requirements()
        if any(spec.operator in ("==", "===") for spec in _specifier(requirement))
        and not (extra == "test" and _requirement_name(requirement) in EXACT_TOOLS)
    ]
    assert pinned == []


def test_every_requirement_has_a_floor() -> None:
    bare = [
        requirement
        for extra, requirement in _requirements()
        if _requirement_name(requirement) not in EXACT_TOOLS
        and not any(spec.operator == ">=" for spec in _specifier(requirement))
    ]
    assert bare == []


def test_the_upper_caps_are_exactly_the_ruled_ones() -> None:
    caps = {}
    for extra, requirement in _requirements():
        if extra in TOOLING_EXTRAS:
            continue
        for spec in _specifier(requirement):
            if spec.operator in ("<", "<=", "~=", "!="):
                caps[_requirement_name(requirement)] = str(spec)
    assert caps == CAPS


def test_the_floors_are_the_proven_ones() -> None:
    floors = {}
    for extra, requirement in _requirements():
        if extra in TOOLING_EXTRAS:
            continue
        for spec in _specifier(requirement):
            if spec.operator == ">=":
                floors[_requirement_name(requirement)] = spec.version
    assert floors == FLOORS


def test_posthog_is_not_declared() -> None:
    assert "posthog" not in {_requirement_name(r) for _, r in _requirements()}


@pytest.mark.parametrize(
    "name,refused,admitted",
    [
        # chromadb before 1.5 calls posthog with a signature posthog 6 removed.
        ("chromadb", "1.0.13", "1.5.3"),
        # transformers before 5.6 prints a LOAD REPORT banner on model load.
        ("transformers", "5.5.4", "5.6.0"),
        ("mcp", "2.0.0", "1.30.0"),
    ],
)
def test_a_measured_bound_refuses_the_failing_version(
    name: str, refused: str, admitted: str
) -> None:
    (requirement,) = [r for _, r in _requirements() if _requirement_name(r) == name]
    specifier = _specifier(requirement)
    assert refused not in specifier
    assert admitted in specifier


def _locked_versions() -> Dict[str, str]:
    with (ROOT / "uv.lock").open("rb") as handle:
        packages = tomllib.load(handle)["package"]
    return {_normalize(package["name"]): package["version"] for package in packages}


def test_the_lock_satisfies_every_declaration() -> None:
    locked = _locked_versions()
    unmet = [
        requirement
        for _, requirement in _requirements()
        if _requirement_name(requirement) in locked
        and locked[_requirement_name(requirement)] not in _specifier(requirement)
    ]
    assert unmet == []


def test_the_test_tools_floors_are_at_most_the_locked_versions() -> None:
    locked = _locked_versions()
    for requirement in _project()["optional-dependencies"]["test"]:
        name = _requirement_name(requirement)
        assert name in locked, name
        assert locked[name] in _specifier(requirement), requirement


def _test_imports() -> Set[str]:
    """Top-level third-party modules the tests and scripts import."""
    local = {"tests", "scripts", "fairlib", "conftest"}
    tops: Set[str] = set()
    stdlib = set(sys.stdlib_module_names)
    for folder in ("tests", "scripts"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            local.add(path.stem)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif (
                    isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
                ):
                    modules = [node.module]
                else:
                    continue
                tops.update(module.split(".")[0] for module in modules)
    return {top for top in tops - stdlib - local if not top.startswith("_")}


def test_tests_import_only_declared_distributions() -> None:
    providers = importlib.metadata.packages_distributions()
    declared = _runtime_names() | _extra_closure("all") | _extra_closure("test")

    def distributions(top: str) -> Set[str]:
        if top in IMPORT_TO_DISTRIBUTION:
            return {_normalize(IMPORT_TO_DISTRIBUTION[top])}
        return {_normalize(name) for name in providers.get(top, ())}

    undeclared = sorted(
        top
        for top in _test_imports()
        if distributions(top) and not distributions(top) & declared
    )
    assert undeclared == []
