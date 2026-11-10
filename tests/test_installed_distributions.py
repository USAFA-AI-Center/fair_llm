# <NOT_REVIEWED>
# tests/test_installed_distributions.py
"""The installed environment is consistent: no file has two owners.

Two distributions that install the same file overwrite each other, and the
one installed last wins whatever the resolver chose (typer and typer-slim
both shipped typer/__init__.py). The check reads every installed
distribution's RECORD, so it holds in whichever environment the suite runs
in: the locked development environment, a CI leg or the slim install.
"""

from __future__ import annotations

import importlib.metadata
from collections import defaultdict
from typing import Dict, List, Tuple


def _owners() -> Dict[str, List[Tuple[str, str, str]]]:
    """Each installed file path to its (distribution, hash, size) owners."""
    owners: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        for entry in distribution.files or ():
            path = entry.as_posix()
            parts = entry.parts
            if path.startswith("..") or any(
                part == "__pycache__" or part.endswith((".dist-info", ".egg-info"))
                for part in parts
            ):
                continue
            digest = entry.hash.value if entry.hash is not None else ""
            owners[path].append((name, digest, str(entry.size)))
    return owners


def _shared_empty_file(owners: List[Tuple[str, str, str]]) -> bool:
    """True when every owner installs the same empty file (a namespace stub)."""
    return (
        all(size == "0" for _, _, size in owners)
        and len({digest for _, digest, _ in owners}) == 1
    )


def test_no_file_is_owned_by_two_installed_distributions() -> None:
    shared = {
        path: sorted({name for name, _, _ in owners})
        for path, owners in _owners().items()
        if len({name for name, _, _ in owners}) > 1 and not _shared_empty_file(owners)
    }
    assert shared == {}


def test_an_identical_empty_file_is_not_a_collision() -> None:
    assert _shared_empty_file([("a", "47DE", "0"), ("b", "47DE", "0")])
    assert not _shared_empty_file([("a", "47DE", "0"), ("b", "47DF", "0")])
    assert not _shared_empty_file([("a", "47DE", "12"), ("b", "47DE", "12")])
