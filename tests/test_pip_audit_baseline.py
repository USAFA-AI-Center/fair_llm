"""Regression for pip-audit ignore attribution vs locked versions (SC-001)."""

from scripts.pip_audit_baseline import (
    active_ignore_ids,
    locked_package_versions,
    parse_ignore_entries_from_text,
)


def test_stale_attributions_are_dropped():
    text = """\
# comment
PYSEC-2026-1998  # urllib3==2.5.0
PYSEC-2026-1097  # aiohttp==3.12.13
CVE-2025-9999  # torch==2.7.1
GHSA-aaaa-bbbb-cccc
"""
    entries, err = parse_ignore_entries_from_text(text)
    assert err is None
    locked = locked_package_versions(
        "urllib3==2.6.3\naiohttp==3.14.3\ntorch==2.7.1\n"
    )
    active = active_ignore_ids(entries, locked)
    assert active == ["CVE-2025-9999", "GHSA-aaaa-bbbb-cccc"]


def test_matching_attributions_remain():
    text = "PYSEC-2026-1998  # urllib3==2.6.3\n"
    entries, err = parse_ignore_entries_from_text(text)
    assert err is None
    locked = locked_package_versions("urllib3==2.6.3\n")
    assert active_ignore_ids(entries, locked) == ["PYSEC-2026-1998"]
