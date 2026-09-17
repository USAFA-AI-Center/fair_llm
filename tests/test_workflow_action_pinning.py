"""Regression: write-capable sync workflow pins checkout by commit SHA (SC-002)."""

from pathlib import Path

SYNC = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "sync-folder.yml"


def test_sync_folder_pins_checkout_by_sha():
    text = SYNC.read_text(encoding="utf-8")
    uses_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith("uses:")
    ]
    assert uses_lines
    assert all(
        "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1" in line
        for line in uses_lines
    )
    assert not any("actions/checkout@v" in line.split("#", 1)[0] for line in uses_lines)
    assert "secrets.PAT_TOKEN" in text
