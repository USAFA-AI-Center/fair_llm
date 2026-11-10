# <NOT_REVIEWED>
# tests/test_pyright_baseline.py
"""The pyright type gate compares a run against a committed, ratcheting baseline.

The tests feed saved pyright JSON reports and baseline files to the script, so
pyright itself never runs here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import pyright_baseline
from scripts.pyright_baseline import ROOT, main, normalize_report


def _diagnostic(
    relative: str,
    message: str,
    rule: str | None = "reportArgumentType",
    severity: str = "error",
) -> dict[str, Any]:
    diagnostic: dict[str, Any] = {
        "file": str(ROOT / relative),
        "severity": severity,
        "message": message,
        "range": {
            "start": {"line": 10, "character": 4},
            "end": {"line": 10, "character": 9},
        },
    }
    if rule is not None:
        diagnostic["rule"] = rule
    return diagnostic


def _report(*diagnostics: dict[str, Any], files: int = 3) -> dict[str, Any]:
    return {
        "version": "1.1.411",
        "summary": {"filesAnalyzed": files, "errorCount": len(diagnostics)},
        "generalDiagnostics": list(diagnostics),
    }


def _write_report(tmp_path: Path, report: object) -> Path:
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def _baseline_text(*lines: str) -> str:
    return "# pyright baseline\n" + "".join(line + "\n" for line in lines)


_A = "fairlib/modules/a.py\treportArgumentType\tArgument is wrong"
_B = "fairlib/modules/b.py\treportOptionalMemberAccess\tMember is unknown"


def _run(tmp_path: Path, report: object, baseline: str | None, *flags: str) -> int:
    baseline_path = tmp_path / "baseline.txt"
    if baseline is not None:
        baseline_path.write_text(baseline, encoding="utf-8")
    argv = [
        "--report",
        str(_write_report(tmp_path, report)),
        "--baseline",
        str(baseline_path),
        *flags,
    ]
    return main(argv)


def test_normalization_drops_positions_collapses_whitespace_and_strips_the_root() -> (
    None
):
    report = _report(
        _diagnostic(
            "fairlib/modules/a.py",
            f'Argument\u00a0of type\n  "{ROOT}/x" is wrong',
        ),
        _diagnostic("fairlib/modules/a.py", "Import cycle", rule=None),
        _diagnostic("fairlib/modules/a.py", "Just a warning", severity="warning"),
    )
    counts, error = normalize_report(report, ROOT)
    assert error is None
    assert counts == {
        (
            "fairlib/modules/a.py",
            "reportArgumentType",
            'Argument of type "/x" is wrong',
        ): 1,
        ("fairlib/modules/a.py", "-", "Import cycle"): 1,
    }


def test_an_unchanged_tree_passes(tmp_path: Path) -> None:
    report = _report(
        _diagnostic("fairlib/modules/a.py", "Argument is wrong"),
        _diagnostic(
            "fairlib/modules/b.py", "Member is unknown", "reportOptionalMemberAccess"
        ),
    )
    assert _run(tmp_path, report, _baseline_text(f"1\t{_A}", f"1\t{_B}")) == 0


def test_a_new_error_fails(tmp_path: Path) -> None:
    report = _report(
        _diagnostic("fairlib/modules/a.py", "Argument is wrong"),
        _diagnostic(
            "fairlib/modules/b.py", "Member is unknown", "reportOptionalMemberAccess"
        ),
    )
    assert _run(tmp_path, report, _baseline_text(f"1\t{_A}")) == 1


def test_a_count_increase_fails(tmp_path: Path) -> None:
    report = _report(
        _diagnostic("fairlib/modules/a.py", "Argument is wrong"),
        _diagnostic("fairlib/modules/a.py", "Argument is wrong"),
    )
    assert _run(tmp_path, report, _baseline_text(f"1\t{_A}")) == 1


def test_a_stale_entry_fails(tmp_path: Path) -> None:
    report = _report(_diagnostic("fairlib/modules/a.py", "Argument is wrong"))
    assert _run(tmp_path, report, _baseline_text(f"1\t{_A}", f"1\t{_B}")) == 1


def test_a_count_decrease_fails(tmp_path: Path) -> None:
    report = _report(_diagnostic("fairlib/modules/a.py", "Argument is wrong"))
    assert _run(tmp_path, report, _baseline_text(f"2\t{_A}")) == 1


def test_an_error_in_the_contract_layer_fails_even_when_listed(tmp_path: Path) -> None:
    contract = "fairlib/core/interfaces/tools.py\treportArgumentType\tArgument is wrong"
    report = _report(
        _diagnostic("fairlib/core/interfaces/tools.py", "Argument is wrong")
    )
    assert _run(tmp_path, report, _baseline_text(f"1\t{contract}")) == 1


def test_update_with_only_fixed_errors_writes_the_smaller_baseline(
    tmp_path: Path,
) -> None:
    report = _report(_diagnostic("fairlib/modules/a.py", "Argument is wrong"))
    assert (
        _run(tmp_path, report, _baseline_text(f"2\t{_A}", f"1\t{_B}"), "--update") == 0
    )
    written = (tmp_path / "baseline.txt").read_text(encoding="utf-8")
    entries = [line for line in written.splitlines() if not line.startswith("#")]
    assert entries == [f"1\t{_A}"]


def test_update_refuses_new_errors_without_accept_new(tmp_path: Path) -> None:
    report = _report(
        _diagnostic(
            "fairlib/modules/b.py", "Member is unknown", "reportOptionalMemberAccess"
        )
    )
    original = _baseline_text(f"1\t{_A}")
    assert _run(tmp_path, report, original, "--update") == 1
    assert (tmp_path / "baseline.txt").read_text(encoding="utf-8") == original


def test_update_refuses_while_a_contract_layer_error_exists(tmp_path: Path) -> None:
    report = _report(
        _diagnostic(
            "fairlib/__init__.py", "Import is unknown", "reportAttributeAccessIssue"
        )
    )
    original = _baseline_text(f"1\t{_A}")
    assert _run(tmp_path, report, original, "--update", "--accept-new") == 1
    assert (tmp_path / "baseline.txt").read_text(encoding="utf-8") == original


def test_update_with_accept_new_creates_a_missing_baseline(tmp_path: Path) -> None:
    report = _report(_diagnostic("fairlib/modules/a.py", "Argument is wrong"))
    assert _run(tmp_path, report, None, "--update", "--accept-new") == 0
    written = (tmp_path / "baseline.txt").read_text(encoding="utf-8")
    assert f"1\t{_A}" in written.splitlines()


def test_update_alone_with_a_missing_baseline_exits_2(tmp_path: Path) -> None:
    report = _report(_diagnostic("fairlib/modules/a.py", "Argument is wrong"))
    assert _run(tmp_path, report, None, "--update") == 2
    assert not (tmp_path / "baseline.txt").exists()


def test_check_with_a_missing_baseline_exits_2(tmp_path: Path) -> None:
    report = _report(_diagnostic("fairlib/modules/a.py", "Argument is wrong"))
    assert _run(tmp_path, report, None) == 2


def test_a_malformed_baseline_exits_2(tmp_path: Path) -> None:
    report = _report(_diagnostic("fairlib/modules/a.py", "Argument is wrong"))
    assert _run(tmp_path, report, _baseline_text("one\tfairlib/modules/a.py")) == 2


@pytest.mark.parametrize(
    "report",
    [
        {"summary": {"filesAnalyzed": 3}},
        _report(files=0),
        ["not", "a", "report"],
    ],
    ids=["no-diagnostics", "nothing-analyzed", "not-an-object"],
)
def test_an_unusable_pyright_report_exits_2(tmp_path: Path, report: object) -> None:
    assert _run(tmp_path, report, _baseline_text(f"1\t{_A}")) == 2


def _verifytypes(venv: Path, *, marked: bool = True, inside: bool = True) -> dict:
    package = venv / "lib" / "python3.12" / "site-packages" / "fairlib"
    root = package if inside else Path("/elsewhere/fair_llm/fairlib")
    completeness: dict[str, Any] = {
        "packageName": "fairlib",
        "moduleRootDirectory": str(root),
        "completenessScore": 0.8741847826086957 if marked else 0,
    }
    diagnostics = []
    if marked:
        completeness["pyTypedPath"] = str(root / "py.typed")
    else:
        diagnostics.append(
            {"file": "", "severity": "error", "message": "No py.typed file found"}
        )
    return {"typeCompleteness": completeness, "generalDiagnostics": diagnostics}


def test_check_verifytypes_accepts_a_marked_package_in_the_venv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    venv = tmp_path / "venv"
    report = _write_report(tmp_path, _verifytypes(venv))
    assert main(["check-verifytypes", str(report), str(venv)]) == 0
    assert "87.4%" in capsys.readouterr().out


def test_check_verifytypes_refuses_a_missing_marker_or_a_package_outside_the_venv(
    tmp_path: Path,
) -> None:
    venv = tmp_path / "venv"
    unmarked = _write_report(tmp_path, _verifytypes(venv, marked=False))
    assert main(["check-verifytypes", str(unmarked), str(venv)]) == 1
    outside = _write_report(tmp_path, _verifytypes(venv, inside=False))
    assert main(["check-verifytypes", str(outside), str(venv)]) == 1
    split = _verifytypes(venv)
    split["typeCompleteness"]["moduleRootDirectory"] = "/elsewhere/fair_llm/fairlib"
    split_report = _write_report(tmp_path, split)
    assert main(["check-verifytypes", str(split_report), str(venv)]) == 1


def test_check_verifytypes_refuses_empty_or_invalid_json(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    report = tmp_path / "report.json"
    for content in ("", "{not json"):
        report.write_text(content, encoding="utf-8")
        assert main(["check-verifytypes", str(report), str(venv)]) == 1


class _Completed:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_the_gate_runs_pyright_with_its_interpreter_and_reads_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    report = _report(_diagnostic("fairlib/modules/a.py", "Argument is wrong"))

    def fake_run(cmd: list[str], **kwargs: Any) -> _Completed:
        calls.append({"cmd": cmd, **kwargs})
        return _Completed(1, stdout=json.dumps(report))

    monkeypatch.setattr(pyright_baseline.subprocess, "run", fake_run)
    baseline = tmp_path / "baseline.txt"
    baseline.write_text(_baseline_text(f"1\t{_A}"), encoding="utf-8")
    assert main(["--baseline", str(baseline)]) == 0
    (call,) = calls
    assert call["cmd"][1:4] == ["-m", "pyright", "--outputjson"]
    assert "--pythonpath" in call["cmd"]
    assert call["cwd"] == ROOT
    assert call["env"]["PYRIGHT_PYTHON_IGNORE_WARNINGS"] == "1"


def test_a_crashed_pyright_run_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pyright_baseline.subprocess,
        "run",
        lambda cmd, **kwargs: _Completed(2, stderr="internal error"),
    )
    baseline = tmp_path / "baseline.txt"
    baseline.write_text(_baseline_text(f"1\t{_A}"), encoding="utf-8")
    assert main(["--baseline", str(baseline)]) == 2


def test_a_pyright_that_cannot_start_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(cmd: list[str], **kwargs: Any) -> _Completed:
        raise FileNotFoundError("pyright is not installed")

    monkeypatch.setattr(pyright_baseline.subprocess, "run", refuse)
    baseline = tmp_path / "baseline.txt"
    baseline.write_text(_baseline_text(f"1\t{_A}"), encoding="utf-8")
    assert main(["--baseline", str(baseline)]) == 2


def test_a_missing_report_file_exits_2(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.txt"
    baseline.write_text(_baseline_text(f"1\t{_A}"), encoding="utf-8")
    missing = tmp_path / "no-report.json"
    assert main(["--report", str(missing), "--baseline", str(baseline)]) == 2


def test_a_baseline_that_cannot_be_written_exits_2(tmp_path: Path) -> None:
    report = _write_report(
        tmp_path, _report(_diagnostic("fairlib/modules/a.py", "Argument is wrong"))
    )
    unwritable = tmp_path / "no-such-directory" / "baseline.txt"
    argv = [
        "--report",
        str(report),
        "--baseline",
        str(unwritable),
        "--update",
        "--accept-new",
    ]
    assert main(argv) == 2
    assert not unwritable.exists()


def test_floor_comparison_refuses_a_drop_and_accepts_equal_or_higher() -> None:
    from scripts.pyright_baseline import compare_to_floor

    assert compare_to_floor(0.874, 0.874) is None
    assert compare_to_floor(0.9, 0.874) is None
    error = compare_to_floor(0.8, 0.874)
    assert error is not None and "below the committed floor" in error


def test_floor_file_parses_one_fraction_and_refuses_anything_else() -> None:
    from scripts.pyright_baseline import parse_floor

    assert parse_floor("# comment\n0.5\n") == (0.5, None)
    for bad in ("", "abc\n", "1.5\n", "-0.1\n", "0.5\n0.6\n", "nan\n"):
        value, error = parse_floor(bad)
        assert value is None and error is not None


def test_check_verifytypes_holds_the_score_to_a_floor_file(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    report = _write_report(tmp_path, _verifytypes(venv))
    floor = tmp_path / "floor.txt"
    floor.write_text("0.87\n", encoding="utf-8")
    assert (
        main(["check-verifytypes", str(report), str(venv), "--floor", str(floor)]) == 0
    )
    floor.write_text("0.9\n", encoding="utf-8")
    assert (
        main(["check-verifytypes", str(report), str(venv), "--floor", str(floor)]) == 1
    )


def test_the_committed_floor_file_parses_and_package_smoke_reads_it() -> None:
    from scripts.pyright_baseline import FLOOR_FILE, parse_floor

    value, error = parse_floor(FLOOR_FILE.read_text(encoding="utf-8"))
    assert error is None and value is not None and 0 < value <= 1
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "scripts/pyright-floor.txt" in makefile
