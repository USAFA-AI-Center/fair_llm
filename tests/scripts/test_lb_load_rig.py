"""The live load rig's process tenancy: it signals only processes it started.

The rig keeps the PIDs of what it started in a state directory only its
user can enter, each beside the start time the kernel reports for it, and
signals a PID only while that PID still names the recorded process. These
rows run the script's own entries with the state planted by the test: a
PID of -1, the PID of an unrelated process, a state directory that is a
symlink, and a second invocation refused while a first rig holds its port.
No row starts an Ollama server, a GPU process or the manager.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Iterator, List, Optional

import pytest

ROOT = Path(__file__).resolve().parents[2]
RIG = ROOT / "scripts" / "lb_load_rig.sh"
MANAGER_PORT = 18123

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not Path("/proc/self/stat").exists(),
    reason="the rig reads process start times from /proc",
)

# Replaces the kill builtin inside the rig: every signal it would send is
# written to KILL_LOG instead, and only kill -0 (a check, no signal) runs.
_RECORDED_KILL = """\
kill() {
    local arg
    for arg in "$@"; do
        if [ "$arg" = "-0" ]; then
            builtin kill "$@"
            return $?
        fi
    done
    printf '%s\\n' "$*" >>"$KILL_LOG"
}
"""


def _start_of(pid: int) -> str:
    """Field 22 of /proc/<pid>/stat: the process's start time."""
    stat = Path(f"/proc/{pid}/stat").read_text()
    return stat.rsplit(")", 1)[1].split()[19]


class _Rig:
    """Runs the rig script with its state, output and home under one test directory."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.run_dir = base / "run"
        self.run_dir.mkdir(mode=0o700)
        self.state = self.run_dir / "fairlib-lb-rig"
        # The shared temporary directory, which the rig must never read.
        self.tmp = base / "tmp"
        self.shared_state = self.tmp / f"fairlib-lb-rig-{os.getuid()}"
        self.kill_log = base / "kill.log"
        ollama = base / "ollama"
        ollama.write_text("#!/bin/sh\nexit 0\n")
        ollama.chmod(0o755)
        self.env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(base / "home"),
            "XDG_RUNTIME_DIR": str(self.run_dir),
            "TMPDIR": str(self.tmp),
            "LB_RIG_OUT": str(base / "out"),
            "LB_RIG_OLLAMA": str(ollama),
            "LB_RIG_BASELINE": str(base / "baseline.json"),
            "KILL_LOG": str(self.kill_log),
        }

    def plant(self, name: str, content: str) -> None:
        """Write a state file where the rig keeps its state, and in the shared temp directory."""
        for directory in (self.state, self.shared_state):
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            (directory / name).write_text(content)

    def run(
        self, command: str, *, record_kills: bool = False
    ) -> subprocess.CompletedProcess:
        env = dict(self.env)
        if record_kills:
            recorder = self.base / "recorded_kill.sh"
            recorder.write_text(_RECORDED_KILL)
            env["BASH_ENV"] = str(recorder)
        return subprocess.run(
            ["bash", str(RIG), command],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def signals(self) -> List[str]:
        if not self.kill_log.exists():
            return []
        return self.kill_log.read_text().splitlines()


@pytest.fixture
def rig(tmp_path: Path) -> _Rig:
    return _Rig(tmp_path)


@pytest.fixture
def bystander() -> Iterator[subprocess.Popen]:
    """A process the rig did not start, reaped the moment it ends.

    Reaped at once, so a stopped bystander leaves no zombie that still
    answers to its PID while the rig waits for it to go.
    """
    process = subprocess.Popen(["sleep", "60"])
    reaper = threading.Thread(target=process.wait, daemon=True)
    reaper.start()
    try:
        yield process
    finally:
        process.kill()
        reaper.join(10)


def test_a_planted_pid_of_minus_one_is_never_signalled(rig: _Rig):
    for name in ("manager.pid", "cli.pid", "sampler.pid", "ollama-11460.pid"):
        rig.plant(name, "-1\n")
    result = rig.run("down", record_kills=True)
    assert result.returncode == 0, result.stderr
    assert rig.signals() == []
    assert not (rig.state / "manager.pid").exists()


@pytest.mark.parametrize(
    "record",
    ["{pid}\n", "{pid} 1\n", "{pid} {start} extra\n", "{pid}abc {start}\n"],
    ids=["no-start-time", "another-start-time", "trailing-field", "not-a-number"],
)
def test_a_pid_file_naming_an_unrelated_process_does_not_stop_it(
    rig: _Rig, bystander: subprocess.Popen, record: str
):
    content = record.format(pid=bystander.pid, start=_start_of(bystander.pid))
    rig.plant("manager.pid", content)
    result = rig.run("down")
    assert result.returncode == 0, result.stderr
    assert bystander.poll() is None


def test_a_pid_file_that_still_names_its_process_stops_it(
    rig: _Rig, bystander: subprocess.Popen
):
    rig.state.mkdir(mode=0o700)
    (rig.state / "manager.pid").write_text(
        f"{bystander.pid} {_start_of(bystander.pid)}\n"
    )
    result = rig.run("down")
    assert result.returncode == 0, result.stderr
    assert bystander.wait(timeout=10) is not None
    assert not (rig.state / "manager.pid").exists()


def test_a_state_directory_that_is_a_symlink_is_refused(
    rig: _Rig, bystander: subprocess.Popen
):
    elsewhere = rig.base / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    (elsewhere / "manager.pid").write_text(
        f"{bystander.pid} {_start_of(bystander.pid)}\n"
    )
    rig.state.symlink_to(elsewhere)
    result = rig.run("down")
    assert result.returncode == 4
    assert "symlink" in result.stderr
    assert bystander.poll() is None
    assert (elsewhere / "manager.pid").exists()


def test_a_state_path_that_is_not_a_directory_is_refused(rig: _Rig):
    rig.state.write_text("not a directory\n")
    result = rig.run("down")
    assert result.returncode == 4
    assert "not a directory this user owns" in result.stderr


def test_the_state_directory_is_private_to_its_user(rig: _Rig):
    rig.state.mkdir(mode=0o755)
    rig.state.chmod(0o755)
    result = rig.run("down")
    assert result.returncode == 0, result.stderr
    assert rig.state.stat().st_mode & 0o777 == 0o700


def _busy(port: int) -> Optional[socket.socket]:
    """A socket listening on port, or None when something already listens there."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", port))
    except OSError:
        listener.close()
        return None
    listener.listen(1)
    return listener


def test_an_invocation_refused_by_its_checks_leaves_a_running_rig_alone(
    rig: _Rig, bystander: subprocess.Popen
):
    # The bystander stands in for the first rig's manager; the second
    # invocation finds the manager's port taken and is refused.
    rig.plant("manager.pid", f"{bystander.pid} {_start_of(bystander.pid)}\n")
    (rig.shared_state / "manager.pid").write_text(f"{bystander.pid}\n")
    listener = _busy(MANAGER_PORT)
    try:
        result = rig.run("up")
    finally:
        if listener is not None:
            listener.close()
    assert result.returncode == 4
    assert bystander.poll() is None
    assert (rig.state / "manager.pid").exists()


def test_the_rig_reads_no_state_from_the_shared_temporary_directory(rig: _Rig):
    rig.plant("manager.pid", "-1\n")
    result = rig.run("down", record_kills=True)
    assert result.returncode == 0, result.stderr
    # The planted file there is left as it was: the rig never opened it.
    assert (rig.shared_state / "manager.pid").read_text() == "-1\n"
    assert rig.signals() == []
