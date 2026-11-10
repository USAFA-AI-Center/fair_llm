# <NOT_REVIEWED>
# tests/scripts/test_lb_load_rig.py
"""The live load rig's process tenancy: it signals only processes it started.

The rig keeps the PIDs of what it started in a state directory only its
user can enter, each beside the start time the kernel reports for it, and
signals a PID only while that PID still names the recorded process. These
rows run the script's own entries with the state planted by the test: a
PID of -1, the PID of an unrelated process, a state directory that is a
symlink, and a second invocation refused while a first rig holds its port.
Each row runs a copy of the script in a tree of its own, whose venv python
and Ollama binary are stand-ins and whose GPUs and HTTP reads are answered
by stand-in nvidia-smi and curl commands, so no row starts an Ollama
server, a GPU process or the manager, and none depends on this host's
venv or models directory.
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Iterator, List, Optional

import pytest

from fairlib.evaluation import load as load_module

ROOT = Path(__file__).resolve().parents[2]
RIG = ROOT / "scripts" / "lb_load_rig.sh"
MANAGER_PORT = 18123
OLLAMA_PORTS = (11460, 11461)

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


# The venv python of the rig's tree: the manager is a process that waits
# to be stopped; anything else runs on the interpreter running the tests.
_PYTHON = """\
#!/bin/sh
case "$1" in
    */lb_reference_manager.py) exec sleep 600 ;;
esac
exec "{python}" "$@"
"""

# nvidia-smi on a host with GPU2 and GPU3, each running only the rig's
# Ollama server on its port.
_NVIDIA_SMI = """\
#!/bin/sh
state="$XDG_RUNTIME_DIR/fairlib-lb-rig"
case "$*" in
    *--query-gpu=uuid*)
        case "$*" in
            *"-i 2 "*) echo GPU-stub-2 ;;
            *) echo GPU-stub-3 ;;
        esac
        ;;
    *--query-gpu=name*) echo Stub GPU ;;
    *--query-compute-apps*)
        for pair in 11460:GPU-stub-2 11461:GPU-stub-3; do
            file="$state/ollama-${pair%%:*}.pid"
            if [ -f "$file" ] && read -r pid start <"$file"; then
                echo "$pid, ${pair#*:}"
            fi
        done
        ;;
esac
exit 0
"""

# curl against servers that are up: a read to /dev/null succeeds, and the
# version and model reads answer.
_CURL = """\
#!/bin/sh
for arg in "$@"; do
    [ "$arg" != "-o" ] || exit 0
done
for arg in "$@"; do
    case "$arg" in
        */api/version) echo '{"version": "stub"}' ;;
        */api/tags) echo '{"models": []}' ;;
    esac
done
exit 0
"""


def _executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


class _Rig:
    """Runs a copy of the rig script with its state, output and home under one test directory.

    The copy's tree holds a stand-in venv python, and PATH starts with
    stand-in nvidia-smi and curl commands; with free_ports, ss reports no
    listener either, so a rig on this host does not refuse the run.
    """

    def __init__(self, base: Path, *, free_ports: bool = False) -> None:
        self.base = base
        tree = base / "root"
        (tree / "scripts").mkdir(parents=True)
        self.script = tree / "scripts" / "lb_load_rig.sh"
        shutil.copy2(RIG, self.script)
        (tree / ".venv" / "bin").mkdir(parents=True)
        _executable(
            tree / ".venv" / "bin" / "python", _PYTHON.format(python=sys.executable)
        )
        bin_dir = base / "bin"
        bin_dir.mkdir()
        _executable(bin_dir / "nvidia-smi", _NVIDIA_SMI)
        _executable(bin_dir / "curl", _CURL)
        if free_ports:
            _executable(bin_dir / "ss", "#!/bin/sh\nexit 0\n")
        models = base / "models"
        models.mkdir()
        self.run_dir = base / "run"
        self.run_dir.mkdir(mode=0o700)
        self.state = self.run_dir / "fairlib-lb-rig"
        # The shared temporary directory, which the rig must never read.
        self.tmp = base / "tmp"
        self.shared_state = self.tmp / f"fairlib-lb-rig-{os.getuid()}"
        self.kill_log = base / "kill.log"
        # An Ollama server that runs until it is stopped.
        ollama = base / "ollama"
        _executable(ollama, "#!/bin/sh\nexec sleep 600\n")
        path = os.environ.get("PATH", "/usr/bin:/bin")
        self.env = {
            "PATH": f"{bin_dir}{os.pathsep}{path}",
            "HOME": str(base / "home"),
            "XDG_RUNTIME_DIR": str(self.run_dir),
            "TMPDIR": str(self.tmp),
            "LB_RIG_OUT": str(base / "out"),
            "LB_RIG_OLLAMA": str(ollama),
            "LB_RIG_MODELS": str(models),
            "LB_RIG_BASELINE": str(base / "baseline.json"),
            "KILL_LOG": str(self.kill_log),
        }

    def plant(self, name: str, content: str) -> None:
        """Write a state file where the rig keeps its state, and in the shared temp directory."""
        for directory in (self.state, self.shared_state):
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            (directory / name).write_text(content)

    def run(
        self,
        command: str,
        *,
        record_kills: bool = False,
        unset: tuple = (),
    ) -> subprocess.CompletedProcess:
        env = {name: value for name, value in self.env.items() if name not in unset}
        if record_kills:
            recorder = self.base / "recorded_kill.sh"
            recorder.write_text(_RECORDED_KILL)
            env["BASH_ENV"] = str(recorder)
        return subprocess.run(
            ["bash", str(self.script), command],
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


def _listening(port: int) -> bool:
    """Whether something on this host listens on port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


def test_an_invocation_refused_by_its_checks_leaves_a_running_rig_alone(
    rig: _Rig, bystander: subprocess.Popen
):
    # The bystander stands in for the first rig's manager; the second
    # invocation finds the manager's port taken and is refused.
    if any(_listening(port) for port in OLLAMA_PORTS):
        pytest.skip("a server on this host holds the rig's Ollama ports")
    rig.plant("manager.pid", f"{bystander.pid} {_start_of(bystander.pid)}\n")
    (rig.shared_state / "manager.pid").write_text(f"{bystander.pid}\n")
    listener = _busy(MANAGER_PORT)
    if listener is None:
        pytest.skip(f"a server on this host holds port {MANAGER_PORT}")
    try:
        result = rig.run("up")
    finally:
        listener.close()
    assert result.returncode == 4
    assert f"port {MANAGER_PORT} is in use" in result.stderr
    assert bystander.poll() is None
    assert (rig.state / "manager.pid").exists()


def _stat_fields(pid: int) -> Optional[List[str]]:
    """The fields of /proc/<pid>/stat after the process name, or None when it is gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()


def _live_in_group(group: int) -> List[int]:
    """The PIDs of process group group that are running (not ended and unreaped)."""
    live = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        fields = _stat_fields(int(entry.name))
        if fields is not None and fields[0] != "Z" and int(fields[2]) == group:
            live.append(int(entry.name))
    return live


def _children(pid: int, argv: List[str]) -> List[int]:
    """The running children of pid whose command line is argv."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        fields = _stat_fields(int(entry.name))
        if fields is None or fields[0] == "Z" or int(fields[1]) != pid:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().split(b"\0")[:-1]
        except OSError:
            continue
        if [part.decode() for part in cmdline] == argv:
            found.append(int(entry.name))
    return found


def _until(condition, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


@pytest.mark.parametrize(
    "sent, code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)], ids=["INT", "TERM"]
)
def test_an_interrupted_rig_up_leaves_no_process_of_its_own(
    tmp_path: Path, sent: int, code: int
):
    rig = _Rig(tmp_path, free_ports=True)
    log = tmp_path / "rig.log"
    with log.open("w") as stderr:
        process = subprocess.Popen(
            ["bash", str(rig.script), "up"],
            cwd=tmp_path,
            env=rig.env,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            start_new_session=True,
        )
    try:
        assert _until(lambda: "rig up:" in log.read_text(), 60), log.read_text()
        # The rig holds itself up on a sleep of its own.
        assert _until(lambda: _children(process.pid, ["sleep", "3600"]), 10)
        process.send_signal(sent)
        assert process.wait(timeout=60) == code, log.read_text()
        # Every process the rig started, that sleep included, is gone.
        assert _until(lambda: not _live_in_group(process.pid), 10), [
            _stat_fields(pid) for pid in _live_in_group(process.pid)
        ]
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)
    gated = " ".join(str(level) for level in load_module.GATED_LEVELS)
    assert f"levels gated against a baseline: {gated}" in log.read_text()


def test_a_rig_with_neither_runtime_nor_home_directory_refuses_with_its_own_code(
    rig: _Rig,
):
    result = rig.run("down", unset=("HOME", "XDG_RUNTIME_DIR"))
    assert result.returncode == 4, result.stderr
    assert "XDG_RUNTIME_DIR" in result.stderr
    assert "unbound variable" not in result.stderr


def test_the_rig_reads_no_state_from_the_shared_temporary_directory(rig: _Rig):
    rig.plant("manager.pid", "-1\n")
    result = rig.run("down", record_kills=True)
    assert result.returncode == 0, result.stderr
    # The planted file there is left as it was: the rig never opened it.
    assert (rig.shared_state / "manager.pid").read_text() == "-1\n"
    assert rig.signals() == []
