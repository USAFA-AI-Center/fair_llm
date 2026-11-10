# <NOT_REVIEWED>
# fairlib/modules/security/sandbox_launcher.py
"""The script a bounded child starts on, private to the backend that owns it.

The child starts on this file under -I, with no fairlib package on its path.
It loads the worker from core and the confinement module beside this file by
their paths, never through the fairlib package, whose import reads
configuration before the child has confined itself. It then serves the
worker's run, with the isolated level the worker leaves to a launcher, and
becomes the command its request names: the process confines itself, checks from
the kernel that the confinement is in force, attests on its attest pipe and
execs, so it keeps its pid, and its standard output and error are the command's.

Channels. The parent starts the child with descriptors 0, 1 and 2, and the write end
of an attest pipe handed over by number in the command. Descriptor 0 carries the
request and then stays open as the liveness channel: the parent never closes its end
while the run is wanted, and the end of that stream means the parent is gone. A forked
watcher reads it and ends the group, since no thread of this process survives the
exec. The attest pipe moves to a private close-on-exec descriptor and the number it
was handed is closed, so the command never holds it and it reaches its end at the
exec. A request that gives the child no usable attest pipe, a malformed frame or an
attest_fd that is missing, out of range or not open, leaves no reply channel: the
child writes one line of reason to descriptor 2, writes no frame, and exits with the
bad_request code. A failure of the launcher itself before it has a pipe does the same
and exits with the internal code.

This file runs unconfined, so it imports the standard library only. The worker
it loads is a module of its own, apart from fairlib.core.sandbox_worker, which
exists too once the entry point imports fairlib.
"""

import errno
import importlib.util
import os
import select
import signal
import sys
from types import ModuleType
from typing import Any, Optional, Union

_SECURITY_DIRECTORY = os.path.dirname(os.path.realpath(__file__))
_WORKER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(_SECURITY_DIRECTORY)), "core", "sandbox_worker.py"
)
_CONFINEMENT_PATH = os.path.join(_SECURITY_DIRECTORY, "confinement.py")
_WORKER_MODULE = "_fairlib_bounded_worker"
_CONFINEMENT_MODULE = "_fairlib_bounded_confinement"


def _load_by_path(name: str, path: str) -> ModuleType:
    """Load the file at path as a module named name, registered before it runs.

    A module defining dataclasses must be registered before it runs, and one
    that fails to load leaves no entry behind.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"No loader takes {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


_worker = _load_by_path(_WORKER_MODULE, _WORKER_PATH)


def _load_confinement() -> Union[ModuleType, str]:
    """Load the confinement module from the file beside this one, or say why not."""
    try:
        return _load_by_path(_CONFINEMENT_MODULE, _CONFINEMENT_PATH)
    except MemoryError:
        # Exhaustion under a memory bound is the bound, never a host that
        # cannot isolate; the run's own handler reports it.
        raise
    except Exception as exc:  # any failure to load it refuses the run
        name, text = _worker.describe_exception(exc, 200)
        return (
            f"The confinement module {_CONFINEMENT_PATH} did not load: {name}: {text}"
        )


_WATCHER_IGNORES: tuple[signal.Signals, ...] = (
    signal.SIGHUP,
    signal.SIGINT,
    signal.SIGQUIT,
    signal.SIGTERM,
    signal.SIGUSR1,
    signal.SIGUSR2,
    signal.SIGALRM,
    signal.SIGXCPU,
)
"""What the watcher ignores: a command that sends one of these to its group, as
kill 0 and the timeout program do, and ignores it itself, keeps its watcher."""

_WATCHER_READY_SECONDS = 5.0
"""How long the watcher has to say it is ready. SIGALRM, the wall backstop, is
blocked by then, so nothing else ends this wait when a watcher is stuck."""

_NO_BYTECODE_VARIABLE = "PYTHONDONTWRITEBYTECODE"

_PR_GET_SECCOMP = 21
_PR_GET_NO_NEW_PRIVS = 39
_SECCOMP_MODE_FILTER = 2

_DENIED_PROBE = "/"
"""A path no rule of the isolated level ever grants, the worker's rule_refusal
saying so. Opening it succeeds in any process Landlock does not confine, so a
denial proves the ruleset is in force for this thread."""


def _landlock_denies() -> bool:
    """Whether opening a path outside every rule is denied, as confinement makes it."""
    try:
        fd = os.open(_DENIED_PROBE, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as exc:
        return exc.errno == errno.EACCES
    os.close(fd)
    return False


def _confinement_gap(module: Any) -> Optional[str]:
    """Why the kernel does not hold this process confined; None when it does.

    The module is the loaded confinement module, whose prctl this asks with. What
    the steps of the confinement reported is not read: the kernel's own answers are.
    """
    if module.prctl(_PR_GET_SECCOMP)[0] != _SECCOMP_MODE_FILTER:
        return "the seccomp filter is not installed"
    if module.prctl(_PR_GET_NO_NEW_PRIVS)[0] != 1:
        return "no_new_privs is not set"
    if not _landlock_denies():
        return "the Landlock ruleset is not in force"
    return None


def _lies_within(path: str, roots: tuple[str, ...]) -> bool:
    return any(
        path == root or path.startswith(root.rstrip("/") + "/") for root in roots
    )


class _Launcher(_worker.Worker):
    """The worker's run, with the confinement and the command the worker leaves to a launcher."""

    def __init__(self) -> None:
        super().__init__()
        self._confinement_module: Optional[Union[ModuleType, str]] = None
        self._liveness_fd = -1

    def take_stream(self) -> None:
        """Leave standard output to the command: the reply goes on the attest pipe."""

    def accept(self, frame: Any) -> Any:
        """Take the attest pipe a frame names, then read the frame as a launcher's request.

        The pipe comes first, as a refusal needs somewhere to be written. The duplicate
        is close-on-exec and the inherited number is closed, so the command never holds
        the pipe.
        """
        number = _worker.attest_fd_of(frame)
        if number is None:
            return "The request's attest_fd is not a descriptor number of 3 or more."
        try:
            self.reply_fd = os.dup(number)
            os.close(number)
        except OSError:
            self.reply_fd = -1
            return f"The request's attest_fd {number} is not an open descriptor."
        return _worker.parse_launcher_request(frame)

    def send(self, reply: Any) -> int:
        """Write the reply on the attest pipe; with no pipe, say why on descriptor 2."""
        if self.reply_fd >= 0:
            return super().send(reply)
        line = _worker.bounded_text(reply.text or "", 200).encode("ascii", "replace")
        try:
            os.write(2, line + b"\n")
        except OSError:
            pass
        return _worker.EXIT_CODES[reply.status]

    def confine(self, request: Any) -> Any:
        """Load the confinement module for an isolated run, then apply the request's terms.

        The load comes before any limit: a write past a file size limit is cut
        short with no error, and a short bytecode file breaks every later import
        of the module.
        """
        if request.terms.required == _worker.ISOLATION_ISOLATED:
            self._confinement()
        return self.apply_terms(request)

    def hide_request_pipe(self) -> Any:
        """Keep the request pipe as the liveness channel, on a descriptor of its own."""
        try:
            self._liveness_fd = os.dup(0)
        except OSError as exc:
            name, text = _worker.describe_exception(exc, 200)
            return _worker.Reply(
                _worker.STATUS_CONFINEMENT_FAILED,
                f"The liveness watch could not be armed: {name}: {text}",
            )
        return super().hide_request_pipe()

    def isolate(self, request: Any) -> Optional[str]:
        """Confine this process to the isolated level; return why it could not be.

        The request is the worker's LauncherRequest. The ruleset grants the interpreter, its libraries, the fairlib code
        packages, the origins and the path grants its command names and the
        work directory it names, which must be the directory this child runs
        in. The child must lead its own process group, because the
        signal scope names that group. Every step is checked, and a step
        that does not take refuses the run: nothing runs half confined. A
        loader directory the rule set could not grant refuses nothing; its
        reason is kept for the handshake. Once every step has reported, the kernel
        is asked whether the confinement is in force, for every run at this level
        whatever it runs: that is what the level promises, and a check that fails
        refuses before the handshake attests the level and before any exec.
        """
        if not sys.platform.startswith("linux"):
            return "The isolated level runs on Linux only."
        if not self.owns_group:
            return (
                "The isolated child does not lead its own process group, so "
                "its signal scope cannot be drawn."
            )
        module = self._confinement()
        if isinstance(module, str):
            return module
        command = request.command
        support = module.probe_support()
        if not support.verified:
            return f"This host cannot confine the child: {support.reason}"
        table = module.table_for_machine(support.arch)
        if table is None:
            return f"The {support.arch} architecture has no syscall table."
        refusal = module.work_root_refusal(table, command.work_dir)
        if refusal is not None:
            return refusal
        layout = module.InterpreterLayout.current()
        rules = module.build_rule_set(
            command.work_dir,
            layout,
            walk=_worker.link_walk,
            refuse=_worker.rule_refusal,
            read_dirs=(*command.origin_read_dirs, *command.grant_read_dirs),
            read_files=(*command.origin_read_files, *command.grant_read_files),
            list_dirs=command.origin_list_dirs,
            write_dirs=command.grant_write_dirs,
            write_files=command.grant_write_files,
            bag_paths=(
                *command.grant_read_dirs,
                *command.grant_read_files,
                *command.grant_write_dirs,
                *command.grant_write_files,
            ),
        )
        if isinstance(rules, str):
            return rules
        self.library_refusal = module.interpreter_loader_refusal(
            layout, refuse=_worker.rule_refusal
        )
        scope = (
            module.SignalScope(pid=os.getpid(), pgid=os.getpid())
            if module.signal_scope_needed(support.landlock_abi)
            else None
        )
        program = module.build_seccomp_program(table, scope, os.getpid())
        refusal = _worker.single_threaded()
        if refusal is not None:
            return refusal
        for step in (
            lambda: module.set_no_new_privs(table),
            lambda: module.apply_landlock(table, rules, support.landlock_abi),
            lambda: module.apply_seccomp(table, program),
        ):
            failure = step()
            if failure is not None:
                return str(failure)
        gap = _confinement_gap(module)
        return None if gap is None else f"The confinement is not in force: {gap}."

    def serve(self, request: Any) -> Any:
        """Become the request's command, with a watcher in the group; return why not.

        The request is the worker's LauncherRequest. A command that cannot run is the
        not_runnable status: a working directory that cannot be entered or, at the
        isolated level, lies outside the rules the child holds, and a program exec
        refuses, which at that level is any the rules do not grant. A watcher that
        cannot start is the confinement_failed status.
        """
        command = request.command
        terms = request.terms
        refusal = self.limit_cpu(terms.cpu_seconds)
        if refusal is None:
            refusal = self.arm_file_size_signal(terms.file_bytes)
        if refusal is not None:
            return refusal
        reason = self._enter(request, command.cwd)
        if reason is not None:
            return _worker.Reply(_worker.STATUS_NOT_RUNNABLE, reason)
        if not self.owns_group:
            return _worker.Reply(
                _worker.STATUS_CONFINEMENT_FAILED,
                "The child does not lead its own process group, so a watcher "
                "could not end the command's group.",
            )
        unwatched = self._start_watcher(command)
        if unwatched is not None:
            return _worker.Reply(_worker.STATUS_CONFINEMENT_FAILED, unwatched)
        try:
            os.close(self._liveness_fd)
            if command.stdin_fd is not None:
                os.dup2(command.stdin_fd, 0)
                os.close(command.stdin_fd)
            # An ignored signal stays ignored across an exec: the interpreter
            # ignores two from its start, and an agent under nohup one more.
            # The two signals glibc reserves, which Python reports as None, are
            # not valid_signals and cannot be reset here: an agent ignoring one
            # hands it on.
            for number in signal.valid_signals():
                if signal.getsignal(number) == signal.SIG_IGN:
                    signal.signal(number, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_SETMASK, ())
            if terms.file_bytes != 0:
                # A write past a file size limit is cut short with no error, and
                # a Python program's short bytecode file breaks every later
                # import of that module, this run's or anyone's.
                os.environ[_NO_BYTECODE_VARIABLE] = "1"
            loader = _worker.attested_library_refusal(self.library_refusal)
            if (
                loader is not None
                and command.argv[1:] == _worker.STREAM_WORKER_ARGUMENTS
            ):
                # The worker this process becomes attests it in its own handshake,
                # and no other command's environment holds it, whatever its arguments.
                os.environ[_worker.LIBRARY_REFUSAL_VARIABLE] = loader
            os.execvpe(command.argv[0], command.argv, dict(os.environ))
        except (OSError, ValueError) as exc:
            name, text = _worker.describe_exception(exc, 200)
            return _worker.Reply(
                _worker.STATUS_NOT_RUNNABLE,
                _worker.bounded_text(
                    f"{command.argv[0]} could not start: {name}: {text}",
                    terms.text_chars,
                ),
            )

    def _enter(self, request: Any, cwd: str) -> Optional[str]:
        """Change to the command's working directory; return why it could not be.

        Landlock does not govern a change of directory, so at the isolated
        level the directory reached is held to the rules here.
        """
        try:
            os.chdir(cwd)
            reached = os.getcwd()
        except (OSError, ValueError) as exc:
            name, text = _worker.describe_exception(exc, 200)
            return f"The working directory {cwd} could not be entered: {name}: {text}"
        if request.terms.required == _worker.ISOLATION_ISOLATED and not _lies_within(
            reached,
            (
                request.command.work_dir,
                *request.command.grant_read_dirs,
                *request.command.grant_write_dirs,
            ),
        ):
            return (
                f"The working directory {reached} lies outside the rules this "
                "child was granted."
            )
        return None

    def _start_watcher(self, command: Any) -> Optional[str]:
        """Fork the process that ends the group when the parent is gone; return why not.

        A second fork leaves the command no child of its own that a wait of
        its would meet. The watcher stays in the group, where the end of the
        run kills it, and holds only the liveness channel: no output pipe, so
        an output stream reaches its end when the command's processes end, and
        no directory of the command's. The signals it ignores stay blocked
        from before the fork, so none reaches it before it ignores them; the
        command's own mask is cleared before the exec. This process waits a
        bounded time for one byte on a pipe from the watcher: the pipe's end or
        the time running out with no byte means the watcher died or stalled
        starting, and nothing runs unwatched.
        """
        signal.pthread_sigmask(signal.SIG_BLOCK, _WATCHER_IGNORES)
        try:
            ready_read, ready_write = os.pipe()
            try:
                try:
                    first = self._fork_watcher(command, ready_read, ready_write)
                finally:
                    os.close(ready_write)
                _, status = os.waitpid(first, 0)
                waiting, _, _ = select.select(
                    [ready_read], [], [], _WATCHER_READY_SECONDS
                )
                ready = os.read(ready_read, 1) if waiting else b""
            finally:
                os.close(ready_read)
        except OSError as exc:
            name, text = _worker.describe_exception(exc, 200)
            return f"The liveness watcher could not start: {name}: {text}"
        if status != 0:
            return "The liveness watcher could not start: its fork failed."
        if not ready:
            return "The liveness watcher could not start: it was never ready."
        return None

    def _fork_watcher(self, command: Any, ready_read: int, ready_write: int) -> int:
        """Fork twice, leaving the watcher in the grandchild; return the child's pid.

        The child ends here once the watcher is forked, so neither it nor the
        watcher ever returns to the caller.
        """
        first = os.fork()
        if first == 0:
            code = 1
            try:
                if os.fork() == 0:
                    self._watch_as_a_process(command, ready_read, ready_write)
                code = 0
            finally:
                os._exit(code)
        return first

    def _watch_as_a_process(
        self, command: Any, ready_read: int, ready_write: int
    ) -> None:
        """Let go of everything but the liveness channel, say so, then watch it.

        This process never returns to its caller's code: whatever fails here
        ends it with no byte written, which refuses the command.
        """
        try:
            for number in _WATCHER_IGNORES:
                signal.signal(number, signal.SIG_IGN)
            try:
                os.chdir("/")
            except OSError:
                pass
            for fd in (0, 1, 2, self.reply_fd, command.stdin_fd, ready_read):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            os.write(ready_write, b"\0")
            os.close(ready_write)
            self._watch(self._liveness_fd)
        finally:
            os._exit(1)

    def _watch(self, liveness_fd: int) -> None:
        """Block until the parent's end of the request pipe is gone, then end the group.

        Bytes that arrive are ignored. A read that fails means the descriptor was
        taken away, which is treated like the end of the stream.
        """
        while True:
            try:
                if not os.read(liveness_fd, _worker.READ_CHUNK_BYTES):
                    break
            except OSError:
                break
        os.killpg(os.getpgrp(), signal.SIGKILL)
        os.kill(os.getpid(), signal.SIGKILL)

    def _confinement(self) -> Union[ModuleType, str]:
        """The confinement module, loaded once, or why it could not be."""
        if self._confinement_module is None:
            self._confinement_module = _load_confinement()
        return self._confinement_module


def main() -> int:
    """Serve one request on the process's own descriptors; return the exit code."""
    return _Launcher().run()


if __name__ == "__main__":
    # The reply is written and the output streams are flushed by now. Leaving
    # through the interpreter's shutdown would wait for any thread the entry
    # point left running and run its exit handlers, holding a finished run
    # open until a bound ends it.
    os._exit(main())
