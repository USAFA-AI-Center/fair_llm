# <NOT_REVIEWED>
"""The entry point that runs model-written code inside an isolated child.

AbstractSecurityManager.sandbox_code_execution runs run_code, always at
IsolationLevel.ISOLATED. Model-written code runs only in an isolated child
that has checked its own confinement, here or in a code tool's driver
(code_drivers, which makes the same check, confinement_gap). run_code
refuses to run the code unless the process it runs in is confined: the
kernel must report the seccomp filter mode and no_new_privs, and a path
outside every Landlock rule must be denied. A child that is only bounded,
or confined by seccomp alone, therefore never runs the code, even when a
caller reaches this entry point through run_bounded at a weaker level.

The code runs as the body of a fresh module whose globals are the
bindings. What it leaves in a global named result is the value of the run
and must be plain JSON data; what it prints returns with that value; the
files it writes at the top level of its working directory return to the
parent as the result's artifacts.
"""

import contextlib
import errno
import io
import os
import sys
from typing import Mapping, Optional

from fairlib.core.errors import ConfigurationError, SandboxUnavailableError
from fairlib.core.limits import type_name
from fairlib.core.sandbox import (
    CODE_RUN_STDOUT,
    CODE_RUN_VALUE,
    IsolationLevel,
    JsonValue,
    bounded_entry_point,
    is_json_value,
)
from fairlib.modules.security.confinement import prctl

__all__ = ["run_code"]

_PR_GET_SECCOMP = 21
_PR_GET_NO_NEW_PRIVS = 39
_SECCOMP_MODE_FILTER = 2

_DENIED_PROBE = "/"
"""A path no Landlock rule of the isolated level ever grants.

Opening it succeeds in any process that Landlock does not confine, so a
denial proves the ruleset is in force for this thread."""

_RESULT = "result"
_MODULE_NAME = "__sandbox__"
_SOURCE_NAME = "<sandboxed code>"


def _landlock_denies() -> bool:
    """Whether opening a path outside every rule is denied, as confinement makes it."""
    try:
        fd = os.open(_DENIED_PROBE, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except PermissionError:
        return True
    except OSError as exc:
        return exc.errno == errno.EACCES
    os.close(fd)
    return False


def confinement_gap() -> Optional[str]:
    """Why this process is not confined enough to run model code; None when it is."""
    if prctl(_PR_GET_SECCOMP)[0] != _SECCOMP_MODE_FILTER:
        return "the seccomp filter is not installed"
    if prctl(_PR_GET_NO_NEW_PRIVS)[0] != 1:
        return "no_new_privs is not set"
    if not _landlock_denies():
        return "the Landlock ruleset is not in force"
    return None


@bounded_entry_point
def run_code(code: str, bindings: Mapping[str, JsonValue]) -> JsonValue:
    """Run code with bindings as its globals; return its result global and what it printed.

    Refused with SandboxUnavailableError, before the code is compiled,
    when this process is not confined at the isolated level. A result that
    is not plain JSON data is refused with ConfigurationError; an exception
    the code raises is the run's own raise, what it printed first going to
    this process's standard output. What the code prints through sys.stdout
    is held in this process, so a print flood meets the memory bound rather
    than limits.compute.output_bytes.
    """
    gap = confinement_gap()
    if gap is not None:
        raise SandboxUnavailableError(
            "Model-written code runs only in a child confined at the isolated "
            f"level, and this one is not: {gap}. The code was not run.",
            required=IsolationLevel.ISOLATED,
            available=(),
        )
    if type(code) is not str:
        raise ConfigurationError(
            f"The code to run must be a str, not a {type_name(code)}."
        )
    namespace: dict[str, object] = {"__name__": _MODULE_NAME}
    namespace.update(bindings)
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            exec(compile(code, _SOURCE_NAME, "exec"), namespace)
    except MemoryError:
        raise
    except BaseException:
        sys.stdout.write(printed.getvalue())
        raise
    value = namespace.get(_RESULT)
    if not is_json_value(value):
        raise ConfigurationError(
            f"The code left a {type_name(value)} in its result global, which is "
            "not plain JSON data."
        )
    return {CODE_RUN_VALUE: value, CODE_RUN_STDOUT: printed.getvalue()}
