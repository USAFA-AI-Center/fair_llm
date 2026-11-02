# <NOT_REVIEWED>
"""The entry point that runs model-written code inside an isolated child.

AbstractSecurityManager.sandbox_code_execution runs run_code, always at
IsolationLevel.ISOLATED. Model-written code runs only in a child at that level,
here or in a code tool's driver (code_drivers, which reads the level the same
way). run_code refuses to run the code unless current_isolation answers the
isolated level, so a child that is only bounded never runs the code, even when
a caller reaches this entry point through run_bounded at a weaker level. What
holds a child to the level it reports is the backend's: see AbstractWorkspace.

The code runs as the body of a fresh module whose globals are the
bindings. What it leaves in a global named result is the value of the run
and must be plain JSON data; what it prints returns with that value; the
files it writes at the top level of its working directory return to the
parent as the result's artifacts.
"""

import contextlib
import io
import sys
from typing import Mapping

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
from fairlib.core.security_context import current_isolation

__all__ = ["run_code"]

_RESULT = "result"
_MODULE_NAME = "__sandbox__"
_SOURCE_NAME = "<sandboxed code>"


@bounded_entry_point
def run_code(code: str, bindings: Mapping[str, JsonValue]) -> JsonValue:
    """Run code with bindings as its globals; return its result global and what it printed.

    Refused with SandboxUnavailableError, before the code is compiled,
    when this process does not run at the isolated level. A result that
    is not plain JSON data is refused with ConfigurationError; an exception
    the code raises is the run's own raise, what it printed first going to
    this process's standard output. What the code prints through sys.stdout
    is held in this process, so a print flood meets the memory bound rather
    than limits.compute.output_bytes.
    """
    level = current_isolation()
    if level is not IsolationLevel.ISOLATED:
        shown = "no level" if level is None else f"the {level.value} level"
        raise SandboxUnavailableError(
            "Model-written code runs only in a child at the isolated level, and "
            f"this process runs at {shown}. The code was not run.",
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
