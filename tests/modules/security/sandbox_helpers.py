# <NOT_REVIEWED>
# tests/modules/security/sandbox_helpers.py
"""What the tests of a bounded child share: its request frames, its reply decoder, its group.

They speak to the worker and the launcher directly, so they build the frames a
backend's parent would write and read the frames it would read back.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pytest

from fairlib.core import sandbox_worker as protocol
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.sandbox_worker import (
    FrameDecoder,
    RunTerms,
    build_launcher_request,
    build_request,
    encode_frame,
)
from fairlib.core.stream_run import child_settings_text
from fairlib.modules.security import confinement
from tests.modules.conftest import PATIENCE_SECONDS, _group_members

WORKER = Path(protocol.__file__).resolve()
SELFTEST_MODULE = "fairlib.modules.security.sandbox_selftest"
SCRIPT_MODULE = "fairlib.modules.security.code_drivers"
RUN_SCRIPT = f"{SCRIPT_MODULE}:run_script"
SHORT_WAIT = 20.0

_SUPPORT = confinement.probe_support()

isolation_supported = pytest.mark.skipif(
    not _SUPPORT.verified,
    reason=f"this host cannot run the isolated level: {_SUPPORT.reason}",
)


def group_members(group: int) -> list[int]:
    """Every live process of a group, read from /proc; a dead one its reaper holds is not."""
    return _group_members(group)


def wait_for(check: Any, seconds: float = PATIENCE_SECONDS) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.01)
    return bool(check())


def decoded(data: bytes) -> tuple[list[dict[str, Any]], Optional[str]]:
    decoder = FrameDecoder()
    frames = decoder.feed(data)
    return frames, decoder.finish()


def run_terms(**overrides: Any) -> RunTerms:
    """The terms of a request, every field at its plainest but those named."""
    values: dict[str, Any] = {
        "cpu_seconds": 0.0,
        "memory_bytes": 0,
        "wall_seconds": 0.0,
        "file_bytes": 0,
        "max_tasks": 0,
        "kill_grace_seconds": 0.0,
        "int_max_str_digits": 4300,
        "text_chars": 0,
        "required": "bounded",
    }
    values.update(overrides)
    return RunTerms(**values)


def launcher_request(command: Mapping[str, Any], **fields: Any) -> dict[str, Any]:
    """A launcher's request naming command, every other field at its plainest."""
    return build_launcher_request(run_terms(**fields), command=command)


def command_field(
    argv: Sequence[str],
    cwd: str,
    attest_fd: int,
    *,
    stdin_fd: Optional[int] = None,
    work_dir: Optional[str] = None,
    origins: Optional[Mapping[str, Sequence[str]]] = None,
    grants: Optional[Mapping[str, Sequence[str]]] = None,
) -> dict[str, Any]:
    """The command object of a launcher's request; work_dir defaults to cwd, the rules to none."""
    return {
        protocol.FIELD_ARGV: list(argv),
        protocol.FIELD_CWD: cwd,
        protocol.FIELD_STDIN_FD: stdin_fd,
        protocol.FIELD_ATTEST_FD: attest_fd,
        protocol.FIELD_WORK_DIR: cwd if work_dir is None else work_dir,
        protocol.FIELD_ORIGINS: {
            name: list((origins or {}).get(name, ())) for name in protocol.ORIGIN_FIELDS
        },
        protocol.FIELD_GRANTS: {
            name: list((grants or {}).get(name, ())) for name in protocol.GRANT_FIELDS
        },
    }


def worker_request(
    entry_point: Any,
    arguments: Any,
    *,
    collect_artifacts: Any = False,
    settings_text: Any = None,
    **terms: Any,
) -> dict[str, Any]:
    """A worker's request naming these fields, whatever they hold, the terms at their plainest."""
    return build_request(
        run_terms(**terms),
        entry_point=entry_point,
        arguments=arguments,
        collect_artifacts=collect_artifacts,
        settings_text=settings_text,
    )


def named_request(
    function: str, arguments: Optional[dict[str, Any]] = None, **fields: Any
) -> dict[str, Any]:
    """A worker's request for a function of the selftest module, or a full entry point."""
    entry = function if ":" in function else f"{SELFTEST_MODULE}:{function}"
    return worker_request(entry, arguments or {}, **fields)


def script_arguments(source: str) -> dict[str, Any]:
    """The arguments of RUN_SCRIPT that run source as main.py, Python in an isolated child."""
    encoded = base64.b64encode(source.encode("utf-8")).decode("ascii")
    return {"files": {"main.py": encoded}, "entry": "main.py"}


def named_run_frame(
    function: str,
    arguments: Optional[dict[str, Any]] = None,
    *,
    required: IsolationLevel,
    **fields: Any,
) -> bytes:
    """The request a named Python run writes to the worker's standard input."""
    frame = encode_frame(
        named_request(
            function,
            arguments,
            required=required.value,
            settings_text=(
                child_settings_text() if required is IsolationLevel.ISOLATED else None
            ),
            **fields,
        )
    )
    assert frame is not None
    return frame


def result_of(frames: list[dict[str, Any]]) -> dict[str, Any]:
    assert [frame["frame"] for frame in frames] == [
        protocol.FRAME_HANDSHAKE,
        protocol.FRAME_RESULT,
    ], frames
    return frames[1]
