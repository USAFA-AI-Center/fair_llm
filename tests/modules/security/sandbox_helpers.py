# <NOT_REVIEWED>
"""What the tests of a bounded child share: its request frames, its reply decoder, its group.

They speak to the worker and the launcher directly, so they build the frames a
backend's parent would write and read the frames it would read back.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from fairlib.core import sandbox_worker as protocol
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.sandbox_worker import FrameDecoder, build_request, encode_frame
from fairlib.modules.security import confinement
from fairlib.modules.security.bounded_runner import _child_settings_text
from tests.modules.conftest import PATIENCE_SECONDS

WORKER = Path(protocol.__file__).resolve()
SELFTEST_MODULE = "fairlib.modules.security.sandbox_selftest"
SHORT_WAIT = 20.0

_SUPPORT = confinement.probe_support()

isolation_supported = pytest.mark.skipif(
    not _SUPPORT.verified,
    reason=f"this host cannot run the isolated level: {_SUPPORT.reason}",
)


def group_members(group: int) -> list[int]:
    """Every live process of a group, read from /proc; a zombie is not alive."""
    members = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="ascii", errors="replace") as file:
                fields = file.read().rpartition(")")[2].split()
        except OSError:
            continue
        if int(fields[2]) == group and fields[0] != "Z":
            members.append(int(name))
    return members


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


def request_fields(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "entry_point": None,
        "arguments": {},
        "cpu_seconds": 0.0,
        "memory_bytes": 0,
        "wall_seconds": 0.0,
        "output_bytes": 0,
        "file_bytes": 0,
        "max_tasks": 0,
        "kill_grace_seconds": 0.0,
        "int_max_str_digits": 4300,
        "text_chars": 0,
        "origins": {name: [] for name in protocol.ORIGIN_FIELDS},
        "grants": {name: [] for name in protocol.GRANT_FIELDS},
        "required": "bounded",
        "collect_artifacts": False,
        "result_fd": None,
        "work_dir": "/",
    }
    values.update(overrides)
    return values


def named_fields(
    function: str, arguments: Optional[dict[str, Any]] = None, **fields: Any
) -> dict[str, Any]:
    entry = function if ":" in function else f"{SELFTEST_MODULE}:{function}"
    return request_fields(entry_point=entry, arguments=arguments or {}, **fields)


def named_run_frame(
    function: str,
    arguments: Optional[dict[str, Any]] = None,
    *,
    required: IsolationLevel,
    **fields: Any,
) -> bytes:
    """The request a named Python run writes to the worker's standard input."""
    frame = encode_frame(
        build_request(
            **named_fields(
                function,
                arguments,
                required=required.value,
                settings_text=(
                    _child_settings_text()
                    if required is IsolationLevel.ISOLATED
                    else None
                ),
                **fields,
            )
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
