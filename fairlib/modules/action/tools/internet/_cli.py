"""Bounded, non-interactive subprocesses for fixed internet operations.

This is an implementation helper, never a registered shell tool. Callers own
the executable, flags, and environment; model input is only argument data.
"""

import asyncio
import os
import signal
from collections.abc import Mapping

from fairlib.core.errors import ToolInvocationError

MAX_OUTPUT_BYTES = 1_000_000
_ENV_KEYS = ("PATH", "HOME", "SYSTEMROOT", "WINDIR", "TMPDIR", "TEMP", "LANG")


async def run_cli(
    tool_name: str,
    executable: str,
    *args: str,
    timeout: float = 30.0,
    env: Mapping[str, str] | None = None,
) -> str:
    """Drain both pipes with a combined byte cap; kill/reap on every early exit.

    stderr and partial stdout never become error observations: either may
    contain credentials or local configuration. POSIX children get their own
    process group so a timed-out backend cannot leave its descendants running.
    On Windows only the direct child can be terminated here.
    """
    child_env = {key: os.environ[key] for key in _ENV_KEYS if key in os.environ}
    child_env.update(env or {})
    child_env.update(NO_COLOR="1", CI="1")
    try:
        process = await asyncio.create_subprocess_exec(
            executable,
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=child_env,
            start_new_session=os.name == "posix",
        )
    except OSError:
        raise ToolInvocationError(
            f"{tool_name}: backend unavailable; install/configure {executable}.",
            tool_name=tool_name,
            retryable=False,
        ) from None

    size = 0

    async def drain(stream: asyncio.StreamReader | None, *, keep: bool) -> bytes:
        nonlocal size
        chunks: list[bytes] = []
        assert stream is not None
        while chunk := await stream.read(8192):
            size += len(chunk)
            if size > MAX_OUTPUT_BYTES:
                raise ToolInvocationError(
                    f"{tool_name}: backend output exceeded the byte limit.",
                    tool_name=tool_name,
                    kind=ToolInvocationError.Kind.RESOURCE_EXHAUSTED,
                )
            if keep:
                chunks.append(chunk)
        return b"".join(chunks)

    readers = [
        asyncio.create_task(drain(process.stdout, keep=True)),
        asyncio.create_task(drain(process.stderr, keep=False)),
    ]
    try:
        async with asyncio.timeout(timeout):
            stdout, _ = await asyncio.gather(*readers)
            await process.wait()
        if process.returncode:
            raise ToolInvocationError(
                f"{tool_name}: backend exited with status {process.returncode}; "
                "check its setup outside the agent.",
                tool_name=tool_name,
                retryable=False,
            )
        return stdout.decode("utf-8", errors="replace")
    except TimeoutError:
        raise ToolInvocationError(
            f"{tool_name} timed out.",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.TIMEOUT,
        ) from None
    finally:
        # Also clean up descendants that retained a pipe after their parent
        # exited. ProcessLookupError means the group is already gone.
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            elif process.returncode is None:
                process.kill()
        except ProcessLookupError:
            pass
        for reader in readers:
            reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)
        await process.wait()
