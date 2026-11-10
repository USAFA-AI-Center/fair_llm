# <NOT_REVIEWED>
# tests/conformance/_printing_tool.py
"""A tool that prints on its standard output, for the tool suite's printing tests.

It lives apart from the test module because an isolated child rebuilds a tool
from its own module, and on LocalWorkspace that module may import only the
standard library, installed libraries and fairlib's core, modules and utils.
"""

import os
import sys

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)

PRINTED = "printed by the tool on its standard output"


class PrintingEchoTool(AbstractTool):
    """Prints PRINTED through print, sys.stdout.write and descriptor 1, then echoes."""

    name = "printing_echo"
    description = "Echo the input back, doubled, after printing on standard output."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        print(PRINTED)
        sys.stdout.write(PRINTED + "\n")
        sys.stdout.flush()
        os.write(1, (PRINTED + "\n").encode())
        if tool_input.input == "fail":
            raise ToolInvocationError("asked to fail", tool_name=self.name)
        return TextResult(result=f"echo: {tool_input.input} " * 8)


class IsolatedPrintingEchoTool(PrintingEchoTool):
    """The same tool, declared to run in a child at the isolated level."""

    isolation = IsolationLevel.ISOLATED
