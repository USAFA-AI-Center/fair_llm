# <REVIEWED_APPROVED>
# demos/security/precision_calculator.py
"""
An adopter's own tool that runs the host's bc program in an isolated child.

Overview:
    PrecisionCalculatorTool evaluates one bc expression at a chosen number
    of decimal places, with the function library its directory holds loaded
    first. Every declaration fairlib needs to run it in a confined child sits
    on the class: isolation asks for IsolationLevel.ISOLATED, executables
    names bc, the one host program the child may start, path_grants gives the
    child read access to the library directory, and bounded_construction
    returns the one constructor argument that rebuilds the tool there. The
    tool itself writes no sandbox code: acall starts bc and reads its answer,
    and the time bound comes from the dispatch, not from the tool.

Used by:
    - demos/security/demo_bounded_tool_evaluation.py
    The bounded child rebuilds the tool from its class path, so the demo
    imports it as demos.security.precision_calculator.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Mapping

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    IsolationLevel,
    JsonValue,
    PathGrants,
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolInvocationError,
    ToolOutput,
)


class PrecisionInput(BaseModel):
    expression: str = Field(
        description=(
            "One bc expression, such as sqrt(2) or binom(60, 30). It may call "
            "the bc math library (s, c, a, l, e, sqrt) and the library "
            "functions fact(n), binom(n, k) and pi()."
        )
    )
    scale: int = Field(
        default=0,
        ge=0,
        description="Decimal places to compute; 0 for an exact integer result",
    )


class PrecisionCalculatorTool(AbstractTool):
    name = "precision_calculator"
    description = (
        "Evaluates an arithmetic expression to any number of decimal places "
        "with the bc arbitrary-precision calculator, and returns every digit."
    )
    input_schema = PrecisionInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY
    isolation = IsolationLevel.ISOLATED
    executables = ("bc",)

    def __init__(self, library_dir: str) -> None:
        self.library_dir = str(Path(library_dir).resolve())
        self.path_grants = PathGrants(read=(self.library_dir,))

    def bounded_construction(self) -> Mapping[str, JsonValue]:
        """Return the library directory, the one argument that rebuilds this tool."""
        return {"library_dir": self.library_dir}

    async def acall(
        self, tool_input: PrecisionInput, context: ToolCallContext
    ) -> ToolOutput:
        bc = shutil.which("bc")
        if bc is None:
            raise ToolInvocationError(
                "The bc program is not on this process's PATH.", tool_name=self.name
            )
        libraries = sorted(str(path) for path in Path(self.library_dir).glob("*.bc"))
        program = f"scale={tool_input.scale}\n{tool_input.expression}\n"
        process = await asyncio.create_subprocess_exec(
            bc,
            "--mathlib",
            "--quiet",
            *libraries,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            # bc breaks long numbers across lines unless told not to.
            env={**os.environ, "BC_LINE_LENGTH": "0"},
        )
        stdout, stderr = await process.communicate(program.encode("utf-8"))
        errors = stderr.decode("utf-8", errors="replace").strip()
        if process.returncode != 0 or errors:
            raise ToolInvocationError(
                f"bc could not evaluate {tool_input.expression}: {errors}",
                tool_name=self.name,
            )
        return TextResult(result=stdout.decode("utf-8", errors="replace").strip())
