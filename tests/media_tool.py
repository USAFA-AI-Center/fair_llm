# <NOT_REVIEWED>
# tests/media_tool.py
"""A tool whose result carries a media block, for the tests of media in tool results."""

from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import MediaBlock
from fairlib.core.types import (
    MediaResult,
    SideEffect,
    StringInput,
    ToolCallContext,
    ToolOutput,
)

PNG = b"\x89PNG\r\n\x1a\n\x00\xff"


class Snapshot(AbstractTool):
    """Answers a caption and one block of the media type its input names.

    An empty input names image/png.
    """

    name = "snapshot"
    description = "Takes a snapshot."
    input_schema = StringInput
    output_schema = MediaResult
    side_effect = SideEffect.READ_ONLY
    output_media = frozenset({"image/png"})

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        block = MediaBlock(tool_input.input or "image/png", PNG)
        return MediaResult(result="a chart", blocks=(block,))
