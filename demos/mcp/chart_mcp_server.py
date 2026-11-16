# <REVIEWED_APPROVED>
# demos/mcp/chart_mcp_server.py
"""
An MCP server whose one tool answers with a caption and a PNG chart.

Overview:
    The server declares sales_chart over stdio. A call answers two content
    blocks: a text caption and an image block holding a small bar chart drawn
    here, three blue bars on white for Q1, Q2 and Q3, the middle one tallest.

Used by:
    - demos/mcp/demo_mcp_image_result.py, which spawns it as a child process
"""

import asyncio
import base64
import struct
import zlib
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import ImageContent, TextContent, Tool

CAPTION = "Quarterly sales chart: one bar each for Q1, Q2 and Q3, left to right."


def bar_chart_png() -> bytes:
    """A 96x64 PNG of three blue bars on white, their heights 24, 56 and 40."""
    width, height, heights = 96, 64, (24, 56, 40)
    rows = b""
    for y in range(height):
        rows += b"\x00"  # each PNG row starts with its filter type, none here
        for x in range(width):
            in_bar = 8 <= x % 32 < 24 and y >= height - heights[x // 32]
            rows += bytes((30, 80, 220) if in_bar else (255, 255, 255))

    def chunk(kind: bytes, data: bytes) -> bytes:
        checksum = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + checksum

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def create_chart_server() -> Server:
    """Create the server and the one tool it declares."""
    server = Server("charts")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name="sales_chart",
                description="Returns the quarterly sales chart as an image.",
                inputSchema={"type": "object", "properties": {}},
            )
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[Any]:
        image = base64.b64encode(bar_chart_png()).decode("ascii")
        return [
            TextContent(type="text", text=CAPTION),
            ImageContent(type="image", data=image, mimeType="image/png"),
        ]

    return server


async def main() -> None:
    server = create_chart_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream, server.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())
