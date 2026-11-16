# <REVIEWED_APPROVED>
# demos/mcp/notebook_mcp_server.py
"""
An MCP server that serves one fairlib tool, save_note, under a security manager.

Overview:
    The server registers SaveNoteTool in a ToolRegistry, wraps the registry
    in a ToolExecutor that holds a SecurityManager, and serves the
    executor over stdio with MCPServer. Every call a client sends is
    dispatched through that executor, so the manager screens the call's
    input before the tool runs, whoever the client is. The notes live in
    this process and last as long as it does. Nothing here prints:
    stdout is the MCP channel, and the server's log goes to stderr.

Used by:
    - demos/mcp/demo_mcp_server.py, which spawns it as a child process
"""

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    LocalWorkspace,
    MCPServer,
    SecurityManager,
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
)


class Note(BaseModel):
    text: str = Field(description="The note's text, exactly as it should be saved")


class SaveNoteTool(AbstractTool):
    name = "save_note"
    description = "Save a note to the user's notebook."
    input_schema = Note
    output_schema = TextResult
    side_effect = SideEffect.MUTATING

    def __init__(self) -> None:
        self.saved: list[str] = []

    async def acall(self, tool_input: Note, context: ToolCallContext) -> ToolOutput:
        self.saved.append(tool_input.text)
        return TextResult(result=f"Saved note {len(self.saved)}: {tool_input.text}")


def build_server() -> MCPServer:
    """The notebook server: one tool, served through a screened executor."""
    registry = ToolRegistry()
    registry.register_tool(SaveNoteTool())
    # MCPServer refuses an executor with no security manager: an MCP server
    # faces clients it cannot vouch for, so it screens every call itself.
    executor = ToolExecutor(registry, SecurityManager(LocalWorkspace()))
    return MCPServer(executor, name="notebook")


if __name__ == "__main__":
    build_server().run()
