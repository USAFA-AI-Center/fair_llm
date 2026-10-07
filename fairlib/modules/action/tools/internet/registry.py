"""Opt-in groups: workers receive only the operations they need."""

from fairlib.modules.action.tools.registry import ToolRegistry

from .github_search_tool import GitHubSearchTool
from .status_tool import InternetCapabilitiesTool
from .web_read_tool import WebReadTool
from .web_search_tool import WebSearchTool


def register_internet_tools(registry: ToolRegistry) -> None:
    """Register core tools plus web/code worker views; perform no I/O."""
    search, read, github = WebSearchTool(), WebReadTool(), GitHubSearchTool()
    registry.register_group(
        "internet", (search, read, github, InternetCapabilitiesTool())
    )
    registry.register_group("internet.web", (search, read))
    registry.register_group("internet.code", (github, read))
