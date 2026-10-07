"""Optional Agent-Reach ecosystem tools; importing never installs backends."""

from .github_search_tool import GitHubSearchInput, GitHubSearchTool
from .registry import register_internet_tools
from .status_tool import InternetCapabilitiesInput, InternetCapabilitiesTool
from .web_read_tool import WebReadInput, WebReadTool
from .web_search_tool import WebSearchInput, WebSearchTool

__all__ = [
    "GitHubSearchInput",
    "GitHubSearchTool",
    "InternetCapabilitiesInput",
    "InternetCapabilitiesTool",
    "WebReadInput",
    "WebReadTool",
    "WebSearchInput",
    "WebSearchTool",
    "register_internet_tools",
]
