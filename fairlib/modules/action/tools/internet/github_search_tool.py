"""Read-only GitHub search with fixed subcommands and JSON fields."""

import os
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)

from ._cli import run_cli
from ._content import InternetInput, external_content

_COMMANDS = {
    "repositories": ("repos", "fullName,description,url"),
    "code": ("code", "path,repository,textMatches,url"),
    "issues": ("issues", "title,body,url"),
    "pull_requests": ("prs", "title,body,url"),
}


class GitHubSearchInput(InternetInput):
    query: str = Field(min_length=1, max_length=500)
    search_type: Literal["repositories", "code", "issues", "pull_requests"] = "code"
    limit: int = Field(default=10, ge=1, le=20)


class GitHubSearchTool(AbstractTool):
    name = "search_github"
    description = "Search GitHub code, repositories, issues, or pull requests; returns source URLs."
    input_schema: type[BaseModel] = GitHubSearchInput
    output_schema: type[ToolOutput] = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    required_capability: str | None = "internet.github"
    reaches_network = True
    network_egress: Sequence[tuple[str, int]] | object | None = (
        ("github.com", 443),
        ("api.github.com", 443),
    )

    async def acall(self, tool_input: GitHubSearchInput) -> ToolOutput:
        command, fields = _COMMANDS[tool_input.search_type]
        env = {
            key: os.environ[key]
            for key in ("GH_TOKEN", "GITHUB_TOKEN", "GH_CONFIG_DIR")
            if key in os.environ
        }
        env.update(GH_HOST="github.com", GH_PROMPT_DISABLED="1", GH_PAGER="cat")
        output = await run_cli(
            self.name,
            "gh",
            "search",
            command,
            "--limit",
            str(tool_input.limit),
            "--json",
            fields,
            "--",
            tool_input.query,
            env=env,
        )
        return external_content(output, source="https://github.com/search")
