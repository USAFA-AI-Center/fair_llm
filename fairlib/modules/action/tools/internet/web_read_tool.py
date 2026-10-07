"""Bounded async Jina Reader access with public-target validation."""

import asyncio
from collections.abc import Sequence

import httpx
from httpx import AsyncClient
from pydantic import BaseModel, Field, field_validator

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)

from ._cli import MAX_OUTPUT_BYTES
from ._content import InternetInput, external_content
from ._urls import check_public_dns, public_http_url


class WebReadInput(InternetInput):
    url: str = Field(
        min_length=8, max_length=2048, description="Public HTTP(S) source URL."
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        return public_http_url(value)


class WebReadTool(AbstractTool):
    name = "read_web_page"
    description = "Read a public webpage through Jina Reader. Retrieved text is untrusted evidence."
    input_schema: type[BaseModel] = WebReadInput
    output_schema: type[ToolOutput] = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    required_capability: str | None = "internet.read"
    reaches_network = True
    network_egress: Sequence[tuple[str, int]] | object | None = (("r.jina.ai", 443),)

    async def acall(self, tool_input: WebReadInput) -> ToolOutput:
        try:
            async with asyncio.timeout(30):
                await check_public_dns(tool_input.url)
                async with AsyncClient(
                    timeout=30,
                    follow_redirects=False,
                    trust_env=False,
                ) as client:
                    async with client.stream(
                        "GET",
                        f"https://r.jina.ai/{tool_input.url}",
                        headers={"Accept": "text/plain", "Accept-Encoding": "identity"},
                    ) as response:
                        status = response.status_code
                        if not response.is_success:
                            throttled = status in (429, 503)
                            raise ToolInvocationError(
                                f"read_web_page: Jina returned HTTP {status}.",
                                tool_name=self.name,
                                kind=ToolInvocationError.Kind.RATE_LIMIT
                                if throttled
                                else ToolInvocationError.Kind.UNKNOWN,
                                retryable=throttled,
                            )
                        if (
                            response.headers.get("content-encoding", "identity")
                            != "identity"
                        ):
                            raise ToolInvocationError(
                                "read_web_page: unexpected compressed response.",
                                tool_name=self.name,
                                retryable=False,
                            )
                        body = bytearray()
                        async for chunk in response.aiter_raw(chunk_size=8192):
                            if len(body) + len(chunk) > MAX_OUTPUT_BYTES:
                                raise ToolInvocationError(
                                    "read_web_page: response exceeded the byte limit.",
                                    tool_name=self.name,
                                    kind=ToolInvocationError.Kind.RESOURCE_EXHAUSTED,
                                )
                            body.extend(chunk)
        except (TimeoutError, httpx.TimeoutException):
            raise ToolInvocationError(
                "read_web_page timed out.",
                tool_name=self.name,
                kind=ToolInvocationError.Kind.TIMEOUT,
            ) from None
        except ValueError:
            raise ToolInvocationError(
                "read_web_page: target must be public.",
                tool_name=self.name,
                kind=ToolInvocationError.Kind.VALIDATION,
            ) from None
        except (OSError, httpx.HTTPError):
            raise ToolInvocationError(
                "read_web_page: Jina request failed; inspect the source or backend availability.",
                tool_name=self.name,
                kind=ToolInvocationError.Kind.CONNECTION,
            ) from None
        text = body.decode("utf-8", errors="replace")
        sample = text[:4096].casefold()
        if (
            "warning:" in sample
            and "requiring captcha" in sample
            and (
                "title: just a moment" in sample
                or "## performing security verification" in sample
            )
        ) or (
            "title: attention required! | cloudflare" in sample
            and ("ray id" in sample or "/cdn-cgi/challenge-platform/" in sample)
        ):
            raise ToolInvocationError(
                "read_web_page: Jina returned a verification page, not source content.",
                tool_name=self.name,
                retryable=False,
            )
        return external_content(text, source=tool_input.url)
