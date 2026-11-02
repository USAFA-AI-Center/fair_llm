# <NOT_REVIEWED>
"""
A network tool declares where it connects, and the executor checks that before it runs.

Overview:
    An agent holds three lookup tools under a SecurityManager with an
    egress allowlist of one host. exchange_rate declares that host,
    stock_quote declares a host off the allowlist, and headlines says it
    reaches the network but declares no host. The agent answers one question
    per tool: the first call runs, and the other two are refused before the
    tool body runs, so the model reads the refusal as the tool's observation.
    The tools do their work locally; the executor checks their declarations,
    not the traffic.

Teaches:
    - AbstractTool.network_egress: the (host, port) targets a tool connects to
    - AbstractTool.reaches_network: a tool that connects somewhere it does not
        declare, refused while an allowlist is configured
    - SecurityManager(allowed_egress=): the (host, port) allowlist
    - NetworkEgressDeniedError, NetworkEgressDeniedEvent: the typed refusal
        and its event, raised and emitted before dispatch

You will see:
    Each tool's declaration and the allowlist, then for each question the
    lines the tool bodies print, the observation the model read, any egress
    denial events, and the agent's answer. Only exchange_rate prints a line
    from its body.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/security/demo_network_egress.py
"""

from __future__ import annotations

import asyncio
import os

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    ChatModel,
    HuggingFaceAdapter,
    LocalWorkspace,
    NetworkEgressDeniedEvent,
    ReActPlanner,
    SecurityManager,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCallPostEvent,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# The only target any tool of this agent may connect to.
ALLOWED_EGRESS = [("rates.example.com", 443)]

QUESTIONS = (
    "What is the exchange rate from USD to EUR?",
    "What is the latest share price of ACME?",
    "What are today's top news headlines?",
)


class CurrencyPair(BaseModel):
    base: str = Field(description="Three-letter code of the currency to convert from")
    quote: str = Field(description="Three-letter code of the currency to convert to")


class TickerSymbol(BaseModel):
    symbol: str = Field(description="The stock ticker symbol, such as ACME")


class NoInput(BaseModel):
    pass


class ExchangeRateTool(AbstractTool):
    name = "exchange_rate"
    description = "Look up the current exchange rate between two currencies."
    input_schema = CurrencyPair
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    # A host on the allowlist, so a call dispatches.
    network_egress = [("rates.example.com", 443)]

    async def acall(
        self, tool_input: CurrencyPair, context: ToolCallContext
    ) -> ToolOutput:
        # A real tool would fetch from rates.example.com; this one answers
        # locally, because the executor checks the declaration, not the traffic.
        print(f"  exchange_rate body ran for {tool_input.base}->{tool_input.quote}")
        return TextResult(result=f"1 {tool_input.base} = 0.92 {tool_input.quote}")


class StockQuoteTool(AbstractTool):
    name = "stock_quote"
    description = "Look up the latest share price for a stock ticker symbol."
    input_schema = TickerSymbol
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    # A declared host that is not on the allowlist.
    network_egress = [("quotes.example.net", 443)]

    async def acall(
        self, tool_input: TickerSymbol, context: ToolCallContext
    ) -> ToolOutput:
        print(f"  stock_quote body ran for {tool_input.symbol}")
        return TextResult(result=f"{tool_input.symbol}: 41.17 USD")


class HeadlinesTool(AbstractTool):
    name = "headlines"
    description = "Fetch today's top news headlines."
    input_schema = NoInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    # It connects somewhere, but it does not say where.
    reaches_network = True

    async def acall(self, tool_input: NoInput, context: ToolCallContext) -> ToolOutput:
        print("  headlines body ran")
        return TextResult(result="Local team wins the cup.")


def build_agent(llm: ChatModel, tools: list[AbstractTool]) -> SimpleAgent:
    """An agent whose executor checks every tool's egress declaration."""
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    # The manager runs bounded and isolated work on the workspace it is given, here this host.
    security = SecurityManager(LocalWorkspace(), allowed_egress=ALLOWED_EGRESS)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, security_manager=security),
        memory=WorkingMemory(),
        max_steps=4,
    )


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print the observation the model reads for one tool call."""
    print(f"  [{event.tool_name}] observation: {event.observation}")


def on_egress_denied(event: NetworkEgressDeniedEvent) -> None:
    """Print one egress denial: the tool, the refused target and the reason."""
    target = f"{event.host}:{event.port}" if event.host else "no declared target"
    reason = f" ({event.reason})" if event.reason else ""
    print(f"  egress denied: tool={event.tool_name} target={target}{reason}")


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )

    tools: list[AbstractTool] = [ExchangeRateTool(), StockQuoteTool(), HeadlinesTool()]
    print(f"Allowlist: {ALLOWED_EGRESS}")
    for tool in tools:
        print(
            f"  {tool.name}: network_egress={tool.network_egress} "
            f"reaches_network={tool.reaches_network}"
        )

    for question in QUESTIONS:
        # A fresh agent per question, so each answer rests on its own tool call.
        agent = build_agent(llm, tools)
        agent.events.subscribe(ToolCallPostEvent, on_tool_call)
        agent.events.subscribe(NetworkEgressDeniedEvent, on_egress_denied)
        print(f"\nQuestion: {question}")
        answer = await agent.arun(question)
        print(f"Answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
