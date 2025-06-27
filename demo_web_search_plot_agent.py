# demo_web_search_plot_agent.py
import asyncio
import yaml
from pathlib import Path
from pydantic import BaseModel, Field, ValidationError
from typing import List, Any, Dict

from modules.agent.multi_agent_runner import _create_default_manager_prompt_builder

"""
This script serves as a hands-on tutorial and demonstration of the framework's
most advanced feature: Hierarchical Multi-Agent Collaboration.

We will construct a "team" of AI agents with a clear reporting structure:
1.  A "Manager" Agent: Its job is to understand a complex user request and
    delegate sub-tasks to the appropriate worker.
2.  "Worker" Agents: Each worker has a specialized role and a specific tool,
    allowing it to excel at one type of task.

The scenario: A user wants to perform a task that requires both real-time
information gathering (research) and graph generation (code creation and execution). No single
agent can solve this alone, but by collaborating, the team can deliver a
comprehensive solution.
"""

# --- Step 1: Import all necessary components ---
from fairlib import (
    settings,
    OpenAIAdapter,
    ManagerPlanner,
    ToolRegistry,
    WebSearcherTool,
    ToolExecutor,
    WorkingMemory,
    ReActPlanner,
    SimpleAgent, 
    HierarchicalAgentRunner,
    GraphingTool,
    WebDataExtractor,
    PromptBuilder,
    Example
)

# --- Step 3: Engineer a specialized prompt for JSON extraction ---

def create_agent(llm, tools, role_description):
    """
    A helper factory function to simplify the creation of worker agents.
    Each agent gets its own tool registry, planner, executor, and memory.
    """
    tool_registry = ToolRegistry()
    for tool in tools:
        tool_registry.register_tool(tool)
    
    planner = ReActPlanner(llm, tool_registry)
    executor = ToolExecutor(tool_registry)
    memory = WorkingMemory()
    
    # create a stateless agent
    agent = SimpleAgent(llm, planner, executor, memory, stateless=True)

    # This custom attribute helps the manager understand the worker's purpose.
    agent.role_description = role_description
    return agent

async def main():
    print("Initializing core components...")
    llm = OpenAIAdapter(
       api_key=settings.api_keys.openai_api_key,
       model_name=settings.models["openai_gpt4"].model_name
    )

    web_search_config = {
        "google_api_key": settings.search_engine.google_cse_search_api,
        "google_search_engine_id": settings.search_engine.google_cse_search_engine_id,
        "cache_ttl": settings.search_engine.web_search_cache_ttl,
        "cache_max_size": settings.search_engine.web_search_cache_max_size,
        "max_results": settings.search_engine.web_search_max_results,
    }

    researcher = create_agent(
        llm,
        [WebSearcherTool(config=web_search_config)],
        "A Researcher agent that uses a web search tool to find current, real-time information like prices, news, and facts." \
        "IMPORTANT: use this agent for any data gathering from the internet using the web_searcher tool."
    )

    data_extractor = create_agent(
        llm,
        [WebDataExtractor(llm=llm)],
        "A DataExtractor agent. This agent expects web URLs as input. An example url that this agent can process: url: https://climate.nasa.gov/vital-signs/global-temperature/." \
        "IMPORTANT: This agent does not search for new URLs, it only processes existing search results, if you need a new search, use the Researcher agent." \
        "RULE: This tool is not used for web searches, use the Researcher for web searches. This agent does not have access to the web_searcher tool."
    )

    grapher = create_agent(
        llm,
        [GraphingTool()],
        "An analyst agent that takes in data from the reasearcher, and plots the data in an informative way for the user."
    )

    summarizer = create_agent(
        llm,
        [],
        "Provide a readable summary of the graph outputted by the graphing agent."
    )


    workers = {"Researcher": researcher, "DataExtractor": data_extractor, "Grapher": grapher, "Summarizer": summarizer}


    manager_memory = WorkingMemory()

    # ---- ATTEMP TO ADD CUSTOM EXAMPLES TO THE PROMPT BUILDER -----
    prompt_builder = _create_default_manager_prompt_builder()

    prompt_builder.examples.append(Example(
        "User Request: Find the price of bitcoin over the past 5 years and plot the data.\n\n"
        "Thought: The user wants historical bitcoin price data and a visualization. This requires: 1) researching current bitcoin price sources, 2) extracting the actual data, 3) creating a plot, and 4) summarizing the results. I'll start by delegating to the Researcher.\n"
        "Action: {\"tool_name\": \"delegate\", \"tool_input\": {\"worker_name\": \"Researcher\", \"task\": \"Search for reliable sources of bitcoin price history over the past 5 years (2019-2024). Find APIs or datasets with daily/weekly price data.\"}}\n\n"
        "Tool Observation: Result from Researcher: [\n"
        "  {\n"
        "    \"title\": \"CoinGecko API - Historical Bitcoin Data\",\n"
        "    \"url\": \"https://api.coingecko.com/api/v3/coins/bitcoin/market_chart/range\",\n"
        "    \"summary\": \"Free API endpoint providing bitcoin price history with customizable date ranges. Returns JSON with timestamps and prices.\",\n"
        "    \"type\": \"api\"\n"
        "  },\n"
        "  {\n"
        "    \"title\": \"Yahoo Finance Bitcoin Historical Data\",\n"
        "    \"url\": \"https://finance.yahoo.com/quote/BTC-USD/history\",\n"
        "    \"summary\": \"Web page with downloadable CSV of bitcoin daily prices including open, high, low, close, and volume.\",\n"
        "    \"type\": \"webpage\"\n"
        "  }\n"
        "]\n\n"
        "Thought: The Researcher found two good sources. The CoinGecko API would be more reliable for programmatic access. I'll delegate to the DataExtractor to fetch the actual price data.\n"
        "Action: {\"tool_name\": \"delegate\", \"tool_input\": {\"worker_name\": \"DataExtractor\", \"task\": \"Extract bitcoin price data from the CoinGecko API for the past 5 years. Use the endpoint: https://api.coingecko.com/api/v3/coins/bitcoin/market_chart/range with parameters from_timestamp=1577836800 (Jan 1, 2019) to_timestamp=1735689600 (Jan 1, 2024). Extract daily prices in USD.\"}}\n\n"
        "Tool Observation: Result from DataExtractor: {\n"
        "  \"status\": \"success\",\n"
        "  \"data_points\": 1827,\n"
        "  \"sample_data\": [\n"
        "    {\"date\": \"2019-01-01\", \"price\": 3746.71},\n"
        "    {\"date\": \"2020-01-01\", \"price\": 7200.17},\n"
        "    {\"date\": \"2021-01-01\", \"price\": 29374.15},\n"
        "    {\"date\": \"2022-01-01\", \"price\": 47686.81},\n"
        "    {\"date\": \"2023-01-01\", \"price\": 16547.91},\n"
        "    {\"date\": \"2024-01-01\", \"price\": 42265.33}\n"
        "  ],\n"
        "  \"summary\": \"Successfully extracted 1,827 daily price points for bitcoin from January 2019 to January 2024. Prices show high volatility with peak around November 2021 (~$69,000) and significant corrections.\"\n"
        "}\n\n"
        "Thought: The DataExtractor successfully retrieved the price data. Now I need to create a visualization. I'll delegate to the Grapher with specific instructions for the plot.\n"
        "Action: {\"tool_name\": \"delegate\", \"tool_input\": {\"worker_name\": \"Grapher\", \"task\": \"Create a line plot of bitcoin prices over the past 5 years using the extracted data. Use these specifications: 1) X-axis: dates from 2019-2024, 2) Y-axis: price in USD (use log scale if needed), 3) Title: 'Bitcoin Price History (2019-2024)', 4) Add grid lines and format prices with commas, 5) Highlight major events if possible (e.g., 2021 peak, 2022 crash), 6) Save as 'bitcoin_price_5years.png'\"}}\n\n"
        "Tool Observation: Result from Grapher: {\n"
        "  \"status\": \"success\",\n"
        "  \"file_path\": \"./outputs/bitcoin_price_5years.png\",\n"
        "  \"plot_details\": {\n"
        "    \"type\": \"line_plot\",\n"
        "    \"dimensions\": \"1200x800\",\n"
        "    \"features\": [\"logarithmic y-axis\", \"date formatting\", \"grid lines\", \"price annotations at peaks/troughs\"]\n"
        "  },\n"
        "  \"execution_log\": \"Generated matplotlib plot with 1,827 data points. Added annotations for Nov 2021 peak ($69,000) and June 2022 low ($17,600).\"\n"
        "}\n\n"
        "Thought: The plot has been successfully created and saved. Now I need to create a comprehensive summary that explains both the data and the visualization to the user. I'll delegate to the Summarizer.\n"
        "Action: {\"tool_name\": \"delegate\", \"tool_input\": {\"worker_name\": \"Summarizer\", \"task\": \"Create a concise summary of the bitcoin price analysis including: 1) Overview of the 5-year price trend, 2) Key statistics (starting price, ending price, peak, lowest point, % change), 3) Description of the generated plot and what it shows, 4) Notable events or patterns in the data. Keep it under 150 words.\"}}\n\n"
        "Tool Observation: Result from Summarizer: \"Bitcoin's price journey from 2019-2024 shows extreme volatility. Starting at $3,747 (Jan 2019), it reached an all-time high of $69,000 (Nov 2021) before crashing to $17,600 (June 2022). Current price: ~$42,265, representing a 1,028% gain over 5 years. The plot visualizes this roller-coaster trajectory with a logarithmic scale to better show percentage changes. Key patterns include: the 2020-2021 bull run (driven by institutional adoption), the 2022 bear market (following rate hikes), and recent recovery in 2023-2024. The visualization clearly shows bitcoin's characteristic boom-bust cycles, with roughly 2-year periods between major peaks.\"\n\n"
        "Thought: I have successfully coordinated all agents to complete the task. The Researcher found data sources, the DataExtractor retrieved the price history, the Grapher created a visualization, and the Summarizer provided context. I can now provide the final answer to the user.\n"
        "Action: {\"tool_name\": \"final_answer\", \"tool_input\": \"I've successfully analyzed bitcoin's price over the past 5 years and created a visualization. Here's what I found:\\n\\nBitcoin's price journey from 2019-2024 shows extreme volatility. Starting at $3,747 (Jan 2019), it reached an all-time high of $69,000 (Nov 2021) before crashing to $17,600 (June 2022). Current price: ~$42,265, representing a 1,028% gain over 5 years.\\n\\nI've created a detailed line plot saved as 'bitcoin_price_5years.png' that visualizes this roller-coaster trajectory using a logarithmic scale to better show percentage changes. The plot includes 1,827 daily price points and highlights major peaks and troughs.\\n\\nKey patterns visible in the data include: the 2020-2021 bull run (driven by institutional adoption), the 2022 bear market (following rate hikes), and recent recovery in 2023-2024. The visualization clearly shows bitcoin's characteristic boom-bust cycles, with roughly 2-year periods between major peaks.\"}"
    ))

    manager_planner = ManagerPlanner(llm, workers, prompt_builder)
    
    manager_agent = SimpleAgent(llm, manager_planner, None, manager_memory) 

    team_runner = HierarchicalAgentRunner(manager_agent, workers)

    user_query = "I want to generate a plot showing the temperature of the earth over the past 20 years."

    final_answer = await team_runner.arun(user_query)
    
    # --- Step 8: Display the Final Result ---
    print("\n✅ --- FINAL Synthesized Answer ---")
    print(final_answer)


if __name__ == "__main__":
    asyncio.run(main())
