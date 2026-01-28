# demo_mcp_multi_agent_research_team.py
"""
================================================================================
                MCP Multi-Agent Research Team Demo
================================================================================

This demo showcases the power of combining MCP (Model Context Protocol) with
hierarchical multi-agent collaboration to create a sophisticated research team.

THE RESEARCH TEAM:
==================

1. MANAGER AGENT (Coordinator)
   - Receives complex research requests from the user
   - Breaks down tasks and delegates to specialized workers
   - Synthesizes final answers from worker results

2. RESEARCHER AGENT
   - Specializes in finding information via web search
   - Uses WebSearcherTool to query the internet
   - Returns relevant findings to the manager

3. DATA EXTRACTOR AGENT
   - Specializes in extracting structured data from web sources
   - Uses WebDataExtractor to pull data from URLs, APIs, tables
   - Can also use MCP filesystem tools to read local documents

4. SUMMARIZER AGENT
   - Specializes in condensing and synthesizing information
   - Takes raw data/findings and produces clear summaries
   - Uses MCP filesystem tools to save reports if needed

THE MCP ADVANTAGE:
==================
With MCP integration, the team can:
- Access local files for context (reading existing reports, data files)
- Save research outputs to the filesystem
- Connect to any MCP-compatible tool server (databases, APIs, etc.)

PREREQUISITES:
- pip install mcp
- Configure Google CSE API keys in settings.yml (for web search)

EXAMPLE QUERY:
"Research the current state of electric vehicle adoption in Europe,
 extract the latest market share data, and provide a summary with key insights."
"""
import asyncio
import os
import sys

from fairlib import (
    settings,
    HuggingFaceAdapter,
    ToolRegistry,
    WebSearcherTool,
    WebDataExtractor,
    ToolExecutor,
    WorkingMemory,
    SimpleReActPlanner,
    SimpleAgent,
    ManagerPlanner,
    HierarchicalAgentRunner,
    MCPServerConfig,
)

from fairlib.modules.mcp import create_mcp_enhanced_registry


def create_worker_agent(llm, tools, role_description, use_mcp_registry=None):
    """
    Factory function to create a specialized worker agent.

    Args:
        llm: The language model to use
        tools: List of tool instances for this agent
        role_description: Description of the agent's role (for manager context)
        use_mcp_registry: Optional pre-configured MCP registry to use

    Returns:
        Configured SimpleAgent with the specified tools and role
    """
    tool_registry = ToolRegistry()
    for tool in tools:
        tool_registry.register_tool(tool)

    # If MCP registry provided, we'll combine them
    if use_mcp_registry is not None:
        from fairlib.modules.action.tools.composite_registry import CompositeToolRegistry
        combined_registry = CompositeToolRegistry([tool_registry, use_mcp_registry])
        registry = combined_registry
    else:
        registry = tool_registry

    planner = SimpleReActPlanner(llm, registry)
    executor = ToolExecutor(registry)
    memory = WorkingMemory()

    agent = SimpleAgent(llm, planner, executor, memory, stateless=True)
    agent.role_description = role_description
    return agent


async def setup_mcp_registry(project_dir: str):
    """
    Set up MCP registry with filesystem access.

    Uses our Python-based MCP filesystem server (no Node.js required).
    Returns None if MCP is not available.
    """
    # Path to our Python-based MCP filesystem server
    mcp_server_script = os.path.join(os.path.dirname(__file__), "mcp_filesystem_server.py")

    try:
        from fairlib.modules.mcp.client.mcp_tool_registry import MCPToolRegistry

        mcp_config = MCPServerConfig(
            name="filesystem",
            transport="stdio",
            command=sys.executable,  # Use current Python interpreter
            args=[mcp_server_script, project_dir],
            timeout=30
        )

        mcp_registry = MCPToolRegistry(tool_prefix="fs")
        await mcp_registry.add_server(mcp_config)
        print(f"MCP filesystem tools available: {list(mcp_registry.get_all_tools().keys())}")
        return mcp_registry

    except ImportError:
        print("MCP library not installed. Running without MCP tools.")
        print("Install with: pip install mcp")
        return None
    except Exception as e:
        print(f"Could not connect to MCP server: {e}")
        print("Running without MCP tools.")
        return None


async def main():
    """
    Main function to set up and run the multi-agent research team.
    """
    print("=" * 70)
    print("         MCP Multi-Agent Research Team Demo")
    print("=" * 70)
    print()

    # --- Step 1: Check prerequisites ---
    has_web_search = (
        settings.search_engine.google_cse_search_api and
        settings.search_engine.google_cse_search_engine_id
    )
    if not has_web_search:
        print("WARNING: Google CSE API keys not configured.")
        print("The Researcher agent will have limited functionality.")
        print()

    # --- Step 2: Initialize the LLM ---
    # Using local HuggingFace model for testing without API keys
    print("Initializing LLM (local HuggingFace model)...")
    print("  (First run may take a moment to download the model)")
    llm = HuggingFaceAdapter("dolphin3-qwen25-3b")

    # --- Step 3: Set up MCP registry (optional) ---
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(f"\nSetting up MCP filesystem access for: {project_dir}")
    mcp_registry = await setup_mcp_registry(project_dir)

    # --- Step 4: Create the Research Team ---
    print("\nBuilding the research team...")

    # 4a. RESEARCHER AGENT - Web search specialist
    researcher_tools = []
    if has_web_search:
        web_search_config = {
            "google_api_key": settings.search_engine.google_cse_search_api,
            "google_search_engine_id": settings.search_engine.google_cse_search_engine_id,
            "cache_ttl": settings.search_engine.web_search_cache_ttl,
            "cache_max_size": settings.search_engine.web_search_cache_max_size,
            "max_results": settings.search_engine.web_search_max_results,
        }
        researcher_tools.append(WebSearcherTool(config=web_search_config))

    researcher = create_worker_agent(
        llm,
        researcher_tools,
        role_description=(
            "A research specialist that searches the web for current information, "
            "news, statistics, and facts. Use this agent when you need to find "
            "real-time data or recent developments on any topic."
        ),
        use_mcp_registry=mcp_registry  # Can also read local files for context
    )
    print("  - Researcher agent ready")

    # 4b. DATA EXTRACTOR AGENT - Structured data extraction
    data_extractor = create_worker_agent(
        llm,
        [WebDataExtractor(llm)],
        role_description=(
            "A data extraction specialist that pulls structured data from web sources, "
            "APIs, tables, and documents. Use this agent when you need to extract "
            "specific data points, statistics, or tabular information from URLs or files."
        ),
        use_mcp_registry=mcp_registry  # Can read local data files
    )
    print("  - Data Extractor agent ready")

    # 4c. SUMMARIZER AGENT - Synthesis and summarization
    # The summarizer doesn't need special tools - it uses the LLM's natural ability
    # to synthesize information. But we give it MCP access to save reports.
    summarizer = create_worker_agent(
        llm,
        [],  # No special tools needed - relies on LLM capabilities
        role_description=(
            "A summarization specialist that takes raw research findings and data, "
            "then produces clear, concise summaries with key insights and conclusions. "
            "Use this agent when you need to synthesize information into a final report."
        ),
        use_mcp_registry=mcp_registry  # Can save summaries to files
    )
    print("  - Summarizer agent ready")

    # --- Step 5: Create the Manager Agent ---
    workers = {
        "Researcher": researcher,
        "DataExtractor": data_extractor,
        "Summarizer": summarizer
    }

    manager_memory = WorkingMemory()
    manager_planner = ManagerPlanner(llm, workers)
    manager_agent = SimpleAgent(llm, manager_planner, None, manager_memory)
    print("  - Manager agent ready")

    # --- Step 6: Create the Team Runner ---
    team = HierarchicalAgentRunner(manager_agent, workers, max_steps=15)

    # --- Step 7: Interactive Mode ---
    print("\n" + "=" * 70)
    print("Research Team is ready!")
    print("=" * 70)
    print("\nThe team consists of:")
    print("  - Manager: Coordinates the research effort")
    print("  - Researcher: Searches the web for information")
    print("  - DataExtractor: Extracts structured data from sources")
    print("  - Summarizer: Synthesizes findings into reports")
    print("\nExample queries:")
    print('  - "Research the latest trends in AI and summarize the key developments"')
    print('  - "Find data on global renewable energy adoption and extract key statistics"')
    print('  - "What are the top programming languages in 2024? Get data and summarize."')
    print("\nType 'exit' to quit.\n")

    while True:
        try:
            user_input = input("Research Request: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "q"]:
                print("Shutting down research team. Goodbye!")
                break

            print("\n" + "-" * 50)
            print("Manager is coordinating the research team...")
            print("-" * 50 + "\n")

            result = await team.arun(user_input)

            print("\n" + "=" * 50)
            print("FINAL RESEARCH REPORT")
            print("=" * 50)
            print(result)
            print()

        except KeyboardInterrupt:
            print("\n\nShutting down. Goodbye!")
            break
        except Exception as e:
            print(f"\nError during research: {e}\n")

    # Cleanup MCP connections
    if mcp_registry:
        await mcp_registry.close_all()


async def demo_preset_query():
    """
    Run a preset demo query to showcase the research team capabilities.
    """
    print("=" * 70)
    print("    MCP Research Team - Preset Demo")
    print("=" * 70)
    print()

    print("Initializing LLM...")
    llm = HuggingFaceAdapter("dolphin3-qwen25-3b")
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mcp_registry = await setup_mcp_registry(project_dir)

    # Create minimal team for demo
    has_web_search = (
        settings.search_engine.google_cse_search_api and
        settings.search_engine.google_cse_search_engine_id
    )

    researcher_tools = []
    if has_web_search:
        researcher_tools.append(WebSearcherTool(config={
            "google_api_key": settings.search_engine.google_cse_search_api,
            "google_search_engine_id": settings.search_engine.google_cse_search_engine_id,
        }))

    researcher = create_worker_agent(
        llm, researcher_tools,
        "Research agent for finding web information",
        use_mcp_registry=mcp_registry
    )

    summarizer = create_worker_agent(
        llm, [],
        "Summarization agent for synthesizing information",
        use_mcp_registry=mcp_registry
    )

    workers = {"Researcher": researcher, "Summarizer": summarizer}
    manager_planner = ManagerPlanner(llm, workers)
    manager = SimpleAgent(llm, manager_planner, None, WorkingMemory())
    team = HierarchicalAgentRunner(manager, workers)

    # Run preset query
    query = (
        "Read the README.md file from our project and provide a brief summary "
        "of what the FAIR-LLM framework is designed to do."
    )

    print(f"Query: {query}\n")
    print("-" * 50)

    result = await team.arun(query)

    print("\n" + "=" * 50)
    print("RESULT:")
    print("=" * 50)
    print(result)

    if mcp_registry:
        await mcp_registry.close_all()


if __name__ == "__main__":
    # Run interactive mode by default
    # Use demo_preset_query() for a quick non-interactive demo
    asyncio.run(main())
