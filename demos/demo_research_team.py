#!/usr/bin/env python3
"""
demo_research_team.py

Workflow:
1. User asks a research question
2. Manager delegates to Researcher to find relevant URLs
3. Manager delegates to DataExtractor to extract data from URLs
4. Manager delegates to Summarizer to synthesize findings
5. Manager provides final answer
"""

import asyncio
from typing import List

from fairlib import (
    settings,
    HuggingFaceAdapter,
    ToolRegistry,
    ToolExecutor,
    WorkingMemory,
    ReActPlanner,
    ManagerPlanner,
    SimpleAgent,
    HierarchicalAgentRunner,
    RoleDefinition,
    FormatInstruction,
    PromptBuilder,
    Example,
)
# Import enhanced prompts (would be from fairlib.core.prompts in production)
# For now, using the enhanced version we created
from fairlib.core.prompts import (
    ManagerPromptBuilder, 
    DelegationExample,
    AgentCapability
)
from fairlib.modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
from fairlib.modules.action.tools.builtin_tools.data_extractor import WebDataExtractor

def create_research_manager_prompt(workers: List[str]) -> ManagerPromptBuilder:
    """
    Create a prompt builder for a research team manager.
    
    Args:
        workers: List of worker names (e.g., ["Researcher", "DataExtractor", "Summarizer"])
    
    Returns:
        Configured ManagerPromptBuilder
    """
    builder = ManagerPromptBuilder(strict_mode=True)
    builder.set_role(
        "You are a research team manager. Your job is to coordinate research by "
        "delegating tasks to your workers in order. Each worker has a specific role:\n"
        + "\n".join([f"- {w}" for w in workers])
    )
    builder.set_workflow(workers)
    
    # Add single-turn examples for each workflow step
    if "Researcher" in workers:
        builder.add_delegation_example(
            context="User Request: What are the latest developments in renewable energy?",
            thought="I need to find information about renewable energy. I will delegate to Researcher first.",
            worker_name="Researcher",
            task="Search for latest renewable energy developments 2024"
        )
    
    if "DataExtractor" in workers:
        builder.add_delegation_example(
            context='Tool Observation: Result from Researcher: {"results": [{"url": "https://example.com/solar"}]}',
            thought="I have URLs from Researcher. Now I delegate to DataExtractor to get the actual data.",
            worker_name="DataExtractor",
            task="Extract renewable energy data from https://example.com/solar"
        )
    
    if "Summarizer" in workers:
        builder.add_delegation_example(
            context='Tool Observation: Result from DataExtractor: {"data": "Solar efficiency reached 33%"}',
            thought="I have extracted data. Now I delegate to Summarizer to create a summary.",
            worker_name="Summarizer",
            task="Summarize: Solar efficiency reached 33% in 2024"
        )
    
    builder.add_final_answer_example(
        observation='Result from Summarizer: "Solar technology achieved 33% efficiency."',
        thought="I have the summary. I will provide the final answer.",
        answer="Recent renewable energy developments show solar technology achieved 33% efficiency in 2024."
    )
    
    return builder

async def main():
    """Run the research team demo"""
    
    print("=" * 70)
    print("RESEARCH TEAM DEMO")
    print("=" * 70)
    print()
    
    # -------------------------------------------------------------------------
    # Check for API keys
    # -------------------------------------------------------------------------
    if not settings.search_engine.google_cse_search_api or not settings.search_engine.google_cse_search_engine_id:
        print("ERROR: Google CSE API key and Search Engine ID required.")
        print("Set these in your environment or settings.")
        return
    
    # -------------------------------------------------------------------------
    # Initialize LLM
    # -------------------------------------------------------------------------
    print("Initializing LLM...")
    llm = HuggingFaceAdapter("dolphin3-qwen25-3b")
    
    web_search_config = {
        "google_api_key": settings.search_engine.google_cse_search_api,
        "google_search_engine_id": settings.search_engine.google_cse_search_engine_id,
        "cache_ttl": settings.search_engine.web_search_cache_ttl,
        "cache_max_size": settings.search_engine.web_search_cache_max_size,
        "max_results": 5,
    }
    
    # -------------------------------------------------------------------------
    # Create Researcher Worker
    # -------------------------------------------------------------------------
    print("Creating Researcher agent...")
    
    researcher_registry = ToolRegistry()
    researcher_registry.register_tool(WebSearcherTool(config=web_search_config))
    
    researcher_builder = PromptBuilder()
    researcher_builder.role_definition = RoleDefinition(
        "You are a research specialist. Search the web for relevant, "
        "accurate, and up-to-date information on the given topic. "
        "Focus on finding authoritative sources and URLs."
    )
    researcher_builder.format_instructions = [
        FormatInstruction(
            '# --- RESPONSE FORMAT ---\n'
            'Respond with a JSON object containing "thought" and "action" keys.\n'
            'Use the web_searcher tool to find information.\n'
            'Example: {"thought": "I need to search for...", "action": {"tool_name": "web_searcher", "tool_input": "search query"}}'
        ),
        FormatInstruction(
            '# --- FINAL ANSWER FORMAT ---\n'
            'When you have gathered search results, use tool_name "final_answer" '
            'with the search results (including URLs) as tool_input.'
        ),
    ]
    
    researcher_planner = ReActPlanner(llm, researcher_registry, prompt_builder=researcher_builder)
    researcher = SimpleAgent(
        llm=llm,
        planner=researcher_planner,
        tool_executor=ToolExecutor(researcher_registry),
        memory=WorkingMemory(),
        max_steps=3,
    )
    
    # -------------------------------------------------------------------------
    # Create DataExtractor Worker
    # -------------------------------------------------------------------------
    print("Creating DataExtractor agent...")
    
    extractor_registry = ToolRegistry()
    extractor_registry.register_tool(WebDataExtractor(llm=llm))
    
    extractor_builder = PromptBuilder()
    extractor_builder.role_definition = RoleDefinition(
        "You are a data extraction specialist. Your job is to extract "
        "structured data from web URLs. You receive search results with URLs "
        "and extract the actual data content from those pages."
    )
    extractor_builder.format_instructions = [
        FormatInstruction(
            '# --- RESPONSE FORMAT ---\n'
            'Respond with a JSON object containing "thought" and "action" keys.\n'
            'Use the web_data_extractor tool to extract data from URLs.\n'
            'Example: {"thought": "I need to extract data from...", "action": {"tool_name": "web_data_extractor", "tool_input": "URL or search results JSON"}}'
        ),
        FormatInstruction(
            '# --- FINAL ANSWER FORMAT ---\n'
            'When you have extracted the data, use tool_name "final_answer" '
            'with the extracted data as tool_input.'
        ),
    ]
    
    extractor_planner = ReActPlanner(llm, extractor_registry, prompt_builder=extractor_builder)
    data_extractor = SimpleAgent(
        llm=llm,
        planner=extractor_planner,
        tool_executor=ToolExecutor(extractor_registry),
        memory=WorkingMemory(),
        max_steps=3,
    )
    
    # -------------------------------------------------------------------------
    # Create Summarizer Worker
    # -------------------------------------------------------------------------
    print("Creating Summarizer agent...")
    
    summarizer_registry = ToolRegistry()  # No tools - pure LLM
    
    summarizer_builder = PromptBuilder()
    summarizer_builder.role_definition = RoleDefinition(
        "You are a research summarizer. Take raw research data and "
        "synthesize it into a clear, concise, and accurate summary. "
        "Highlight key findings and identify important patterns."
    )
    summarizer_builder.format_instructions = [
        FormatInstruction(
            '# --- RESPONSE FORMAT ---\n'
            'Respond with a JSON object containing "thought" and "action" keys.\n'
            'Analyze the provided data and formulate your summary.'
        ),
        FormatInstruction(
            '# --- FINAL ANSWER FORMAT ---\n'
            'Provide your summary using tool_name "final_answer" with the summary as tool_input.'
        ),
    ]
    
    summarizer_planner = ReActPlanner(llm, summarizer_registry, prompt_builder=summarizer_builder)
    summarizer = SimpleAgent(
        llm=llm,
        planner=summarizer_planner,
        tool_executor=ToolExecutor(summarizer_registry),
        memory=WorkingMemory(),
        max_steps=2,
    )
    
    # -------------------------------------------------------------------------
    # Create Workers Dict (needed for ManagerPlanner)
    # -------------------------------------------------------------------------
    workers = {
        "Researcher": researcher,
        "DataExtractor": data_extractor,
        "Summarizer": summarizer,
    }
    
    # -------------------------------------------------------------------------
    # Create Manager Agent (uses ManagerPromptBuilder for strict formatting)
    # -------------------------------------------------------------------------
    print("Creating Manager agent...")
    
    # Use ManagerPromptBuilder which automatically adds strict format rules
    # for smaller models (no code fences, flat JSON, single-turn output)
    manager_builder = ManagerPromptBuilder(strict_mode=True)
    manager_builder.set_role(
        "You are a research team manager. Coordinate research by delegating to workers in order:\n"
        "1. Researcher - finds URLs and sources\n"
        "2. DataExtractor - extracts actual data from URLs\n"
        "3. Summarizer - synthesizes findings into summaries"
    )
    manager_builder.set_workflow(["Researcher", "DataExtractor", "Summarizer"])
    
    # Add single-turn examples using DelegationExample (cleaner than raw Example)
    manager_builder.add_delegation_example(
        context="User Request: What are the latest developments in renewable energy?",
        thought="I need to find information about renewable energy. I will delegate to Researcher first.",
        worker_name="Researcher",
        task="Search for latest renewable energy developments 2024 solar wind"
    )
    
    manager_builder.add_delegation_example(
        context='Tool Observation: Result from Researcher: {"results": [{"url": "https://example.com/solar", "snippet": "33% efficiency"}]}',
        thought="I have URLs from Researcher. Now I delegate to DataExtractor to get the actual data.",
        worker_name="DataExtractor",
        task="Extract renewable energy data from https://example.com/solar"
    )
    
    manager_builder.add_delegation_example(
        context='Tool Observation: Result from DataExtractor: {"data": "Solar efficiency reached 33%"}',
        thought="I have extracted data. Now I delegate to Summarizer to create a clear summary.",
        worker_name="Summarizer",
        task="Summarize: Solar efficiency reached 33% in 2024"
    )
    
    manager_builder.add_final_answer_example(
        observation='Result from Summarizer: "Solar technology achieved 33% efficiency."',
        thought="I have the complete summary. I will provide the final answer.",
        answer="Recent renewable energy developments show solar technology achieved 33% efficiency in 2024."
    )
    
    # ManagerPlanner takes workers dict and adds them to prompt automatically
    manager_planner = ManagerPlanner(llm, workers, prompt_builder=manager_builder)
    manager = SimpleAgent(
        llm=llm,
        planner=manager_planner,
        tool_executor=None,  # Manager delegates, doesn't execute tools
        memory=WorkingMemory(),
        max_steps=10,
    )
    manager.role_description = "Research team manager coordinating Researcher, DataExtractor, and Summarizer."
    
    # -------------------------------------------------------------------------
    # Create Team Runner
    # -------------------------------------------------------------------------
    print("Creating research team...")
    
    team = HierarchicalAgentRunner(manager, workers)
    
    # -------------------------------------------------------------------------
    # Run Test Queries
    # -------------------------------------------------------------------------
    test_queries = [
        "What are the latest developments in quantum computing?",
    ]
    
    for query in test_queries:
        print()
        print("=" * 70)
        print(f"QUERY: {query}")
        print("=" * 70)
        print()
        
        try:
            # Clear memories before each run
            manager.memory.clear()
            researcher.memory.clear()
            data_extractor.memory.clear()
            summarizer.memory.clear()
            
            result = await team.arun(query)
            
            print()
            print("-" * 70)
            print("FINAL ANSWER:")
            print("-" * 70)
            print(result)
            print()
            
        except Exception as e:
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    print("=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())