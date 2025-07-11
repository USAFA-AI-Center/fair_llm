"""
title: Multi-Agent Collaboration Pipeline
author: Austin Weingart
description: Hierarchical multi-agent system with Manager and Worker agents for complex tasks
requirements:
version: 1.0.0
"""

from typing import List, Union, Generator, Iterator, Dict, Any
from pydantic import BaseModel
import sys
import asyncio
import traceback
import concurrent.futures

sys.path.append('/app/fair_llm')

try:
    from fairlib import (
        settings,
        OpenAIAdapter,
        HuggingFaceAdapter,
        ToolRegistry,
        SafeCalculatorTool,
        WebSearcherTool,
        ToolExecutor,
        WorkingMemory,
        ReActPlanner,
        SimpleAgent,
        ManagerPlanner,
        HierarchicalAgentRunner,
        RoleDefinition
    )
    
    FAIRLIB_AVAILABLE = True
    print("FAIR-LLM framework imported successfully")
    
except ImportError as e:
    print(f"FAIR-LLM import error: {e}")
    FAIRLIB_AVAILABLE = False


class Pipeline:
    class Valves(BaseModel):
        pipelines: List[str] = ["*"]
        priority: int = 0
        
        # Model Configuration
        HF_MODEL_NAME: str = "dolphin3-qwen25-3b"
        MAX_STEPS: int = 15  # Increased for multi-agent workflows
        OPENAI_API_KEY: str = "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"
        OPENAI_MODEL: str = "gpt-4"
        
        # Multi-Agent Configuration
        USE_HIERARCHICAL_SYSTEM: bool = True
        ENABLE_RESEARCHER: bool = True
        ENABLE_ANALYST: bool = True
        
        # Debug and Display Options
        DEBUG_MODE: bool = True
        SHOW_RAW_OUTPUT: bool = True
        SHOW_AGENT_THINKING: bool = True
        SHOW_DELEGATION_FLOW: bool = True
        
        # Timeout settings
        AGENT_TIMEOUT: int = 120  # Longer timeout for multi-agent workflows
        WORKER_TIMEOUT: int = 60   # Timeout for individual worker tasks

    def __init__(self):
        self.type = "manifold"
        self.name = "Multi-Agent Team"
        self.valves = self.Valves()
        
        # Set up available models
        self.pipelines = self.get_multiagent_models()
        
        # Cache for agent teams
        self._agent_teams = {}
        
        # Thread pool for async operations
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=3)
        
        print(f"Multi-Agent Pipeline initialized: {self.name}")

    async def on_startup(self):
        print(f"on_startup: {__name__}")

    async def on_shutdown(self):
        print(f"on_shutdown: {__name__}")
        # Cleanup thread pool and agent teams
        if hasattr(self, '_executor'):
            self._executor.shutdown(wait=True)
        
        for team_type, team in self._agent_teams.items():
            try:
                if hasattr(team, 'cleanup'):
                    await team.cleanup()
            except Exception as e:
                print(f"Error cleaning up agent team {team_type}: {e}")

    async def on_valves_updated(self):
        print(f"on_valves_updated: {__name__}")
        self.pipelines = self.get_multiagent_models()
        # Clear agent team cache when valves are updated
        self._agent_teams = {}

    def get_multiagent_models(self):
        """Return available multi-agent models"""
        if not FAIRLIB_AVAILABLE:
            return [{
                "id": "multiagent-error",
                "name": "FAIR-LLM Multi-Agent Not Available",
            }]
        
        models = []
        
        # Add HuggingFace option
        models.append({
            "id": "multiagent-team-hf",
            "name": "Multi-Agent Team (HuggingFace)",
        })
        
        # Add OpenAI option if API key is provided
        if self.valves.OPENAI_API_KEY:
            models.append({
                "id": "multiagent-team-openai", 
                "name": "Multi-Agent Team (OpenAI)",
            })
        
        if self.valves.DEBUG_MODE:
            print(f"Available multi-agent models: {[m['name'] for m in models]}")
        
        return models

    def create_worker_agent(self, llm, tools: List, role_description: str):
        """
        Factory function to create specialized worker agents.
        Each agent gets its own tool registry, planner, executor, and memory.
        """
        try:
            tool_registry = ToolRegistry()
            for tool in tools:
                tool_registry.register_tool(tool)
            
            # Use SimpleReActPlanner for HuggingFace, ReActPlanner for OpenAI
            if isinstance(llm, HuggingFaceAdapter):
                from fairlib import SimpleReActPlanner
                planner = SimpleReActPlanner(llm, tool_registry)
            else:
                planner = ReActPlanner(llm, tool_registry)
            
            executor = ToolExecutor(tool_registry)
            memory = WorkingMemory()
            
            # Create stateless agent for worker roles
            agent = SimpleAgent(
                llm=llm, 
                planner=planner, 
                tool_executor=executor, 
                memory=memory, 
                max_steps=self.valves.MAX_STEPS,
                stateless=True
            )
            
            # Add role description for manager understanding
            agent.role_description = role_description
            
            if self.valves.DEBUG_MODE:
                print(f"Created worker agent: {role_description}")
            
            return agent
            
        except Exception as e:
            if self.valves.DEBUG_MODE:
                print(f"Error creating worker agent: {e}")
            return None

    async def get_or_create_agent_team(self, team_type: str = "hf"):
        """Get or create the multi-agent team"""
        if team_type in self._agent_teams:
            return self._agent_teams[team_type]
            
        if not FAIRLIB_AVAILABLE:
            return None
            
        try:
            if self.valves.DEBUG_MODE:
                print("🔧 Initializing multi-agent team...")
            
            # Initialize language model
            if team_type == "openai" and self.valves.OPENAI_API_KEY:
                if self.valves.DEBUG_MODE:
                    print("Using OpenAI adapter for multi-agent team...")
                llm = OpenAIAdapter(
                    api_key=self.valves.OPENAI_API_KEY,
                    model_name=self.valves.OPENAI_MODEL
                )
            else:
                if self.valves.DEBUG_MODE:
                    print(f"Using HuggingFace adapter with model: {self.valves.HF_MODEL_NAME}")
                llm = HuggingFaceAdapter(self.valves.HF_MODEL_NAME)

            # Create specialized worker agents
            workers = {}
            
            # The Researcher: Uses WebSearcher for real-time information
            if self.valves.ENABLE_RESEARCHER:
                try:
                    web_search_config = {
                        "google_api_key": settings.search_engine.google_cse_search_api,
                        "google_search_engine_id": settings.search_engine.google_cse_search_engine_id,
                        "cache_ttl": settings.search_engine.web_search_cache_ttl,
                        "cache_max_size": settings.search_engine.web_search_cache_max_size,
                        "max_results": settings.search_engine.web_search_max_results,
                    }
                    researcher = self.create_worker_agent(
                        llm,
                        [WebSearcherTool(config=web_search_config)],
                        "A research agent that uses web search to find current, real-time information like prices, news, and facts."
                    )
                    if researcher:
                        workers["Researcher"] = researcher
                        if self.valves.DEBUG_MODE:
                            print("Researcher agent added to team")
                except Exception as e:
                    if self.valves.DEBUG_MODE:
                        print(f"Could not create Researcher: {e}")
            
            # The Analyst: Uses SafeCalculator for mathematical analysis
            if self.valves.ENABLE_ANALYST:
                try:
                    analyst = self.create_worker_agent(
                        llm,
                        [SafeCalculatorTool()],
                        "An analyst agent that performs mathematical calculations and analysis using a safe calculator."
                    )
                    if analyst:
                        workers["Analyst"] = analyst
                        if self.valves.DEBUG_MODE:
                            print("✅ Analyst agent added to team")
                except Exception as e:
                    if self.valves.DEBUG_MODE:
                        print(f"⚠️  Could not create Analyst: {e}")
            
            if not workers:
                raise Exception("No worker agents could be created")
            
            # Create the Manager Agent
            manager_memory = WorkingMemory()
            manager_planner = ManagerPlanner(llm, workers)
            
            # Manager doesn't execute tools directly - only delegates
            manager_agent = SimpleAgent(
                llm=llm,
                planner=manager_planner,
                tool_executor=None,  # Manager delegates, doesn't execute
                memory=manager_memory,
                max_steps=self.valves.MAX_STEPS
            )
            
            # Create the Hierarchical Team Runner
            team_runner = HierarchicalAgentRunner(manager_agent, workers)
            
            if self.valves.DEBUG_MODE:
                worker_names = list(workers.keys())
                print(f"Multi-agent team created with workers: {worker_names}")
            
            # Store the complete team
            team_info = {
                'runner': team_runner,
                'manager': manager_agent,
                'workers': workers,
                'llm': llm
            }
            
            self._agent_teams[team_type] = team_info
            return team_info
            
        except Exception as e:
            if self.valves.DEBUG_MODE:
                print(f"Error creating multi-agent team: {e}")
                traceback.print_exc()
            return None

    def _run_async_safely(self, coro):
        """Safely run async coroutine in sync context"""
        try:
            # Check if there's already an event loop running
            try:
                loop = asyncio.get_running_loop()
                # If we're in an event loop, run in thread
                future = self._executor.submit(asyncio.run, coro)
                return future.result(timeout=self.valves.AGENT_TIMEOUT)
            except RuntimeError:
                # No event loop running, safe to use asyncio.run
                return asyncio.run(coro)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"Multi-agent operation timed out after {self.valves.AGENT_TIMEOUT} seconds")
        except Exception as e:
            if self.valves.DEBUG_MODE:
                print(f"Error in _run_async_safely: {e}")
            raise

    # Main pipeline method
    def pipe(self, user_message: str, model_id: str, messages: List[dict], body: dict) -> Union[str, Generator, Iterator]:
        """
        Process complex requests using hierarchical multi-agent collaboration
        """
        
        if not FAIRLIB_AVAILABLE:
            return "FAIR-LLM framework is not available. Please check the installation."
        
        if self.valves.DEBUG_MODE:
            print(f"User input: {user_message}")
            print(f"Multi-agent model: {model_id}")
        
        try:
            # Determine team type
            if "openai" in model_id:
                team_type = "openai"
            else:
                team_type = "hf"
            
            # Get existing team or create new one
            team_info = self._agent_teams.get(team_type)
            if team_info is None:
                if self.valves.DEBUG_MODE:
                    print(f"Creating new multi-agent team of type: {team_type}")
                team_info = self._run_async_safely(self.get_or_create_agent_team(team_type))
            
            if team_info is None:
                return f"Could not create multi-agent team for {team_type}"
            
            team_runner = team_info['runner']
            workers = team_info['workers']
            
            # Extract user input
            user_input = user_message.strip()
            if not user_input and messages and len(messages) > 0:
                last_message = messages[-1]
                if isinstance(last_message, dict) and "content" in last_message:
                    user_input = last_message["content"].strip()

            if not user_input:
                return "No input provided"
            
            if self.valves.DEBUG_MODE:
                print(f"Processing multi-agent request: {user_input}")
                print(f"Available workers: {list(workers.keys())}")
            
            # Run the hierarchical agent team with timeout
            try:
                if self.valves.SHOW_AGENT_THINKING:
                    # Capture intermediate thinking if debug mode
                    final_answer = self._run_async_safely(team_runner.arun(user_input))
                else:
                    final_answer = self._run_async_safely(team_runner.arun(user_input))
                    
            except TimeoutError:
                return f"Multi-agent request timed out after {self.valves.AGENT_TIMEOUT} seconds. Try a simpler task."
            
            if not final_answer:
                return "Multi-agent team returned empty response"
            
            if self.valves.DEBUG_MODE and self.valves.SHOW_RAW_OUTPUT:
                print(f"Raw team response:\n{final_answer}")
            
            # Format the response for OpenWebUI
            if self.valves.SHOW_RAW_OUTPUT:
                formatted_response = f"👥 Multi-Agent Team Response:\n\n{final_answer}"
            else:
                formatted_response = final_answer
            
            # Add team composition info if enabled
            if self.valves.SHOW_DELEGATION_FLOW:
                worker_list = ", ".join(workers.keys())
                formatted_response = f"Team: Manager + {worker_list}\n\n{formatted_response}"
            
            return formatted_response
            
        except Exception as e:
            error_msg = f"Multi-agent team error: {str(e)}"
            if self.valves.DEBUG_MODE:
                error_msg += f"\n\nDebug traceback:\n```\n{traceback.format_exc()}\n```"
                print(f"Error during multi-agent processing: {e}")
            return error_msg