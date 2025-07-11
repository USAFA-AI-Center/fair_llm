"""
title: Advanced Calculator Pipeline
author: Austin Weingart
description: Advanced mathematical calculator with calculus capabilities using FAIR-LLM
requirements:
version: 1.0.0
"""

from typing import List, Union, Generator, Iterator
from pydantic import BaseModel
import sys
import asyncio
import traceback

sys.path.append('/app/fair_llm')

try:
    from fairlib import (
        settings,
        OpenAIAdapter,
        HuggingFaceAdapter,
        ToolRegistry,
        SafeCalculatorTool,
        ToolExecutor,
        WorkingMemory,
        ReActPlanner,
        SimpleAgent, 
        SimpleReActPlanner,
        RoleDefinition
    )
    
    from modules.action.tools.advanced_calculus_tool import AdvancedCalculusTool
    from utils.math_expression_parser import parse_math_expression
    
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
        MAX_STEPS: int = 10
        OPENAI_API_KEY: str = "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"
        OPENAI_MODEL: str = "gpt-4"
        
        # Debug and Display Options
        DEBUG_MODE: bool = False
        SHOW_RAW_OUTPUT: bool = True
        
        # Advanced Features
        ENABLE_CALCULUS: bool = True
        PARSE_MATH_EXPRESSIONS: bool = True

    def __init__(self):
        self.type = "manifold"
        self.name = "Advanced Calculator"
        self.valves = self.Valves()
        
        # Set up models
        self.pipelines = self.get_calculator_models()
        
        # Cache for agents
        self._agents = {}
        
        print(f"Advanced Calculator Pipeline initialized: {self.name}")

    async def on_startup(self):
        print(f"on_startup: {__name__}")

    async def on_shutdown(self):
        print(f"on_shutdown: {__name__}")
        # Cleanup agents
        for agent_type, agent in self._agents.items():
            try:
                if hasattr(agent, 'cleanup'):
                    await agent.cleanup()
            except Exception as e:
                print(f"Error cleaning up agent {agent_type}: {e}")

    async def on_valves_updated(self):
        print(f"on_valves_updated: {__name__}")
        self.pipelines = self.get_calculator_models()
        # Clear agent cache when valves are updated
        self._agents = {}

    def get_calculator_models(self):
        """Return available calculator models"""
        if not FAIRLIB_AVAILABLE:
            return [{
                "id": "calculator-error",
                "name": "FAIR-LLM Calculator Not Available",
            }]
        
        models = [{
            "id": "advanced-calculator-hf",
            "name": "Advanced Calculator (HuggingFace)",
        }]
        
        if self.valves.OPENAI_API_KEY:
            models.append({
                "id": "advanced-calculator-openai", 
                "name": "Advanced Calculator (OpenAI)",
            })
        
        if self.valves.DEBUG_MODE:
            print(f"Available calculator models: {[m['name'] for m in models]}")
        
        return models

    async def get_or_create_agent(self, agent_type: str = "hf"):
        """Get or create the advanced calculator agent"""
        if agent_type in self._agents:
            return self._agents[agent_type]
            
        if not FAIRLIB_AVAILABLE:
            return None
            
        try:
            if self.valves.DEBUG_MODE:
                print("Initializing advanced calculator agent...")
            
            if agent_type == "openai" and self.valves.OPENAI_API_KEY:
                if self.valves.DEBUG_MODE:
                    print("Using OpenAI adapter...")
                llm = OpenAIAdapter(
                    api_key=self.valves.OPENAI_API_KEY,
                    model_name=self.valves.OPENAI_MODEL
                )
                use_simple_planner = False
            else:
                if self.valves.DEBUG_MODE:
                    print(f"Using HuggingFace adapter with model: {self.valves.HF_MODEL_NAME}")
                llm = HuggingFaceAdapter(self.valves.HF_MODEL_NAME)
                use_simple_planner = True

            tool_registry = ToolRegistry()
            calculator_tool = SafeCalculatorTool()
            tool_registry.register_tool(calculator_tool)
            
            # Register advanced calculus tool if enabled
            if self.valves.ENABLE_CALCULUS:
                try:
                    calculus_tool = AdvancedCalculusTool()
                    tool_registry.register_tool(calculus_tool)
                    if self.valves.DEBUG_MODE:
                        print("Advanced calculus tool registered")
                except Exception as e:
                    if self.valves.DEBUG_MODE:
                        print(f"⚠️  Could not register calculus tool: {e}")
            
            if self.valves.DEBUG_MODE:
                tools_list = [tool.name for tool in tool_registry.get_all_tools().values()]
                print(f"Agent's tools: {tools_list}")

            executor = ToolExecutor(tool_registry)
            memory = WorkingMemory()

            if use_simple_planner:
                planner = SimpleReActPlanner(llm, tool_registry)
            else:
                planner = ReActPlanner(llm, tool_registry)

            planner.prompt_builder.role_definition = RoleDefinition(
                "You are an advanced expert mathematical calculator whose job it is to perform calculations.\n"
                "You can handle basic arithmetic, advanced mathematics, and symbolic calculus operations.\n"
                "You must reason step-by-step to determine the best course of action. If a user's request requires "
                "multiple steps or tools, you must break it down and execute them sequentially.\n"
                "Available capabilities:\n"
                "- Basic arithmetic calculations\n"
                "- Advanced mathematical functions\n"
                "- Symbolic derivatives and integrals\n"
                "- Multi-step mathematical reasoning\n"
                "Always show your work and explain your reasoning clearly."
            )

            agent = SimpleAgent(
                llm=llm,
                planner=planner,
                tool_executor=executor,
                memory=memory,
                max_steps=self.valves.MAX_STEPS
            )
            
            if self.valves.DEBUG_MODE:
                print("Advanced calculator agent created successfully")
            
            self._agents[agent_type] = agent
            return agent
            
        except Exception as e:
            if self.valves.DEBUG_MODE:
                print(f"Error creating advanced calculator agent: {e}")
                traceback.print_exc()
            return None
        

    # Main method, invoked on user sending chat
    def pipe(self, user_message: str, model_id: str, messages: List[dict], body: dict) -> Union[str, Generator, Iterator]:
        """
        Process advanced calculator requests with mathematical reasoning capabilities
        """
        
        if not FAIRLIB_AVAILABLE:
            return "FAIR-LLM framework is not available. Please check the installation."
        
        if self.valves.DEBUG_MODE:
            print(f"User input: {user_message}")
            print(f"Calculator model: {model_id}")
        
        try:
            # Determine agent type from model ID
            if "openai" in model_id:
                agent_type = "openai"
            else:
                agent_type = "hf"
            
            # Get or create the agent
            agent = self._agents.get(agent_type)
            
            if agent is None:
                # Create agent synchronously
                try:
                    loop = asyncio.get_event_loop()
                    agent = loop.run_until_complete(self.get_or_create_agent(agent_type))
                except RuntimeError:
                    # If no event loop, create one
                    agent = asyncio.run(self.get_or_create_agent(agent_type))
                
            if agent is None:
                return f"Could not create calculator agent for {agent_type}"
            
            # Extract user input
            user_input = user_message
            if not user_input and messages and len(messages) > 0:
                last_message = messages[-1]
                if isinstance(last_message, dict) and "content" in last_message:
                    user_input = last_message["content"]
            
            if not user_input:
                return "No input provided"
            
            # Parse mathematical expressions
            if self.valves.PARSE_MATH_EXPRESSIONS:
                try:
                    user_input = parse_math_expression(user_input)
                    if self.valves.DEBUG_MODE:
                        print(f"Parsed mathematical expression: {user_input}")
                except Exception as e:
                    if self.valves.DEBUG_MODE:
                        print(f"Math expression parsing failed: {e}")
                    # Continue with original input if parsing fails
            
            if self.valves.DEBUG_MODE:
                print(f"Processing calculation request: {user_input}")
            
            # Run the agent's reasoning cycle
            try:
                loop = asyncio.get_event_loop()
                agent_response = loop.run_until_complete(agent.arun(user_input))
            except RuntimeError:
                agent_response = asyncio.run(agent.arun(user_input))
            
            if self.valves.DEBUG_MODE and self.valves.SHOW_RAW_OUTPUT:
                print(f"Raw agent response:\n{agent_response}")
            
            # Format the response for OpenWebUI
            if self.valves.SHOW_RAW_OUTPUT:
                formatted_response = f"🧮 Advanced Calculator Response:\n\n{agent_response}"
            else:
                formatted_response = agent_response
            
            return formatted_response
            
        except Exception as e:
            error_msg = f"Advanced calculator error: {str(e)}"
            if self.valves.DEBUG_MODE:
                error_msg += f"\n\nDebug traceback:\n```\n{traceback.format_exc()}\n```"
                print(f"Error during calculation: {e}")
            return error_msg