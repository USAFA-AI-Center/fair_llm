from typing import List, Union, Generator, Iterator
from pydantic import BaseModel
import sys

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
    
    from modules.mal import huggingface_adapter
    
    FAIRLIB_AVAILABLE = True
    print("FAIR-LLM framework imported successfully")
    
except ImportError as e:
    print(f"FAIR-LLM import error: {e}")
    FAIRLIB_AVAILABLE = False

class Pipeline:
    class Valves(BaseModel):
        pipelines: List[str] = ["*"]
        priority: int = 0
        
        HF_MODEL_NAME: str = "dolphin3-qwen25-3b"
        MAX_STEPS: int = 10
        OPENAI_API_KEY: str = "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"
        OPENAI_MODEL: str = "gpt-4"
        DEBUG_MODE: bool = False
        SHOW_RAW_OUTPUT: bool = True

    def __init__(self):
        self.type = "manifold"
        self.name = "FAIR Calculator: "
        self.valves = self.Valves()
        
        # Set up models
        self.pipelines = self.get_calculator_models()
        
        # Cache for agents
        self._agents = {}
        
        print(f"FAIR Calculator Pipeline initialized: {self.name}")

    async def on_startup(self):
        print(f"on_startup: {__name__}")

    async def on_shutdown(self):
        print(f"on_shutdown: {__name__}")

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
            "id": "fair-calculator-hf",
            "name": "FAIR Calculator (HuggingFace)",
        }]
        
        if self.valves.OPENAI_API_KEY:
            models.append({
                "id": "fair-calculator-openai", 
                "name": "FAIR Calculator (OpenAI)",
            })
        
        if self.valves.DEBUG_MODE:
            print(f"Available calculator models: {[m['name'] for m in models]}")
        
        return models

    async def get_or_create_agent(self, agent_type: str = "hf"):
        """Get or create the calculator agent"""
        if agent_type in self._agents:
            return self._agents[agent_type]
            
        if not FAIRLIB_AVAILABLE:
            return None
            
        try:
            if self.valves.DEBUG_MODE:
                print("🔍 Initializing a single calculator agent...")
            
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
            
            if self.valves.DEBUG_MODE:
                tools_list = [tool.name for tool in tool_registry.get_all_tools().values()]
                print(f"Agent's tools: {tools_list}")

            executor = ToolExecutor(tool_registry)

            memory = WorkingMemory()

            planner = SimpleReActPlanner(llm, tool_registry)

            planner.prompt_builder.role_definition = RoleDefinition(
                "You are an expert mathematical calculator. Your job it is to perform mathematical calculations.\n"
                "You reason step-by-step to determine the best course of action. If a user's request requires "
                "multiple steps or tools, you must break it down and execute them sequentially. You must follow the strict formatting rules that follow..."
            )

            agent = SimpleAgent(
                llm=llm,
                planner=planner,
                tool_executor=executor,
                memory=memory,
                max_steps=self.valves.MAX_STEPS
            )
            
            if self.valves.DEBUG_MODE:
                print("Calculator agent created successfully")
            
            self._agents[agent_type] = agent
            return agent
            
        except Exception as e:
            if self.valves.DEBUG_MODE:
                print(f"Error creating calculator agent: {e}")
                import traceback
                traceback.print_exc()
            return None

    # Filter methods (passthroughs for now)
    async def inlet(self, body: dict, user: dict) -> dict:
        if self.valves.DEBUG_MODE:
            print(f"Inlet filter - user: {user.get('name', 'Unknown')}, model: {body.get('model', 'unknown')}")
        return body

    async def outlet(self, body: dict, user: dict) -> dict:
        if self.valves.DEBUG_MODE:
            print(f"Outlet filter - calculator response processed for user: {user.get('name', 'Unknown')}")
        return body

    # Manifold method
    def pipe(self, user_message: str, model_id: str, messages: List[dict], body: dict) -> Union[str, Generator, Iterator]:
        """
        Process calculator requests (replicating the interaction loop from your demo)
        """
        
        if not FAIRLIB_AVAILABLE:
            return "FAIR-LLM framework is not available. Please check the installation."
        
        if self.valves.DEBUG_MODE:
            print(f"User input: {user_message}")
            print(f"Calculator model: {model_id}")
        
        try:
            if "openai" in model_id:
                agent_type = "openai"
            else:
                agent_type = "hf"
            
            # Get or create the agent - this needs to be synchronous for the pipe method
            import asyncio
            
            # Try to get existing agent first
            agent = self._agents.get(agent_type)
            
            if agent is None:
                # Create agent synchronously (note: this is a workaround)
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
            if messages and len(messages) > 0:
                last_message = messages[-1]
                if isinstance(last_message, dict) and "content" in last_message:
                    user_input = last_message["content"]
            
            if self.valves.DEBUG_MODE:
                print(f"Processing calculation request: {user_input}")
            
            # This is the main call
            # The agent takes the input and runs its entire Reason-Act loop
            try:
                loop = asyncio.get_event_loop()
                agent_response = loop.run_until_complete(agent.arun(user_input))
            except RuntimeError:
                agent_response = asyncio.run(agent.arun(user_input))
            
            if self.valves.DEBUG_MODE and self.valves.SHOW_RAW_OUTPUT:
                print(f"LLM Raw Output:\n{agent_response}")
                print(f"Agent: {agent_response}")
            
            # Format the response for OpenWebUI
            if self.valves.SHOW_RAW_OUTPUT:
                formatted_response = f"🧮 Calculator Agent Response:\n\n{agent_response}"
            else:
                formatted_response = agent_response
            
            return formatted_response
            
        except Exception as e:
            error_msg = f"Calculator agent error: {str(e)}"
            if self.valves.DEBUG_MODE:
                import traceback
                error_msg += f"\n\n**Debug traceback:**\n```\n{traceback.format_exc()}\n```"
                print(f"Error during calculation: {e}")
            return error_msg