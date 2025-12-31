# fairlib.utils.config_manager.py
"""
This module provides a clean, symmetrical API for saving and loading complete
agent configurations. It handles the full round-trip: from a running agent to
JSON and back to a fully functional agent.
"""

import json
from pathlib import Path
from typing import Dict, Any
from datetime import datetime

from fairlib.core.base_agent import BaseAgent
from fairlib.core.interfaces.llm import AbstractChatModel


def save_agent_config(agent: 'BaseAgent', path: str) -> Dict[str, Any]:
    """Save an agent's complete configuration to a JSON file."""
    config = extract_config(agent)
    
    # Ensure directory exists
    filepath = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to file
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Saved agent configuration to {filepath}")
    return config


def load_agent(path: str, llm: 'AbstractChatModel') -> 'BaseAgent':
    """Load an agent configuration and return a fully constructed agent."""
    # Import here to avoid circular imports
    from fairlib import (
        ToolRegistry,
        ToolExecutor,
        WorkingMemory,
        SimpleAgent,
        SimpleReActPlanner,
        RoleDefinition,
        FormatInstruction,
        Example,
        ToolInstruction,
        WorkerInstruction,
    )
    from fairlib.modules.action.tools.builtin_tools.safe_calculator import SafeCalculatorTool  # Add more tool imports as needed
    
    # Tool registry mapping
    TOOL_CLASSES = {
        "SafeCalculatorTool": SafeCalculatorTool,
        # Add more tools here as your framework grows:
        # "WebSearchTool": WebSearchTool,
        # "KnowledgeBaseQueryTool": KnowledgeBaseQueryTool,
    }
    
    config = load_agent_config(path)
    
    agent_config = config.get("agent", {})
    
    # --- Build Tool Registry ---
    tool_registry = ToolRegistry()
    for tool_name in agent_config.get("tools", []):
        if tool_name in TOOL_CLASSES:
            tool_registry.register_tool(TOOL_CLASSES[tool_name]())
        else:
            print(f"Warning: Unknown tool '{tool_name}', skipping")
    
    # --- Build Planner with Prompts ---
    planner = SimpleReActPlanner(llm, tool_registry)
    
    # Load role definition
    if config.get("role_definition"):
        planner.prompt_builder.role_definition = RoleDefinition(config["role_definition"])
    
    # Load tool instructions
    if config.get("tool_instructions"):
        planner.prompt_builder.tool_instructions = [
            ToolInstruction(t["name"], t["description"])
            for t in config["tool_instructions"]
        ]
    
    # Load worker instructions
    if config.get("worker_instructions"):
        planner.prompt_builder.worker_instructions = [
            WorkerInstruction(w["name"], w["role_description"])
            for w in config["worker_instructions"]
        ]
    
    # Load format instructions
    if config.get("format_instructions"):
        planner.prompt_builder.format_instructions = [
            FormatInstruction(f) for f in config["format_instructions"]
        ]
    
    # Load examples
    if config.get("examples"):
        planner.prompt_builder.examples = [
            Example(e) for e in config["examples"]
        ]
    
    # --- Build Agent ---
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(),
        max_steps=agent_config.get("max_steps", 10)
    )
    
    # Set role description if available
    if config.get("role_definition"):
        agent.role_description = config["role_definition"]
    
    return agent


def load_agent_config(path: str) -> Dict[str, Any]:
    """
    Load an agent configuration file and return the raw dictionary.
    """
    filepath = Path(path)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Agent configuration file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        config = json.load(f)
    
    return config


def extract_config(agent: 'BaseAgent') -> Dict[str, Any]:
    """
    Extract the complete configuration from a running agent.
    
    This creates a dictionary that captures all aspects of the agent
    needed for serialization and later reconstruction.
    
    Args:
        agent: A configured FAIR-LLM agent
        
    Returns:
        Dictionary with complete agent configuration
    """
    # Extract LLM/adapter info
    llm = agent.llm
    model_config = {
        "model_name": getattr(llm, 'model_name', None) or getattr(llm, 'model', 'unknown'),
        "adapter": llm.__class__.__name__,
        "adapter_kwargs": {}
    }
    
    # Try to extract adapter kwargs if available
    if hasattr(llm, 'temperature'):
        model_config["adapter_kwargs"]["temperature"] = llm.temperature
    if hasattr(llm, 'max_tokens'):
        model_config["adapter_kwargs"]["max_tokens"] = llm.max_tokens
    if hasattr(llm, 'device'):
        model_config["adapter_kwargs"]["device"] = str(llm.device)
    
    # Extract planner info
    planner = agent.planner
    prompt_builder = planner.prompt_builder
    
    # Extract tool names and info from registry
    tool_names = []
    tools_from_registry = []
    if hasattr(planner, 'tool_registry'):
        tools = planner.tool_registry.get_all_tools()
        for name, tool in tools.items():
            tool_names.append(tool.__class__.__name__)
            tools_from_registry.append({
                "name": name,
                "description": getattr(tool, 'description', f"Tool: {name}")
            })
    
    # Extract agent config
    agent_config = {
        "agent_type": agent.__class__.__name__,
        "planner_type": planner.__class__.__name__,
        "max_steps": getattr(agent, 'max_steps', 10),
        "tools": tool_names
    }
    
    # Extract prompt builder state
    role_definition = None
    if prompt_builder.role_definition:
        role_definition = prompt_builder.role_definition.text
    
    # Get tool instructions - prefer prompt_builder, fallback to registry
    if prompt_builder.tool_instructions:
        tool_instructions = [
            {"name": t.name, "description": t.description}
            for t in prompt_builder.tool_instructions
        ]
    else:
        # Use tools from registry as fallback
        tool_instructions = tools_from_registry
    
    worker_instructions = [
        {"name": w.name, "role_description": w.role_description}
        for w in prompt_builder.worker_instructions
    ]
    
    format_instructions = [
        f.text for f in prompt_builder.format_instructions
    ]
    
    examples = [
        e.text for e in prompt_builder.examples
    ]
    
    # Check if this came from an optimized config
    is_optimized = getattr(prompt_builder, '_optimized', False)
    optimization_metadata = getattr(prompt_builder, '_optimization_metadata', {})
    
    # Build complete config
    config = {
        "version": "1.0",
        "role_definition": role_definition,
        "tool_instructions": tool_instructions,
        "worker_instructions": worker_instructions,
        "format_instructions": format_instructions,
        "examples": examples,
        "model": model_config,
        "agent": agent_config,
        "metadata": {
            "optimized": is_optimized,
            "exported_at": datetime.now().isoformat(),
            "source": "fairlib.utils.agent_config",
            **optimization_metadata
        }
    }
    
    return config