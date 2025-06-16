"""
Abstract planner interface for cognitive logic.
"""
from abc import ABC, abstractmethod
from typing import List


class AbstractPlanner(ABC):
    @abstractmethod
    def plan(self, goal: str, available_tools: List[str]) -> List[str]:
        pass

# MODULE OVERALL GOAL: act as the "brain" of each agent, handle higher-order cognitive functions such as planning,
# task decomposition, decision-making, and dynamic prompt construction

# TODO::DESIGN::
#   planner: responsible for generating multi-step plans to achieve a goal
#       Support many strategies [ReAct or Plan-and-Execute models]
#   Task Decomposer: for complex tasks -> break down overarching goals into small sub-tasks
#       Assign the sub tasks to different individual agents, or execute sequentially
#   Prompt Engine: Dynamically assemble prompts for the MAL based on the current task [or available context]
#       support sophisticated templating, few-shot example injection, prompt optimization techniques

#   TODO::COMPONENTS::
#       1. Implementation of various planning algos
#           - state-space search, LLM-based planning
#       2. Robust prompt template management system
#           - allow for versioning and reuse [similar ot langChan's templates]
#       3. State tracking mechanisms
#           - maintain context throughout complex reasoning
#       4. Agentic RAG logic
#           - ability for agent to dynamical decide when and what to retrieve based on evolving context
