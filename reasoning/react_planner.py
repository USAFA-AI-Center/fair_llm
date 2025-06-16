"""
ReAct-style planner that just returns the goal as a step.
"""
from reasoning.base import AbstractPlanner


class ReActPlanner(AbstractPlanner):
    def plan(self, goal, available_tools):
        return [goal]
