# <NOT_REVIEWED>
"""The evaluation grid's composition root: every concrete class the grid runs is built here.

The runner and the report are typed against fairlib's contracts; this module
is the one place the grid names concrete implementations, the way a demo
does. Routes are model aliases in a settings document (routes.yml by
default) that ModelManager builds, so a route is configuration, never a
provider class named in code. GridRoutes builds the routes; a
GridComposition, one per (route, planner), is the grid's
AbstractEvaluationComposition. Each run gets a fresh registry holding only
its tools, the file and shell tools rooted at the task's workspace, an
executor whose security manager carries a capability bag granting exactly
those tools (CapabilityBag.for_tools: by name and declared capability tag),
that root and the route's model, and a WorkingMemory.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Callable, Dict, Mapping, Tuple, Union

import fairlib.core.config as config_mod
from fairlib.core.base_agent import BaseAgent
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.config import load_settings
from fairlib.core.config_schemas import AppSettings
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.evaluation import AbstractEvaluationComposition
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry
from fairlib.core.types import ReplyFormat, TaskSpec
from fairlib.evaluation.runner import cell_directory
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileTool
from fairlib.modules.action.tools.builtin_tools.glob_tool import GlobTool
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepTool
from fairlib.modules.action.tools.builtin_tools.list_dir import ListDirTool
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellTool
from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileTool
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.mal.model_manager import ModelManager
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.basic_security_manager import BasicSecurityManager

__all__ = [
    "PLANNERS",
    "ROUTES_FILE",
    "ROUTE_SECTIONS",
    "GridComposition",
    "GridRoutes",
    "load_routes",
]

ROUTES_FILE = Path(__file__).resolve().parent / "routes.yml"
"""The packaged routes document: one model alias per route."""

MAX_STEPS = 12
"""The step ceiling of every task run."""

ROUTE_SECTIONS: frozenset[str] = frozenset(
    {"api_keys", "models", "default_model", "llm"}
)
"""The settings sections a routes document may set: the ones ModelManager reads.

Every other section a task run reads (tool dispatch, security, limits,
logging, ...) comes from the live settings singleton, loaded from
FAIR_LLM_SETTINGS or the packaged settings.yml.
"""

PlannerFactory = Callable[[AbstractChatModel, AbstractToolRegistry], AbstractPlanner]


def _key_value(llm: AbstractChatModel, registry: AbstractToolRegistry) -> ReActPlanner:
    """Key-value replies, one action per turn."""
    return ReActPlanner(llm, registry, reply_format=ReplyFormat.KEY_VALUE)


def _json_action_batch(
    llm: AbstractChatModel, registry: AbstractToolRegistry
) -> ReActPlanner:
    """JSON replies at the count tool_dispatch.max_actions_per_turn sets.

    The live settings singleton is read when the agent is built, so a
    condition's overlay applies.
    """
    count = config_mod.settings.tool_dispatch.max_actions_per_turn
    return ReActPlanner(llm, registry, max_actions_per_turn=count)


PLANNERS: Mapping[str, PlannerFactory] = MappingProxyType(
    {
        "key_value": _key_value,
        "json_action": ReActPlanner,
        "json_action_batch": _json_action_batch,
    }
)
"""The planner configurations the grid compares, by the name reports use.

key_value: key-value replies, one action per turn. json_action: JSON
replies, one action per turn. json_action_batch: JSON replies at the count
tool_dispatch.max_actions_per_turn sets.
"""


def _calculus_tool(root: Path) -> AbstractTool:
    """AdvancedCalculusTool, imported when a task names it.

    SymPy is the math extra, so the grid imports without it and only a task
    that names this tool raises MissingExtraError.
    """
    from fairlib.modules.action.tools.advanced_calculus_tool import (
        AdvancedCalculusTool,
    )

    return AdvancedCalculusTool()


_TOOLS: Dict[str, Callable[[Path], AbstractTool]] = {
    "advanced_calculus_tool": _calculus_tool,
    "edit_file": EditFileTool,
    "glob": GlobTool,
    "grep": GrepTool,
    "list_dir": ListDirTool,
    "read_file": ReadFileTool,
    "safe_calculator": lambda root: SafeCalculatorTool(),
    "shell": ShellTool,
    "write_file": WriteFileTool,
}


def load_routes(path: Union[str, Path, None] = None) -> AppSettings:
    """The routes document at path (the packaged routes.yml by default), validated.

    Raises:
        ConfigurationError: When the document is missing or invalid.
    """
    return load_settings(ROUTES_FILE if path is None else path)


class GridRoutes:
    """The grid's routes: one chat model per alias in a routes document.

    Args:
        routes: The settings document whose models section names the routes.

    Raises:
        ConfigurationError: When a route alias is not a plain name (it
            starts each of the route's cell labels), or the document sets a
            section outside ROUTE_SECTIONS, which the grid would never read.
    """

    def __init__(self, routes: AppSettings) -> None:
        unread = sorted(set(routes.model_fields_set) - ROUTE_SECTIONS)
        if unread:
            raise ConfigurationError(
                f"The routes document sets {', '.join(unread)}, which the grid "
                "never reads from it: a routes document holds only "
                f"{', '.join(sorted(ROUTE_SECTIONS))}. Every other section comes "
                "from the live settings singleton; set it in the settings file "
                "FAIR_LLM_SETTINGS names (or the packaged settings.yml)."
            )
        for name in routes.models:
            # A route alias starts each of the route's cell labels.
            cell_directory(Path("."), name)
        self._routes = routes
        self._manager = ModelManager(routes)

    @property
    def route_names(self) -> Tuple[str, ...]:
        """Every route alias the document declares, in document order."""
        return tuple(self._manager.list_models())

    def route(self, name: str) -> AbstractChatModel:
        """The chat model for route name, built once and reused across planners.

        Raises:
            ConfigurationError: When the document has no such route, or its
                adapter cannot be built.
        """
        if name not in self._routes.models:
            raise ConfigurationError(
                f"Route {name!r} is not in the routes document; the routes are "
                f"{', '.join(self.route_names)}."
            )
        return self._manager.get_model(name)


class GridComposition(AbstractEvaluationComposition):
    """Builds every run's agent for one route and one planner of the grid.

    Args:
        llm: The route's chat model.
        planner_name: A key of PLANNERS.

    Raises:
        ConfigurationError: When planner_name is not a key of PLANNERS.
    """

    def __init__(self, llm: AbstractChatModel, planner_name: str) -> None:
        build_planner = PLANNERS.get(planner_name)
        if build_planner is None:
            raise ConfigurationError(
                f"Unknown planner {planner_name!r}; the planners are "
                f"{', '.join(PLANNERS)}."
            )
        self._llm = llm
        self._build_planner = build_planner

    def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
        """An agent for task: tools rooted at workspace, a bag granting exactly those.

        A grid task lists one or more distinct tool names, each one the grid
        builds. The agent publishes on a bus of its own.

        Raises:
            ConfigurationError: When the task's tool list is empty, names a
                tool the grid does not build, or repeats one.
            MissingExtraError: When a tool's package is not installed (the
                calculus tool needs the math extra).
        """
        names = task.tools
        if (
            not names
            or any(name not in _TOOLS for name in names)
            or len(set(names)) != len(names)
        ):
            raise ConfigurationError(
                f"Task {task.task_id} must list one or more distinct tools from "
                f"{', '.join(_TOOLS)}; got {list(names)!r}."
            )
        llm = self._llm
        registry = ToolRegistry()
        tools = []
        for tool_name in names:
            tool = _TOOLS[tool_name](workspace)
            registry.register_tool(tool)
            tools.append(tool)
        bag = CapabilityBag.for_tools(
            tools,
            path_prefixes=[str(workspace)],
            models=[llm.describe_config().model_name],
        )
        # The live settings singleton, read when the agent is built, so a
        # condition's overlay applies.
        security = BasicSecurityManager.from_settings(
            config_mod.settings
        ).with_capability_bag(bag)
        executor = ToolExecutor(registry, security)
        planner = self._build_planner(llm, registry)
        return SimpleAgent(
            llm=llm,
            planner=planner,
            tool_executor=executor,
            memory=WorkingMemory(),
            max_steps=MAX_STEPS,
        )
