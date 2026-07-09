"""Agent base class with lifecycle management and tool registration."""

import asyncio
import logging
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Callable, Optional

from agent_harness.core.task import Task

logger = logging.getLogger(__name__)


class AgentStatus(str, Enum):
    IDLE = "idle"
    BUSY = "busy"
    ERROR = "error"
    SHUTDOWN = "shutdown"


class Agent(ABC):
    """Base class for all agents in the harness.

    An Agent is a specialized worker that can execute tasks of certain types.
    Agents have a well-defined lifecycle and can register tool functions that
    extend their capabilities.

    Lifecycle:
        1. setup()     - Initialize resources, load models, connect to services
        2. execute()   - Process tasks (called repeatedly)
        3. cleanup()   - Release resources, save state

    Usage:
        class SearchAgent(Agent):
            def __init__(self):
                super().__init__(
                    name="search",
                    description="Searches knowledge bases and returns results",
                    capabilities=["search", "lookup", "query"],
                )

            async def setup(self):
                # Load search index
                self.index = load_index()
                self.status = AgentStatus.IDLE

            async def execute(self, task: Task) -> Any:
                query = task.payload.get("query", "")
                results = self.index.search(query)
                return {"results": results, "count": len(results)}

            async def cleanup(self):
                self.index.close()
    """

    def __init__(
        self,
        name: str,
        description: str = "",
        capabilities: Optional[list[str]] = None,
    ):
        self.name = name
        self.description = description
        self.capabilities = capabilities or []
        self.status = AgentStatus.IDLE
        self._tools: dict[str, Callable] = {}
        self._message_handlers: list[Callable] = []

    # ---- Lifecycle hooks ----

    @abstractmethod
    async def setup(self) -> None:
        """Initialize the agent. Called once before any tasks are dispatched."""
        ...

    @abstractmethod
    async def execute(self, task: Task) -> Any:
        """Execute a single task and return the result.

        Args:
            task: The task to execute, containing type, payload, and metadata.

        Returns:
            The result of the task execution (any JSON-serializable value).
        """
        ...

    @abstractmethod
    async def cleanup(self) -> None:
        """Release resources and perform final cleanup. Called on shutdown."""
        ...

    # ---- Tool management ----

    def register_tool(self, name: str, handler: Callable) -> None:
        """Register a tool function that the agent can invoke.

        Tools extend the agent's capabilities and are discoverable by
        the orchestrator and other agents.

        Args:
            name: Unique tool name (e.g., "search_web", "calculate").
            handler: Async callable that implements the tool logic.
        """
        if name in self._tools:
            logger.warning("Tool %r is being overwritten for agent %r", name, self.name)
        self._tools[name] = handler
        logger.info("Agent %r registered tool: %s", self.name, name)

    def unregister_tool(self, name: str) -> bool:
        """Remove a registered tool. Returns True if the tool existed."""
        if name in self._tools:
            del self._tools[name]
            return True
        return False

    def get_tool(self, name: str) -> Optional[Callable]:
        """Get a registered tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return list(self._tools.keys())

    async def invoke_tool(self, name: str, **kwargs) -> Any:
        """Invoke a registered tool by name with keyword arguments.

        Raises:
            KeyError: If the tool is not registered.
        """
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"Tool {name!r} not found in agent {self.name!r}")
        if asyncio.iscoroutinefunction(tool):
            return await tool(**kwargs)
        return tool(**kwargs)

    # ---- Inter-agent messaging ----

    def on_message(self, handler: Callable) -> Callable:
        """Decorator / registration for message handlers from other agents.

        Usage:
            @agent.on_message
            async def handle_query(sender: str, message: dict):
                ...
        """
        self._message_handlers.append(handler)
        return handler

    async def receive_message(self, sender: str, message: dict) -> Any:
        """Process a message from another agent."""
        results = []
        for handler in self._message_handlers:
            result = handler(sender, message)
            if asyncio.iscoroutinefunction(handler):
                result = await result
            results.append(result)
        return results

    # ---- Helpers ----

    def can_handle(self, task_type: str) -> bool:
        """Check if this agent can handle a given task type."""
        return task_type in self.capabilities

    def __repr__(self) -> str:
        return f"Agent(name={self.name!r}, status={self.status.value})"
