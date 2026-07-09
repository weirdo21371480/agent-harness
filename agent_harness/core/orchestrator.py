"""Task orchestrator: DAG-based scheduling, parallel execution, and lifecycle management.

The Orchestrator is the central nervous system of the Agent Harness.
It receives tasks, resolves dependencies, schedules them on available agents,
manages parallel execution, handles failures with retry policies, and
emits lifecycle events for observability.
"""

import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

from agent_harness.core.task import Task, TaskStatus
from agent_harness.core.agent import Agent, AgentStatus
from agent_harness.core.context import ExecutionContext

logger = logging.getLogger(__name__)


@dataclass
class OrchestratorConfig:
    """Configuration for the Orchestrator."""

    max_concurrency: int = 10
    default_timeout: float = 30.0
    retry_enabled: bool = True
    dead_letter_enabled: bool = True


@dataclass
class OrchestratorStats:
    """Runtime statistics for the orchestrator."""

    tasks_submitted: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    tasks_retried: int = 0
    dead_lettered: int = 0
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class CircularDependencyError(Exception):
    """Raised when a circular dependency is detected in the task DAG."""

    pass


class Orchestrator:
    """Central task scheduler and executor for the Agent Harness.

    Features:
    - Priority-based scheduling (higher priority tasks first)
    - DAG dependency resolution with topological sort
    - Parallel execution with configurable concurrency
    - Automatic retry with exponential backoff
    - Dead letter queue for permanently failed tasks
    - Lifecycle event hooks for observability

    Usage:
        orchestrator = Orchestrator(context=ExecutionContext())
        orchestrator.register_agent(search_agent)
        orchestrator.register_agent(order_agent)

        task1 = Task(type="search", payload={"query": "..."})
        task2 = Task(type="order_lookup", payload={"order_id": "..."},
                      dependencies={task1.id})

        results = await orchestrator.run([task1, task2])
    """

    def __init__(
        self,
        context: Optional[ExecutionContext] = None,
        config: Optional[OrchestratorConfig] = None,
    ):
        self.context = context or ExecutionContext()
        self.config = config or OrchestratorConfig()

        self._agents: dict[str, Agent] = {}
        self._capability_map: dict[str, list[str]] = defaultdict(list)
        self._task_registry: dict[str, Task] = {}
        self._dead_letter: list[Task] = []
        self._stats = OrchestratorStats()

        # Event hooks
        self._hooks: dict[str, list[Callable]] = defaultdict(list)

        # Concurrency control
        self._semaphore = asyncio.Semaphore(self.config.max_concurrency)

    # ---- Agent Management ----

    def register_agent(self, agent: Agent) -> None:
        """Register an agent with the orchestrator.

        The agent's capabilities determine which task types it can handle.
        """
        self._agents[agent.name] = agent
        for cap in agent.capabilities:
            self._capability_map[cap].append(agent.name)
        logger.info(
            "Registered agent %r with capabilities: %s", agent.name, agent.capabilities
        )

    def unregister_agent(self, name: str) -> bool:
        """Remove an agent from the orchestrator."""
        agent = self._agents.pop(name, None)
        if agent is None:
            return False
        for cap in agent.capabilities:
            self._capability_map[cap] = [
                a for a in self._capability_map[cap] if a != name
            ]
        return True

    def get_agent_for_task(self, task: Task) -> Optional[Agent]:
        """Find an agent that can handle the given task type.

        Strategy:
        1. If task specifies an agent_name, use that.
        2. Otherwise, find an idle agent that supports the task type.
        3. Fall back to any agent that supports the task type.
        """
        if task.agent_name and task.agent_name in self._agents:
            return self._agents[task.agent_name]

        candidates = self._capability_map.get(task.type, [])
        if not candidates:
            logger.warning("No agent found for task type: %s", task.type)
            return None

        # Prefer idle agents
        for name in candidates:
            agent = self._agents[name]
            if agent.status == AgentStatus.IDLE:
                return agent

        # Fall back to first capable agent
        return self._agents[candidates[0]]

    # ---- Event Hooks ----

    def on(self, event: str):
        """Decorator to register an event hook.

        Supported events:
        - task_start(task)
        - task_complete(task, result)
        - task_fail(task, error)
        - task_retry(task, attempt)
        - all_complete(results)

        Usage:
            @orchestrator.on("task_complete")
            def log_completion(task, result):
                print(f"Task {task.id} completed: {result}")
        """

        def decorator(fn):
            self._hooks[event].append(fn)
            return fn

        return decorator

    async def _emit(self, event: str, *args, **kwargs) -> None:
        """Emit an event to all registered hooks."""
        for hook in self._hooks.get(event, []):
            try:
                result = hook(*args, **kwargs)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.error("Hook %s/%s failed: %s", event, hook.__name__, e)

    # ---- Task Submission & Execution ----

    async def run(self, tasks: list[Task]) -> dict[str, Any]:
        """Execute a set of tasks respecting dependencies and priorities.

        This is the main entry point. Tasks are topologically sorted,
        then executed in parallel where possible (independent tasks).

        Args:
            tasks: List of Task objects to execute.

        Returns:
            Dict mapping task_id -> result (or error message for failures).

        Raises:
            CircularDependencyError: If the task DAG contains a cycle.
        """
        self._stats = OrchestratorStats(started_at=datetime.now())

        # Register all tasks
        for task in tasks:
            self._task_registry[task.id] = task

        # Validate and get execution order
        try:
            execution_order = self._topological_sort(tasks)
        except Exception as e:
            raise CircularDependencyError(f"Invalid task DAG: {e}") from e

        # Setup all agents
        await self._setup_agents()

        # Execute level by level (tasks at the same level can run in parallel)
        try:
            for level in execution_order:
                self._stats.tasks_submitted += len(level)
                level_tasks = [
                    self._execute_single_task(task_id) for task_id in level
                ]
                await asyncio.gather(*level_tasks)

                # Check cancellation
                if self.context.cancellation_token.is_cancelled:
                    logger.info("Execution cancelled, stopping")
                    break
        finally:
            await self._cleanup_agents()

        self._stats.completed_at = datetime.now()

        # Collect results
        results = {}
        for task in tasks:
            if task.status == TaskStatus.COMPLETED:
                results[task.id] = task.result
                self._stats.tasks_completed += 1
            elif task.status in (TaskStatus.FAILED, TaskStatus.TIMEOUT):
                results[task.id] = {"error": task.error}
                self._stats.tasks_failed += 1
            elif task.status == TaskStatus.CANCELLED:
                results[task.id] = {"error": "Cancelled"}

        await self._emit("all_complete", results)
        return results

    async def run_single(self, task: Task) -> Any:
        """Execute a single task and return its result."""
        results = await self.run([task])
        result = results.get(task.id, {})
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(result["error"])
        return result

    async def _execute_single_task(self, task_id: str) -> None:
        """Execute one task with retry logic."""
        task = self._task_registry.get(task_id)
        if task is None:
            return

        # Wait for dependencies
        if not await self._wait_for_dependencies(task):
            task.mark_cancelled()
            return

        agent = self.get_agent_for_task(task)
        if agent is None:
            task.mark_failed(f"No agent available for task type: {task.type}")
            await self._emit("task_fail", task, task.error)
            return

        task.mark_scheduled(agent.name)

        # Execute with retry
        while True:
            try:
                await self._emit("task_start", task)

                # Execute with concurrency limit and timeout
                async with self._semaphore:
                    self.context.cancellation_token.throw_if_cancelled()

                    task.mark_running()
                    agent.status = AgentStatus.BUSY

                    try:
                        result = await asyncio.wait_for(
                            agent.execute(task),
                            timeout=task.timeout_seconds
                            or self.config.default_timeout,
                        )
                        task.mark_completed(result)
                        agent.status = AgentStatus.IDLE
                        await self._emit("task_complete", task, result)
                        return

                    except asyncio.TimeoutError:
                        task.mark_timeout()
                        agent.status = AgentStatus.IDLE
                        await self._emit("task_fail", task, "Timeout")

                    except asyncio.CancelledError:
                        task.mark_cancelled()
                        agent.status = AgentStatus.IDLE
                        return

                    except Exception as e:
                        task.mark_failed(str(e))
                        agent.status = AgentStatus.IDLE
                        await self._emit("task_fail", task, str(e))

                # Check retry
                if (
                    self.config.retry_enabled
                    and task.can_retry()
                    and task.status != TaskStatus.COMPLETED
                ):
                    task.retry_count += 1
                    delay = task.get_retry_delay()
                    logger.info(
                        "Retrying task %s (attempt %d/%d, delay=%.1fs)",
                        task.id,
                        task.retry_count,
                        task.retry_policy.max_retries,
                        delay,
                    )
                    await self._emit("task_retry", task, task.retry_count)
                    await asyncio.sleep(delay)
                    task.status = TaskStatus.PENDING
                    continue
                else:
                    # Dead letter
                    if self.config.dead_letter_enabled:
                        self._dead_letter.append(task)
                        self._stats.dead_lettered += 1
                    return

            except asyncio.CancelledError:
                task.mark_cancelled()
                agent.status = AgentStatus.IDLE
                return

    async def _wait_for_dependencies(self, task: Task) -> bool:
        """Wait for all dependencies of a task to complete.

        Returns False if any dependency failed (task should be cancelled).
        """
        if not task.dependencies:
            return True

        while True:
            all_done = True
            for dep_id in task.dependencies:
                dep_task = self._task_registry.get(dep_id)
                if dep_task is None:
                    # Unknown dependency — treat as satisfied
                    continue
                if not dep_task.is_terminal():
                    all_done = False
                    break
                if dep_task.status in (TaskStatus.FAILED, TaskStatus.TIMEOUT):
                    logger.warning(
                        "Task %s: dependency %s failed, cancelling",
                        task.id,
                        dep_id,
                    )
                    return False

            if all_done:
                return True

            await asyncio.sleep(0.1)

    # ---- DAG Resolution ----

    def _topological_sort(self, tasks: list[Task]) -> list[list[str]]:
        """Sort tasks into execution levels using Kahn's algorithm.

        Each level contains task IDs that can be executed in parallel
        (all their dependencies are in previous levels).

        Returns:
            List of lists, where each inner list is a level of task IDs.

        Raises:
            ValueError: If a circular dependency is detected.
        """
        task_ids = {t.id for t in tasks}
        task_map = {t.id: t for t in tasks}

        # Build in-degree map and adjacency list
        in_degree: dict[str, int] = {t.id: 0 for t in tasks}
        dependents: dict[str, list[str]] = defaultdict(list)

        for task in tasks:
            for dep_id in task.dependencies:
                if dep_id not in task_ids:
                    # External dependency — treat as already satisfied
                    continue
                in_degree[task.id] += 1
                dependents[dep_id].append(task.id)

        # Kahn's algorithm
        queue = [tid for tid, deg in in_degree.items() if deg == 0]
        levels: list[list[str]] = []

        while queue:
            # Sort current level by priority (highest first)
            level = sorted(queue, key=lambda tid: task_map[tid].priority, reverse=True)
            levels.append(level)

            next_queue = []
            for tid in level:
                for dep_id in dependents[tid]:
                    in_degree[dep_id] -= 1
                    if in_degree[dep_id] == 0:
                        next_queue.append(dep_id)

            queue = next_queue

        # Check for cycles
        total_scheduled = sum(len(level) for level in levels)
        if total_scheduled < len(tasks):
            # Find the cycle participants
            cycle_ids = [tid for tid, deg in in_degree.items() if deg > 0]
            raise ValueError(f"Circular dependency detected among: {cycle_ids}")

        return levels

    # ---- Agent Lifecycle ----

    async def _setup_agents(self) -> None:
        """Initialize all registered agents."""
        for agent in self._agents.values():
            try:
                await agent.setup()
            except Exception as e:
                logger.error("Failed to setup agent %r: %s", agent.name, e)
                agent.status = AgentStatus.ERROR

    async def _cleanup_agents(self) -> None:
        """Shutdown all agents."""
        for agent in self._agents.values():
            try:
                await agent.cleanup()
                agent.status = AgentStatus.SHUTDOWN
            except Exception as e:
                logger.error("Failed to cleanup agent %r: %s", agent.name, e)

    # ---- Properties ----

    @property
    def dead_letter_queue(self) -> list[Task]:
        """Get the dead letter queue (permanently failed tasks)."""
        return list(self._dead_letter)

    @property
    def stats(self) -> OrchestratorStats:
        return self._stats

    @property
    def agents(self) -> dict[str, Agent]:
        return dict(self._agents)

    def __repr__(self) -> str:
        return (
            f"Orchestrator(agents={len(self._agents)}, "
            f"tasks={len(self._task_registry)}, "
            f"dead_letter={len(self._dead_letter)})"
        )
