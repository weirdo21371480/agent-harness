"""Tests for the Orchestrator."""

import asyncio
import pytest
from agent_harness.core.agent import Agent, AgentStatus
from agent_harness.core.task import Task, TaskStatus, TaskPriority
from agent_harness.core.orchestrator import Orchestrator, CircularDependencyError
from agent_harness.core.context import ExecutionContext


class EchoAgent(Agent):
    def __init__(self, name="echo", delay=0):
        super().__init__(name=name, capabilities=["echo", "process"])
        self.delay = delay
        self.executed_tasks = []

    async def setup(self):
        self.status = AgentStatus.IDLE

    async def execute(self, task):
        if self.delay:
            await asyncio.sleep(self.delay)
        self.executed_tasks.append(task)
        return {"echo": task.payload, "agent": self.name}

    async def cleanup(self):
        self.status = AgentStatus.SHUTDOWN


class FailingAgent(Agent):
    def __init__(self, name="failer"):
        super().__init__(name=name, capabilities=["fail"])
        self.fail_count = 0

    async def setup(self):
        self.status = AgentStatus.IDLE

    async def execute(self, task):
        self.fail_count += 1
        raise RuntimeError(f"Intentional failure #{self.fail_count}")

    async def cleanup(self):
        self.status = AgentStatus.SHUTDOWN


class TestOrchestrator:

    @pytest.mark.asyncio
    async def test_register_agent(self):
        orch = Orchestrator()
        agent = EchoAgent()
        orch.register_agent(agent)
        assert "echo" in orch.agents
        assert orch.get_agent_for_task(Task(type="echo")) is agent

    @pytest.mark.asyncio
    async def test_run_single_task(self):
        orch = Orchestrator()
        orch.register_agent(EchoAgent())

        task = Task(type="echo", payload={"msg": "hello"})
        results = await orch.run([task])

        assert task.id in results
        assert results[task.id]["echo"]["msg"] == "hello"
        assert task.status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_run_multiple_independent_tasks(self):
        orch = Orchestrator()
        orch.register_agent(EchoAgent("echo1"))
        orch.register_agent(EchoAgent("echo2"))

        tasks = [
            Task(type="echo", payload={"n": i})
            for i in range(5)
        ]
        results = await orch.run(tasks)

        assert len(results) == 5
        for t in tasks:
            assert t.status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_task_dependencies(self):
        orch = Orchestrator()
        agent = EchoAgent()
        orch.register_agent(agent)

        task_a = Task(type="echo", payload={"step": 1}, id="a")
        task_b = Task(type="echo", payload={"step": 2}, id="b", dependencies={"a"})
        task_c = Task(type="echo", payload={"step": 3}, id="c", dependencies={"b"})

        results = await orch.run([task_a, task_b, task_c])

        assert all(t.status == TaskStatus.COMPLETED for t in [task_a, task_b, task_c])
        assert len(agent.executed_tasks) == 3
        # Task A should execute before B, B before C
        order = [t.id for t in agent.executed_tasks]
        assert order.index("a") < order.index("b") < order.index("c")

    @pytest.mark.asyncio
    async def test_topological_sort(self):
        orch = Orchestrator()
        task_a = Task(type="t", id="a")
        task_b = Task(type="t", id="b", dependencies={"a"})
        task_c = Task(type="t", id="c", dependencies={"a"})
        task_d = Task(type="t", id="d", dependencies={"b", "c"})

        levels = orch._topological_sort([task_a, task_b, task_c, task_d])

        # Level 0: [a], Level 1: [b, c] (parallel), Level 2: [d]
        assert len(levels) == 3
        assert levels[0] == ["a"]
        assert set(levels[1]) == {"b", "c"}
        assert levels[2] == ["d"]

    @pytest.mark.asyncio
    async def test_circular_dependency_detection(self):
        orch = Orchestrator()
        task_a = Task(type="t", id="a", dependencies={"b"})
        task_b = Task(type="t", id="b", dependencies={"a"})

        with pytest.raises(CircularDependencyError):
            await orch.run([task_a, task_b])

    @pytest.mark.asyncio
    async def test_priority_scheduling(self):
        orch = Orchestrator()
        agent = EchoAgent()
        orch.register_agent(agent)

        low = Task(type="echo", id="low", priority=TaskPriority.LOW)
        normal = Task(type="echo", id="normal", priority=TaskPriority.NORMAL)
        high = Task(type="echo", id="high", priority=TaskPriority.HIGH)

        levels = orch._topological_sort([low, normal, high])
        # All independent, sorted by priority
        assert levels[0] == ["high", "normal", "low"]

    @pytest.mark.asyncio
    async def test_task_failure_handling(self):
        orch = Orchestrator()
        orch.register_agent(FailingAgent())

        task = Task(type="fail")
        results = await orch.run([task])

        assert task.status == TaskStatus.FAILED
        assert task.error is not None

    @pytest.mark.asyncio
    async def test_dependency_cancelled_on_failure(self):
        orch = Orchestrator()
        orch.register_agent(EchoAgent())
        orch.register_agent(FailingAgent())

        fail_task = Task(type="fail", id="fail")
        depend_task = Task(type="echo", id="depend", dependencies={"fail"})

        results = await orch.run([fail_task, depend_task])

        assert fail_task.status == TaskStatus.FAILED
        assert depend_task.status == TaskStatus.CANCELLED

    @pytest.mark.asyncio
    async def test_dead_letter_queue(self):
        orch = Orchestrator()
        orch.register_agent(FailingAgent())

        task = Task(type="fail")
        await orch.run([task])

        assert len(orch.dead_letter_queue) == 1
        assert orch.dead_letter_queue[0] is task

    @pytest.mark.asyncio
    async def test_event_hooks(self):
        orch = Orchestrator()
        orch.register_agent(EchoAgent())

        events = []

        @orch.on("task_start")
        def on_start(task):
            events.append(("start", task.id))

        @orch.on("task_complete")
        def on_complete(task, result):
            events.append(("complete", task.id))

        task = Task(type="echo", payload={"x": 1})
        await orch.run([task])

        assert ("start", task.id) in events
        assert ("complete", task.id) in events

    @pytest.mark.asyncio
    async def test_stats_tracking(self):
        orch = Orchestrator()
        orch.register_agent(EchoAgent())
        orch.register_agent(FailingAgent())

        good = Task(type="echo")
        bad = Task(type="fail")

        await orch.run([good, bad])

        assert orch.stats.tasks_completed == 1
        assert orch.stats.tasks_failed == 1
        assert orch.stats.tasks_submitted == 2

    @pytest.mark.asyncio
    async def test_run_single_convenience(self):
        orch = Orchestrator()
        orch.register_agent(EchoAgent())

        task = Task(type="echo", payload={"key": "value"})
        result = await orch.run_single(task)

        assert result["echo"]["key"] == "value"

    @pytest.mark.asyncio
    async def test_unregister_agent(self):
        orch = Orchestrator()
        agent = EchoAgent()
        orch.register_agent(agent)
        assert orch.unregister_agent("echo")
        assert "echo" not in orch.agents
