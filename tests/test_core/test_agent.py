"""Tests for Agent base class."""

import asyncio
import pytest
from agent_harness.core.agent import Agent, AgentStatus
from agent_harness.core.task import Task


class MockAgent(Agent):
    """A concrete agent for testing."""

    def __init__(self, name="mock", capabilities=None):
        super().__init__(name=name, capabilities=capabilities or ["test", "mock"])
        self.setup_called = False
        self.cleanup_called = False
        self.last_task = None

    async def setup(self):
        self.setup_called = True
        self.status = AgentStatus.IDLE

    async def execute(self, task):
        self.last_task = task
        return {"result": f"processed {task.type}"}

    async def cleanup(self):
        self.cleanup_called = True
        self.status = AgentStatus.SHUTDOWN


class TestAgent:
    @pytest.mark.asyncio
    async def test_agent_lifecycle(self):
        agent = MockAgent()
        assert agent.status == AgentStatus.IDLE

        await agent.setup()
        assert agent.setup_called

        task = Task(type="test")
        result = await agent.execute(task)
        assert result == {"result": "processed test"}
        assert agent.last_task is not None

        await agent.cleanup()
        assert agent.cleanup_called
        assert agent.status == AgentStatus.SHUTDOWN

    def test_can_handle(self):
        agent = MockAgent(capabilities=["search", "analyze"])
        assert agent.can_handle("search")
        assert agent.can_handle("analyze")
        assert not agent.can_handle("unknown")

    def test_register_tool(self):
        agent = MockAgent()

        async def my_tool(x: int) -> int:
            return x * 2

        agent.register_tool("double", my_tool)
        assert "double" in agent.list_tools()
        assert agent.get_tool("double") is not None

    @pytest.mark.asyncio
    async def test_invoke_tool(self):
        agent = MockAgent()

        async def add(a: int, b: int) -> int:
            return a + b

        agent.register_tool("add", add)
        result = await agent.invoke_tool("add", a=3, b=4)
        assert result == 7

    @pytest.mark.asyncio
    async def test_invoke_tool_sync(self):
        agent = MockAgent()

        def square(x: int) -> int:
            return x * x

        agent.register_tool("square", square)
        result = await agent.invoke_tool("square", x=5)
        assert result == 25

    @pytest.mark.asyncio
    async def test_invoke_missing_tool(self):
        agent = MockAgent()
        with pytest.raises(KeyError):
            await agent.invoke_tool("nonexistent")

    def test_unregister_tool(self):
        agent = MockAgent()
        agent.register_tool("temp", lambda: None)
        assert agent.unregister_tool("temp")
        assert not agent.unregister_tool("temp")

    def test_capabilities(self):
        agent = MockAgent(capabilities=["a", "b", "c"])
        assert "a" in agent.capabilities
        assert len(agent.capabilities) == 3

    def test_repr(self):
        agent = MockAgent(name="testbot")
        assert "testbot" in repr(agent)


class TestAgentMessaging:
    @pytest.mark.asyncio
    async def test_message_handler(self):
        agent = MockAgent()
        received = []

        @agent.on_message
        async def handler(sender, msg):
            received.append((sender, msg))

        await agent.receive_message("agent2", {"data": "hello"})
        assert len(received) == 1
        assert received[0] == ("agent2", {"data": "hello"})
