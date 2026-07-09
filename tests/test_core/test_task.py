"""Tests for the Task model."""

import pytest
from agent_harness.core.task import Task, TaskStatus, TaskPriority, RetryPolicy


class TestTask:
    def test_create_task_defaults(self):
        task = Task(type="search")
        assert task.type == "search"
        assert task.status == TaskStatus.PENDING
        assert task.priority == TaskPriority.NORMAL
        assert task.dependencies == set()
        assert task.payload == {}
        assert task.id  # auto-generated

    def test_create_task_with_payload(self):
        task = Task(
            type="search",
            payload={"query": "hello", "limit": 10},
            priority=TaskPriority.HIGH,
        )
        assert task.payload["query"] == "hello"
        assert task.priority == TaskPriority.HIGH

    def test_task_lifecycle(self):
        task = Task(type="test")

        assert task.status == TaskStatus.PENDING

        task.mark_scheduled("agent1")
        assert task.status == TaskStatus.SCHEDULED
        assert task.agent_name == "agent1"

        task.mark_running()
        assert task.status == TaskStatus.RUNNING
        assert task.started_at is not None

        task.mark_completed({"result": "ok"})
        assert task.status == TaskStatus.COMPLETED
        assert task.result == {"result": "ok"}
        assert task.completed_at is not None
        assert task.is_terminal()

    def test_task_failure(self):
        task = Task(type="fail")
        task.mark_failed("something went wrong")
        assert task.status == TaskStatus.FAILED
        assert task.error == "something went wrong"
        assert task.is_terminal()

    def test_task_timeout(self):
        task = Task(type="slow", timeout_seconds=5)
        task.mark_timeout()
        assert task.status == TaskStatus.TIMEOUT
        assert "timed out" in task.error.lower()

    def test_task_cancellation(self):
        task = Task(type="test")
        task.mark_cancelled()
        assert task.status == TaskStatus.CANCELLED

    def test_retry_policy(self):
        rp = RetryPolicy(max_retries=3, delay_seconds=1.0, backoff_multiplier=2.0)
        task = Task(type="test", retry_policy=rp)

        assert task.can_retry()
        assert task.get_retry_delay() == pytest.approx(1.0)

        task.retry_count = 3
        assert not task.can_retry()

    def test_retry_delay_backoff(self):
        rp = RetryPolicy(max_retries=5, delay_seconds=1.0, backoff_multiplier=2.0)
        task = Task(type="test", retry_policy=rp)

        task.retry_count = 2
        # 1.0 * 2^2 = 4.0
        assert task.get_retry_delay() == pytest.approx(4.0)

    def test_dependencies(self):
        task_a = Task(type="search", id="a")
        task_b = Task(type="analyze", id="b", dependencies={"a"})

        assert "a" in task_b.dependencies

    def test_to_dict(self):
        task = Task(type="search", payload={"q": "x"}, priority=TaskPriority.HIGH)
        d = task.to_dict()
        assert d["type"] == "search"
        assert d["payload"] == {"q": "x"}
        assert d["priority"] == 8

    def test_priority_ordering(self):
        low = Task(type="t", priority=TaskPriority.LOW, id="low")
        high = Task(type="t", priority=TaskPriority.HIGH, id="high")
        assert low < high
