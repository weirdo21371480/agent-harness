"""Task definition with priority, dependencies, and lifecycle management."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from typing import Any, Optional
import uuid


class TaskPriority(IntEnum):
    """Task priority levels. Higher values = higher priority."""

    LOW = 1
    NORMAL = 5
    HIGH = 8
    CRITICAL = 10


class TaskStatus:
    """Task lifecycle states."""

    PENDING = "pending"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"

    TERMINAL_STATES = {COMPLETED, FAILED, TIMEOUT, CANCELLED}


@dataclass
class RetryPolicy:
    """Defines how a failed task should be retried."""

    max_retries: int = 0
    delay_seconds: float = 1.0
    backoff_multiplier: float = 2.0  # exponential backoff
    retry_on_timeout: bool = True


@dataclass
class Task:
    """A unit of work to be executed by an Agent.

    Tasks can have dependencies on other tasks, forming a DAG.
    The Orchestrator resolves dependencies and schedules tasks
    based on priority and resource availability.

    Attributes:
        id: Unique task identifier.
        type: Task type string used to route to the correct Agent.
        payload: The data the agent needs to execute this task.
        priority: Scheduling priority (higher = sooner).
        dependencies: Set of task IDs that must complete before this one.
        timeout_seconds: Maximum execution time before timeout.
        retry_policy: How to handle failures and retries.
        status: Current lifecycle state.
        result: Output from successful execution.
        error: Error message if execution failed.
        agent_name: Name of the agent assigned to this task.
        created_at: When this task was created.
        started_at: When execution began.
        completed_at: When execution ended.
        retry_count: How many retries have been attempted.
        metadata: Arbitrary extra data.
    """

    type: str
    payload: dict[str, Any] = field(default_factory=dict)
    priority: TaskPriority = TaskPriority.NORMAL
    dependencies: set[str] = field(default_factory=set)
    timeout_seconds: float = 30.0
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    agent_name: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    retry_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_ready(self) -> bool:
        """Check if this task is ready to be scheduled (no pending dependencies)."""
        return self.status == TaskStatus.PENDING

    def is_terminal(self) -> bool:
        """Check if this task has reached a terminal state."""
        return self.status in TaskStatus.TERMINAL_STATES

    def mark_scheduled(self, agent_name: str) -> None:
        self.status = TaskStatus.SCHEDULED
        self.agent_name = agent_name

    def mark_running(self) -> None:
        self.status = TaskStatus.RUNNING
        self.started_at = datetime.now()

    def mark_completed(self, result: Any = None) -> None:
        self.status = TaskStatus.COMPLETED
        self.result = result
        self.completed_at = datetime.now()

    def mark_failed(self, error: str) -> None:
        self.status = TaskStatus.FAILED
        self.error = error
        self.completed_at = datetime.now()

    def mark_timeout(self) -> None:
        self.status = TaskStatus.TIMEOUT
        self.error = f"Task timed out after {self.timeout_seconds}s"
        self.completed_at = datetime.now()

    def mark_cancelled(self) -> None:
        self.status = TaskStatus.CANCELLED
        self.completed_at = datetime.now()

    def can_retry(self) -> bool:
        """Check if this task can still be retried."""
        return self.retry_count < self.retry_policy.max_retries

    def get_retry_delay(self) -> float:
        """Calculate the delay before next retry (exponential backoff)."""
        return self.retry_policy.delay_seconds * (
            self.retry_policy.backoff_multiplier ** self.retry_count
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "payload": self.payload,
            "priority": int(self.priority),
            "dependencies": list(self.dependencies),
            "timeout_seconds": self.timeout_seconds,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "agent_name": self.agent_name,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "retry_count": self.retry_count,
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        return (
            f"Task(id={self.id!r}, type={self.type!r}, "
            f"status={self.status!r}, priority={self.priority.name})"
        )

    def __lt__(self, other: "Task") -> bool:
        """Compare by priority for priority queue ordering."""
        return self.priority < other.priority
