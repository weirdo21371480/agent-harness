"""Execution context with scoped variable storage and cancellation support."""

import asyncio
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional
from collections.abc import MutableMapping


class CancellationToken:
    """A token that can be used to signal cancellation to running tasks.

    Usage:
        token = CancellationToken()
        # ... pass token to tasks ...
        token.cancel()  # signals all listeners

        # In task code:
        if token.is_cancelled:
            raise asyncio.CancelledError()
    """

    def __init__(self):
        self._cancelled = False
        self._callbacks: list[callable] = []

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        """Signal cancellation and invoke all registered callbacks."""
        self._cancelled = True
        for cb in self._callbacks:
            try:
                cb()
            except Exception:
                pass

    def throw_if_cancelled(self) -> None:
        """Raise CancelledError if cancellation has been requested."""
        if self._cancelled:
            raise asyncio.CancelledError("Task was cancelled")

    def on_cancel(self, callback: callable) -> None:
        """Register a callback to be invoked on cancellation."""
        self._callbacks.append(callback)


class ScopedDict(MutableMapping):
    """A dictionary with parent-scope fallback.

    Supports three scopes:
    - TaskLocal: task-specific variables (highest priority)
    - Session: conversation-session variables
    - Global: system-wide configuration (lowest priority, read-only)

    Reads cascade upward: task → session → global.
    Writes always go to the current scope.
    """

    def __init__(self, parent: Optional["ScopedDict"] = None, read_only: bool = False):
        self._data: dict[str, Any] = {}
        self._parent = parent
        self._read_only = read_only

    def __getitem__(self, key: str) -> Any:
        if key in self._data:
            return self._data[key]
        if self._parent is not None:
            return self._parent[key]
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        if self._read_only:
            raise ValueError(f"Cannot write to read-only scope (key={key!r})")
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        if self._read_only:
            raise ValueError(f"Cannot delete from read-only scope (key={key!r})")
        del self._data[key]

    def __iter__(self):
        seen = set()
        for k in self._data:
            if k not in seen:
                seen.add(k)
                yield k
        if self._parent is not None:
            for k in self._parent:
                if k not in seen:
                    seen.add(k)
                    yield k

    def __len__(self):
        return len(set(self))

    def __repr__(self):
        return f"ScopedDict(data={self._data!r}, parent={self._parent!r})"


@dataclass
class ResourceHandle:
    """A managed resource registered in the execution context.

    Resources are automatically released when the context is destroyed.
    """

    name: str
    resource: Any
    cleanup: Optional[callable] = None
    metadata: dict = field(default_factory=dict)


class ExecutionContext:
    """Manages shared state and resources for agent task execution.

    Provides three scopes of variable storage:
    - TaskLocal: specific to a single task execution
    - Session: shared across all tasks within a conversation session
    - Global: system-wide, read-only configuration

    Also manages resource handles (DB connections, file handles, API clients)
    and provides cancellation token support.

    Usage:
        ctx = ExecutionContext()
        ctx.global_scope["model_name"] = "gpt-4"
        ctx.session_scope["user_id"] = "user-123"

        with ctx.task_scope() as task:
            task["query"] = "What is ML?"
            result = await agent.execute(task_obj)
    """

    def __init__(self, global_config: Optional[dict] = None):
        self.global_scope = ScopedDict(read_only=False)
        if global_config:
            self.global_scope.update(global_config)

        self.session_scope = ScopedDict(parent=self.global_scope)
        self._task_scope: Optional[ScopedDict] = None
        self._resources: dict[str, ResourceHandle] = {}
        self._cancellation_token: Optional[CancellationToken] = None
        self._lock = threading.Lock()

    # ---- Variable scopes ----

    @property
    def task_scope(self) -> ScopedDict:
        """Get the current task-local scope (session-scoped if no task active)."""
        if self._task_scope is not None:
            return self._task_scope
        return self.session_scope

    @contextmanager
    def new_task_scope(self, initial: Optional[dict] = None):
        """Context manager that creates a fresh task-local scope.

        Usage:
            with ctx.new_task_scope({"query": "..."}) as task_scope:
                task_scope["result"] = await do_work()
        """
        old_task = self._task_scope
        self._task_scope = ScopedDict(parent=self.session_scope)
        if initial:
            self._task_scope.update(initial)
        try:
            yield self._task_scope
        finally:
            self._task_scope = old_task

    def clear_session(self) -> None:
        """Reset the session scope, keeping global configuration."""
        self.session_scope = ScopedDict(parent=self.global_scope)

    # ---- Resource management ----

    def register_resource(
        self, name: str, resource: Any, cleanup: Optional[callable] = None, **metadata
    ) -> None:
        """Register a resource that should be cleaned up on context destruction."""
        with self._lock:
            self._resources[name] = ResourceHandle(
                name=name, resource=resource, cleanup=cleanup, metadata=metadata
            )

    def get_resource(self, name: str) -> Optional[Any]:
        """Get a registered resource by name."""
        handle = self._resources.get(name)
        return handle.resource if handle else None

    def release_resource(self, name: str) -> None:
        """Release a specific resource, calling its cleanup if defined."""
        with self._lock:
            handle = self._resources.pop(name, None)
        if handle and handle.cleanup:
            try:
                handle.cleanup(handle.resource)
            except Exception:
                pass

    async def release_all(self) -> None:
        """Release all registered resources."""
        with self._lock:
            handles = list(self._resources.values())
            self._resources.clear()
        for handle in handles:
            if handle.cleanup:
                try:
                    result = handle.cleanup(handle.resource)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:
                    pass

    # ---- Cancellation ----

    @property
    def cancellation_token(self) -> CancellationToken:
        if self._cancellation_token is None:
            self._cancellation_token = CancellationToken()
        return self._cancellation_token

    def cancel_all(self) -> None:
        """Cancel all running tasks in this context."""
        if self._cancellation_token:
            self._cancellation_token.cancel()

    def reset_cancellation(self) -> None:
        """Reset the cancellation token for a new round of execution."""
        self._cancellation_token = CancellationToken()

    def __repr__(self) -> str:
        return (
            f"ExecutionContext(resources={len(self._resources)}, "
            f"global_keys={len(self.global_scope)}, "
            f"session_keys={len(self.session_scope)})"
        )
