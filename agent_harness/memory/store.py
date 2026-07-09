"""Abstract memory store interface."""

from abc import ABC, abstractmethod
from typing import Optional

from agent_harness.memory.models import Memory


class MemoryStore(ABC):
    """Abstract interface for memory storage backends.

    All memory store implementations (short-term, long-term, etc.)
    must implement this interface, ensuring interoperability.
    """

    @abstractmethod
    async def write(self, memory: Memory) -> str:
        """Store a memory and return its ID.

        Args:
            memory: The memory entry to store.

        Returns:
            The memory's unique ID.
        """
        ...

    @abstractmethod
    async def read(self, memory_id: str) -> Optional[Memory]:
        """Retrieve a memory by its ID.

        Args:
            memory_id: The unique identifier of the memory.

        Returns:
            The Memory object, or None if not found.
        """
        ...

    @abstractmethod
    async def search(
        self, query: str, top_k: int = 10, **filters
    ) -> list[Memory]:
        """Search for memories matching the query.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return.
            **filters: Additional filter criteria (tags, time range, etc.).

        Returns:
            A list of matching Memory objects, sorted by relevance.
        """
        ...

    @abstractmethod
    async def update(self, memory_id: str, memory: Memory) -> bool:
        """Update an existing memory.

        Args:
            memory_id: The ID of the memory to update.
            memory: The updated memory object.

        Returns:
            True if the update succeeded, False if the memory was not found.
        """
        ...

    @abstractmethod
    async def delete(self, memory_id: str) -> bool:
        """Delete a memory by its ID.

        Args:
            memory_id: The ID of the memory to delete.

        Returns:
            True if the memory was deleted, False if it was not found.
        """
        ...

    @abstractmethod
    async def list_by_tag(self, tag: str) -> list[Memory]:
        """List all memories with a given tag.

        Args:
            tag: The tag to filter by.

        Returns:
            A list of Memory objects with the specified tag.
        """
        ...

    @abstractmethod
    async def clear(self) -> None:
        """Remove all memories from this store."""
        ...
