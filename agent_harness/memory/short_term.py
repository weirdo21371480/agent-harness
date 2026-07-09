"""Short-term memory: in-memory storage with TTL and LRU eviction.

Short-term memory stores temporary context for the current session only.
Memories expire after a configurable TTL (default: 30 minutes).
When capacity is reached, the least-recently-used entries are evicted.
"""

import asyncio
import logging
import time
from collections import OrderedDict
from typing import Optional

from agent_harness.memory.models import Memory
from agent_harness.memory.store import MemoryStore

logger = logging.getLogger(__name__)


class ShortTermMemory(MemoryStore):
    """In-memory storage for transient, session-scoped memories.

    Features:
    - TTL-based expiry (default 30 minutes)
    - LRU eviction when capacity is exceeded
    - Thread-safe operations

    This is the fastest memory tier and is checked first during retrieval.
    """

    def __init__(self, max_size: int = 100, ttl_seconds: float = 1800.0):
        """Initialize short-term memory.

        Args:
            max_size: Maximum number of memories to store before eviction.
            ttl_seconds: Time-to-live in seconds before a memory expires.
        """
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, Memory] = OrderedDict()
        self._lock = asyncio.Lock()

    def _evict_expired(self) -> None:
        """Remove all memories that have exceeded their TTL."""
        now = time.time()
        expired = [
            mid
            for mid, mem in self._store.items()
            if now - mem.last_accessed.timestamp() > self._ttl_seconds
        ]
        for mid in expired:
            del self._store[mid]
            logger.debug("Expired short-term memory: %s", mid)

    def _evict_lru(self) -> None:
        """Evict the least-recently-used memory if over capacity."""
        while len(self._store) > self._max_size:
            # OrderedDict is insertion-ordered; first item is oldest
            mid, _ = self._store.popitem(last=False)
            logger.debug("LRU evicted short-term memory: %s", mid)

    async def write(self, memory: Memory) -> str:
        async with self._lock:
            self._evict_expired()
            # LRU: remove and re-insert to move to end
            if memory.id in self._store:
                del self._store[memory.id]
            self._store[memory.id] = memory
            self._evict_lru()
            return memory.id

    async def read(self, memory_id: str) -> Optional[Memory]:
        async with self._lock:
            self._evict_expired()
            mem = self._store.get(memory_id)
            if mem:
                mem.access()
                # Move to end (most recently used)
                self._store.move_to_end(memory_id)
            return mem

    async def search(
        self, query: str, top_k: int = 10, **filters
    ) -> list[Memory]:
        """Simple keyword search in short-term memory.

        Note: For semantic search, use LongTermMemory with EmbeddingRetriever.
        """
        async with self._lock:
            self._evict_expired()
            query_lower = query.lower()
            results = []
            for mem in reversed(self._store.values()):
                # Keyword match in content or summary
                if query_lower in mem.content.lower() or query_lower in mem.summary.lower():
                    # Apply tag filter if specified
                    required_tags = filters.get("tags")
                    if required_tags and not any(t in mem.tags for t in required_tags):
                        continue
                    results.append(mem)
                    if len(results) >= top_k:
                        break
            return results

    async def update(self, memory_id: str, memory: Memory) -> bool:
        async with self._lock:
            if memory_id not in self._store:
                return False
            self._store[memory_id] = memory
            self._store.move_to_end(memory_id)
            return True

    async def delete(self, memory_id: str) -> bool:
        async with self._lock:
            if memory_id not in self._store:
                return False
            del self._store[memory_id]
            return True

    async def list_by_tag(self, tag: str) -> list[Memory]:
        async with self._lock:
            self._evict_expired()
            return [mem for mem in self._store.values() if tag in mem.tags]

    async def clear(self) -> None:
        async with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return f"ShortTermMemory(size={len(self._store)}/{self._max_size}, ttl={self._ttl_seconds}s)"
