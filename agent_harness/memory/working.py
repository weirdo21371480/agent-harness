"""Working memory: active context window with intelligent eviction.

Working memory is the agent's "attention" — a limited-capacity window
of the most relevant memories for the current task. It combines:
- Fresh short-term memories from the current session
- Relevant long-term memories loaded on demand
- LRU + importance-weighted eviction when capacity is exceeded
"""

import asyncio
import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from agent_harness.memory.models import Memory
from agent_harness.memory.store import MemoryStore

logger = logging.getLogger(__name__)


@dataclass
class WorkingMemoryEntry:
    """A memory entry in the working set with eviction metadata."""

    memory: Memory
    score: float  # Composite relevance+importance+recency score
    pinned: bool = False  # Pinned memories are never evicted


class WorkingMemory:
    """Fixed-capacity working memory window for active agent context.

    Responsibilities:
    1. Maintain the most relevant memories for the current task
    2. Evict less-important memories when capacity is exceeded
    3. Load relevant long-term memories on demand
    4. Provide context summaries for LLM prompts

    Eviction strategy:
    - Pinned memories are never evicted
    - Among unpinned entries, the one with the lowest composite score
      (combining importance, recency, and relevance to current query) is evicted
    """

    def __init__(self, max_size: int = 20):
        self._max_size = max_size
        self._entries: OrderedDict[str, WorkingMemoryEntry] = OrderedDict()
        self._lock = asyncio.Lock()

    @property
    def size(self) -> int:
        return len(self._entries)

    @property
    def is_full(self) -> bool:
        return len(self._entries) >= self._max_size

    async def add(
        self,
        memory: Memory,
        relevance_score: float = 0.5,
        pinned: bool = False,
    ) -> None:
        """Add a memory to the working set.

        Args:
            memory: The memory to add.
            relevance_score: How relevant this memory is to the current task (0-1).
            pinned: If True, this memory will never be auto-evicted.
        """
        async with self._lock:
            # Calculate composite score
            recency_bonus = 0.1  # small bonus for just being added
            composite = (
                memory.importance * 0.4
                + relevance_score * 0.4
                + recency_bonus * 0.2
            )

            # If already present, update
            if memory.id in self._entries:
                existing = self._entries[memory.id]
                existing.score = max(existing.score, composite)
                existing.pinned = existing.pinned or pinned
                self._entries.move_to_end(memory.id)
                return

            # Evict if full
            if len(self._entries) >= self._max_size:
                await self._evict_one()

            self._entries[memory.id] = WorkingMemoryEntry(
                memory=memory, score=composite, pinned=pinned
            )

    async def _evict_one(self) -> None:
        """Evict the lowest-scoring unpinned entry."""
        evict_candidates = [
            (mid, entry) for mid, entry in self._entries.items() if not entry.pinned
        ]
        if not evict_candidates:
            logger.warning("Working memory full and all entries are pinned!")
            return

        # Find lowest score
        victim_id, victim = min(evict_candidates, key=lambda x: x[1].score)
        del self._entries[victim_id]
        logger.debug(
            "Evicted from working memory: %s (score=%.2f)", victim_id, victim.score
        )

    async def get(self, memory_id: str) -> Optional[Memory]:
        async with self._lock:
            entry = self._entries.get(memory_id)
            if entry:
                entry.memory.access()
                self._entries.move_to_end(memory_id)
                return entry.memory
            return None

    async def get_all(self) -> list[Memory]:
        """Get all memories in the working set, most recent first."""
        async with self._lock:
            return [entry.memory for entry in reversed(self._entries.values())]

    async def get_context_string(self, max_chars: int = 4000) -> str:
        """Build a context string from working memory for LLM prompts.

        Memories are included in order of composite score (highest first),
        truncated to fit within max_chars.

        Args:
            max_chars: Maximum total characters for the context string.

        Returns:
            A formatted string summarizing the working memory contents.
        """
        async with self._lock:
            sorted_entries = sorted(
                self._entries.values(), key=lambda e: e.score, reverse=True
            )

            lines = []
            chars_used = 0
            for entry in sorted_entries:
                mem = entry.memory
                line = f"- [{', '.join(mem.tags)}] {mem.summary or mem.content[:200]}"
                if chars_used + len(line) > max_chars:
                    break
                lines.append(line)
                chars_used += len(line)

            return "\n".join(lines)

    async def remove(self, memory_id: str) -> bool:
        async with self._lock:
            if memory_id in self._entries:
                del self._entries[memory_id]
                return True
            return False

    async def pin(self, memory_id: str) -> bool:
        async with self._lock:
            entry = self._entries.get(memory_id)
            if entry:
                entry.pinned = True
                return True
            return False

    async def unpin(self, memory_id: str) -> bool:
        async with self._lock:
            entry = self._entries.get(memory_id)
            if entry:
                entry.pinned = False
                return True
            return False

    async def clear(self) -> None:
        async with self._lock:
            self._entries.clear()

    def __repr__(self) -> str:
        pinned = sum(1 for e in self._entries.values() if e.pinned)
        return f"WorkingMemory(size={len(self._entries)}/{self._max_size}, pinned={pinned})"
