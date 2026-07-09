"""Memory lifecycle manager: decay, consolidation, and cleanup.

Implements the full memory lifecycle:
  CREATED → ACTIVE → DECAYING → CONSOLIDATED → ARCHIVED

Lifecycle stages:
  1. Creation: Memory is written to the store with initial importance
  2. Active: Frequently accessed, importance stays high
  3. Decaying: Importance decreases over time without access
  4. Consolidation: Multiple weak related memories are merged into one strong one
  5. Archival: Very old, low-importance memories are removed
"""

import asyncio
import logging
from datetime import datetime
from typing import Callable, Optional

from agent_harness.memory.models import Memory
from agent_harness.memory.store import MemoryStore
from agent_harness.memory.embedding import EmbeddingRetriever

logger = logging.getLogger(__name__)


class LifecycleManager:
    """Manages the lifecycle of memories across all storage tiers.

    Responsibilities:
    - Periodically decay importance of inactive memories
    - Consolidate similar weak memories into stronger summarized ones
    - Archive/delete very old, low-importance memories
    - Promote important short-term memories to long-term storage

    Usage:
        mgr = LifecycleManager(
            short_term=short_term_store,
            long_term=long_term_store,
        )
        # Run periodically (e.g., every hour or at session end)
        await mgr.run_maintenance()
    """

    def __init__(
        self,
        long_term: MemoryStore,
        short_term: Optional[MemoryStore] = None,
        decay_rate: float = 0.1,
        archive_threshold: float = 0.1,
        consolidation_similarity: float = 0.7,
        summarizer: Optional[Callable[[list[Memory]], str]] = None,
    ):
        """
        Args:
            long_term: The long-term memory store.
            short_term: Optional short-term memory store.
            decay_rate: How much importance decays per maintenance cycle (0-1).
            archive_threshold: Memories below this importance are candidates for archival.
            consolidation_similarity: Similarity threshold for merging memories (0-1).
            summarizer: Optional function that summarizes multiple memories into one.
        """
        self._long_term = long_term
        self._short_term = short_term
        self._decay_rate = decay_rate
        self._archive_threshold = archive_threshold
        self._consolidation_similarity = consolidation_similarity
        self._summarizer = summarizer or self._default_summarizer
        self._retriever = EmbeddingRetriever()
        self._last_maintenance: Optional[datetime] = None

    async def run_maintenance(self) -> dict:
        """Run a full maintenance cycle.

        Returns a dict with counts of actions taken:
            {decayed, consolidated, archived, promoted}
        """
        stats = {"decayed": 0, "consolidated": 0, "archived": 0, "promoted": 0}

        # 1. Decay all memories
        decayed = await self._decay_memories()
        stats["decayed"] = decayed

        # 2. Consolidate similar weak memories
        consolidated = await self._consolidate_memories()
        stats["consolidated"] = consolidated

        # 3. Archive very old, low-importance memories
        archived = await self._archive_memories()
        stats["archived"] = archived

        # 4. Promote important short-term memories to long-term
        if self._short_term:
            promoted = await self._promote_memories()
            stats["promoted"] = promoted

        self._last_maintenance = datetime.now()
        logger.info("Maintenance complete: %s", stats)
        return stats

    async def _decay_memories(self) -> int:
        """Reduce importance of memories that haven't been accessed recently."""
        count = 0
        # Get all memories from long-term store
        all_memories = await self._get_all_memories()

        for mem in all_memories:
            # Calculate days since last access
            days_since_access = (
                datetime.now() - mem.last_accessed
            ).total_seconds() / 86400.0

            if days_since_access > 1.0:  # Only decay if inactive for >1 day
                # Decay rate scales with inactivity
                scaled_rate = self._decay_rate * min(days_since_access / 7.0, 1.0)
                old_importance = mem.importance
                mem.decay(scaled_rate)
                if mem.importance < old_importance:
                    await self._long_term.update(mem.id, mem)
                    count += 1

        logger.debug("Decayed %d memories", count)
        return count

    async def _consolidate_memories(self) -> int:
        """Merge similar weak memories into stronger consolidated ones."""
        all_memories = await self._get_all_memories()
        if len(all_memories) < 2:
            return 0

        # Encode any memories missing embeddings, then search
        await self._retriever.encode_memories(all_memories)

        # Find weak memories (importance < 0.4)
        weak = [m for m in all_memories if m.importance < 0.4]
        if len(weak) < 2:
            return 0

        merged_ids: set[str] = set()
        count = 0

        for i, mem_a in enumerate(weak):
            if mem_a.id in merged_ids:
                continue

            # Find similar memories
            similar = await self._retriever.search(
                mem_a.summary or mem_a.content[:100],
                top_k=5,
                memories=weak,
            )

            group = [mem_a]
            for sim_mem, score in similar:
                if (
                    sim_mem.id != mem_a.id
                    and score >= self._consolidation_similarity
                    and sim_mem.id not in merged_ids
                ):
                    group.append(sim_mem)

            if len(group) >= 2:
                # Create consolidated memory
                consolidated = await self._merge_group(group)
                await self._long_term.write(consolidated)

                # Delete originals
                for mem in group:
                    if mem.id != consolidated.id:
                        await self._long_term.delete(mem.id)
                        merged_ids.add(mem.id)

                merged_ids.add(mem_a.id)
                count += 1

        logger.debug("Consolidated %d memory groups", count)
        return count

    async def _archive_memories(self) -> int:
        """Archive (delete) memories below the archive threshold."""
        all_memories = await self._get_all_memories()
        count = 0

        for mem in all_memories:
            days_since_creation = (
                datetime.now() - mem.created_at
            ).total_seconds() / 86400.0

            # Archive if: very low importance AND old (>30 days)
            if mem.importance < self._archive_threshold and days_since_creation > 30:
                await self._long_term.delete(mem.id)
                count += 1
                logger.debug("Archived memory: %s", mem.id)

        logger.debug("Archived %d memories", count)
        return count

    async def _promote_memories(self) -> int:
        """Promote important short-term memories to long-term storage."""
        if self._short_term is None:
            return 0

        count = 0
        # Get all short-term memories
        all_short = await self._get_all_memories_from_store(self._short_term)

        for mem in all_short:
            if mem.importance >= 0.6:
                # Check if already in long-term
                existing = await self._long_term.read(mem.id)
                if existing is None:
                    await self._long_term.write(mem)
                    count += 1

        return count

    async def _get_all_memories(self) -> list[Memory]:
        """Get all memories from long-term store."""
        # Use a broad search to get everything
        return await self._get_all_memories_from_store(self._long_term)

    @staticmethod
    async def _get_all_memories_from_store(store: MemoryStore) -> list[Memory]:
        """Get all memories from a store using a broad search."""
        try:
            # Try searching with empty query to get all
            return await store.search("", top_k=10000)
        except Exception:
            return []

    async def _merge_group(self, memories: list[Memory]) -> Memory:
        """Merge a group of related memories into one consolidated memory."""
        # Sort by importance, newest first
        sorted_mems = sorted(memories, key=lambda m: m.importance, reverse=True)
        primary = sorted_mems[0]

        # Combine content
        combined_content = "\n---\n".join(
            f"[{mem.source or 'unknown'}] {mem.content}" for mem in sorted_mems
        )

        # Generate summary
        summary = self._summarizer(sorted_mems)

        # Combined importance: average, biased toward primary
        avg_importance = sum(m.importance for m in sorted_mems) / len(sorted_mems)
        new_importance = min(1.0, avg_importance * 1.2)  # Slight boost for consolidation

        # Merge tags
        all_tags = list(set(tag for mem in sorted_mems for tag in mem.tags))

        consolidated = Memory(
            id=sorted_mems[-1].id,  # Reuse the oldest ID
            content=combined_content,
            summary=f"[Consolidated] {summary}",
            tags=all_tags,
            importance=new_importance,
            source="consolidation",
            metadata={
                "consolidated_from": [mem.id for mem in sorted_mems],
                "original_count": len(sorted_mems),
            },
        )

        logger.info(
            "Consolidated %d memories into %s (importance: %.2f)",
            len(sorted_mems),
            consolidated.id,
            new_importance,
        )
        return consolidated

    @staticmethod
    def _default_summarizer(memories: list[Memory]) -> str:
        """Default summarizer: take the highest-importance summary or truncate."""
        sorted_mems = sorted(memories, key=lambda m: m.importance, reverse=True)
        best = sorted_mems[0]
        if best.summary:
            return f"Merged {len(memories)} memories: {best.summary}"
        return f"Merged {len(memories)} related memories"

    @property
    def last_maintenance(self) -> Optional[datetime]:
        return self._last_maintenance

    def __repr__(self) -> str:
        return (
            f"LifecycleManager(decay={self._decay_rate}, "
            f"archive_threshold={self._archive_threshold}, "
            f"last_maintenance={self._last_maintenance})"
        )
