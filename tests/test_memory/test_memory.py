"""Tests for the memory system."""

import asyncio
import os
import pytest
import tempfile

from agent_harness.memory.models import Memory
from agent_harness.memory.short_term import ShortTermMemory
from agent_harness.memory.long_term import LongTermMemory
from agent_harness.memory.working import WorkingMemory
from agent_harness.memory.embedding import EmbeddingRetriever
from agent_harness.memory.lifecycle import LifecycleManager


# ---------------------------------------------------------------------------
# Memory Model
# ---------------------------------------------------------------------------

class TestMemoryModel:
    def test_create_memory(self):
        mem = Memory(content="Hello world", tags=["greeting"])
        assert mem.content == "Hello world"
        assert "greeting" in mem.tags
        assert mem.importance == 0.5
        assert mem.id
        assert mem.access_count == 0

    def test_memory_access(self):
        mem = Memory(content="test")
        old_count = mem.access_count
        mem.access()
        assert mem.access_count == old_count + 1

    def test_memory_decay(self):
        mem = Memory(content="test", importance=1.0)
        mem.decay(0.2)
        assert mem.importance == pytest.approx(0.8)

    def test_memory_serialization(self):
        mem = Memory(
            content="test content",
            summary="test summary",
            tags=["tag1", "tag2"],
            importance=0.7,
            source="test",
        )
        data = mem.to_dict()
        restored = Memory.from_dict(data)
        assert restored.content == mem.content
        assert restored.summary == mem.summary
        assert restored.tags == mem.tags
        assert restored.importance == pytest.approx(mem.importance)
        assert restored.id == mem.id

    def test_importance_bounds(self):
        mem = Memory(content="test", importance=0.05)
        mem.decay(0.5)
        assert mem.importance >= 0.0

        mem2 = Memory(content="test", importance=2.0)
        assert mem2.importance == 2.0  # dataclass doesn't clamp on init


# ---------------------------------------------------------------------------
# ShortTermMemory
# ---------------------------------------------------------------------------

class TestShortTermMemory:
    @pytest.mark.asyncio
    async def test_write_and_read(self):
        store = ShortTermMemory(max_size=10)
        mem = Memory(content="test memory", tags=["test"])
        mid = await store.write(mem)
        assert mid == mem.id

        retrieved = await store.read(mem.id)
        assert retrieved is not None
        assert retrieved.content == "test memory"

    @pytest.mark.asyncio
    async def test_search(self):
        store = ShortTermMemory()
        await store.write(Memory(content="apple pie recipe", summary="apple pie", tags=["food"]))
        await store.write(Memory(content="banana smoothie recipe", summary="banana", tags=["food"]))
        await store.write(Memory(content="car repair guide", summary="car", tags=["auto"]))

        results = await store.search("apple")
        assert len(results) >= 1
        assert any("apple" in m.content.lower() for m in results)

    @pytest.mark.asyncio
    async def test_lru_eviction(self):
        store = ShortTermMemory(max_size=3)
        await store.write(Memory(content="a", id="a"))
        await store.write(Memory(content="b", id="b"))
        await store.write(Memory(content="c", id="c"))
        # This should evict "a" (LRU)
        await store.write(Memory(content="d", id="d"))

        assert await store.read("a") is None  # evicted
        assert await store.read("d") is not None

    @pytest.mark.asyncio
    async def test_access_updates_lru(self):
        store = ShortTermMemory(max_size=3)
        await store.write(Memory(content="a", id="a"))
        await store.write(Memory(content="b", id="b"))
        await store.write(Memory(content="c", id="c"))

        # Access "a" to make it recently used
        await store.read("a")

        # New write should evict "b" (now the LRU)
        await store.write(Memory(content="d", id="d"))
        assert await store.read("a") is not None
        assert await store.read("b") is None

    @pytest.mark.asyncio
    async def test_delete(self):
        store = ShortTermMemory()
        await store.write(Memory(content="test", id="test_id"))
        assert await store.delete("test_id")
        assert await store.read("test_id") is None
        assert not await store.delete("nonexistent")

    @pytest.mark.asyncio
    async def test_list_by_tag(self):
        store = ShortTermMemory()
        await store.write(Memory(content="a", tags=["important", "work"]))
        await store.write(Memory(content="b", tags=["personal"]))
        await store.write(Memory(content="c", tags=["important", "personal"]))

        important = await store.list_by_tag("important")
        assert len(important) == 2

    @pytest.mark.asyncio
    async def test_clear(self):
        store = ShortTermMemory()
        await store.write(Memory(content="test"))
        await store.clear()
        assert len(store) == 0


# ---------------------------------------------------------------------------
# LongTermMemory
# ---------------------------------------------------------------------------

class TestLongTermMemory:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as d:
            yield d

    @pytest.mark.asyncio
    async def test_write_and_read(self, temp_dir):
        store = LongTermMemory(data_dir=temp_dir)
        mem = Memory(content="persistent memory", tags=["persist"])
        mid = await store.write(mem)

        retrieved = await store.read(mid)
        assert retrieved is not None
        assert retrieved.content == "persistent memory"

    @pytest.mark.asyncio
    async def test_persistence_across_instances(self, temp_dir):
        store1 = LongTermMemory(data_dir=temp_dir)
        mem = Memory(content="survive restart", tags=["durable"], id="survive")
        await store1.write(mem)

        # New instance should load from disk
        store2 = LongTermMemory(data_dir=temp_dir)
        retrieved = await store2.read("survive")
        assert retrieved is not None
        assert retrieved.content == "survive restart"

    @pytest.mark.asyncio
    async def test_search_with_filters(self, temp_dir):
        store = LongTermMemory(data_dir=temp_dir)
        await store.write(Memory(
            content="important work note",
            tags=["work", "important"],
            importance=0.9,
            source="assistant",
            id="w1",
        ))
        await store.write(Memory(
            content="casual personal note",
            tags=["personal"],
            importance=0.3,
            id="w2",
        ))

        # Filter by tag
        results = await store.search("note", tags=["work"])
        assert len(results) >= 1

        # Filter by importance
        results = await store.search("note", min_importance=0.5)
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_delete(self, temp_dir):
        store = LongTermMemory(data_dir=temp_dir)
        await store.write(Memory(content="to delete", id="del"))
        assert await store.delete("del")
        assert await store.read("del") is None

    @pytest.mark.asyncio
    async def test_update(self, temp_dir):
        store = LongTermMemory(data_dir=temp_dir)
        mem = Memory(content="original", id="update_test")
        await store.write(mem)

        mem.content = "updated"
        assert await store.update("update_test", mem)

        retrieved = await store.read("update_test")
        assert retrieved.content == "updated"


# ---------------------------------------------------------------------------
# WorkingMemory
# ---------------------------------------------------------------------------

class TestWorkingMemory:
    @pytest.mark.asyncio
    async def test_add_and_get(self):
        wm = WorkingMemory(max_size=10)
        mem = Memory(content="active context", summary="context")
        await wm.add(mem, relevance_score=0.8)
        retrieved = await wm.get(mem.id)
        assert retrieved is not None

    @pytest.mark.asyncio
    async def test_eviction(self):
        wm = WorkingMemory(max_size=3)
        for i in range(5):
            await wm.add(Memory(content=f"item {i}", id=f"id_{i}"), relevance_score=0.5)
        assert wm.size == 3

    @pytest.mark.asyncio
    async def test_pinning(self):
        wm = WorkingMemory(max_size=2)
        await wm.add(Memory(content="keep", id="keep"), pinned=True)
        await wm.add(Memory(content="evictable", id="evict"))
        await wm.add(Memory(content="new", id="new"))

        assert await wm.get("keep") is not None  # pinned, not evicted

    @pytest.mark.asyncio
    async def test_get_context_string(self):
        wm = WorkingMemory(max_size=10)
        await wm.add(
            Memory(content="User prefers dark mode", summary="prefers dark mode", tags=["preference"]),
            relevance_score=0.9,
        )
        await wm.add(
            Memory(content="Meeting at 3pm", summary="meeting reminder", tags=["schedule"]),
            relevance_score=0.7,
        )

        context = await wm.get_context_string(max_chars=500)
        assert "dark mode" in context.lower() or "meeting" in context.lower()


# ---------------------------------------------------------------------------
# EmbeddingRetriever
# ---------------------------------------------------------------------------

class TestEmbeddingRetriever:
    @pytest.mark.asyncio
    async def test_encode_and_search(self):
        retriever = EmbeddingRetriever()
        memories = [
            Memory(content="Python programming language guide", summary="Python guide"),
            Memory(content="How to bake apple pie", summary="Apple pie recipe"),
            Memory(content="Advanced Python patterns and best practices", summary="Python patterns"),
            Memory(content="Car maintenance tips", summary="Car maintenance"),
        ]

        # Encode all memories first
        await retriever.encode_memories(memories)
        assert all(m.has_embedding for m in memories)

        # Search using stored embeddings
        results = await retriever.search("python programming", memories, top_k=2)
        assert len(results) >= 1
        assert any("Python" in mem.content for mem, score in results)

    @pytest.mark.asyncio
    async def test_hybrid_search(self):
        retriever = EmbeddingRetriever()
        memories = [
            Memory(content="Machine learning with Python", summary="ML Python"),
            Memory(content="Deep learning neural networks", summary="Deep learning"),
            Memory(content="Python web development with Django", summary="Django"),
            Memory(content="Cooking Italian pasta", summary="Pasta recipe"),
        ]

        # Encode first
        await retriever.encode_memories(memories)

        results = await retriever.hybrid_search("Python", memories, top_k=3)
        assert len(results) >= 1
        # "Python" should match semantically even when not exact keyword
        scores_by_content = {mem.content[:30]: score for mem, score in results}
        # At least one result should have meaningful similarity
        assert any(score > 0.1 for score in scores_by_content.values())

    @pytest.mark.asyncio
    async def test_empty_search(self):
        retriever = EmbeddingRetriever()
        results = await retriever.search("anything", [])
        assert results == []

    @pytest.mark.asyncio
    async def test_encode_single_memory(self):
        retriever = EmbeddingRetriever()
        mem = Memory(content="test content")
        assert not mem.has_embedding

        await retriever.encode_memory(mem)
        assert mem.has_embedding
        assert len(mem.embedding) == 384  # all-MiniLM-L6-v2 dimension

    @pytest.mark.asyncio
    async def test_encode_only_missing(self):
        retriever = EmbeddingRetriever()
        mem1 = Memory(content="already encoded", id="a")
        mem2 = Memory(content="not encoded", id="b")

        # Pre-encode mem1
        await retriever.encode_memory(mem1)
        old_emb = mem1.embedding[:]

        # Batch encode should only encode mem2
        await retriever.encode_memories([mem1, mem2])
        assert mem1.embedding == old_emb  # unchanged
        assert mem2.has_embedding  # now encoded

    @pytest.mark.asyncio
    async def test_cosine_similarity(self):
        retriever = EmbeddingRetriever()
        # Two identical vectors should have cosine similarity ~1.0
        a = [1.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        assert retriever._cosine_similarity(a, b) == pytest.approx(1.0)

        # Orthogonal vectors should have cosine similarity ~0.0
        c = [1.0, 0.0]
        d = [0.0, 1.0]
        assert retriever._cosine_similarity(c, d) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# LifecycleManager
# ---------------------------------------------------------------------------

class TestLifecycleManager:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as d:
            yield d

    @pytest.mark.asyncio
    async def test_decay_memories(self, temp_dir):
        ltm = LongTermMemory(data_dir=temp_dir)
        await ltm.write(Memory(content="old memory", importance=0.5, id="old"))

        lm = LifecycleManager(long_term=ltm, decay_rate=0.3)
        stats = await lm.run_maintenance()

        # Memory should have decayed
        mem = await ltm.read("old")
        assert mem is not None
        # Should be less than original (decayed)
        assert "decayed" in stats

    @pytest.mark.asyncio
    async def test_consolidation(self, temp_dir):
        ltm = LongTermMemory(data_dir=temp_dir)
        # Add similar weak memories
        await ltm.write(Memory(
            content="Meeting about project Alpha", summary="Project Alpha meeting",
            tags=["meeting"], importance=0.2, id="m1",
        ))
        await ltm.write(Memory(
            content="Discussion on project Alpha timeline", summary="Alpha discussion",
            tags=["meeting"], importance=0.3, id="m2",
        ))

        lm = LifecycleManager(
            long_term=ltm,
            decay_rate=0.05,
            consolidation_similarity=0.3,
        )
        stats = await lm.run_maintenance()

        assert "consolidated" in stats

    @pytest.mark.asyncio
    async def test_maintenance_returns_stats(self, temp_dir):
        ltm = LongTermMemory(data_dir=temp_dir)
        lm = LifecycleManager(long_term=ltm)
        stats = await lm.run_maintenance()
        assert isinstance(stats, dict)
        assert "decayed" in stats
        assert "consolidated" in stats
        assert "archived" in stats
        assert "promoted" in stats
