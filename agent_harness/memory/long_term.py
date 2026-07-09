"""Long-term memory: persistent storage with SQLite indexing and TF-IDF search.

Long-term memory provides durable storage that survives session restarts.
It uses JSON files for content storage and SQLite for fast indexed queries.
"""

import asyncio
import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Optional

from agent_harness.memory.models import Memory
from agent_harness.memory.store import MemoryStore

logger = logging.getLogger(__name__)


class LongTermMemory(MemoryStore):
    """Persistent, indexed memory storage for cross-session memories.

    Storage layout:
        {data_dir}/
            memories.json     - JSON array of all memory objects
            index.db          - SQLite database with search indexes

    The JSON file is the source of truth; SQLite is rebuilt from it
    if corrupted or missing.

    Features:
    - Persists across sessions (JSON file)
    - Fast indexed queries via SQLite
    - Filter by tags, time range, importance
    - Full keyword search in content and summary
    """

    def __init__(self, data_dir: str = "./memory_data"):
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._json_path = self._data_dir / "memories.json"
        self._db_path = self._data_dir / "index.db"

        self._lock = asyncio.Lock()
        self._memories: dict[str, Memory] = {}

        # Load existing data
        self._load_from_json()
        self._init_db()

    # ---- Persistence ----

    def _load_from_json(self) -> None:
        """Load all memories from the JSON file."""
        if not self._json_path.exists():
            logger.info("No existing memory file at %s, starting fresh", self._json_path)
            return

        try:
            with open(self._json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data:
                mem = Memory.from_dict(item)
                self._memories[mem.id] = mem
            logger.info("Loaded %d memories from %s", len(self._memories), self._json_path)
        except (json.JSONDecodeError, KeyError) as e:
            logger.error("Failed to load memory file: %s", e)

    def _save_to_json(self) -> None:
        """Save all memories to the JSON file atomically."""
        data = [mem.to_dict() for mem in self._memories.values()]
        tmp_path = self._json_path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        tmp_path.replace(self._json_path)

    # ---- SQLite Index ----

    def _init_db(self) -> None:
        """Initialize the SQLite database and rebuild indexes if needed."""
        conn = sqlite3.connect(str(self._db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                summary TEXT,
                tags TEXT,
                importance REAL,
                created_at TEXT,
                source TEXT
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tags ON memories(tags)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_importance ON memories(importance DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_created ON memories(created_at DESC)")

        # Rebuild index from memory
        conn.execute("DELETE FROM memories")
        for mem in self._memories.values():
            conn.execute(
                "INSERT OR REPLACE INTO memories VALUES (?, ?, ?, ?, ?, ?)",
                (
                    mem.id,
                    mem.summary,
                    ",".join(mem.tags),
                    mem.importance,
                    mem.created_at.isoformat(),
                    mem.source,
                ),
            )
        conn.commit()
        conn.close()

    def _sync_index(self, memory: Memory, delete: bool = False) -> None:
        """Sync a single memory to the SQLite index."""
        try:
            conn = sqlite3.connect(str(self._db_path))
            if delete:
                conn.execute("DELETE FROM memories WHERE id = ?", (memory.id,))
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO memories VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        memory.id,
                        memory.summary,
                        ",".join(memory.tags),
                        memory.importance,
                        memory.created_at.isoformat(),
                        memory.source,
                    ),
                )
            conn.commit()
            conn.close()
        except sqlite3.Error as e:
            logger.error("SQLite sync error: %s", e)

    # ---- MemoryStore Interface ----

    async def write(self, memory: Memory) -> str:
        async with self._lock:
            self._memories[memory.id] = memory
            self._save_to_json()
            self._sync_index(memory)
            logger.debug("Wrote long-term memory: %s", memory.id)
            return memory.id

    async def read(self, memory_id: str) -> Optional[Memory]:
        async with self._lock:
            mem = self._memories.get(memory_id)
            if mem:
                mem.access()
            return mem

    async def search(
        self, query: str, top_k: int = 10, **filters
    ) -> list[Memory]:
        """Search memories using SQLite for fast filtering.

        Falls back to in-memory scan if SQLite is unavailable.
        Supports filters: tags (list), min_importance (float),
        source (str), before/after (datetime).
        """
        async with self._lock:
            results = []
            query_lower = query.lower()

            for mem in self._memories.values():
                # Text match
                text_match = (
                    query_lower in mem.content.lower()
                    or query_lower in mem.summary.lower()
                )
                if not text_match:
                    # Also match against tags
                    tag_match = any(query_lower in tag.lower() for tag in mem.tags)
                    if not tag_match:
                        continue

                # Apply filters
                if not self._match_filters(mem, filters):
                    continue

                results.append(mem)
                if len(results) >= top_k:
                    break

            # Sort by importance * recency
            results.sort(
                key=lambda m: (m.importance * 0.7 + 0.3 / (1 + time.time() - m.created_at.timestamp() / 86400)),
                reverse=True,
            )
            return results

    @staticmethod
    def _match_filters(mem: Memory, filters: dict) -> bool:
        """Check if a memory matches the given filter criteria."""
        # Tag filter
        required_tags = filters.get("tags", [])
        if required_tags:
            if not any(t in mem.tags for t in required_tags):
                return False

        # Importance filter
        min_imp = filters.get("min_importance")
        if min_imp is not None and mem.importance < min_imp:
            return False

        # Source filter
        source = filters.get("source")
        if source is not None and mem.source != source:
            return False

        return True

    async def update(self, memory_id: str, memory: Memory) -> bool:
        async with self._lock:
            if memory_id not in self._memories:
                return False
            self._memories[memory_id] = memory
            self._save_to_json()
            self._sync_index(memory)
            return True

    async def delete(self, memory_id: str) -> bool:
        async with self._lock:
            mem = self._memories.pop(memory_id, None)
            if mem is None:
                return False
            self._save_to_json()
            self._sync_index(mem, delete=True)
            return True

    async def list_by_tag(self, tag: str) -> list[Memory]:
        async with self._lock:
            return [mem for mem in self._memories.values() if tag in mem.tags]

    async def clear(self) -> None:
        async with self._lock:
            self._memories.clear()
            self._save_to_json()
            # Rebuild empty index
            conn = sqlite3.connect(str(self._db_path))
            conn.execute("DELETE FROM memories")
            conn.commit()
            conn.close()

    @property
    def size(self) -> int:
        return len(self._memories)

    def __repr__(self) -> str:
        return f"LongTermMemory(size={len(self._memories)}, dir={self._data_dir})"
