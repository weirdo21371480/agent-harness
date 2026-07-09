"""Memory data models for the Agent Harness memory system."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import uuid


@dataclass
class Memory:
    """A single memory entry in the agent's memory system.

    Attributes:
        id: Unique identifier for this memory.
        content: The full text content of the memory.
        summary: A concise summary used for retrieval and quick display.
        tags: Categorical tags for organization and filtering.
        importance: A score from 0.0 to 1.0 indicating how important this memory is.
        created_at: Timestamp when this memory was first created.
        last_accessed: Timestamp of the most recent access.
        access_count: How many times this memory has been retrieved.
        source: Which agent or dialogue session created this memory.
        metadata: Arbitrary extra data associated with this memory.
        embedding: Pre-computed embedding vector for semantic search (None until encoded).
    """

    content: str
    summary: str = ""
    tags: list[str] = field(default_factory=list)
    importance: float = 0.5
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    source: str = ""
    metadata: dict = field(default_factory=dict)
    embedding: Optional[list[float]] = None

    @property
    def has_embedding(self) -> bool:
        return self.embedding is not None and len(self.embedding) > 0

    def access(self) -> None:
        """Record an access to this memory, updating timestamp and counter."""
        self.last_accessed = datetime.now()
        self.access_count += 1

    def decay(self, rate: float = 0.1) -> None:
        """Reduce importance by a given rate (0.0 to 1.0)."""
        self.importance = max(0.0, self.importance * (1.0 - rate))

    def to_dict(self) -> dict:
        """Serialize to a dictionary for persistence."""
        return {
            "id": self.id,
            "content": self.content,
            "summary": self.summary,
            "tags": self.tags,
            "importance": self.importance,
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "access_count": self.access_count,
            "source": self.source,
            "metadata": self.metadata,
            "embedding": self.embedding,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Memory":
        """Deserialize from a dictionary."""
        return cls(
            id=data["id"],
            content=data["content"],
            summary=data.get("summary", ""),
            tags=data.get("tags", []),
            importance=data.get("importance", 0.5),
            created_at=datetime.fromisoformat(data["created_at"]),
            last_accessed=datetime.fromisoformat(data["last_accessed"]),
            access_count=data.get("access_count", 0),
            source=data.get("source", ""),
            metadata=data.get("metadata", {}),
            embedding=data.get("embedding"),
        )

    def __repr__(self) -> str:
        emb_status = "embedded" if self.has_embedding else "no-emb"
        return f"Memory(id={self.id!r}, summary={self.summary!r}, importance={self.importance:.2f}, {emb_status})"
