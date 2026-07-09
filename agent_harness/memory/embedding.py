"""Semantic memory retrieval using real sentence-transformer embeddings.

Uses all-MiniLM-L6-v2 (384-dim vectors, ~80MB, runs on CPU):
- write 时: 文本 → encode → 384维向量 → 存到 memory.embedding
- search 时: query → encode → 对已存向量做余弦相似度 → 排序返回

This replaces the previous TF-IDF implementation with genuine semantic search.
"remind" will now match "schedule", "meeting", "appointment" etc.
"""

import asyncio
import logging
import math
from typing import Optional

from agent_harness.memory.models import Memory

logger = logging.getLogger(__name__)


class EmbeddingEncoder:
    """Encodes text into dense vector embeddings using sentence-transformers.

    Lazy-loads the model on first use to avoid slowing down imports.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model = None

    def _load_model(self):
        """Lazy-load the model (called on first encode)."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for embedding search. "
                    "Install it with: pip install sentence-transformers"
                )
            logger.info("Loading embedding model: %s ...", self._model_name)
            self._model = SentenceTransformer(self._model_name)
            logger.info("Embedding model loaded (dim=%d)", self.dim)
        return self._model

    @property
    def dim(self) -> int:
        if self._model is None:
            # Return the known dimension for all-MiniLM-L6-v2
            return 384
        # Compatibility with both old and new sentence-transformers API
        if hasattr(self._model, 'get_embedding_dimension'):
            return self._model.get_embedding_dimension()
        return self._model.get_sentence_embedding_dimension()

    def encode(self, text: str) -> list[float]:
        """Encode a single text into an embedding vector."""
        model = self._load_model()
        vec = model.encode(text, normalize_embeddings=True)
        return vec.tolist()

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode multiple texts at once (faster than one-by-one)."""
        model = self._load_model()
        vecs = model.encode(texts, normalize_embeddings=True)
        return vecs.tolist()


class EmbeddingRetriever:
    """Semantic search over memories using stored embedding vectors.

    Replaces the old TF-IDF approach with real neural embeddings.
    Search is O(n) dot-product over pre-computed vectors — fast even for large n.

    Usage:
        encoder = EmbeddingEncoder()
        retriever = EmbeddingRetriever(encoder)

        # Encoding happens at write time
        await retriever.encode_memory(memory)

        # Search uses stored vectors
        results = await retriever.search("remind me", memories, top_k=5)
    """

    def __init__(self, encoder: Optional[EmbeddingEncoder] = None):
        self._encoder = encoder or EmbeddingEncoder()
        self._lock = asyncio.Lock()

    # ---- Embedding computation ----

    async def encode_memory(self, memory: Memory) -> None:
        """Encode a single memory and store the vector on it.

        Should be called before writing to any memory store.
        """
        async with self._lock:
            text = f"{memory.summary} {memory.content[:500]}"
            memory.embedding = self._encoder.encode(text)

    async def encode_memories(self, memories: list[Memory]) -> None:
        """Batch-encode memories that don't have embeddings yet."""
        async with self._lock:
            to_encode = [m for m in memories if not m.has_embedding]
            if not to_encode:
                return

            texts = [f"{m.summary} {m.content[:500]}" for m in to_encode]
            vectors = self._encoder.encode_batch(texts)
            for mem, vec in zip(to_encode, vectors):
                mem.embedding = vec

    # ---- Search ----

    async def search(
        self,
        query: str,
        memories: list[Memory],
        top_k: int = 10,
    ) -> list[tuple[Memory, float]]:
        """Semantic search: encode query, compute cosine similarity against stored vectors.

        Args:
            query: The search query.
            memories: Candidate memories (must have embeddings pre-computed).
            top_k: Max results to return.

        Returns:
            List of (Memory, similarity_score) sorted by score descending.
        """
        async with self._lock:
            # Filter to memories that have embeddings
            candidates = [m for m in memories if m.has_embedding]
            if not candidates:
                logger.warning("No memories with embeddings for search")
                return []

            # Encode query
            query_vec = self._encoder.encode(query)

            # Compute cosine similarity against each candidate
            # (vectors are already normalized, so dot product = cosine similarity)
            scored = []
            for mem in candidates:
                score = self._cosine_similarity(query_vec, mem.embedding)
                if score > 0.0:
                    scored.append((mem, score))

            # Sort and return top_k
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_k]

    async def hybrid_search(
        self,
        query: str,
        memories: list[Memory],
        top_k: int = 10,
        semantic_weight: float = 0.7,
    ) -> list[tuple[Memory, float]]:
        """Combine semantic (embedding) and keyword search.

        Args:
            query: Search query.
            memories: Candidate memories.
            top_k: Max results.
            semantic_weight: Weight for semantic score (0-1). Higher = more semantic.

        Returns:
            List of (Memory, combined_score).
        """
        # Semantic scores
        semantic_results = await self.search(query, memories, top_k=len(memories))
        semantic_scores = {mem.id: score for mem, score in semantic_results}

        # Keyword scores
        query_terms = set(query.lower().split())
        keyword_scores = {}
        for mem in memories:
            text = (mem.summary + " " + mem.content).lower()
            if query_terms:
                hits = sum(1 for term in query_terms if term in text)
                keyword_scores[mem.id] = hits / len(query_terms)
            else:
                keyword_scores[mem.id] = 0.0

        # Combine
        combined = {}
        for mem in memories:
            sem = semantic_scores.get(mem.id, 0.0)
            kw = keyword_scores.get(mem.id, 0.0)
            combined[mem.id] = semantic_weight * sem + (1.0 - semantic_weight) * kw

        # Sort and return
        sorted_ids = sorted(combined, key=combined.get, reverse=True)[:top_k]
        result = [(mem, combined[mem.id]) for mem in memories if mem.id in sorted_ids]
        result.sort(key=lambda x: x[1], reverse=True)
        return result

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Dot product of two normalized vectors = cosine similarity.

        Vectors from sentence-transformers with normalize_embeddings=True
        are already L2-normalized, so no need to divide by norms.
        """
        return sum(x * y for x, y in zip(a, b))

    def __repr__(self) -> str:
        return f"EmbeddingRetriever(encoder={self._encoder._model_name})"
