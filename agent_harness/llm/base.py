"""LLM abstraction layer - allows swapping different model backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Optional


@dataclass
class LLMMessage:
    """A single message in an LLM conversation."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: Optional[str] = None
    tool_calls: Optional[list[dict]] = None


@dataclass
class LLMResponse:
    """Response from an LLM call."""

    content: str
    role: str = "assistant"
    tool_calls: Optional[list[dict]] = None
    usage: Optional[dict] = None  # token counts etc.
    finish_reason: str = "stop"
    model: str = ""


@dataclass
class LLMConfig:
    """Configuration for an LLM backend."""

    model: str = "gpt-4"
    temperature: float = 0.7
    max_tokens: int = 2048
    top_p: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)


class LLMBackend(ABC):
    """Abstract interface for LLM backends.

    This allows the framework to work with different LLM providers
    (OpenAI, Anthropic, local models, mock implementations, etc.)
    without changing the dialogue and agent logic.

    Usage:
        backend = OpenAICompatibleBackend(api_key="...", config=LLMConfig(model="gpt-4"))
        response = await backend.chat([
            LLMMessage(role="system", content="You are helpful."),
            LLMMessage(role="user", content="Hello!"),
        ])
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()

    @abstractmethod
    async def chat(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[dict]] = None,
        **kwargs,
    ) -> LLMResponse:
        """Send a conversation to the LLM and get a response.

        Args:
            messages: The conversation history.
            tools: Optional tool definitions for function calling.
            **kwargs: Backend-specific overrides.

        Returns:
            The model's response.
        """
        ...

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for the given text.

        Used by the memory system for semantic search.
        """
        ...

    def estimate_tokens(self, text: str) -> int:
        """Rough token count estimate. Override for model-specific counting.

        Default: ~4 chars per token (rough English estimate).
        """
        return len(text) // 4


class MockLLMBackend(LLMBackend):
    """A mock LLM backend for testing and demonstration.

    Returns pre-configured responses based on pattern matching.
    Useful for running demos without an actual API key.
    """

    def __init__(self, responses: Optional[dict[str, str]] = None):
        super().__init__()
        self.responses = responses or {}
        self.call_history: list[list[LLMMessage]] = []

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[dict]] = None,
        **kwargs,
    ) -> LLMResponse:
        self.call_history.append(messages)
        last_msg = messages[-1].content if messages else ""

        # Try to match a response pattern
        for pattern, response in self.responses.items():
            if pattern.lower() in last_msg.lower():
                return LLMResponse(content=response, model="mock")

        # Default response
        return LLMResponse(
            content=f"[Mock] I received your message: '{last_msg[:100]}...' "
            f"({len(messages)} messages in context)",
            model="mock",
        )

    async def embed(self, text: str) -> list[float]:
        """Return a simple hash-based embedding (not for real use)."""
        # Simple deterministic embedding for testing
        import hashlib

        h = hashlib.md5(text.encode())
        digest = int(h.hexdigest()[:16], 16)
        return [(digest >> i) & 0xFF for i in range(0, 128, 8)]
