"""OpenAI-compatible LLM backend — works with DeepSeek, OpenAI, and any compatible API.

DeepSeek:  base_url="https://api.deepseek.com", model="deepseek-chat"
OpenAI:   base_url="https://api.openai.com/v1", model="gpt-4o"
Others:   any v1/chat/completions-compatible endpoint

Usage:
    from agent_harness.llm import OpenAICompatibleBackend, LLMConfig

    backend = OpenAICompatibleBackend(
        api_key="sk-xxx",
        config=LLMConfig(model="deepseek-chat", temperature=0.7),
        base_url="https://api.deepseek.com",
    )
    response = await backend.chat([
        LLMMessage(role="system", content="You are helpful."),
        LLMMessage(role="user", content="Hello!"),
    ])
"""

import logging
from typing import Any, Optional

from agent_harness.llm.base import LLMBackend, LLMMessage, LLMResponse, LLMConfig

logger = logging.getLogger(__name__)


class OpenAICompatibleBackend(LLMBackend):
    """Backend for any OpenAI-compatible API (OpenAI, DeepSeek, vLLM, etc.).

    Uses the openai Python SDK under the hood.
    Requires: pip install openai
    """

    def __init__(
        self,
        api_key: str,
        config: Optional[LLMConfig] = None,
        base_url: str = "https://api.deepseek.com",
    ):
        super().__init__(config=config or LLMConfig(model="deepseek-chat"))
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = None

    def _get_client(self):
        """Lazy-load the OpenAI client (so module can import without the SDK installed)."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError:
                raise ImportError(
                    "openai package is required for OpenAICompatibleBackend. "
                    "Install it with: pip install openai"
                )
            self._client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
            )
        return self._client

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[dict]] = None,
        **kwargs,
    ) -> LLMResponse:
        """Send messages to the LLM and return the response."""
        client = self._get_client()

        # Convert our message format to OpenAI format
        openai_messages = []
        for msg in messages:
            m = {"role": msg.role, "content": msg.content}
            if msg.name:
                m["name"] = msg.name
            if msg.tool_calls:
                m["tool_calls"] = msg.tool_calls
            openai_messages.append(m)

        # Build request params
        params = {
            "model": self.config.model,
            "messages": openai_messages,
            "temperature": kwargs.get("temperature", self.config.temperature),
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "top_p": kwargs.get("top_p", self.config.top_p),
        }

        if tools:
            params["tools"] = tools

        try:
            response = await client.chat.completions.create(**params)
            choice = response.choices[0]

            return LLMResponse(
                content=choice.message.content or "",
                role="assistant",
                tool_calls=(
                    [tc.model_dump() for tc in choice.message.tool_calls]
                    if choice.message.tool_calls
                    else None
                ),
                usage={
                    "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                    "total_tokens": response.usage.total_tokens if response.usage else 0,
                },
                finish_reason=choice.finish_reason or "stop",
                model=response.model,
            )
        except Exception as e:
            logger.error("LLM API call failed: %s", e)
            raise

    async def embed(self, text: str) -> list[float]:
        """Generate embeddings (not yet supported for DeepSeek — returns zeros).

        For production with embeddings, use an embedding-specific model or
        override this method.
        """
        # DeepSeek doesn't have an embeddings endpoint yet.
        # For semantic search, the TF-IDF retriever in memory/embedding.py is used instead.
        logger.warning("Embedding not supported by DeepSeek API — using zeros")
        return [0.0] * 128

    def estimate_tokens(self, text: str) -> int:
        """DeepSeek uses roughly similar tokenization to GPT models.

        ~3.5 chars per token for Chinese, ~4 for English.
        """
        # Count Chinese characters (they use more tokens)
        chinese_chars = sum(1 for c in text if '一' <= c <= '鿿')
        other_chars = len(text) - chinese_chars
        return max(1, chinese_chars // 2 + other_chars // 4)
