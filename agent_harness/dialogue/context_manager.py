"""Context manager: conversation history, windowing, and compression.

Manages the conversation context for LLM prompts, ensuring:
- Conversation history is tracked with metadata
- Context window stays within token budget
- Older messages are compressed/summarized when budget is exceeded
- Important messages can be pinned to prevent compression
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from agent_harness.llm.base import LLMBackend, LLMMessage

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """A single turn in the conversation (user message + assistant response).

    Attributes:
        user_message: The user's input text.
        assistant_message: The assistant's response text.
        intent: The classified intent for this turn.
        timestamp: When this turn occurred.
        metadata: Extra data (e.g., task results, state info).
        pinned: If True, this turn is preserved during compression.
    """

    user_message: str
    assistant_message: str = ""
    intent: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)
    pinned: bool = False
    summary: str = ""  # Compressed summary if this turn was summarized


class ContextManager:
    """Manages conversation context with windowing and compression.

    Responsibilities:
    1. Record all conversation turns with metadata
    2. Maintain a sliding window of recent turns
    3. Compress older turns into summaries when the budget is exceeded
    4. Build LLM-ready message lists from the context
    5. Support message pinning for important information

    Usage:
        ctx_mgr = ContextManager(max_window_turns=20, max_token_budget=4000)

        # Record a turn
        ctx_mgr.add_turn("Where is my order?", "Let me look that up...", intent="inquire")

        # Get messages for LLM
        messages = ctx_mgr.build_messages(system_prompt="You are a helpful assistant.")
    """

    def __init__(
        self,
        max_window_turns: int = 20,
        max_token_budget: int = 4000,
        llm: Optional[LLMBackend] = None,
    ):
        self._max_window_turns = max_window_turns
        self._max_token_budget = max_token_budget
        self._llm = llm

        self._turns: list[ConversationTurn] = []
        self._compressed_summary: str = ""
        self._system_prompt: str = ""

        # Counters
        self._total_turns: int = 0
        self._compressed_count: int = 0

    # ---- Adding turns ----

    def add_turn(
        self,
        user_message: str,
        assistant_message: str = "",
        intent: str = "",
        metadata: Optional[dict] = None,
        pin: bool = False,
    ) -> ConversationTurn:
        """Record a new conversation turn.

        Args:
            user_message: What the user said.
            assistant_message: What the assistant responded.
            intent: The classified intent for this turn.
            metadata: Extra data to store with this turn.
            pin: Whether to pin this turn (prevent compression).

        Returns:
            The created ConversationTurn.
        """
        turn = ConversationTurn(
            user_message=user_message,
            assistant_message=assistant_message,
            intent=intent,
            metadata=metadata or {},
            pinned=pin,
        )
        self._turns.append(turn)
        self._total_turns += 1

        # Check if we need to compress
        self._maybe_compress()

        return turn

    def _maybe_compress(self) -> None:
        """Compress old turns if we exceed the window or token budget."""
        # Compress if too many turns
        while len(self._turns) > self._max_window_turns:
            self._compress_oldest_unpinned()

        # Compress if token budget exceeded
        while self._estimate_total_tokens() > self._max_token_budget:
            if not self._compress_oldest_unpinned():
                break  # Cannot compress further

    def _compress_oldest_unpinned(self) -> bool:
        """Compress the oldest unpinned turn into the summary.

        Returns True if compression happened, False if no eligible turns.
        """
        for i, turn in enumerate(self._turns):
            if not turn.pinned:
                # Generate summary for this turn
                summary = self._summarize_turn(turn)
                # Append to compressed summary
                if self._compressed_summary:
                    self._compressed_summary += f"\n[Earlier] {summary}"
                else:
                    self._compressed_summary = f"[Earlier] {summary}"

                # Remove from active turns
                self._turns.pop(i)
                self._compressed_count += 1
                logger.debug("Compressed turn %d into summary", i)
                return True

        logger.warning("No unpinned turns available for compression")
        return False

    async def summarize_with_llm(self) -> str:
        """Generate a high-quality summary of compressed turns using the LLM.

        Call this explicitly (e.g., at session end or when context is too large).
        Falls back to the existing concatenated summary if no LLM is available.
        """
        if self._llm is None or self._compressed_summary == "":
            return self._compressed_summary or "[No summary available]"

        try:
            response = await self._llm.chat(
                [
                    LLMMessage(
                        role="system",
                        content="Summarize this conversation history in 2-3 sentences. "
                                "Focus on key facts, user preferences, decisions made, and action items. "
                                "Write in English.",
                    ),
                    LLMMessage(
                        role="user",
                        content=f"Conversation to summarize:\n{self._compressed_summary}",
                    ),
                ],
                temperature=0.3,
                max_tokens=300,
            )
            summary = response.content.strip()
            self._compressed_summary = summary
            return summary
        except Exception as e:
            logger.error("LLM summarization failed: %s", e)
            return self._compressed_summary

    def _summarize_turn(self, turn: ConversationTurn) -> str:
        """Generate a concise summary of a conversation turn."""
        user_short = turn.user_message[:150]
        assistant_short = turn.assistant_message[:150] if turn.assistant_message else ""
        intent_info = f" [intent: {turn.intent}]" if turn.intent else ""
        return f"User: {user_short}{intent_info}" + (
            f" → Assistant: {assistant_short}" if assistant_short else ""
        )

    # ---- Pinning ----

    def pin_turn(self, index: int) -> bool:
        """Pin a turn to prevent it from being compressed."""
        if 0 <= index < len(self._turns):
            self._turns[index].pinned = True
            return True
        return False

    def unpin_turn(self, index: int) -> bool:
        """Unpin a previously pinned turn."""
        if 0 <= index < len(self._turns):
            self._turns[index].pinned = False
            return True
        return False

    # ---- Building LLM messages ----

    def build_messages(
        self,
        system_prompt: str = "",
        include_summary: bool = True,
    ) -> list[LLMMessage]:
        """Build a list of LLMMessage objects for the LLM.

        Constructs:
        1. System message (with compressed summary if available)
        2. Active conversation turns (within window)

        Args:
            system_prompt: The system prompt for the LLM.
            include_summary: Whether to include the compressed summary.

        Returns:
            List of LLMMessage objects ready for the LLM.
        """
        messages = []

        # System prompt with compressed context
        system = system_prompt or self._system_prompt
        if include_summary and self._compressed_summary:
            system += f"\n\n[Previous conversation summary]\n{self._compressed_summary}"
            system += f"\n[End of summary — {self._compressed_count} earlier turns summarized]"

        if system:
            messages.append(LLMMessage(role="system", content=system))

        # Active turns
        for turn in self._turns:
            messages.append(LLMMessage(role="user", content=turn.user_message))
            if turn.assistant_message:
                messages.append(
                    LLMMessage(role="assistant", content=turn.assistant_message)
                )

        return messages

    def get_recent_context(self, n: int = 5) -> str:
        """Get the most recent conversation as a compact string."""
        recent = self._turns[-n:] if n > 0 else self._turns
        lines = []
        for turn in recent:
            lines.append(f"User: {turn.user_message}")
            if turn.assistant_message:
                lines.append(f"Assistant: {turn.assistant_message[:300]}")
        return "\n".join(lines)

    # ---- Token estimation ----

    def _estimate_total_tokens(self) -> int:
        """Estimate total tokens in the active context window."""
        total = 0
        for turn in self._turns:
            total += self._estimate_tokens(turn.user_message)
            total += self._estimate_tokens(turn.assistant_message)
        if self._compressed_summary:
            total += self._estimate_tokens(self._compressed_summary)
        return total

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text."""
        if self._llm and hasattr(self._llm, "estimate_tokens"):
            return self._llm.estimate_tokens(text)
        # Rough: ~4 characters per token for English
        return max(1, len(text) // 4)

    @property
    def token_usage(self) -> int:
        """Current estimated token usage."""
        return self._estimate_total_tokens()

    @property
    def token_budget_remaining(self) -> int:
        """Remaining token budget."""
        return max(0, self._max_token_budget - self._estimate_total_tokens())

    # ---- Utility ----

    def set_system_prompt(self, prompt: str) -> None:
        """Set the default system prompt."""
        self._system_prompt = prompt

    def get_last_n_turns(self, n: int = 1) -> list[ConversationTurn]:
        """Get the last N conversation turns."""
        return self._turns[-n:] if n > 0 else []

    def clear(self) -> None:
        """Clear all conversation context."""
        self._turns.clear()
        self._compressed_summary = ""
        self._compressed_count = 0

    @property
    def active_turns(self) -> int:
        """Number of active (uncompressed) turns."""
        return len(self._turns)

    @property
    def total_turns(self) -> int:
        """Total turns ever recorded."""
        return self._total_turns

    def __repr__(self) -> str:
        return (
            f"ContextManager(turns={len(self._turns)}, "
            f"compressed={self._compressed_count}, "
            f"tokens≈{self._estimate_total_tokens()}/{self._max_token_budget})"
        )
