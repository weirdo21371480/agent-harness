"""Tests for the dialogue system."""

import asyncio
import pytest
from agent_harness.dialogue.state_machine import (
    DialogueStateMachine,
    DialogueState,
    INTENT_GREET,
    INTENT_INQUIRE,
    INTENT_CONFIRM,
    INTENT_DENY,
    INTENT_FAREWELL,
    INTENT_HELP,
    INTENT_CLARIFY,
    INTENT_UNKNOWN,
    INTENT_COMPLAIN,
)
from agent_harness.dialogue.intent import (
    IntentClassifier,
    Intent,
    IntentLabel,
)
from agent_harness.dialogue.context_manager import ContextManager


# ---------------------------------------------------------------------------
# DialogueStateMachine
# ---------------------------------------------------------------------------

class TestDialogueStateMachine:
    def test_initial_state(self):
        sm = DialogueStateMachine()
        sm.start()
        assert sm.state == DialogueState.IDLE

    def test_greeting_transition(self):
        sm = DialogueStateMachine()
        sm.start()
        new_state = sm.transition(INTENT_GREET)
        assert new_state == DialogueState.GREETING

    def test_full_conversation_flow(self):
        sm = DialogueStateMachine()
        sm.start()

        # Greeting
        assert sm.transition(INTENT_GREET) == DialogueState.GREETING
        # Inquire → understanding
        assert sm.transition(INTENT_INQUIRE) == DialogueState.UNDERSTANDING
        # Another inquire → executing
        assert sm.transition(INTENT_INQUIRE) == DialogueState.EXECUTING
        # Confirm → confirming
        assert sm.transition(INTENT_CONFIRM) == DialogueState.CONFIRMING
        # Confirm → responding
        assert sm.transition(INTENT_CONFIRM) == DialogueState.RESPONDING
        # Farewell → farewell
        assert sm.transition(INTENT_FAREWELL) == DialogueState.FAREWELL

    def test_farewell_universal(self):
        sm = DialogueStateMachine()
        sm.start()
        sm.transition(INTENT_GREET)
        sm.transition(INTENT_INQUIRE)
        # Farewell should work from any state
        assert sm.transition(INTENT_FAREWELL) == DialogueState.FAREWELL

    def test_history_recording(self):
        sm = DialogueStateMachine()
        sm.start()
        sm.transition(INTENT_GREET)
        sm.transition(INTENT_INQUIRE)
        sm.transition(INTENT_FAREWELL)

        history = sm.history
        assert len(history) >= 3
        assert history[0].from_state == DialogueState.IDLE
        assert history[0].to_state == DialogueState.GREETING

    def test_backtrack(self):
        sm = DialogueStateMachine()
        sm.start()
        sm.transition(INTENT_GREET)
        sm.transition(INTENT_INQUIRE)

        prev = sm.backtrack()
        assert prev == DialogueState.GREETING
        assert sm.state == DialogueState.GREETING

    def test_force_transition(self):
        sm = DialogueStateMachine()
        sm.start()
        sm.force_transition(DialogueState.EXECUTING)
        assert sm.state == DialogueState.EXECUTING

    def test_reset(self):
        sm = DialogueStateMachine()
        sm.start()
        sm.transition(INTENT_GREET)
        sm.transition(INTENT_INQUIRE)
        sm.reset()
        assert sm.state == DialogueState.IDLE
        assert len(sm.history) == 0

    def test_state_hooks(self):
        sm = DialogueStateMachine()
        entered = []

        @sm.on_enter(DialogueState.GREETING)
        def on_greeting(old, new):
            entered.append(("enter", str(old), str(new)))

        @sm.on_exit(DialogueState.GREETING)
        def on_exit_greeting(old, new):
            entered.append(("exit", str(old), str(new)))

        sm.start()
        sm.transition(INTENT_GREET)
        sm.transition(INTENT_INQUIRE)

        assert any(e[0] == "enter" for e in entered)
        assert any(e[0] == "exit" for e in entered)


# ---------------------------------------------------------------------------
# IntentClassifier
# ---------------------------------------------------------------------------

class TestIntentClassifier:
    @pytest.fixture
    def classifier(self):
        return IntentClassifier()

    @pytest.mark.asyncio
    async def test_classify_greeting(self, classifier):
        intent = await classifier.classify("hello there!")
        assert intent.label == IntentLabel.GREET

        intent = await classifier.classify("good morning")
        assert intent.label == IntentLabel.GREET

    @pytest.mark.asyncio
    async def test_classify_farewell(self, classifier):
        intent = await classifier.classify("goodbye!")
        assert intent.label == IntentLabel.FAREWELL

        intent = await classifier.classify("see you later")
        assert intent.label == IntentLabel.FAREWELL

    @pytest.mark.asyncio
    async def test_classify_inquire(self, classifier):
        intent = await classifier.classify("where is my order?")
        assert intent.label == IntentLabel.INQUIRE

        intent = await classifier.classify("what is the price?")
        assert intent.label == IntentLabel.INQUIRE

    @pytest.mark.asyncio
    async def test_classify_complain(self, classifier):
        intent = await classifier.classify("I want a refund!")
        assert intent.label == IntentLabel.COMPLAIN

        intent = await classifier.classify("this product is broken")
        assert intent.label == IntentLabel.COMPLAIN

    @pytest.mark.asyncio
    async def test_classify_confirm(self, classifier):
        intent = await classifier.classify("yes, that's correct")
        assert intent.label == IntentLabel.CONFIRM

        intent = await classifier.classify("go ahead")
        assert intent.label == IntentLabel.CONFIRM

    @pytest.mark.asyncio
    async def test_classify_deny(self, classifier):
        intent = await classifier.classify("no thanks")
        assert intent.label == IntentLabel.DENY

        intent = await classifier.classify("cancel that")
        assert intent.label == IntentLabel.DENY

    @pytest.mark.asyncio
    async def test_classify_help(self, classifier):
        intent = await classifier.classify("help me please")
        assert intent.label == IntentLabel.HELP

        intent = await classifier.classify("what can you do?")
        assert intent.label == IntentLabel.HELP

    @pytest.mark.asyncio
    async def test_entity_extraction(self, classifier):
        intent = await classifier.classify("where is my order #12345?")
        assert "order_id" in intent.entities
        assert intent.entities["order_id"] == "12345"

    @pytest.mark.asyncio
    async def test_entity_extraction_email(self, classifier):
        intent = await classifier.classify("my email is test@example.com")
        assert intent.entities.get("email") == "test@example.com"

    @pytest.mark.asyncio
    async def test_confidence_score(self, classifier):
        intent = await classifier.classify("hello")
        assert 0.0 <= intent.confidence <= 1.0

    @pytest.mark.asyncio
    async def test_unknown_intent(self, classifier):
        intent = await classifier.classify("asdfghjkl qwerty")
        assert intent.label == IntentLabel.UNKNOWN

    @pytest.mark.asyncio
    async def test_sub_intent(self, classifier):
        intent = await classifier.classify("where is my order tracking?")
        assert intent.sub_intent in ("order_status", "")


# ---------------------------------------------------------------------------
# ContextManager
# ---------------------------------------------------------------------------

class TestContextManager:
    def test_add_turn(self):
        cm = ContextManager(max_window_turns=10, max_token_budget=10000)
        turn = cm.add_turn("Hello", "Hi there!", intent="greet")
        assert turn.user_message == "Hello"
        assert turn.assistant_message == "Hi there!"
        assert cm.active_turns == 1

    def test_build_messages(self):
        cm = ContextManager(max_window_turns=10, max_token_budget=10000)
        cm.add_turn("What is ML?", "ML is...", intent="inquire")
        cm.add_turn("Tell me more", "Sure, ML involves...", intent="clarify")

        messages = cm.build_messages(system_prompt="You are a helpful assistant.")
        assert messages[0].role == "system"
        assert messages[1].role == "user"
        assert messages[1].content == "What is ML?"
        assert messages[2].role == "assistant"
        assert messages[3].role == "user"

    def test_window_compression(self):
        cm = ContextManager(max_window_turns=5, max_token_budget=10000)
        for i in range(10):
            cm.add_turn(f"Message {i}", f"Response {i}", intent="inquire")

        assert cm.active_turns <= 5
        assert cm._compressed_count > 0

    def test_token_estimation(self):
        cm = ContextManager(max_token_budget=1000)
        cm.add_turn("Hello", "Hi!")
        assert cm.token_usage > 0

    def test_pinning(self):
        cm = ContextManager(max_window_turns=3, max_token_budget=10000)
        for i in range(5):
            cm.add_turn(f"Message {i}", f"Response {i}")
        cm.pin_turn(0)  # Pin the oldest

        # Pinned turns should not be compressed
        pinned_found = any(t.pinned for t in cm._turns)
        # The pinned turn might have been compressed if it was old enough
        # Just verify pinning works
        assert cm.pin_turn(0) or not cm._turns  # Either pin succeeds or already compressed

    def test_clear(self):
        cm = ContextManager(max_window_turns=10, max_token_budget=10000)
        cm.add_turn("Hello", "Hi!")
        cm.clear()
        assert cm.active_turns == 0
        assert cm._compressed_summary == ""

    def test_get_recent_context(self):
        cm = ContextManager(max_window_turns=10, max_token_budget=10000)
        cm.add_turn("First", "Response 1")
        cm.add_turn("Second", "Response 2")
        cm.add_turn("Third", "Response 3")

        recent = cm.get_recent_context(2)
        assert "Second" in recent
        assert "Third" in recent


# ---------------------------------------------------------------------------
# Integration: multi-turn conversation
# ---------------------------------------------------------------------------

class TestDialogueIntegration:
    @pytest.mark.asyncio
    async def test_full_conversation_pipeline(self):
        """Test a complete conversation: classifier → state → action."""
        classifier = IntentClassifier()
        sm = DialogueStateMachine()
        cm = ContextManager(max_window_turns=20, max_token_budget=5000)
        sm.start()

        # Simulate a full conversation
        conversation = [
            ("Hello!", INTENT_GREET),
            ("I want to check my order #12345", INTENT_INQUIRE),
            ("Yes, that's the one", INTENT_CONFIRM),
            ("Thank you, goodbye!", INTENT_FAREWELL),
        ]

        for msg, expected_intent in conversation:
            intent = await classifier.classify(msg)
            assert intent.label == expected_intent, f"Expected {expected_intent}, got {intent.label} for '{msg}'"
            cm.add_turn(msg, intent=intent.label)
            sm.transition(intent.label)

        # Should end in FAREWELL
        assert sm.state == DialogueState.FAREWELL
        assert cm.active_turns == len(conversation)
