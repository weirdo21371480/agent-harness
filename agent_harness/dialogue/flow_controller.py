"""Dialogue flow controller: connects state, intent, and context to drive actions.

The FlowController is the decision-making component of the dialogue system.
It takes the current dialogue state, classified intent, conversation context,
and working memory, then decides what action to take next.

Actions include:
- EXECUTE_TASK: Dispatch a task to the agent orchestrator
- ASK_CLARIFY: Ask the user for more information
- GENERATE_RESPONSE: Generate a direct text response
- END_CONVERSATION: End the dialogue session
- HANDOFF: Transfer to a different agent or human
"""

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional

from agent_harness.dialogue.state_machine import (
    DialogueStateMachine,
    DialogueState,
    INTENT_GREET,
    INTENT_INQUIRE,
    INTENT_COMPLAIN,
    INTENT_CONFIRM,
    INTENT_DENY,
    INTENT_CLARIFY,
    INTENT_FAREWELL,
    INTENT_HELP,
)
from agent_harness.dialogue.intent import Intent
from agent_harness.dialogue.context_manager import ContextManager
from agent_harness.memory.working import WorkingMemory
from agent_harness.llm.base import LLMBackend, LLMMessage

logger = logging.getLogger(__name__)


class ActionType(StrEnum):
    """Types of actions the flow controller can decide on."""

    EXECUTE_TASK = "execute_task"          # Dispatch to orchestrator
    ASK_CLARIFY = "ask_clarify"            # Request more info from user
    GENERATE_RESPONSE = "generate_response" # Produce a text response
    END_CONVERSATION = "end_conversation"   # End the dialogue
    HANDOFF = "handoff"                     # Transfer to another agent
    GREET = "greet"                         # Send greeting


@dataclass
class Action:
    """An action decided by the flow controller.

    Attributes:
        type: The type of action to take.
        task_type: Task type for EXECUTE_TASK actions.
        task_payload: Payload for EXECUTE_TASK actions.
        response_template: Template for GENERATE_RESPONSE / ASK_CLARIFY.
        metadata: Extra data for the action.
        priority: Priority for task scheduling.
    """

    type: ActionType
    task_type: str = ""
    task_payload: dict[str, Any] = field(default_factory=dict)
    response_template: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    priority: int = 5


class FlowController:
    """Decides the next action based on dialogue state and user intent.

    The FlowController integrates:
    - DialogueStateMachine: current conversation phase
    - IntentClassifier result: what the user wants
    - ContextManager: conversation history
    - WorkingMemory: relevant memories for personalization

    Usage:
        fc = FlowController(state_machine, context_manager, working_memory)

        intent = classifier.classify("Where is my order?")
        action = fc.decide(intent)

        if action.type == ActionType.EXECUTE_TASK:
            orchestrator.run_single(Task(type=action.task_type, payload=action.task_payload))
    """

    # Response templates for common scenarios
    RESPONSES = {
        "greeting": "Hello! How can I help you today?",
        "greeting_return": "Welcome back! How can I assist you?",
        "farewell": "Thank you for chatting! Have a great day. Is there anything else I can help with?",
        "help": "I can help you with:\n- Looking up information\n- Checking order status\n- Managing your account\n- Answering questions\n\nWhat would you like to do?",
        "clarify": "I want to make sure I understand correctly. Could you tell me more about what you need?",
        "unknown": "I'm not quite sure I understood that. Could you rephrase or tell me more?",
        "confirm_action": "I'll go ahead and do that. Is there anything you'd like to add?",
        "task_complete": "I've completed your request. Here's what I found:\n{result}",
        "task_failed": "I ran into an issue while processing your request: {error}. Would you like me to try again?",
        "complain_acknowledge": "I understand your frustration, and I'm sorry about this experience. Let me look into this right away.",
        "handoff": "This seems like it needs specialized attention. Let me transfer you to the right team.",
    }

    def __init__(
        self,
        state_machine: DialogueStateMachine,
        context_manager: ContextManager,
        working_memory: Optional[WorkingMemory] = None,
        llm: Optional[LLMBackend] = None,
    ):
        self._state_machine = state_machine
        self._context_manager = context_manager
        self._working_memory = working_memory
        self._llm = llm

        # Custom response templates override defaults (fallback when no LLM)
        self._custom_responses: dict[str, str] = {}

        # Action hooks: called after an action is decided
        self._action_hooks: list[callable] = []

    # ---- Main decision method ----

    def decide(self, intent: Intent) -> Action:
        """Decide the next action based on current state and classified intent.

        This is the main entry point for the flow controller.

        Args:
            intent: The classified user intent.

        Returns:
            An Action object describing what to do next.
        """
        state = self._state_machine.state
        logger.info("Deciding action: state=%s, intent=%s", state.value, intent.label)

        # Handle state-specific decisions
        if state == DialogueState.IDLE:
            action = self._decide_idle(intent)

        elif state == DialogueState.GREETING:
            action = self._decide_greeting(intent)

        elif state == DialogueState.UNDERSTANDING:
            action = self._decide_understanding(intent)

        elif state == DialogueState.CLARIFYING:
            action = self._decide_clarifying(intent)

        elif state == DialogueState.EXECUTING:
            action = self._decide_executing(intent)

        elif state == DialogueState.CONFIRMING:
            action = self._decide_confirming(intent)

        elif state == DialogueState.RESPONDING:
            action = self._decide_responding(intent)

        elif state == DialogueState.FAREWELL:
            action = self._decide_farewell(intent)

        else:
            action = Action(type=ActionType.GENERATE_RESPONSE, response_template="unknown")

        # Transition the state machine
        self._state_machine.transition(intent.label)

        # Call action hooks
        for hook in self._action_hooks:
            try:
                hook(action, intent)
            except Exception as e:
                logger.error("Action hook error: %s", e)

        return action

    # ---- State-specific decision methods ----

    def _decide_idle(self, intent: Intent) -> Action:
        if intent.label == INTENT_GREET:
            return Action(
                type=ActionType.GREET,
                response_template=self._get_response("greeting"),
            )
        elif intent.label == INTENT_INQUIRE:
            return self._build_task_action(intent)
        elif intent.label == INTENT_HELP:
            return Action(
                type=ActionType.GENERATE_RESPONSE,
                response_template=self._get_response("help"),
            )
        else:
            return Action(
                type=ActionType.GREET,
                response_template=self._get_response("greeting"),
            )

    def _decide_greeting(self, intent: Intent) -> Action:
        if intent.label == INTENT_INQUIRE:
            return self._build_task_action(intent)
        elif intent.label == INTENT_COMPLAIN:
            return Action(
                type=ActionType.EXECUTE_TASK,
                task_type="complaint",
                task_payload={"complaint": intent.sub_intent, "entities": intent.entities},
                response_template=self._get_response("complain_acknowledge"),
            )
        elif intent.label == INTENT_FAREWELL:
            return Action(
                type=ActionType.GENERATE_RESPONSE,
                response_template=self._get_response("farewell"),
            )
        elif intent.label == INTENT_HELP:
            return Action(
                type=ActionType.GENERATE_RESPONSE,
                response_template=self._get_response("help"),
            )
        else:
            return Action(
                type=ActionType.ASK_CLARIFY,
                response_template=self._get_response("clarify"),
            )

    def _decide_understanding(self, intent: Intent) -> Action:
        if intent.label == INTENT_INQUIRE:
            return self._build_task_action(intent)
        elif intent.label == INTENT_COMPLAIN:
            return Action(
                type=ActionType.EXECUTE_TASK,
                task_type="complaint",
                task_payload={"complaint": intent.sub_intent, "entities": intent.entities},
            )
        elif intent.label == INTENT_CLARIFY:
            return Action(
                type=ActionType.ASK_CLARIFY,
                response_template=self._get_response("clarify"),
            )
        elif intent.label == INTENT_FAREWELL:
            return Action(
                type=ActionType.GENERATE_RESPONSE,
                response_template=self._get_response("farewell"),
            )
        else:
            return Action(
                type=ActionType.ASK_CLARIFY,
                response_template=self._get_response("unknown"),
            )

    def _decide_clarifying(self, intent: Intent) -> Action:
        if intent.label == INTENT_INQUIRE:
            return self._build_task_action(intent)
        elif intent.label == INTENT_CONFIRM:
            return Action(
                type=ActionType.EXECUTE_TASK,
                task_type="pending_action",
                response_template=self._get_response("confirm_action"),
            )
        elif intent.label == INTENT_FAREWELL:
            return Action(
                type=ActionType.END_CONVERSATION,
                response_template=self._get_response("farewell"),
            )
        else:
            return Action(
                type=ActionType.ASK_CLARIFY,
                response_template=self._get_response("clarify"),
            )

    def _decide_executing(self, intent: Intent) -> Action:
        if intent.label == INTENT_INQUIRE:
            return self._build_task_action(intent)
        elif intent.label == INTENT_COMPLAIN:
            return Action(
                type=ActionType.EXECUTE_TASK,
                task_type="order_status",
                task_payload={"complaint": intent.sub_intent, "entities": intent.entities},
                response_template=self._get_response("complain_acknowledge"),
            )
        elif intent.label == INTENT_CONFIRM:
            return Action(
                type=ActionType.GENERATE_RESPONSE,
                response_template=self._get_response("task_complete"),
            )
        elif intent.label == INTENT_DENY:
            return Action(
                type=ActionType.ASK_CLARIFY,
                response_template=self._get_response("clarify"),
            )
        elif intent.label == INTENT_CLARIFY:
            return Action(
                type=ActionType.ASK_CLARIFY,
                response_template=self._get_response("clarify"),
            )
        else:
            return Action(
                type=ActionType.GENERATE_RESPONSE,
                response_template=self._get_response("task_complete"),
            )

    def _decide_confirming(self, intent: Intent) -> Action:
        if intent.label == INTENT_CONFIRM:
            return Action(
                type=ActionType.GENERATE_RESPONSE,
                response_template=self._get_response("task_complete"),
            )
        elif intent.label == INTENT_DENY:
            return Action(
                type=ActionType.ASK_CLARIFY,
                response_template=self._get_response("clarify"),
            )
        else:
            return Action(
                type=ActionType.GENERATE_RESPONSE,
                response_template="Okay, let me know if you need anything else!",
            )

    def _decide_responding(self, intent: Intent) -> Action:
        if intent.label == INTENT_INQUIRE:
            return self._build_task_action(intent)
        elif intent.label == INTENT_COMPLAIN:
            return Action(
                type=ActionType.EXECUTE_TASK,
                task_type="order_status",
                task_payload={"complaint": intent.sub_intent, "entities": intent.entities},
                response_template=self._get_response("complain_acknowledge"),
            )
        elif intent.label == INTENT_FAREWELL:
            return Action(
                type=ActionType.END_CONVERSATION,
                response_template=self._get_response("farewell"),
            )
        elif intent.label == INTENT_CONFIRM:
            return Action(
                type=ActionType.GENERATE_RESPONSE,
                response_template="Great! Is there anything else I can help with?",
            )
        else:
            return Action(
                type=ActionType.GENERATE_RESPONSE,
                response_template="Is there anything else I can help you with?",
            )

    def _decide_farewell(self, intent: Intent) -> Action:
        if intent.label == INTENT_GREET:
            return Action(
                type=ActionType.GREET,
                response_template=self._get_response("greeting_return"),
            )
        else:
            return Action(
                type=ActionType.END_CONVERSATION,
                response_template="Goodbye! Feel free to reach out anytime.",
            )

    # ---- Helpers ----

    def _build_task_action(self, intent: Intent) -> Action:
        """Build an EXECUTE_TASK action from the classified intent."""
        task_type = intent.sub_intent or intent.label
        return Action(
            type=ActionType.EXECUTE_TASK,
            task_type=task_type,
            task_payload={
                "intent": intent.label,
                "sub_intent": intent.sub_intent,
                "entities": intent.entities,
            },
            priority=7 if intent.label == INTENT_COMPLAIN else 5,
        )

    def _get_response(self, key: str) -> str:
        """Get a response template, preferring custom overrides."""
        return self._custom_responses.get(key, self.RESPONSES.get(key, ""))

    # ---- Customization ----

    def set_response(self, key: str, template: str) -> None:
        """Override a default response template."""
        self._custom_responses[key] = template

    def on_action(self, hook: callable) -> None:
        """Register an action hook that is called after each decision."""
        self._action_hooks.append(hook)

    # ---- LLM-powered response generation ----

    async def generate_response(
        self,
        action: Action,
        task_results: Optional[dict] = None,
    ) -> str:
        """Generate a natural language response using the LLM backend.

        Falls back to template strings if no LLM is available.

        Args:
            action: The action decided by the flow controller.
            task_results: Results from executed tasks (for EXECUTE_TASK actions).

        Returns:
            A response string ready to show to the user.
        """
        # If no LLM, use template fallback
        if self._llm is None:
            return self._template_response(action, task_results)

        # Build a prompt for the LLM
        system_prompt = self._build_system_prompt(action)
        user_context = self._build_user_context(action, task_results)

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_context),
        ]

        try:
            response = await self._llm.chat(
                messages,
                temperature=0.7,
                max_tokens=min(self._llm.config.max_tokens, 1024),
            )
            return response.content.strip()
        except Exception as e:
            logger.error("LLM response generation failed: %s", e)
            return self._template_response(action, task_results)

    def _build_system_prompt(self, action: Action) -> str:
        """Build the system prompt for response generation."""
        state = self._state_machine.state.value

        base = (
            f"You are a helpful, concise assistant. "
            f"The current conversation phase is '{state}'. "
            f"The action type is '{action.type.value}'. "
        )

        # Add working memory context if available
        if self._working_memory:
            # Memory loading happens async; we do a best-effort sync read
            pass  # Working memory context is added in _build_user_context

        # Add action-specific guidance
        if action.type == ActionType.ASK_CLARIFY:
            base += "The user's intent is unclear — ask a specific, friendly follow-up question."
        elif action.type == ActionType.EXECUTE_TASK:
            base += "Task results are provided below. Summarize them clearly for the user."
        elif action.type == ActionType.GREET:
            base += "Greet the user warmly and ask how you can help."
        elif action.type == ActionType.END_CONVERSATION:
            base += "Say goodbye politely."
        else:
            base += "Respond naturally and helpfully."

        return base

    def _build_user_context(self, action: Action, task_results: Optional[dict]) -> str:
        """Build the user-facing context for the LLM."""
        parts = []

        # Recent conversation
        recent = self._context_manager.get_recent_context(n=6)
        if recent:
            parts.append(f"Recent conversation:\n{recent}")

        # Task results
        if task_results:
            import json
            results_str = json.dumps(task_results, ensure_ascii=False, indent=2, default=str)
            parts.append(f"Task execution results:\n{results_str}")

        # Action hints
        if action.response_template:
            parts.append(f"Suggested response direction: {action.response_template}")

        parts.append("Generate a natural, helpful response to the user based on the above.")

        return "\n\n".join(parts)

    def _template_response(self, action: Action, task_results: Optional[dict]) -> str:
        """Fallback template-based response (used when no LLM is available)."""
        if action.type in (ActionType.GREET, ActionType.GENERATE_RESPONSE):
            return action.response_template or "How can I help you?"
        elif action.type == ActionType.ASK_CLARIFY:
            return action.response_template or "Could you tell me more?"
        elif action.type == ActionType.END_CONVERSATION:
            return action.response_template or "Goodbye!"
        elif action.type == ActionType.EXECUTE_TASK and task_results:
            import json
            return json.dumps(task_results, ensure_ascii=False, indent=2, default=str)
        return action.response_template or "Done!"

    # ---- Integration helpers ----

    def process_message(
        self, user_message: str, intent: Intent
    ) -> Action:
        """Process a user message end-to-end: context recording + action decision.

        This is a convenience method that records the turn and decides an action.

        Args:
            user_message: The raw user message.
            intent: The classified intent.

        Returns:
            The decided Action.
        """
        # Record the turn (assistant response will be added later)
        self._context_manager.add_turn(
            user_message=user_message,
            intent=intent.label,
            metadata={"sub_intent": intent.sub_intent, "entities": intent.entities},
        )

        # Decide action
        return self.decide(intent)

    def record_response(self, response: str) -> None:
        """Record the assistant's response in the last turn."""
        turns = self._context_manager.get_last_n_turns(1)
        if turns:
            turns[0].assistant_message = response

    def __repr__(self) -> str:
        return (
            f"FlowController(state={self._state_machine.state.value})"
        )
