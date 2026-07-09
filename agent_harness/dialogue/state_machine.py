"""Dialogue state machine for multi-turn conversation flow control.

Models conversation as a finite state machine where:
- States represent the current phase of the conversation
- Transitions are triggered by classified intents
- Each state has entry/exit hooks for side effects
- A history stack allows backtracking
"""

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class DialogueState(StrEnum):
    """Conversation states in the dialogue lifecycle."""

    IDLE = "idle"                      # No active conversation
    GREETING = "greeting"              # Initial greeting phase
    UNDERSTANDING = "understanding"    # Analyzing user intent
    CLARIFYING = "clarifying"          # Asking follow-up questions
    EXECUTING = "executing"            # Performing agent tasks
    RESPONDING = "responding"          # Formulating response
    CONFIRMING = "confirming"          # Confirming action with user
    FAREWELL = "farewell"              # Ending the conversation


# Intent names used as transition triggers
INTENT_GREET = "greet"
INTENT_INQUIRE = "inquire"
INTENT_COMPLAIN = "complain"
INTENT_CONFIRM = "confirm"
INTENT_DENY = "deny"
INTENT_CLARIFY = "clarify"
INTENT_FAREWELL = "farewell"
INTENT_HELP = "help"
INTENT_UNKNOWN = "unknown"


@dataclass
class StateTransition:
    """Records a state transition for history tracking."""

    from_state: DialogueState
    to_state: DialogueState
    intent: str
    metadata: dict = field(default_factory=dict)


class DialogueStateMachine:
    """Finite state machine for dialogue flow control.

    Manages the conversation lifecycle with well-defined state transitions.
    Supports state entry/exit hooks and a history stack for backtracking.

    Default transition table:
        IDLE        + greet     → GREETING
        GREETING    + inquire   → UNDERSTANDING
        GREETING    + help      → UNDERSTANDING
        UNDERSTANDING + inquire → EXECUTING
        UNDERSTANDING + complain → EXECUTING
        UNDERSTANDING + clarify  → CLARIFYING
        UNDERSTANDING + unknown  → CLARIFYING
        CLARIFYING  + inquire   → UNDERSTANDING
        CLARIFYING  + clarify   → CLARIFYING
        EXECUTING   + confirm   → CONFIRMING
        EXECUTING   + inquire   → EXECUTING
        EXECUTING   + unknown   → CLARIFYING
        CONFIRMING  + confirm   → RESPONDING
        CONFIRMING  + deny      → CLARIFYING
        RESPONDING  + inquire   → UNDERSTANDING
        RESPONDING  + farewell  → FAREWELL
        RESPONDING  + complain  → EXECUTING
        FAREWELL    + *         → IDLE
        *           + greet     → GREETING
        *           + farewell  → FAREWELL

    Usage:
        sm = DialogueStateMachine()
        sm.start()
        assert sm.state == DialogueState.IDLE

        sm.transition(INTENT_GREET)
        assert sm.state == DialogueState.GREETING

        sm.transition(INTENT_INQUIRE)
        assert sm.state == DialogueState.UNDERSTANDING
    """

    # Default transition table: (current_state, intent) → next_state
    DEFAULT_TRANSITIONS: dict[tuple[DialogueState, str], DialogueState] = {
        # Initial engagement
        (DialogueState.IDLE, INTENT_GREET): DialogueState.GREETING,
        (DialogueState.IDLE, INTENT_INQUIRE): DialogueState.UNDERSTANDING,
        (DialogueState.IDLE, INTENT_HELP): DialogueState.UNDERSTANDING,

        # Greeting → understanding the need
        (DialogueState.GREETING, INTENT_INQUIRE): DialogueState.UNDERSTANDING,
        (DialogueState.GREETING, INTENT_COMPLAIN): DialogueState.UNDERSTANDING,
        (DialogueState.GREETING, INTENT_HELP): DialogueState.UNDERSTANDING,
        (DialogueState.GREETING, INTENT_CLARIFY): DialogueState.CLARIFYING,
        (DialogueState.GREETING, INTENT_FAREWELL): DialogueState.FAREWELL,

        # Understanding → acting or clarifying
        (DialogueState.UNDERSTANDING, INTENT_INQUIRE): DialogueState.EXECUTING,
        (DialogueState.UNDERSTANDING, INTENT_COMPLAIN): DialogueState.EXECUTING,
        (DialogueState.UNDERSTANDING, INTENT_CONFIRM): DialogueState.EXECUTING,
        (DialogueState.UNDERSTANDING, INTENT_CLARIFY): DialogueState.CLARIFYING,
        (DialogueState.UNDERSTANDING, INTENT_UNKNOWN): DialogueState.CLARIFYING,

        # Clarifying → back to understanding
        (DialogueState.CLARIFYING, INTENT_INQUIRE): DialogueState.UNDERSTANDING,
        (DialogueState.CLARIFYING, INTENT_CONFIRM): DialogueState.UNDERSTANDING,
        (DialogueState.CLARIFYING, INTENT_DENY): DialogueState.UNDERSTANDING,
        (DialogueState.CLARIFYING, INTENT_CLARIFY): DialogueState.CLARIFYING,
        (DialogueState.CLARIFYING, INTENT_FAREWELL): DialogueState.FAREWELL,

        # Executing → confirming results or continuing
        (DialogueState.EXECUTING, INTENT_CONFIRM): DialogueState.CONFIRMING,
        (DialogueState.EXECUTING, INTENT_DENY): DialogueState.CLARIFYING,
        (DialogueState.EXECUTING, INTENT_INQUIRE): DialogueState.EXECUTING,
        (DialogueState.EXECUTING, INTENT_UNKNOWN): DialogueState.CLARIFYING,
        (DialogueState.EXECUTING, INTENT_FAREWELL): DialogueState.FAREWELL,

        # Confirming → respond or re-clarify
        (DialogueState.CONFIRMING, INTENT_CONFIRM): DialogueState.RESPONDING,
        (DialogueState.CONFIRMING, INTENT_DENY): DialogueState.CLARIFYING,

        # Responding → next turn or end
        (DialogueState.RESPONDING, INTENT_INQUIRE): DialogueState.UNDERSTANDING,
        (DialogueState.RESPONDING, INTENT_COMPLAIN): DialogueState.UNDERSTANDING,
        (DialogueState.RESPONDING, INTENT_CONFIRM): DialogueState.RESPONDING,
        (DialogueState.RESPONDING, INTENT_FAREWELL): DialogueState.FAREWELL,
        (DialogueState.RESPONDING, INTENT_HELP): DialogueState.UNDERSTANDING,

        # Universal transitions
        (DialogueState.FAREWELL, INTENT_GREET): DialogueState.GREETING,
        (DialogueState.FAREWELL, INTENT_INQUIRE): DialogueState.UNDERSTANDING,
    }

    def __init__(
        self,
        transitions: Optional[dict] = None,
        initial_state: DialogueState = DialogueState.IDLE,
    ):
        self._transitions = dict(self.DEFAULT_TRANSITIONS)
        if transitions:
            self._transitions.update(transitions)

        self._state: DialogueState = initial_state
        self._history: deque[StateTransition] = deque(maxlen=100)
        self._state_stack: list[DialogueState] = []

        # State hooks: on_enter[state] = [callbacks], on_exit[state] = [callbacks]
        self._on_enter: dict[DialogueState, list[Callable]] = {}
        self._on_exit: dict[DialogueState, list[Callable]] = {}

    # ---- State property ----

    @property
    def state(self) -> DialogueState:
        return self._state

    @property
    def history(self) -> list[StateTransition]:
        return list(self._history)

    # ---- Transition logic ----

    def transition(self, intent: str, **metadata) -> DialogueState:
        """Attempt to transition based on the given intent.

        Args:
            intent: The classified intent name.
            **metadata: Extra data to store with the transition record.

        Returns:
            The new state after transition.

        If no transition is defined for the current state+intent pair,
        the state remains unchanged.
        """
        key = (self._state, intent)

        next_state = self._transitions.get(key)

        if next_state is None:
            # Try universal transitions (any state → next)
            # Check if intent is a universal trigger
            if intent == INTENT_FAREWELL:
                next_state = DialogueState.FAREWELL
            elif intent == INTENT_GREET:
                next_state = DialogueState.GREETING
            else:
                logger.debug(
                    "No transition for (%s, %s), staying in %s",
                    self._state.value,
                    intent,
                    self._state.value,
                )
                return self._state

        return self._do_transition(next_state, intent, **metadata)

    def force_transition(self, target: DialogueState, reason: str = "forced") -> None:
        """Force the state machine to a specific state (bypasses transition table)."""
        self._do_transition(target, "forced", reason=reason)

    def _do_transition(
        self, next_state: DialogueState, intent: str, **metadata
    ) -> DialogueState:
        """Execute a state transition with hooks and history recording."""
        if next_state == self._state:
            return self._state

        old_state = self._state

        # Exit hook
        self._run_hooks(self._on_exit.get(old_state, []), old_state, next_state)

        # Record transition
        transition = StateTransition(
            from_state=old_state,
            to_state=next_state,
            intent=intent,
            metadata=metadata,
        )
        self._history.append(transition)

        # Push old state for potential backtrack
        self._state_stack.append(old_state)

        # Change state
        self._state = next_state

        # Entry hook
        self._run_hooks(self._on_enter.get(next_state, []), old_state, next_state)

        logger.debug(
            "State transition: %s → %s (intent=%s)",
            old_state.value,
            next_state.value,
            intent,
        )
        return next_state

    # ---- Backtracking ----

    def backtrack(self) -> Optional[DialogueState]:
        """Return to the previous state if possible."""
        if not self._state_stack:
            return None
        prev = self._state_stack.pop()
        self._state = prev
        return prev

    # ---- Hooks ----

    def on_enter(self, state: DialogueState):
        """Decorator: register a callback for state entry.

        Usage:
            @sm.on_enter(DialogueState.EXECUTING)
            def start_work(old_state, new_state):
                print(f"Entering execution from {old_state}")
        """
        def decorator(fn):
            self._on_enter.setdefault(state, []).append(fn)
            return fn
        return decorator

    def on_exit(self, state: DialogueState):
        """Decorator: register a callback for state exit."""
        def decorator(fn):
            self._on_exit.setdefault(state, []).append(fn)
            return fn
        return decorator

    def _run_hooks(
        self,
        hooks: list[Callable],
        old_state: DialogueState,
        new_state: DialogueState,
    ) -> None:
        for hook in hooks:
            try:
                hook(old_state, new_state)
            except Exception as e:
                logger.error("State hook error: %s", e)

    # ---- Lifecycle ----

    def start(self) -> None:
        """Initialize or reset the state machine."""
        self._state = DialogueState.IDLE
        self._history.clear()
        self._state_stack.clear()

    def reset(self) -> None:
        """Full reset including hooks."""
        self.start()
        self._on_enter.clear()
        self._on_exit.clear()

    def __repr__(self) -> str:
        return f"DialogueStateMachine(state={self._state.value}, history={len(self._history)})"
