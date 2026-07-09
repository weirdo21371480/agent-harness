"""
Customer Service Agent Demo
============================
Demonstrates the Agent Harness Framework in an e-commerce customer service scenario.

Features demonstrated:
  - Multi-turn dialogue state machine (greeting → understanding → executing → responding)
  - Parallel task orchestration (order lookup + logistics tracking)
  - Intent classification with entity extraction
  - Short-term session memory for conversation context
  - Context window management and compression
  - Optional LLM integration (DeepSeek / OpenAI-compatible)

Usage:
    python examples/customer_service.py                        # Run with mock LLM
    python examples/customer_service.py --llm                  # Run with DeepSeek (set DEEPSEEK_API_KEY env var)
    python examples/customer_service.py --llm --model deepseek-chat --api-key sk-xxx
"""

import asyncio
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent_harness.core import (
    Agent,
    AgentStatus,
    Task,
    TaskPriority,
    Orchestrator,
    ExecutionContext,
)
from agent_harness.memory import (
    Memory,
    ShortTermMemory,
    WorkingMemory,
    EmbeddingEncoder,
)
from agent_harness.dialogue import (
    DialogueStateMachine,
    DialogueState,
    IntentClassifier,
    Intent,
    ContextManager,
    FlowController,
    Action,
    ActionType,
)
from agent_harness.llm import (
    OpenAICompatibleBackend,
    MockLLMBackend,
    LLMConfig,
)


# ---------------------------------------------------------------------------
# Custom Agents for customer service
# ---------------------------------------------------------------------------

class OrderLookupAgent(Agent):
    """Agent that looks up order information from a mock database."""

    def __init__(self):
        super().__init__(
            name="order_lookup",
            description="Looks up order details and status",
            capabilities=["order_status", "order_info", "track_order"],
        )
        # Mock order database
        self._orders = {
            "12345": {
                "order_id": "12345",
                "status": "Shipped",
                "items": ["Wireless Mouse", "USB-C Hub"],
                "total": "$49.98",
                "order_date": "2026-06-10",
                "estimated_delivery": "2026-06-16",
            },
            "67890": {
                "order_id": "67890",
                "status": "Processing",
                "items": ["Mechanical Keyboard"],
                "total": "$89.99",
                "order_date": "2026-06-13",
                "estimated_delivery": "2026-06-18",
            },
            "11111": {
                "order_id": "11111",
                "status": "Delivered",
                "items": ["Monitor Stand", "Desk Lamp"],
                "total": "$75.50",
                "order_date": "2026-06-01",
                "estimated_delivery": "2026-06-05",
            },
        }

    async def setup(self) -> None:
        self.status = AgentStatus.IDLE
        print(f"  [Agent] {self.name} initialized with {len(self._orders)} orders")

    async def execute(self, task: Task) -> dict:
        order_id = task.payload.get("entities", {}).get("order_id", "")
        if not order_id:
            # Try to extract from payload
            order_id = task.payload.get("order_id", "")

        if order_id and order_id in self._orders:
            order = self._orders[order_id]
            return {"found": True, "order": order}
        elif order_id:
            return {"found": False, "error": f"Order #{order_id} not found"}

        # Return recent orders if no specific ID
        return {"found": True, "recent_orders": list(self._orders.values())}

    async def cleanup(self) -> None:
        self.status = AgentStatus.SHUTDOWN


class LogisticsAgent(Agent):
    """Agent that tracks shipment and logistics information."""

    def __init__(self):
        super().__init__(
            name="logistics",
            description="Tracks shipment and delivery status",
            capabilities=["shipment", "tracking", "delivery_status", "logistics"],
        )
        self._tracking = {
            "12345": {
                "carrier": "SF Express",
                "tracking_number": "SF1234567890",
                "current_location": "Beijing Sorting Center",
                "status": "In Transit",
                "estimated_delivery": "2026-06-16",
                "history": [
                    {"date": "2026-06-10", "status": "Order Received"},
                    {"date": "2026-06-11", "status": "Picked Up"},
                    {"date": "2026-06-13", "status": "In Transit - Beijing"},
                ],
            }
        }

    async def setup(self) -> None:
        self.status = AgentStatus.IDLE
        print(f"  [Agent] {self.name} initialized with tracking data")

    async def execute(self, task: Task) -> dict:
        order_id = task.payload.get("order_id", "")
        if not order_id:
            order_id = task.payload.get("entities", {}).get("order_id", "")

        if order_id and order_id in self._tracking:
            return {"found": True, "tracking": self._tracking[order_id]}
        return {"found": False, "error": "No tracking information available"}

    async def cleanup(self) -> None:
        self.status = AgentStatus.SHUTDOWN


class RecommendationAgent(Agent):
    """Agent that provides product recommendations."""

    def __init__(self):
        super().__init__(
            name="recommendations",
            description="Provides product recommendations based on user preferences",
            capabilities=["product_info", "recommend", "suggest"],
        )

    async def setup(self) -> None:
        self.status = AgentStatus.IDLE

    async def execute(self, task: Task) -> dict:
        topic = task.payload.get("entities", {}).get("topic", "")
        return {
            "recommendations": [
                {"name": f"Popular {topic} - Model A", "price": "$29.99", "rating": 4.5},
                {"name": f"Premium {topic} - Model B", "price": "$59.99", "rating": 4.8},
                {"name": f"Budget {topic} - Model C", "price": "$14.99", "rating": 4.2},
            ]
        }

    async def cleanup(self) -> None:
        self.status = AgentStatus.SHUTDOWN


# ---------------------------------------------------------------------------
# Demo scenarios
# ---------------------------------------------------------------------------

class CustomerServiceDemo:
    """Runs the customer service demo with simulated conversations."""

    def __init__(self, llm=None):
        # Core infrastructure
        self.context = ExecutionContext(global_config={"app": "customer_service", "version": "1.0"})
        self.orchestrator = Orchestrator(context=self.context)

        # Memory system
        self.short_term = ShortTermMemory(max_size=50, ttl_seconds=600)
        self.working = WorkingMemory(max_size=15)

        # LLM backend (mock or real)
        self._llm = llm

        # Dialogue system
        self.state_machine = DialogueStateMachine()
        # Use embedding encoder for semantic intent matching (Layer 2)
        self._intent_encoder = EmbeddingEncoder()
        self.classifier = IntentClassifier(llm_backend=llm, embedding_encoder=self._intent_encoder)
        self.ctx_manager = ContextManager(max_window_turns=15, max_token_budget=3000, llm=llm)
        self.flow_controller = FlowController(
            state_machine=self.state_machine,
            context_manager=self.ctx_manager,
            working_memory=self.working,
            llm=llm,
        )

        # Register agents
        self.orchestrator.register_agent(OrderLookupAgent())
        self.orchestrator.register_agent(LogisticsAgent())
        self.orchestrator.register_agent(RecommendationAgent())

        # Conversation log for display
        self._conversation: list[tuple[str, str]] = []

        # Statistics
        self._tasks_executed = 0

        # Hooks
        self._setup_hooks()

    def _setup_hooks(self) -> None:
        """Register event hooks for observability."""

        @self.orchestrator.on("task_complete")
        def on_task_done(task, result):
            self._tasks_executed += 1
            print(f"\n  ✓ Task [{task.type}] completed: {str(result)[:100]}")

        @self.orchestrator.on("task_fail")
        def on_task_fail(task, error):
            print(f"\n  ✗ Task [{task.type}] failed: {error}")

        @self.state_machine.on_enter(DialogueState.EXECUTING)
        def on_executing(old, new):
            print(f"\n  🔄 State: {old.value} → {new.value}")

        @self.state_machine.on_enter(DialogueState.RESPONDING)
        def on_responding(old, new):
            print(f"  📝 State: {old.value} → {new.value}")

    async def process_message(self, user_message: str) -> str:
        """Process a single user message end-to-end.

        Pipeline:
        1. Classify intent
        2. Decide action via flow controller
        3. Execute action (run tasks via orchestrator)
        4. Generate response
        """
        print(f"\n{'='*60}")
        print(f"  User: {user_message}")
        print(f"{'='*60}")

        # Step 1: Classify intent (async — may call LLM for Layer 3)
        intent = await self.classifier.classify(user_message)
        print(f"  🎯 Intent: {intent.label}.{intent.sub_intent} "
              f"(confidence: {intent.confidence:.2f}, source: {intent.source})")
        if intent.entities:
            print(f"  📎 Entities: {intent.entities}")

        # Step 2: Decide action
        action = self.flow_controller.process_message(user_message, intent)
        print(f"  ⚡ Action: {action.type.value}")

        # Step 3: Execute action
        task_results = await self._execute_action(action, user_message, intent)

        # Step 4: Generate LLM-powered response
        response = await self.flow_controller.generate_response(action, task_results)

        # Step 5: Record response
        self.flow_controller.record_response(response)

        # Store in short-term memory
        mem = Memory(
            content=f"User: {user_message}\nAssistant: {response}",
            summary=f"Turn: {intent.label} - {user_message[:80]}",
            tags=[intent.label, "conversation"],
            importance=0.5 + 0.1 * (intent.confidence),
            source="customer_service",
        )
        await self.short_term.write(mem)

        self._conversation.append((user_message, response))
        return response

    async def _execute_action(
        self, action: Action, user_message: str, intent: Intent
    ) -> dict:
        """Execute the decided action. Returns task results for LLM response generation."""

        if action.type in (
            ActionType.GREET,
            ActionType.GENERATE_RESPONSE,
            ActionType.ASK_CLARIFY,
            ActionType.END_CONVERSATION,
        ):
            return None  # No task results; LLM generates response from context

        elif action.type == ActionType.EXECUTE_TASK:
            tasks = self._build_tasks(action, intent)

            if not tasks:
                return {"error": "No tasks generated for this intent"}

            print(f"  🚀 Dispatching {len(tasks)} task(s)...")
            results = await self.orchestrator.run(tasks)
            return results

        return None

    def _build_tasks(self, action: Action, intent: Intent) -> list[Task]:
        """Build task list based on the action and intent."""
        tasks = []
        order_id = intent.entities.get("order_id", "")

        # Determine task type from intent
        task_type = intent.sub_intent or intent.label

        if task_type in ("order_status", "inquire"):
            tasks.append(
                Task(
                    type="order_status",
                    payload={"order_id": order_id, "entities": intent.entities},
                    priority=TaskPriority.HIGH,
                    metadata={"user_intent": task_type},
                )
            )
            if order_id:
                tasks.append(
                    Task(
                        type="tracking",
                        payload={"order_id": order_id},
                        priority=TaskPriority.NORMAL,
                        dependencies={tasks[0].id},
                    )
                )

        elif task_type == "product_info":
            tasks.append(
                Task(
                    type="product_info",
                    payload={"entities": intent.entities, "topic": intent.entities.get("topic", "")},
                    priority=TaskPriority.NORMAL,
                )
            )

        elif task_type == "complain":
            tasks.append(
                Task(
                    type="order_status",
                    payload={"order_id": order_id, "entities": intent.entities},
                    priority=TaskPriority.HIGH,
                )
            )

        else:
            tasks.append(
                Task(
                    type=action.task_type or "order_status",
                    payload=action.task_payload,
                    priority=TaskPriority.NORMAL,
                )
            )

        return tasks

    def _format_response(
        self,
        action: Action,
        intent: Intent,
        results: dict,
        tasks: list[Task],
    ) -> str:
        """Format task results into a user-friendly response."""
        parts = []

        for task_id, result in results.items():
            if isinstance(result, dict) and "error" in result:
                parts.append(f"❌ {result['error']}")
                continue

            task = next((t for t in tasks if t.id == task_id), None)
            if task is None:
                continue

            if task.type == "order_status" and isinstance(result, dict):
                if result.get("found"):
                    if "order" in result:
                        order = result["order"]
                        parts.append(
                            f"📦 Order #{order['order_id']}\n"
                            f"   Status: {order['status']}\n"
                            f"   Items: {', '.join(order['items'])}\n"
                            f"   Total: {order['total']}\n"
                            f"   Estimated Delivery: {order['estimated_delivery']}"
                        )
                    elif "recent_orders" in result:
                        parts.append("Here are your recent orders:")
                        for order in result["recent_orders"]:
                            parts.append(
                                f"  • #{order['order_id']}: {order['status']} - {order['total']}"
                            )

            elif task.type == "tracking" and isinstance(result, dict):
                if result.get("found"):
                    t = result["tracking"]
                    parts.append(
                        f"🚚 Tracking: {t['carrier']} - {t['tracking_number']}\n"
                        f"   Status: {t['status']}\n"
                        f"   Location: {t['current_location']}\n"
                        f"   ETA: {t['estimated_delivery']}"
                    )

            elif task.type == "product_info" and isinstance(result, dict):
                if "recommendations" in result:
                    parts.append("Here are some recommendations:")
                    for rec in result["recommendations"]:
                        parts.append(
                            f"  • {rec['name']} - {rec['price']} (⭐{rec['rating']})"
                        )

        if not parts:
            return action.response_template or "I've processed your request."

        return "\n\n".join(parts)

    def print_summary(self) -> None:
        """Print a summary of the demo session."""
        print(f"\n{'='*60}")
        print(f"  Demo Summary")
        print(f"{'='*60}")
        print(f"  Total turns: {len(self._conversation)}")
        print(f"  Tasks executed: {self._tasks_executed}")
        print(f"  Orchestrator stats: {self.orchestrator.stats}")
        print(f"  Context window: {self.ctx_manager.active_turns} turns "
              f"(~{self.ctx_manager.token_usage} tokens)")
        print(f"  Short-term memories: {len(self.short_term)}")
        print(f"  Working memories: {self.working.size}")
        print(f"  Final state: {self.state_machine.state.value}")


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

async def run_demo(llm=None):
    """Run the customer service demo with a simulated conversation."""

    backend_name = llm.config.model if llm else "mock (no LLM)"
    print("=" * 60)
    print("  🏪 Customer Service Agent Demo")
    print(f"  Agent Harness Framework v0.1.0  |  LLM: {backend_name}")
    print("=" * 60)

    demo = CustomerServiceDemo(llm=llm)

    # Simulated conversation covering different scenarios
    conversations = [
        # Scenario 1: Greeting and order inquiry
        "Hello! I need help with my order.",
        "I want to check the status of my order #12345.",
        "That's great, thanks! Can you also tell me about your wireless products?",

        # Scenario 2: Complaint handling
        "I'm not happy with the delay on my order #67890. This is frustrating!",

        # Scenario 3: Clarification and follow-up
        "Actually, can you explain what 'Processing' means for my order?",

        # Scenario 4: Wrapping up
        "OK, I understand now. Thanks for your help!",
        "Goodbye!",
    ]

    for msg in conversations:
        response = await demo.process_message(msg)

        # Display response cleanly
        print(f"\n  🤖 Assistant:")
        for line in response.split("\n"):
            print(f"     {line}")

        await asyncio.sleep(0.3)  # Small pause for readability

    # If LLM is available, also do smart summarization
    if llm:
        print(f"\n  📝 Generating LLM summary of compressed context...")
        summary = await demo.ctx_manager.summarize_with_llm()
        if summary:
            print(f"     {summary[:300]}")

    demo.print_summary()
    print("\n  ✅ Demo completed successfully!")


def _build_llm(args: list[str]):
    """Parse CLI args to build an LLM backend."""
    if "--llm" not in args:
        return None

    api_key = None
    model = "deepseek-chat"
    base_url = "https://api.deepseek.com"

    for i, arg in enumerate(args):
        if arg == "--api-key" and i + 1 < len(args):
            api_key = args[i + 1]
        elif arg == "--model" and i + 1 < len(args):
            model = args[i + 1]
        elif arg == "--base-url" and i + 1 < len(args):
            base_url = args[i + 1]

    if not api_key:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("  ⚠️  No API key found. Set DEEPSEEK_API_KEY env var or pass --api-key.")
        print("  ℹ️  Falling back to mock LLM.")
        return None

    print(f"  🔗 Connecting to {base_url} with model {model}...")
    return OpenAICompatibleBackend(
        api_key=api_key,
        config=LLMConfig(model=model, temperature=0.7, max_tokens=2048),
        base_url=base_url,
    )


if __name__ == "__main__":
    llm = _build_llm(sys.argv)
    asyncio.run(run_demo(llm=llm))
