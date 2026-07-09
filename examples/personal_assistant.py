"""
Personal Assistant Agent Demo
==============================
Demonstrates the Agent Harness Framework as a personal assistant with:

Features demonstrated:
  - Cross-session persistent memory (remembers user across "sessions")
  - Memory lifecycle: creation → active → decay → consolidation → archival
  - Semantic search with real sentence-transformer embeddings (all-MiniLM-L6-v2)
  - Context compression for long conversations
  - Working memory for active task context
  - Long-term memory with JSON persistence

Usage:
    python examples/personal_assistant.py
    python examples/personal_assistant.py --clean   # Start fresh
"""

import asyncio
import sys
import os
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta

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
    LongTermMemory,
    WorkingMemory,
    EmbeddingRetriever,
    EmbeddingEncoder,
    LifecycleManager,
)
from agent_harness.dialogue import (
    DialogueStateMachine,
    DialogueState,
    IntentClassifier,
    ContextManager,
    FlowController,
    ActionType,
)


# ---------------------------------------------------------------------------
# Custom Agents
# ---------------------------------------------------------------------------

class ScheduleAgent(Agent):
    """Manages user schedule: tasks, reminders, calendar events."""

    def __init__(self):
        super().__init__(
            name="schedule",
            description="Manages personal schedule, tasks, and reminders",
            capabilities=["schedule", "reminder", "calendar", "todo", "task"],
        )

    async def setup(self) -> None:
        self.status = AgentStatus.IDLE
        self._reminders: list[dict] = []

    async def execute(self, task: Task) -> dict:
        action = task.payload.get("action", "list")
        entities = task.payload.get("entities", {})

        if action == "add" or entities.get("date"):
            reminder = {
                "title": task.payload.get("title", entities.get("topic", "Untitled")),
                "date": entities.get("date", str(datetime.now().date())),
                "created": datetime.now().isoformat(),
            }
            self._reminders.append(reminder)
            return {"action": "added", "reminder": reminder, "total": len(self._reminders)}

        elif action == "list":
            return {"action": "list", "reminders": self._reminders, "total": len(self._reminders)}

        return {"action": "list", "reminders": self._reminders, "total": len(self._reminders)}

    async def cleanup(self) -> None:
        self.status = AgentStatus.SHUTDOWN


class KnowledgeAgent(Agent):
    """Looks up information and answers questions."""

    def __init__(self):
        super().__init__(
            name="knowledge",
            description="Answers questions using a knowledge base",
            capabilities=["inquire", "question", "knowledge", "info"],
        )
        self._knowledge = {
            "machine learning": "Machine Learning is a subset of AI that enables systems to learn from data without explicit programming.",
            "python": "Python is a high-level programming language known for its readability and extensive ecosystem.",
            "agent": "An AI Agent is an autonomous system that perceives its environment and takes actions to achieve goals.",
        }

    async def setup(self) -> None:
        self.status = AgentStatus.IDLE

    async def execute(self, task: Task) -> dict:
        query = task.payload.get("entities", {}).get("topic", task.payload.get("query", ""))
        query_lower = query.lower()

        for key, answer in self._knowledge.items():
            if key in query_lower:
                return {"found": True, "topic": key, "answer": answer}

        return {"found": False, "topic": query, "answer": "I don't have information on that topic yet."}

    async def cleanup(self) -> None:
        self.status = AgentStatus.SHUTDOWN


# ---------------------------------------------------------------------------
# Demo class
# ---------------------------------------------------------------------------

class PersonalAssistantDemo:
    """Runs the personal assistant demo with cross-session memory."""

    def __init__(self, data_dir: str = "./memory_data", clean: bool = False):
        if clean and os.path.exists(data_dir):
            shutil.rmtree(data_dir)
            print(f"  🧹 Cleaned previous memory data at {data_dir}")

        # Core
        self.context = ExecutionContext(global_config={"app": "personal_assistant"})
        self.orchestrator = Orchestrator(context=self.context)

        # Memory - Three-tier architecture
        self.short_term = ShortTermMemory(max_size=50, ttl_seconds=1800)
        self.long_term = LongTermMemory(data_dir=data_dir)
        self.working = WorkingMemory(max_size=20)

        # Semantic retrieval with real embeddings
        self.encoder = EmbeddingEncoder()                      # ← 384-dim neural embeddings
        self.retriever = EmbeddingRetriever(self.encoder)

        # Lifecycle manager
        self.lifecycle = LifecycleManager(
            long_term=self.long_term,
            short_term=self.short_term,
            decay_rate=0.05,
            archive_threshold=0.05,
            consolidation_similarity=0.6,
        )

        # Dialogue
        self.state_machine = DialogueStateMachine()
        self.classifier = IntentClassifier()
        self.ctx_manager = ContextManager(max_window_turns=10, max_token_budget=2000)
        self.flow_controller = FlowController(
            state_machine=self.state_machine,
            context_manager=self.ctx_manager,
            working_memory=self.working,
        )

        # Agents
        self.orchestrator.register_agent(ScheduleAgent())
        self.orchestrator.register_agent(KnowledgeAgent())

        self._conversation: list[tuple[str, str]] = []

        self._setup_hooks()

    def _setup_hooks(self) -> None:
        @self.orchestrator.on("task_complete")
        def on_done(task, result):
            pass  # Quiet during demo

        @self.state_machine.on_enter(DialogueState.EXECUTING)
        def on_exec(old, new):
            print(f"  ⚙️  Executing...")

    async def start_session(self, session_name: str) -> None:
        """Start a new conversation session."""
        print(f"\n{'='*60}")
        print(f"  📅 Session: {session_name}")
        print(f"{'='*60}")

        self.state_machine.start()
        self.ctx_manager.clear()
        await self.working.clear()

        # Load relevant long-term memories into working memory
        await self._load_working_memory()

    async def process_message(self, user_message: str) -> str:
        """Process a user message with full dialogue pipeline."""
        print(f"\n  👤 User: {user_message}")

        # 1. Intent classification
        intent = await self.classifier.classify(user_message)
        print(f"  🎯 Intent: {intent.label}.{intent.sub_intent} "
              f"(conf={intent.confidence:.1f})")

        # 2. Search memory for relevant context
        relevant = await self._search_memories(user_message)
        if relevant:
            print(f"  💾 Found {len(relevant)} relevant memories")
            for mem, score in relevant[:3]:
                print(f"     • {mem.summary[:80]}... (score={score:.3f})")
                await self.working.add(mem, relevance_score=score)

        # 3. Decide action
        action = self.flow_controller.process_message(user_message, intent)
        print(f"  ⚡ Action: {action.type.value}")

        # 4. Execute
        response = await self._execute_action(action, intent)

        # 5. Record
        self.flow_controller.record_response(response)
        self._conversation.append((user_message, response))

        # 6. Store in memory
        await self._store_memory(user_message, response, intent)

        return response

    async def _search_memories(
        self, query: str
    ) -> list[tuple[Memory, float]]:
        """Search both short-term and long-term memory."""
        # Get all available memories
        all_memories = []

        # From long-term
        ltm_results = await self.long_term.search(query, top_k=20)
        all_memories.extend(ltm_results)

        # From short-term
        stm_results = await self.short_term.search(query, top_k=10)
        # Deduplicate by ID
        ltm_ids = {m.id for m in ltm_results}
        for mem in stm_results:
            if mem.id not in ltm_ids:
                all_memories.append(mem)

        # Semantic search (using stored embedding vectors)
        if all_memories:
            # Encode any memories that don't have embeddings yet (backward compat)
            await self.retriever.encode_memories(all_memories)
            return await self.retriever.hybrid_search(
                query, all_memories, top_k=5, semantic_weight=0.7
            )

        return []

    async def _store_memory(
        self, user_message: str, response: str, intent
    ) -> None:
        """Store a conversation turn in both short-term and long-term memory."""
        mem = Memory(
            content=f"User: {user_message}\nAssistant: {response}",
            summary=f"{intent.label}: {user_message[:100]}",
            tags=[intent.label, intent.sub_intent, "conversation"],
            importance=0.3 + 0.2 * intent.confidence,
            source="personal_assistant",
            metadata={
                "intent": intent.label,
                "sub_intent": intent.sub_intent,
                "entities": intent.entities,
            },
        )

        # ★ Encode embedding BEFORE writing (so the vector is persisted)
        await self.retriever.encode_memory(mem)

        # Write to both stores (embedding is serialized with the Memory)
        await self.short_term.write(mem)
        await self.long_term.write(mem)

    async def _load_working_memory(self) -> None:
        """Load relevant long-term memories into working memory."""
        # Load high-importance memories
        important = await self.long_term.search(
            "", top_k=10, min_importance=0.3
        )

        # ★ Encode any memories that don't have embeddings yet
        # (e.g., old data from before the embedding system was added)
        await self.retriever.encode_memories(important)

        for mem in important:
            await self.working.add(mem, relevance_score=mem.importance)

        if important:
            print(f"  📂 Loaded {len(important)} memories from long-term storage")

    async def _execute_action(self, action, intent) -> str:
        """Execute the decided action."""
        if action.type in (ActionType.GREET, ActionType.GENERATE_RESPONSE):
            return action.response_template

        elif action.type == ActionType.ASK_CLARIFY:
            return action.response_template

        elif action.type == ActionType.END_CONVERSATION:
            return action.response_template

        elif action.type == ActionType.EXECUTE_TASK:
            tasks = self._build_tasks(action, intent)
            if not tasks:
                return "Let me think about how to help with that."

            results = await self.orchestrator.run(tasks)
            return self._format_response(results, tasks)

        return "How can I help you?"

    def _build_tasks(self, action, intent) -> list[Task]:
        """Build tasks from intent."""
        tasks = []
        if intent.sub_intent == "schedule":
            tasks.append(
                Task(
                    type="schedule",
                    payload={
                        "action": "add",
                        "title": intent.entities.get("topic", "Reminder"),
                        "entities": intent.entities,
                    },
                    priority=TaskPriority.HIGH,
                )
            )
        elif intent.sub_intent == "product_info":
            tasks.append(
                Task(
                    type="inquire",
                    payload={"entities": intent.entities, "query": intent.entities.get("topic", "")},
                    priority=TaskPriority.NORMAL,
                )
            )
        else:
            tasks.append(
                Task(
                    type=action.task_type or "inquire",
                    payload=action.task_payload,
                    priority=TaskPriority.NORMAL,
                )
            )
        return tasks

    def _format_response(self, results: dict, tasks: list[Task]) -> str:
        """Format task results."""
        parts = []
        for task_id, result in results.items():
            if isinstance(result, dict):
                if result.get("action") == "added":
                    r = result["reminder"]
                    parts.append(f"✅ Added reminder: '{r['title']}' for {r['date']}")
                elif result.get("action") == "list":
                    if result["reminders"]:
                        parts.append("Your reminders:")
                        for r in result["reminders"]:
                            parts.append(f"  • {r['title']} ({r['date']})")
                    else:
                        parts.append("You have no reminders.")
                elif result.get("found"):
                    parts.append(f"📖 {result['answer']}")
                elif "error" in result:
                    parts.append(f"❌ {result['error']}")
        return "\n".join(parts) if parts else "Done!"

    async def run_maintenance(self) -> dict:
        """Run memory lifecycle maintenance."""
        print(f"\n  🔧 Running memory maintenance...")
        stats = await self.lifecycle.run_maintenance()
        print(f"  📊 Maintenance results: decayed={stats['decayed']}, "
              f"consolidated={stats['consolidated']}, "
              f"archived={stats['archived']}, "
              f"promoted={stats['promoted']}")
        return stats

    def print_memory_state(self) -> None:
        """Show current memory system state."""
        print(f"\n  💾 Memory State:")
        print(f"     Short-term: {len(self.short_term)} entries")
        print(f"     Long-term:  {self.long_term.size} entries")
        print(f"     Working:    {self.working.size}/{20}")
        print(f"     Context:    {self.ctx_manager.active_turns} turns, "
              f"~{self.ctx_manager.token_usage} tokens")


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

async def run_demo(clean: bool = False):
    """Run the personal assistant demo simulating two sessions."""

    print("=" * 60)
    print("  🤖 Personal Assistant Agent Demo")
    print("  Cross-Session Memory + Lifecycle Management")
    print("=" * 60)

    demo = PersonalAssistantDemo(clean=clean)

    # ===== Session 1: First meeting =====
    await demo.start_session("Session 1 - First Meeting")

    session1_messages = [
        "Hi! I'm Alex, nice to meet you.",
        "I have a meeting about Machine Learning on 2026-06-20. Remind me!",
        "Can you tell me about Python programming?",
        "Also remind me to buy groceries on 2026-06-15.",
        "I prefer dark mode and short responses by the way.",
        "That's all for now, bye!",
    ]

    for msg in session1_messages:
        response = await demo.process_message(msg)
        print(f"  🤖 Assistant: {response[:200]}")
        await asyncio.sleep(0.2)

    demo.print_memory_state()

    # Run maintenance to process memories
    await demo.run_maintenance()

    # ===== Session 2: Return visit (demonstrates memory) =====
    print(f"\n\n  ⏰ Time passes... (simulating next day)")
    print(f"  📝 Memories should persist across sessions\n")

    # Simulate time passing by tweaking memory ages (demo purposes)
    for mem_id in list(demo.long_term._memories.keys()):
        mem = demo.long_term._memories[mem_id]
        mem.last_accessed = datetime.now() - timedelta(days=1, hours=5)
        mem.decay(0.05)  # slight decay

    await demo.start_session("Session 2 - Return Visit")

    session2_messages = [
        "Hey again! Do you remember me?",
        "What reminders do I have coming up?",
        "Tell me more about AI agents.",
        "Can you remember my preferences from last time?",
        "Great, thanks! Goodbye!",
    ]

    for msg in session2_messages:
        response = await demo.process_message(msg)
        print(f"  🤖 Assistant: {response[:200]}")
        await asyncio.sleep(0.2)

    demo.print_memory_state()

    # Final maintenance
    await demo.run_maintenance()

    print(f"\n{'='*60}")
    print(f"  🏁 Long-term memories persisted: {demo.long_term.size}")
    print(f"  📁 Memory file: {demo.long_term._json_path}")
    print(f"  ✅ Demo completed!")
    print(f"{'='*60}")


if __name__ == "__main__":
    clean = "--clean" in sys.argv
    asyncio.run(run_demo(clean=clean))
