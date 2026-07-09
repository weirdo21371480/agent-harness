# Agent Harness Framework

A comprehensive AI Agent runtime framework. Think of it as the "spinal cord and nervous system" for LLM-based agents — it handles scheduling, memory, and conversation flow so agents can focus on execution.

## Architecture Overview

```
                              User Message
                                   │
    ┌──────────────────────────────┼──────────────────────────────┐
    │                              ▼                              │
    │  ┌──────────────────────────────────────────────┐          │
    │  │          IntentClassifier (3-layer)           │          │
    │  │  Layer 1: Rule matching          (0ms)       │          │
    │  │  Layer 2: Embedding similarity   (~10ms)     │ ← shared │
    │  │  Layer 3: DeepSeek LLM           (~500ms)    │   model  │
    │  └──────────────────┬───────────────────────────┘          │
    │                     │                                      │
    │                     ▼                                      │
    │  ┌──────────────────────────────────────────────┐          │
    │  │          Memory Search                        │          │
    │  │  ShortTerm + LongTerm → TF-IDF filter        │          │
    │  │  → Embedding cosine similarity → top 5       │──────────┤
    │  └──────────────────┬───────────────────────────┘          │
    │                     │                                      │
    │                     ▼                                      │
    │  ┌──────────────────────────────────────────────┐          │
    │  │          Dialogue State Machine (8 states)    │          │
    │  │  (IDLE → GREETING → UNDERSTANDING →          │          │
    │  │   EXECUTING → CONFIRMING → RESPONDING →      │          │
    │  │   FAREWELL)                                   │          │
    │  └──────────────────┬───────────────────────────┘          │
    │                     │                                      │
    │                     ▼                                      │
    │  ┌──────────────────────────────────────────────┐          │
    │  │          FlowController                       │          │
    │  │  (state, intent) → Action                    │          │
    │  │  EXECUTE_TASK / ASK_CLARIFY / GREET / END    │          │
    │  └──────────────────┬───────────────────────────┘          │
    │                     │                                      │
    │           ┌─────────┴──────────┐                           │
    │           ▼                    ▼                           │
    │  EXECUTE_TASK           GENERATE_RESPONSE                  │
    │       │                      │                            │
    │       ▼                      │                            │
    │  ┌──────────────────┐        │                            │
    │  │   Orchestrator   │        │                            │
    │  │  Kahn DAG sort   │        │                            │
    │  │  Agent dispatch  │        │                            │
    │  │  Parallel exec   │        │                            │
    │  │  Retry/DeadLetter│        │                            │
    │  └────────┬─────────┘        │                            │
    │           │                  │                            │
    │           ▼                  ▼                            │
    │  Agent results (JSON)    Context + Memory                 │
    │           │                  │                            │
    │           └────────┬─────────┘                            │
    │                    ▼                                      │
    │  ┌──────────────────────────────────────────────┐          │
    │  │          DeepSeek LLM                         │          │
    │  │  JSON task results → natural language        │──────────┤
    │  └──────────────────┬───────────────────────────┘          │
    │                     │                                      │
    │                     ▼                                      │
    │  ┌──────────────────────────────────────────────┐          │
    │  │          Memory Storage                       │          │
    │  │  encode(text) → embedding →                  │          │
    │  │  ShortTerm (memory, TTL 30min) +             │          │
    │  │  LongTerm (JSON + SQLite, permanent)         │          │
    │  └──────────────────────────────────────────────┘          │
    │                                                            │
    │   all-MiniLM-L6-v2  — shared embedding model —            │
    └────────────────────────────────────────────────────────────┘
```

---

## Full Workflow — Single Message Processing

Each user message goes through **10 steps** in `process_message()`:

```
① 用户输入: "I want to check my order #12345"

② Intent Classification (3-layer cascade)
   ├─ Layer 1 — Rule matching: "check my order" → inquire.order_status, conf=0.85
   │   25 predefined patterns, keyword boundary-aware matching, 0ms
   ├─ Layer 2 — Embedding similarity: encode msg → cosine vs 40+ template vectors → conf=0.76
   │   all-MiniLM-L6-v2, ~10ms, catches "not happy with delay" as inquire not complain
   └─ Layer 3 — DeepSeek LLM: JSON classification prompt, only when L1+L2 fail
       ~500ms, used for truly ambiguous inputs

③ Memory Search (_search_memories)
   ├─ LongTermMemory.search(query): keyword pre-filter via SQLite tags/importance index
   ├─ ShortTermMemory.search(query): in-memory keyword scan
   ├─ Combine candidates, encode all with EmbeddingEncoder
   └─ Cosine similarity ranking → load top 5 into WorkingMemory

④ State Transition (DialogueStateMachine)
   Current state + intent → next state via transition table
   GREETING + inquire → UNDERSTANDING
   Triggers on_exit/on_enter hooks (for logging, side effects)

⑤ Flow Decision (FlowController)
   Each (state, intent) pair has explicit handler
   _decide_understanding(inquire) → Action(type=EXECUTE_TASK, task_type="order_status")

⑥ Task Construction (_build_tasks)
   Task_A: type="order_status", payload={order_id:"12345"}, priority=HIGH
   Task_B: type="tracking",   payload={order_id:"12345"}, priority=NORMAL
           dependencies={Task_A.id}  ← 数据依赖声明

⑦ DAG Orchestration (Orchestrator.run)
   ├─ Kahn's topological sort: in_degree(A)=0, in_degree(B)=1
   │   → Level 0: [A], Level 1: [B]
   ├─ Level 0: asyncio.gather → get_agent_for_task → OrderLookupAgent.execute()
   │   → {"found":true, "order":{order_id, status:"Shipped", items, total}}
   ├─ Level 1: wait_for_dependencies(A completed) → LogisticsAgent.execute()
   │   → {"found":true, "tracking":{carrier, tracking_number, location, history}}
   └─ Return: {task_id_A: result_A, task_id_B: result_B}

⑧ LLM Response Generation (FlowController.generate_response)
   System prompt: "Current phase: 'understanding'. Summarize task results clearly."
   User context: "Recent conversation: ... Task results: {JSON} ..."
   DeepSeek chat() → natural language reply with formatting, emoji, structure

⑨ Memory Storage (_store_memory)
   ├─ EmbeddingEncoder.encode(summary + content) → 384-dim vector
   ├─ ShortTermMemory.write(mem)   ← in-memory OrderedDict, TTL 30min
   └─ LongTermMemory.write(mem)    ← JSON file + SQLite index, permanent

⑩ Return response to user
```

---

## Component Details

### 1. Intent Classification — intent.py

**3-layer cascade**, each layer has a distinct role:

| Layer | Method | Speed | Accuracy | When used |
|-------|--------|-------|----------|-----------|
| Layer 1 | Keyword + regex patterns | 0ms | High precision | ~80% of inputs |
| Layer 2 | Embedding cosine similarity | ~10ms | High recall | Layer 1 missed, catches synonyms |
| Layer 3 | DeepSeek LLM classify | ~500ms | Highest | Both L1+L2 failed |

**Keyword boundary detection**: Short keywords (≤5 chars) use regex `\bword\b` to avoid false matches like "no" hitting inside "another".

**Entity extraction** runs in parallel with intent classification: order IDs, emails, dates, amounts.

### 2. Dialogue State Machine — state_machine.py

8 states, ~30 transition rules in a `{(state, intent): next_state}` table:

```
IDLE → GREETING → UNDERSTANDING → EXECUTING → CONFIRMING → RESPONDING → FAREWELL
                   ↑       ↑          ↑  ↓         ↓                         │
                   └───────┴── CLARIFYING ←┴─────────┘─────────────────────────┘
```

Features: state history stack, backtrack(), entry/exit hooks, forced transitions.

### 3. Task Orchestration — orchestrator.py

**Kahn's algorithm** for DAG topological sorting:

```
Input:  Task_A (deps={}), Task_B (deps={A}), Task_C (deps={A}), Task_D (deps={B,C})

Output: Level 0: [A]          ← run first, alone
        Level 1: [B, C]       ← run in parallel after A completes
        Level 2: [D]          ← run after B and C both complete
```

Features:
- **Agent routing**: `capability_map[task.type]` dispatches to matching agent, prefers idle ones
- **Concurrency control**: `asyncio.Semaphore(max_concurrency=10)`
- **Timeout**: `asyncio.wait_for(timeout_seconds)`
- **Retry**: exponential backoff (1s → 2s → 4s → 8s), max_retries configurable
- **Dead letter queue**: permanently failed tasks collected for inspection
- **Cascading cancellation**: dependency failure → downstream tasks auto-cancelled
- **Event hooks**: `on("task_start")`, `on("task_complete")`, `on("task_fail")`

### 4. Memory System — memory/

**Three-tier architecture** (human memory model):

```
WorkingMemory (20 items, in-memory OrderedDict)
    "What I'm thinking about right now"
    Composite scoring: importance×0.4 + relevance×0.4 + recency×0.2
    Pin system: pinned items immune to eviction

ShortTermMemory (100 items, in-memory, TTL 30min)
    "This session's conversation"
    LRU eviction, keyword search

LongTermMemory (unlimited, JSON + SQLite on disk)
    "Everything I've learned, forever"
    JSON = source of truth, SQLite = fast index
    Survives process restart
```

**Memory lifecycle** (LifecycleManager.run_maintenance()):
```
CREATED → ACTIVE → DECAYING (inactive >1 day, importance × 0.95)
                 → CONSOLIDATED (similar weak memories merged by embedding similarity)
                 → ARCHIVED (importance < 0.05 AND age > 30 days → deleted)
```

**Semantic retrieval**: `all-MiniLM-L6-v2` neural embeddings (384-dim vectors)
- Encode at **write time**, store vector in Memory.embedding
- Search at **query time**: encode query → dot product against stored vectors → rank
- Hybrid bonus: 0.7×semantic + 0.3×keyword for best of both

### 5. Context Manager — context_manager.py

- **Sliding window**: most recent 20 turns active, older turns auto-compressed
- **Token budget**: 4000 token limit, compresses oldest unpinned turns when exceeded
- **Pinned messages**: user preferences, key decisions — never compressed
- **LLM summarization**: `summarize_with_llm()` rewrites compressed summary into 2-3 coherent sentences
- **build_messages()**: system prompt + compressed history + active window → ready for LLM API

### 6. LLM Integration — llm/

| Backend | File | Usage |
|---------|------|-------|
| `OpenAICompatibleBackend` | openai_compatible.py | DeepSeek, OpenAI, any v1/chat/completions API |
| `MockLLMBackend` | base.py | Offline testing, no API cost |

LLM is called at **three points** in the pipeline:
1. Intent classification Layer 3 (only when rules + embedding both fail)
2. Response generation (every turn) — turns task JSON into natural language
3. Context summarization (on demand) — rewrites compressed history

---

## Project Structure

```
agent_harness/
├── core/                  # Agent scheduling & task orchestration
│   ├── agent.py           #   Agent ABC: setup → execute → cleanup, tool registry
│   ├── task.py            #   Task dataclass: priority, deps, timeout, retry policy
│   ├── orchestrator.py    #   Kahn DAG sort, parallel asyncio.gather, agent dispatch
│   └── context.py         #   3-scope variables (Task/Session/Global), cancellation
├── memory/                # Multi-tier memory with semantic search
│   ├── models.py          #   Memory dataclass with embedding field
│   ├── store.py           #   Abstract MemoryStore interface
│   ├── short_term.py      #   In-memory, TTL 30min, LRU eviction
│   ├── long_term.py       #   JSON persistent + SQLite indexed
│   ├── working.py         #   Fixed-size window, importance-weighted eviction
│   ├── embedding.py       #   EmbeddingEncoder + EmbeddingRetriever (sentence-transformers)
│   └── lifecycle.py       #   Decay → consolidate → archive
├── dialogue/              # Conversation management
│   ├── state_machine.py   #   8-state FSM with transition table
│   ├── intent.py          #   3-layer cascade: rules → embedding → LLM
│   ├── context_manager.py #   Sliding window + auto-compression + LLM summary
│   └── flow_controller.py #   (state, intent) → Action decision + LLM response gen
└── llm/                   # LLM abstraction
    ├── base.py            #   LLMBackend ABC + MockLLMBackend
    └── openai_compatible.py # DeepSeek/OpenAI-compatible backend
```

---

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Customer Service Demo (multi-turn dialogue + parallel task orchestration)
python examples/customer_service.py                   # mock mode, no API cost
python examples/customer_service.py --llm             # with DeepSeek (needs DEEPSEEK_API_KEY)

# Personal Assistant Demo (cross-session memory + lifecycle)
python examples/personal_assistant.py                 # first run
python examples/personal_assistant.py                 # second run — see memory persist!
python examples/personal_assistant.py --clean         # start fresh

# Tests
pytest tests/ -v                                      # 94 tests
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.10+ |
| Async | asyncio |
| LLM API | DeepSeek (OpenAI-compatible) |
| Embedding model | all-MiniLM-L6-v2 (384-dim, ~80MB, CPU) |
| Memory persistence | JSON + SQLite |
| Testing | pytest + pytest-asyncio |
