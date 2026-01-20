"""
Module 2: LangChain - Memory Systems
====================================

Learn different memory types for maintaining conversation context.
Understanding memory is crucial for building production chatbots.

Key Concepts:
- Buffer memory (store all)
- Window memory (recent N turns)
- Summary memory (compressed history)
- Entity memory (track entities)
- Combining memory types

Run: python 04_memory_systems.py
"""

import os

# ============================================
# SETUP
# ============================================

USE_OLLAMA = True

if USE_OLLAMA:
    from langchain_community.llms import Ollama
    llm = Ollama(model="llama3.2")
else:
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# ============================================
# PART 1: Conversation Buffer Memory
# ============================================

print("=" * 60)
print("PART 1: Conversation Buffer Memory")
print("=" * 60)

from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

# Create buffer memory - stores ALL messages
buffer_memory = ConversationBufferMemory()

# Create conversation chain with memory
conversation = ConversationChain(
    llm=llm,
    memory=buffer_memory,
    verbose=True
)

# Simulate conversation
print("\n--- Buffer Memory Demo ---")
messages = [
    "Hi, my name is Alice and I work at TechCorp.",
    "What's my name?",
    "Where do I work?"
]

for msg in messages:
    print(f"\nHuman: {msg}")
    try:
        response = conversation.predict(input=msg)
        print(f"AI: {response[:200]}...")
    except Exception as e:
        print(f"Error: {e}")

# Inspect memory contents
print("\n--- Memory Contents ---")
print(buffer_memory.load_memory_variables({}))

# ============================================
# PART 2: Conversation Buffer Window Memory
# ============================================

print("\n" + "=" * 60)
print("PART 2: Conversation Buffer Window Memory")
print("=" * 60)

from langchain.memory import ConversationBufferWindowMemory

# Window memory - only keeps last K exchanges
window_memory = ConversationBufferWindowMemory(k=2)  # Keep last 2 exchanges

# Add some history
window_memory.save_context({"input": "Hi, I'm Bob"}, {"output": "Hello Bob!"})
window_memory.save_context({"input": "I like pizza"}, {"output": "Pizza is great!"})
window_memory.save_context({"input": "What's 2+2?"}, {"output": "4"})
window_memory.save_context({"input": "Thanks!"}, {"output": "You're welcome!"})

# Only last 2 exchanges are kept
print("Window Memory (k=2) contents:")
print(window_memory.load_memory_variables({}))

print("\nUse Case: Chat interfaces where old context isn't relevant")
print("Benefit: Controls token usage in long conversations")

# ============================================
# PART 3: Conversation Summary Memory
# ============================================

print("\n" + "=" * 60)
print("PART 3: Conversation Summary Memory")
print("=" * 60)

from langchain.memory import ConversationSummaryMemory

# Summary memory - uses LLM to summarize conversation
summary_memory = ConversationSummaryMemory(llm=llm)

# Add conversation history
conversations = [
    ("I'm planning a trip to Japan next month", "That sounds exciting! Japan has amazing culture and food."),
    ("I want to visit Tokyo and Kyoto", "Great choices! Tokyo for modern experiences, Kyoto for traditional temples."),
    ("My budget is around $3000 for 2 weeks", "That's a reasonable budget. Consider staying in hostels to save money."),
    ("I'm interested in Japanese cuisine", "Try ramen, sushi, and visit a conveyor belt restaurant!"),
]

print("Adding conversation history...")
for human, ai in conversations:
    summary_memory.save_context({"input": human}, {"output": ai})

# View the summary
print("\n--- Summary of Conversation ---")
print(summary_memory.load_memory_variables({}))

print("\nUse Case: Long conversations where full history exceeds token limits")
print("Trade-off: Some details may be lost in summarization")

# ============================================
# PART 4: Entity Memory
# ============================================

print("\n" + "=" * 60)
print("PART 4: Entity Memory")
print("=" * 60)

from langchain.memory import ConversationEntityMemory

# Entity memory - tracks entities mentioned in conversation
entity_memory = ConversationEntityMemory(llm=llm)

# Create chain with entity memory
entity_chain = ConversationChain(
    llm=llm,
    memory=entity_memory,
    verbose=False
)

# Conversation about multiple entities
entity_conversations = [
    "My friend Sarah works at Google as a software engineer.",
    "John is my brother who lives in Seattle.",
    "Sarah just got promoted to senior engineer.",
]

print("--- Entity Tracking Demo ---")
for msg in entity_conversations:
    print(f"\nHuman: {msg}")
    try:
        response = entity_chain.predict(input=msg)
        print(f"AI: {response[:150]}...")
    except Exception as e:
        print(f"Error: {e}")

# Check entity store
print("\n--- Tracked Entities ---")
try:
    entities = entity_memory.entity_store.store
    for entity, info in entities.items():
        print(f"{entity}: {info}")
except Exception as e:
    print(f"Entity store: {e}")

print("\nUse Case: Customer service bots tracking user/product info")
print("Benefit: Maintains structured knowledge about key entities")

# ============================================
# PART 5: Combining Memory Types
# ============================================

print("\n" + "=" * 60)
print("PART 5: Combining Memory Types")
print("=" * 60)

from langchain.memory import CombinedMemory

# Create multiple memory types
conv_memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    input_key="input",
    k=3
)

summary_mem = ConversationSummaryMemory(
    llm=llm,
    memory_key="summary",
    input_key="input"
)

# Combine them
combined = CombinedMemory(memories=[conv_memory, summary_mem])

print("Combined Memory contains:")
print("1. Recent conversation (last 3 exchanges)")
print("2. Summary of entire conversation")

# Add some context
combined.save_context({"input": "Tell me about AI"}, {"output": "AI is fascinating!"})

print("\n--- Combined Memory State ---")
print(combined.load_memory_variables({}))

# ============================================
# PART 6: Custom Memory Implementation
# ============================================

print("\n" + "=" * 60)
print("PART 6: Custom Memory Implementation")
print("=" * 60)

from langchain.schema import BaseMemory
from typing import Dict, List, Any

class TopicMemory(BaseMemory):
    """Custom memory that tracks conversation topics."""

    topics: List[str] = []
    topic_details: Dict[str, List[str]] = {}

    @property
    def memory_variables(self) -> List[str]:
        return ["topic_history"]

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, str]:
        topic_summary = "Topics discussed:\n"
        for topic in self.topics[-5:]:  # Last 5 topics
            details = self.topic_details.get(topic, [])
            topic_summary += f"- {topic}: {', '.join(details[-2:])}\n"
        return {"topic_history": topic_summary}

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, str]) -> None:
        # Simple topic extraction (in production, use NLP)
        text = inputs.get("input", "").lower()

        # Extract topics based on keywords
        topic_keywords = {
            "programming": ["python", "code", "programming", "software"],
            "travel": ["travel", "trip", "vacation", "visit"],
            "food": ["food", "restaurant", "eat", "cuisine"],
            "work": ["work", "job", "office", "meeting"],
        }

        for topic, keywords in topic_keywords.items():
            if any(kw in text for kw in keywords):
                if topic not in self.topics:
                    self.topics.append(topic)
                    self.topic_details[topic] = []
                self.topic_details[topic].append(text[:50])

    def clear(self) -> None:
        self.topics = []
        self.topic_details = {}

# Test custom memory
topic_mem = TopicMemory()
topic_mem.save_context({"input": "I'm learning Python programming"}, {"output": "Great!"})
topic_mem.save_context({"input": "Planning a trip to Paris"}, {"output": "Wonderful!"})
topic_mem.save_context({"input": "The code isn't working"}, {"output": "Let's debug!"})

print("Custom Topic Memory:")
print(topic_mem.load_memory_variables({}))

# ============================================
# PART 7: Memory Best Practices
# ============================================

print("\n" + "=" * 60)
print("PART 7: Memory Selection Guide")
print("=" * 60)

guide = """
MEMORY TYPE SELECTION:

┌─────────────────────────┬────────────────────────────────────┐
│ Scenario                │ Recommended Memory                 │
├─────────────────────────┼────────────────────────────────────┤
│ Short conversations     │ ConversationBufferMemory           │
│ (<10 turns)             │                                    │
├─────────────────────────┼────────────────────────────────────┤
│ Long conversations      │ ConversationBufferWindowMemory     │
│ (recent context only)   │ (k=5-10)                           │
├─────────────────────────┼────────────────────────────────────┤
│ Very long conversations │ ConversationSummaryMemory or       │
│ (need full context)     │ ConversationSummaryBufferMemory    │
├─────────────────────────┼────────────────────────────────────┤
│ Track specific info     │ ConversationEntityMemory           │
│ (users, products)       │                                    │
├─────────────────────────┼────────────────────────────────────┤
│ Complex requirements    │ CombinedMemory                     │
│                         │                                    │
└─────────────────────────┴────────────────────────────────────┘

PRODUCTION CONSIDERATIONS:

1. Token Limits
   - Buffer memory can exceed context window
   - Use window or summary for long conversations
   - Monitor and truncate when necessary

2. Persistence
   - Default memory is in-memory (lost on restart)
   - Use vector stores for persistent memory
   - Consider Redis or database backends

3. Multi-User
   - Each user needs separate memory instance
   - Use session IDs to isolate conversations
   - Consider privacy and data retention

4. Cost
   - Summary memory makes LLM calls
   - Entity memory makes LLM calls
   - Balance quality vs. API costs
"""
print(guide)

# ============================================
# INTERVIEW TIPS
# ============================================

print("\n" + "=" * 60)
print("INTERVIEW TIPS: Memory Systems")
print("=" * 60)

tips = """
COMMON INTERVIEW QUESTIONS:

1. "How do you handle conversation history that exceeds the context window?"

   Answer: Use one of these strategies:
   - ConversationBufferWindowMemory: Keep only recent messages
   - ConversationSummaryMemory: Summarize older messages
   - ConversationSummaryBufferMemory: Hybrid approach
   - Truncation: Remove oldest messages when limit reached

2. "How would you implement memory for a multi-user chatbot?"

   Answer:
   - Create separate memory instance per user session
   - Use session ID as key in a dictionary or database
   - Consider privacy: clear memory after conversation ends
   - For persistence: store in Redis/database with user ID

3. "What are the trade-offs of summary memory?"

   Answer:
   Pros:
   - Handles unlimited conversation length
   - Preserves key information
   - Reduces token usage

   Cons:
   - Additional LLM calls (cost, latency)
   - May lose specific details
   - Summary quality depends on LLM

4. "How do you implement persistent memory?"

   Answer:
   - Vector store backed: ChromaDB, Pinecone
   - Database backed: PostgreSQL with pgvector
   - Cache backed: Redis
   - Example: ConversationBufferMemory with chat_memory=RedisChatMessageHistory()

5. "How do you test memory implementations?"

   Answer:
   - Unit test save_context and load_memory_variables
   - Integration test with conversation chain
   - Test edge cases: empty memory, single turn, many turns
   - Test memory clearing and isolation
"""
print(tips)

print("\n✓ Module completed! Practice implementing different memory types.")
