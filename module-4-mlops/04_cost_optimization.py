"""
Module 4: MLOps - Cost Optimization
===================================

Learn strategies to optimize costs in production LLM applications.
This is crucial knowledge for any GenAI engineer.

Key Concepts:
- Token usage monitoring
- Caching strategies
- Model selection and routing
- Prompt optimization
- Batch processing

Run: python 04_cost_optimization.py
"""

import os
import time
import hashlib
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from functools import lru_cache

# ============================================
# PART 1: Understanding LLM Costs
# ============================================

print("=" * 60)
print("PART 1: Understanding LLM Costs")
print("=" * 60)

cost_breakdown = """
LLM COST STRUCTURE (as of 2024):

┌────────────────────────────────────────────────────────────┐
│ MODEL                │ INPUT ($/1M)  │ OUTPUT ($/1M)       │
├────────────────────────────────────────────────────────────┤
│ GPT-4 Turbo          │ $10.00        │ $30.00              │
│ GPT-4                │ $30.00        │ $60.00              │
│ GPT-3.5 Turbo        │ $0.50         │ $1.50               │
│ Claude 3 Opus        │ $15.00        │ $75.00              │
│ Claude 3 Sonnet      │ $3.00         │ $15.00              │
│ Claude 3 Haiku       │ $0.25         │ $1.25               │
│ Gemini 1.5 Pro       │ $3.50         │ $10.50              │
│ Local (Ollama)       │ $0.00*        │ $0.00*              │
└────────────────────────────────────────────────────────────┘
* Hardware/electricity costs apply

EMBEDDING COSTS:

┌────────────────────────────────────────────────────────────┐
│ MODEL                │ COST ($/1M tokens)                  │
├────────────────────────────────────────────────────────────┤
│ text-embedding-3-small│ $0.02                              │
│ text-embedding-3-large│ $0.13                              │
│ Cohere embed         │ $0.10                               │
│ Local models         │ $0.00*                              │
└────────────────────────────────────────────────────────────┘

COST CALCULATION EXAMPLE:

RAG Query with GPT-4 Turbo:
- Input: ~2000 tokens (context + question) = $0.02
- Output: ~200 tokens (answer) = $0.006
- Total per query: ~$0.026

10,000 queries/day = $260/day = $7,800/month

With optimization (50% reduction): $3,900/month saved!
"""
print(cost_breakdown)

# ============================================
# PART 2: Token Usage Monitoring
# ============================================

print("\n" + "=" * 60)
print("PART 2: Token Usage Monitoring")
print("=" * 60)

@dataclass
class TokenUsage:
    """Track token usage for a request."""
    prompt_tokens: int
    completion_tokens: int
    model: str
    timestamp: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def cost(self, price_per_1k_input: float, price_per_1k_output: float) -> float:
        input_cost = (self.prompt_tokens / 1000) * price_per_1k_input
        output_cost = (self.completion_tokens / 1000) * price_per_1k_output
        return input_cost + output_cost

class TokenTracker:
    """Track and analyze token usage over time."""

    # Model pricing (per 1K tokens)
    PRICING = {
        "gpt-4-turbo": {"input": 0.01, "output": 0.03},
        "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
        "claude-3-opus": {"input": 0.015, "output": 0.075},
        "claude-3-sonnet": {"input": 0.003, "output": 0.015},
        "local": {"input": 0, "output": 0},
    }

    def __init__(self):
        self.usage_history: List[TokenUsage] = []

    def log_usage(self, prompt_tokens: int, completion_tokens: int, model: str):
        """Log token usage for a request."""
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=model,
            timestamp=time.time()
        )
        self.usage_history.append(usage)
        return usage

    def get_total_cost(self, since: Optional[float] = None) -> float:
        """Calculate total cost since a given timestamp."""
        total = 0
        for usage in self.usage_history:
            if since and usage.timestamp < since:
                continue
            if usage.model in self.PRICING:
                pricing = self.PRICING[usage.model]
                total += usage.cost(pricing["input"], pricing["output"])
        return total

    def get_usage_summary(self) -> Dict:
        """Get summary of token usage."""
        if not self.usage_history:
            return {"error": "No usage data"}

        total_input = sum(u.prompt_tokens for u in self.usage_history)
        total_output = sum(u.completion_tokens for u in self.usage_history)
        total_cost = self.get_total_cost()

        return {
            "total_requests": len(self.usage_history),
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_tokens": total_input + total_output,
            "total_cost_usd": round(total_cost, 4),
            "avg_tokens_per_request": (total_input + total_output) // len(self.usage_history),
            "avg_cost_per_request": round(total_cost / len(self.usage_history), 4),
        }

# Demo token tracking
tracker = TokenTracker()

# Simulate some usage
test_requests = [
    (1500, 200, "gpt-4-turbo"),
    (1200, 150, "gpt-4-turbo"),
    (2000, 300, "gpt-3.5-turbo"),
    (1800, 250, "gpt-3.5-turbo"),
]

print("Simulating token usage...")
for prompt, completion, model in test_requests:
    tracker.log_usage(prompt, completion, model)

summary = tracker.get_usage_summary()
print("\nUsage Summary:")
for key, value in summary.items():
    print(f"  {key}: {value}")

# ============================================
# PART 3: Caching Strategies
# ============================================

print("\n" + "=" * 60)
print("PART 3: Caching Strategies")
print("=" * 60)

class LLMCache:
    """
    Simple in-memory cache for LLM responses.
    In production, use Redis or similar.
    """

    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self.cache: Dict[str, Tuple[str, float]] = {}
        self.max_size = max_size
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    def _hash_key(self, prompt: str, model: str) -> str:
        """Create cache key from prompt and model."""
        content = f"{model}:{prompt}"
        return hashlib.sha256(content.encode()).hexdigest()

    def get(self, prompt: str, model: str) -> Optional[str]:
        """Get cached response if available and not expired."""
        key = self._hash_key(prompt, model)

        if key in self.cache:
            response, timestamp = self.cache[key]
            if time.time() - timestamp < self.ttl:
                self.hits += 1
                return response
            else:
                # Expired, remove it
                del self.cache[key]

        self.misses += 1
        return None

    def set(self, prompt: str, model: str, response: str):
        """Cache a response."""
        # Evict oldest if at capacity
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.cache, key=lambda k: self.cache[k][1])
            del self.cache[oldest_key]

        key = self._hash_key(prompt, model)
        self.cache[key] = (response, time.time())

    @property
    def hit_rate(self) -> float:
        """Calculate cache hit rate."""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0

    def stats(self) -> Dict:
        """Get cache statistics."""
        return {
            "size": len(self.cache),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{self.hit_rate:.1%}",
        }

# Demo caching
print("Demonstrating LLM caching...")
cache = LLMCache()

queries = [
    "What is machine learning?",
    "How does RAG work?",
    "What is machine learning?",  # Duplicate
    "What is Python?",
    "How does RAG work?",  # Duplicate
    "What is machine learning?",  # Duplicate
]

for query in queries:
    cached = cache.get(query, "gpt-3.5-turbo")
    if cached:
        print(f"  CACHE HIT: {query[:30]}...")
    else:
        print(f"  CACHE MISS: {query[:30]}... (fetching)")
        cache.set(query, "gpt-3.5-turbo", f"Answer to: {query}")

print(f"\nCache stats: {cache.stats()}")

# ============================================
# PART 4: Model Routing
# ============================================

print("\n" + "=" * 60)
print("PART 4: Smart Model Routing")
print("=" * 60)

class ModelRouter:
    """
    Route queries to appropriate models based on complexity.
    Use cheaper models for simple queries.
    """

    def __init__(self):
        self.simple_patterns = [
            "what is",
            "define",
            "who is",
            "when was",
            "where is",
        ]
        self.complex_patterns = [
            "explain in detail",
            "analyze",
            "compare and contrast",
            "step by step",
            "why does",
            "how would you",
        ]

    def classify_query(self, query: str) -> str:
        """Classify query complexity: simple, medium, complex."""
        query_lower = query.lower()

        # Check for complex patterns
        if any(p in query_lower for p in self.complex_patterns):
            return "complex"

        # Check for simple patterns
        if any(p in query_lower for p in self.simple_patterns):
            return "simple"

        # Default to medium
        return "medium"

    def route(self, query: str) -> Tuple[str, str]:
        """Route query to appropriate model."""
        complexity = self.classify_query(query)

        routing = {
            "simple": ("gpt-3.5-turbo", "Fast, cheap model for simple queries"),
            "medium": ("gpt-4-turbo", "Balanced model for moderate complexity"),
            "complex": ("gpt-4", "Most capable model for complex reasoning"),
        }

        return routing[complexity][0], f"{complexity}: {routing[complexity][1]}"

# Demo routing
router = ModelRouter()

test_queries = [
    "What is Python?",
    "Explain how neural networks learn in detail",
    "Compare and contrast SQL and NoSQL databases",
    "When was Python created?",
    "How would you design a scalable RAG system?",
]

print("Query routing demo:")
for query in test_queries:
    model, reason = router.route(query)
    print(f"\n  Query: {query[:40]}...")
    print(f"  → Model: {model}")
    print(f"  → Reason: {reason}")

# ============================================
# PART 5: Prompt Optimization
# ============================================

print("\n" + "=" * 60)
print("PART 5: Prompt Optimization")
print("=" * 60)

class PromptOptimizer:
    """Techniques to reduce prompt token count."""

    @staticmethod
    def count_tokens_approx(text: str) -> int:
        """Approximate token count (actual varies by model)."""
        # Rough estimate: 1 token ≈ 4 characters
        return len(text) // 4

    @staticmethod
    def compress_context(context: str, max_tokens: int = 500) -> str:
        """Compress context to fit within token limit."""
        current_tokens = PromptOptimizer.count_tokens_approx(context)

        if current_tokens <= max_tokens:
            return context

        # Simple truncation (in production, use summarization)
        target_chars = max_tokens * 4
        return context[:target_chars] + "..."

    @staticmethod
    def optimize_system_prompt(prompt: str) -> str:
        """
        Optimize system prompt to reduce tokens.
        Remove unnecessary whitespace and verbosity.
        """
        # Remove extra whitespace
        import re
        optimized = re.sub(r'\s+', ' ', prompt)

        # Remove common filler phrases
        fillers = [
            "please note that",
            "it is important to",
            "make sure to",
            "remember that",
            "keep in mind that",
        ]
        for filler in fillers:
            optimized = optimized.replace(filler, "")

        return optimized.strip()

    @staticmethod
    def select_relevant_context(query: str, contexts: List[str], max_contexts: int = 3) -> List[str]:
        """Select most relevant contexts to include."""
        # Simple keyword matching (use embeddings in production)
        query_words = set(query.lower().split())

        def relevance_score(context: str) -> int:
            context_words = set(context.lower().split())
            return len(query_words & context_words)

        scored = [(c, relevance_score(c)) for c in contexts]
        scored.sort(key=lambda x: x[1], reverse=True)

        return [c for c, _ in scored[:max_contexts]]

# Demo prompt optimization
optimizer = PromptOptimizer()

verbose_prompt = """
Please note that you are a helpful assistant. It is important to
remember that you should answer questions based on the provided context.
Make sure to be accurate and helpful. Keep in mind that the user
expects concise responses.
"""

optimized = optimizer.optimize_system_prompt(verbose_prompt)
print(f"Original prompt tokens: ~{optimizer.count_tokens_approx(verbose_prompt)}")
print(f"Optimized prompt tokens: ~{optimizer.count_tokens_approx(optimized)}")
print(f"Reduction: {100 * (1 - optimizer.count_tokens_approx(optimized) / optimizer.count_tokens_approx(verbose_prompt)):.0f}%")

# ============================================
# PART 6: Cost Optimization Checklist
# ============================================

print("\n" + "=" * 60)
print("PART 6: Cost Optimization Checklist")
print("=" * 60)

checklist = """
COST OPTIMIZATION CHECKLIST:

□ CACHING
  □ Cache identical queries (hit rate target: >30%)
  □ Cache embeddings for frequently accessed documents
  □ Use semantic caching for similar queries
  □ Set appropriate TTL (balance freshness vs. cost)

□ MODEL SELECTION
  □ Use cheaper models for simple queries
  □ Route based on query complexity
  □ Consider local models for high-volume, simple tasks
  □ A/B test model quality vs. cost

□ PROMPT OPTIMIZATION
  □ Minimize system prompt length
  □ Limit context window usage
  □ Use precise, concise instructions
  □ Avoid repetitive examples in few-shot

□ RETRIEVAL OPTIMIZATION
  □ Retrieve fewer, more relevant documents
  □ Use reranking to reduce top-k
  □ Compress retrieved content
  □ Filter irrelevant content before LLM

□ BATCHING
  □ Batch similar requests together
  □ Use async processing for non-urgent tasks
  □ Aggregate analytics queries

□ MONITORING
  □ Track cost per query
  □ Set budget alerts
  □ Monitor token usage trends
  □ Identify expensive query patterns

COST SAVINGS POTENTIAL:

| Strategy              | Typical Savings |
|-----------------------|-----------------|
| Caching               | 20-40%          |
| Model routing         | 30-50%          |
| Prompt optimization   | 10-20%          |
| Context compression   | 15-30%          |
| Batch processing      | 10-25%          |

Combined: 50-80% cost reduction possible!
"""
print(checklist)

# ============================================
# INTERVIEW TIPS
# ============================================

print("\n" + "=" * 60)
print("INTERVIEW TIPS: Cost Optimization")
print("=" * 60)

tips = """
COMMON INTERVIEW QUESTIONS:

1. "How would you reduce LLM API costs by 50%?"

   Answer: Multi-pronged approach:
   a) Implement caching for repeated queries (20-40% savings)
   b) Route simple queries to cheaper models (30-50% savings)
   c) Optimize prompts to reduce token usage (10-20% savings)
   d) Limit retrieved context to most relevant chunks

2. "When would you use a local model vs. API?"

   Answer: Local models when:
   - High query volume (amortize hardware cost)
   - Privacy/data residency requirements
   - Latency is critical (no network)
   - Simple, repetitive tasks

   API when:
   - Need best quality (GPT-4, Claude)
   - Variable/unpredictable load
   - Don't want to manage infrastructure
   - Quick prototyping

3. "How do you monitor and forecast LLM costs?"

   Answer:
   - Track tokens per request (by model, user, query type)
   - Calculate cost per query, per user, per feature
   - Set budget alerts at 70%, 90%, 100%
   - Forecast based on usage trends
   - Break down by: embedding, retrieval, generation

4. "What's semantic caching?"

   Answer:
   - Cache based on query similarity, not exact match
   - Embed queries, find similar cached queries
   - If similarity > threshold, return cached response
   - Benefits: Higher hit rate than exact match
   - Trade-off: May return slightly mismatched answers

5. "How do you balance cost vs. quality?"

   Answer:
   - Define quality metrics (faithfulness, relevancy)
   - Measure quality at each cost tier
   - Find the "elbow" where quality drops significantly
   - A/B test with real users
   - Different tiers for different use cases
     (customer-facing = high quality, internal = optimize cost)
"""
print(tips)

print("\n✓ Module completed! Apply these strategies to reduce your GenAI costs.")
