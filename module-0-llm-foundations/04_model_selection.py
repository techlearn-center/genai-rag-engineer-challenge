"""
Module 0.4: Model Selection Guide
=================================

This module helps you choose the right LLM for your use case.
Understanding model trade-offs is crucial for building cost-effective,
high-quality GenAI applications.

Learning Objectives:
- Compare major LLM providers and models
- Understand cost vs quality trade-offs
- Learn when to use local vs API models
- Build a model selection framework

Prerequisites:
- Understanding of transformers (Module 0.1)
- Basic understanding of fine-tuning (Module 0.3)
"""

from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

# =============================================================================
# PART 1: MODEL LANDSCAPE OVERVIEW
# =============================================================================

"""
THE LLM LANDSCAPE (2024)
========================

┌─────────────────────────────────────────────────────────────────────────────┐
│                          LLM PROVIDER LANDSCAPE                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  PROPRIETARY (API-based)              │  OPEN SOURCE (Local/Self-hosted)    │
│  ─────────────────────────            │  ─────────────────────────────      │
│                                       │                                      │
│  OpenAI                               │  Meta                                │
│  • GPT-4o, GPT-4-turbo               │  • Llama 3 (8B, 70B, 405B)          │
│  • GPT-4o-mini                       │  • Code Llama                        │
│  • o1, o1-mini (reasoning)           │                                      │
│                                       │  Mistral AI                          │
│  Anthropic                            │  • Mistral 7B, Mixtral 8x7B         │
│  • Claude 3.5 Sonnet                 │  • Mistral Large                     │
│  • Claude 3 Opus                     │                                      │
│  • Claude 3 Haiku                    │  Google                              │
│                                       │  • Gemma 2 (2B, 9B, 27B)            │
│  Google                               │                                      │
│  • Gemini 1.5 Pro/Flash              │  Microsoft                           │
│  • Gemini Ultra                      │  • Phi-3 (3.8B, 7B, 14B)            │
│                                       │                                      │
│  Amazon                               │  Alibaba                             │
│  • Titan models                      │  • Qwen 2 (7B, 72B)                 │
│                                       │                                      │
│  Cohere                               │  Stability AI                        │
│  • Command R+                        │  • StableLM                          │
│                                       │                                      │
└─────────────────────────────────────────────────────────────────────────────┘

KEY DECISION: API vs Self-Hosted
--------------------------------
API (OpenAI, Anthropic):
  ✓ No infrastructure needed
  ✓ Always latest models
  ✓ Easy to start
  ✗ Data leaves your network
  ✗ Ongoing costs
  ✗ Rate limits

Self-Hosted (Llama, Mistral):
  ✓ Data stays private
  ✓ No per-token costs (after setup)
  ✓ Full control
  ✗ Requires GPU infrastructure
  ✗ Need to handle updates
  ✗ Smaller models = lower quality
"""


# =============================================================================
# PART 2: MODEL COMPARISON
# =============================================================================

@dataclass
class ModelInfo:
    """Information about an LLM model."""
    name: str
    provider: str
    context_window: int
    input_cost_per_1m: float  # USD per 1M tokens
    output_cost_per_1m: float
    strengths: List[str]
    weaknesses: List[str]
    best_for: List[str]


def get_model_database() -> Dict[str, ModelInfo]:
    """Database of major models with specs and pricing."""

    return {
        # OpenAI Models
        "gpt-4o": ModelInfo(
            name="GPT-4o",
            provider="OpenAI",
            context_window=128000,
            input_cost_per_1m=5.0,
            output_cost_per_1m=15.0,
            strengths=["Multimodal", "Fast", "Good reasoning", "Large context"],
            weaknesses=["Cost at scale", "Data privacy"],
            best_for=["Complex reasoning", "Multimodal tasks", "General purpose"]
        ),
        "gpt-4o-mini": ModelInfo(
            name="GPT-4o-mini",
            provider="OpenAI",
            context_window=128000,
            input_cost_per_1m=0.15,
            output_cost_per_1m=0.60,
            strengths=["Very cheap", "Fast", "Good quality for price"],
            weaknesses=["Less capable than full GPT-4"],
            best_for=["Cost-sensitive apps", "Simple tasks", "High volume"]
        ),
        "gpt-4-turbo": ModelInfo(
            name="GPT-4-turbo",
            provider="OpenAI",
            context_window=128000,
            input_cost_per_1m=10.0,
            output_cost_per_1m=30.0,
            strengths=["Best reasoning", "Knowledge cutoff", "JSON mode"],
            weaknesses=["Expensive", "Slower than 4o"],
            best_for=["Complex analysis", "Research tasks"]
        ),

        # Anthropic Models
        "claude-3-5-sonnet": ModelInfo(
            name="Claude 3.5 Sonnet",
            provider="Anthropic",
            context_window=200000,
            input_cost_per_1m=3.0,
            output_cost_per_1m=15.0,
            strengths=["Best coding", "Long context", "Nuanced", "Safe"],
            weaknesses=["Occasional refusals", "Slightly verbose"],
            best_for=["Code generation", "Analysis", "Writing", "RAG"]
        ),
        "claude-3-opus": ModelInfo(
            name="Claude 3 Opus",
            provider="Anthropic",
            context_window=200000,
            input_cost_per_1m=15.0,
            output_cost_per_1m=75.0,
            strengths=["Highest quality", "Complex reasoning", "Nuanced"],
            weaknesses=["Very expensive", "Slower"],
            best_for=["Research", "Complex analysis", "Quality-critical tasks"]
        ),
        "claude-3-haiku": ModelInfo(
            name="Claude 3 Haiku",
            provider="Anthropic",
            context_window=200000,
            input_cost_per_1m=0.25,
            output_cost_per_1m=1.25,
            strengths=["Very fast", "Cheap", "Good for simple tasks"],
            weaknesses=["Less capable than Sonnet"],
            best_for=["Classification", "Simple Q&A", "High volume"]
        ),

        # Google Models
        "gemini-1-5-pro": ModelInfo(
            name="Gemini 1.5 Pro",
            provider="Google",
            context_window=1000000,
            input_cost_per_1m=3.50,
            output_cost_per_1m=10.50,
            strengths=["1M context!", "Multimodal", "Google integration"],
            weaknesses=["Less proven than GPT/Claude"],
            best_for=["Very long documents", "Multimodal", "GCP users"]
        ),
        "gemini-1-5-flash": ModelInfo(
            name="Gemini 1.5 Flash",
            provider="Google",
            context_window=1000000,
            input_cost_per_1m=0.075,
            output_cost_per_1m=0.30,
            strengths=["Extremely cheap", "1M context", "Fast"],
            weaknesses=["Less capable than Pro"],
            best_for=["Budget apps", "Long context on budget"]
        ),

        # Open Source Models (Ollama pricing = $0 API, just compute)
        "llama-3-70b": ModelInfo(
            name="Llama 3 70B",
            provider="Meta (Open)",
            context_window=8192,
            input_cost_per_1m=0.0,  # Self-hosted
            output_cost_per_1m=0.0,
            strengths=["Free", "Private", "Good quality", "Customizable"],
            weaknesses=["Requires GPU", "Smaller context", "Setup needed"],
            best_for=["Privacy-critical", "On-premise", "Cost at scale"]
        ),
        "llama-3-8b": ModelInfo(
            name="Llama 3 8B",
            provider="Meta (Open)",
            context_window=8192,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            strengths=["Runs on laptop", "Fast", "Free", "Good for size"],
            weaknesses=["Less capable than larger models"],
            best_for=["Local development", "Edge deployment", "Simple tasks"]
        ),
        "mistral-7b": ModelInfo(
            name="Mistral 7B",
            provider="Mistral (Open)",
            context_window=8192,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            strengths=["Very efficient", "Fast", "Good quality/size ratio"],
            weaknesses=["Limited context", "Less capable than large models"],
            best_for=["Efficient deployment", "Cost-sensitive", "Local use"]
        ),
        "mixtral-8x7b": ModelInfo(
            name="Mixtral 8x7B",
            provider="Mistral (Open)",
            context_window=32768,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            strengths=["MoE efficiency", "32K context", "Strong performance"],
            weaknesses=["Large model size", "Needs good GPU"],
            best_for=["Quality self-hosted", "Longer context needs"]
        ),
    }


def compare_models():
    """Print model comparison table."""

    print("\nMODEL COMPARISON TABLE")
    print("=" * 100)

    models = get_model_database()

    # Group by provider
    providers = {}
    for model_id, info in models.items():
        if info.provider not in providers:
            providers[info.provider] = []
        providers[info.provider].append((model_id, info))

    for provider, model_list in providers.items():
        print(f"\n{provider}")
        print("-" * 80)
        print(f"{'Model':<20} {'Context':>10} {'Input$/1M':>12} {'Output$/1M':>12} {'Best For':<30}")
        print("-" * 80)

        for model_id, info in model_list:
            context = f"{info.context_window:,}"
            input_cost = f"${info.input_cost_per_1m:.2f}" if info.input_cost_per_1m > 0 else "Free*"
            output_cost = f"${info.output_cost_per_1m:.2f}" if info.output_cost_per_1m > 0 else "Free*"
            best_for = ", ".join(info.best_for[:2])

            print(f"{info.name:<20} {context:>10} {input_cost:>12} {output_cost:>12} {best_for:<30}")

    print("\n* Free for API, but requires GPU infrastructure for self-hosting")


# =============================================================================
# PART 3: COST CALCULATOR
# =============================================================================

def cost_calculator():
    """
    Interactive cost calculator for different models.
    """

    print("\nCOST CALCULATOR")
    print("=" * 60)

    # Scenario: RAG application
    scenario = {
        "name": "RAG Application",
        "requests_per_day": 10000,
        "avg_input_tokens": 2000,  # System prompt + context + question
        "avg_output_tokens": 300,
    }

    models_to_compare = ["gpt-4o", "gpt-4o-mini", "claude-3-5-sonnet", "claude-3-haiku", "gemini-1-5-flash"]

    print(f"\nScenario: {scenario['name']}")
    print(f"  Requests/day: {scenario['requests_per_day']:,}")
    print(f"  Avg input tokens: {scenario['avg_input_tokens']:,}")
    print(f"  Avg output tokens: {scenario['avg_output_tokens']:,}")

    print(f"\n{'Model':<25} {'Daily Cost':>15} {'Monthly Cost':>15} {'Yearly Cost':>15}")
    print("-" * 75)

    models = get_model_database()

    for model_id in models_to_compare:
        if model_id not in models:
            continue

        info = models[model_id]

        daily_input_cost = (scenario['requests_per_day'] * scenario['avg_input_tokens'] / 1_000_000) * info.input_cost_per_1m
        daily_output_cost = (scenario['requests_per_day'] * scenario['avg_output_tokens'] / 1_000_000) * info.output_cost_per_1m
        daily_cost = daily_input_cost + daily_output_cost
        monthly_cost = daily_cost * 30
        yearly_cost = daily_cost * 365

        print(f"{info.name:<25} ${daily_cost:>14,.2f} ${monthly_cost:>14,.2f} ${yearly_cost:>14,.2f}")

    # Self-hosted comparison
    print("\n" + "-" * 75)
    print("Self-Hosted Comparison (Llama 3 70B on cloud GPU):")
    print("-" * 75)

    # Assume A100 80GB rental
    gpu_cost_per_hour = 2.50  # Approximate for A100 80GB
    hours_per_day = 24
    daily_gpu_cost = gpu_cost_per_hour * hours_per_day
    monthly_gpu_cost = daily_gpu_cost * 30
    yearly_gpu_cost = daily_gpu_cost * 365

    print(f"{'A100 80GB (24/7)':<25} ${daily_gpu_cost:>14,.2f} ${monthly_gpu_cost:>14,.2f} ${yearly_gpu_cost:>14,.2f}")
    print("\n* Self-hosted becomes cheaper at ~50K+ requests/day with good utilization")


# =============================================================================
# PART 4: MODEL SELECTION DECISION TREE
# =============================================================================

class UseCase(Enum):
    CHAT_BOT = "chatbot"
    CODE_GENERATION = "code"
    DOCUMENT_QA = "document_qa"
    CLASSIFICATION = "classification"
    SUMMARIZATION = "summarization"
    TRANSLATION = "translation"
    CREATIVE_WRITING = "creative"
    DATA_EXTRACTION = "extraction"


def model_recommendation_engine():
    """
    Recommend models based on requirements.
    """

    print("\nMODEL RECOMMENDATION ENGINE")
    print("=" * 60)

    recommendations = {
        "High quality, cost not a concern": {
            "primary": "claude-3-opus or gpt-4-turbo",
            "reason": "Best reasoning and quality"
        },
        "Good quality, reasonable cost": {
            "primary": "claude-3-5-sonnet or gpt-4o",
            "reason": "Best quality/cost ratio for complex tasks"
        },
        "Cost-sensitive, decent quality": {
            "primary": "gpt-4o-mini or claude-3-haiku",
            "reason": "Very cheap with good quality"
        },
        "High volume, budget critical": {
            "primary": "gemini-1-5-flash",
            "reason": "Lowest cost per token"
        },
        "Privacy/compliance required": {
            "primary": "llama-3-70b (self-hosted)",
            "reason": "Data never leaves your infrastructure"
        },
        "Very long documents (>100K tokens)": {
            "primary": "gemini-1-5-pro or claude-3-5-sonnet",
            "reason": "Largest context windows"
        },
        "Code generation focus": {
            "primary": "claude-3-5-sonnet",
            "reason": "Best coding performance"
        },
        "Local/offline deployment": {
            "primary": "llama-3-8b or mistral-7b",
            "reason": "Runs on consumer hardware"
        },
        "Multimodal (images + text)": {
            "primary": "gpt-4o or gemini-1-5-pro",
            "reason": "Best vision capabilities"
        },
    }

    for scenario, rec in recommendations.items():
        print(f"\n{scenario}")
        print(f"  → {rec['primary']}")
        print(f"     Reason: {rec['reason']}")


def task_specific_recommendations():
    """
    Task-specific model recommendations.
    """

    print("\nTASK-SPECIFIC RECOMMENDATIONS")
    print("=" * 60)

    tasks = {
        "RAG / Document Q&A": {
            "budget": "gpt-4o-mini + text-embedding-3-small",
            "balanced": "claude-3-5-sonnet + text-embedding-3-large",
            "premium": "gpt-4o + text-embedding-3-large",
            "notes": "Embedding model quality matters as much as LLM"
        },
        "Code Generation": {
            "budget": "claude-3-haiku or gpt-4o-mini",
            "balanced": "claude-3-5-sonnet (best for code)",
            "premium": "claude-3-5-sonnet",
            "notes": "Claude significantly outperforms others on code"
        },
        "Customer Support Chatbot": {
            "budget": "gpt-4o-mini with good prompting",
            "balanced": "claude-3-haiku (fast + good)",
            "premium": "claude-3-5-sonnet",
            "notes": "Speed matters for chat; haiku is very fast"
        },
        "Content Generation": {
            "budget": "gpt-4o-mini",
            "balanced": "gpt-4o",
            "premium": "claude-3-opus (most nuanced)",
            "notes": "All are good; test for your specific style"
        },
        "Data Extraction / Structured Output": {
            "budget": "gpt-4o-mini with JSON mode",
            "balanced": "gpt-4o with JSON mode",
            "premium": "gpt-4o with structured outputs",
            "notes": "OpenAI's JSON mode is most reliable"
        },
        "Classification": {
            "budget": "gpt-4o-mini (or fine-tuned smaller model)",
            "balanced": "claude-3-haiku",
            "premium": "Any (overkill for classification)",
            "notes": "Fine-tuning small models often best ROI"
        },
        "Translation": {
            "budget": "gpt-4o-mini",
            "balanced": "gpt-4o",
            "premium": "gpt-4o or claude-3-opus",
            "notes": "All major models good at translation"
        },
        "Long Document Processing": {
            "budget": "gemini-1-5-flash (1M context!)",
            "balanced": "gemini-1-5-pro",
            "premium": "claude-3-opus (200K) or gemini-1-5-pro",
            "notes": "Gemini's 1M context is game-changing for long docs"
        },
    }

    for task, recs in tasks.items():
        print(f"\n{task}")
        print("-" * 50)
        print(f"  Budget:   {recs['budget']}")
        print(f"  Balanced: {recs['balanced']}")
        print(f"  Premium:  {recs['premium']}")
        print(f"  Notes:    {recs['notes']}")


# =============================================================================
# PART 5: EMBEDDING MODEL SELECTION
# =============================================================================

def embedding_model_comparison():
    """
    Compare embedding models for RAG.
    """

    print("\nEMBEDDING MODEL COMPARISON")
    print("=" * 60)

    embeddings = [
        {
            "name": "text-embedding-3-large",
            "provider": "OpenAI",
            "dimensions": 3072,
            "cost_per_1m": 0.13,
            "quality": "Excellent",
            "notes": "Best quality, highest cost"
        },
        {
            "name": "text-embedding-3-small",
            "provider": "OpenAI",
            "dimensions": 1536,
            "cost_per_1m": 0.02,
            "quality": "Very Good",
            "notes": "Great quality/cost ratio"
        },
        {
            "name": "text-embedding-ada-002",
            "provider": "OpenAI",
            "dimensions": 1536,
            "cost_per_1m": 0.10,
            "quality": "Good",
            "notes": "Legacy, use 3-small instead"
        },
        {
            "name": "embed-english-v3.0",
            "provider": "Cohere",
            "dimensions": 1024,
            "cost_per_1m": 0.10,
            "quality": "Very Good",
            "notes": "Good for English, has multilingual version"
        },
        {
            "name": "all-MiniLM-L6-v2",
            "provider": "HuggingFace (Local)",
            "dimensions": 384,
            "cost_per_1m": 0.0,
            "quality": "Good",
            "notes": "Free, fast, runs anywhere"
        },
        {
            "name": "all-mpnet-base-v2",
            "provider": "HuggingFace (Local)",
            "dimensions": 768,
            "cost_per_1m": 0.0,
            "quality": "Very Good",
            "notes": "Free, better quality than MiniLM"
        },
        {
            "name": "nomic-embed-text",
            "provider": "Ollama (Local)",
            "dimensions": 768,
            "cost_per_1m": 0.0,
            "quality": "Very Good",
            "notes": "Free, 8K context, runs via Ollama"
        },
        {
            "name": "mxbai-embed-large",
            "provider": "Ollama (Local)",
            "dimensions": 1024,
            "cost_per_1m": 0.0,
            "quality": "Excellent",
            "notes": "Free, high quality, local"
        },
    ]

    print(f"\n{'Model':<25} {'Provider':<20} {'Dims':>6} {'$/1M':>8} {'Quality':<12}")
    print("-" * 80)

    for emb in embeddings:
        cost = f"${emb['cost_per_1m']:.2f}" if emb['cost_per_1m'] > 0 else "Free"
        print(f"{emb['name']:<25} {emb['provider']:<20} {emb['dimensions']:>6} {cost:>8} {emb['quality']:<12}")

    print("\nRECOMMENDATIONS:")
    print("  - Budget: nomic-embed-text (Ollama) or all-MiniLM-L6-v2")
    print("  - Balanced: text-embedding-3-small (OpenAI)")
    print("  - Premium: text-embedding-3-large (OpenAI)")
    print("  - Privacy: mxbai-embed-large (Ollama) or all-mpnet-base-v2")


# =============================================================================
# PART 6: MODEL ROUTING STRATEGY
# =============================================================================

def model_routing_strategy():
    """
    Implement intelligent model routing for cost optimization.
    """

    print("\nMODEL ROUTING STRATEGY")
    print("=" * 60)

    print("""
CONCEPT: Use different models for different query complexities
to optimize cost while maintaining quality.

┌─────────────────────────────────────────────────────────────────────────────┐
│                         MODEL ROUTING ARCHITECTURE                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   User Query                                                                 │
│       │                                                                      │
│       ▼                                                                      │
│   ┌─────────────────────┐                                                   │
│   │  QUERY CLASSIFIER   │  Determine complexity (simple/medium/complex)     │
│   │  (cheap, fast model)│                                                   │
│   └─────────────────────┘                                                   │
│       │                                                                      │
│       ├─────────────────┬─────────────────┐                                 │
│       ▼                 ▼                 ▼                                 │
│   ┌───────┐       ┌───────────┐    ┌──────────┐                            │
│   │ Haiku │       │ GPT-4o-   │    │  GPT-4o  │                            │
│   │ $0.25 │       │   mini    │    │   $5.00  │                            │
│   └───────┘       │   $0.15   │    └──────────┘                            │
│   Simple Q&A      └───────────┘    Complex tasks                            │
│   ~70% traffic    Medium tasks     ~10% traffic                             │
│                   ~20% traffic                                               │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘

EXPECTED SAVINGS: 50-70% compared to using premium model for everything
""")

    routing_code = """
# Example Model Router Implementation

from enum import Enum
from typing import Tuple

class QueryComplexity(Enum):
    SIMPLE = "simple"      # Factual Q&A, greetings, simple lookups
    MEDIUM = "medium"      # Summaries, explanations, moderate analysis
    COMPLEX = "complex"    # Multi-step reasoning, code, complex analysis

class ModelRouter:
    def __init__(self):
        self.model_map = {
            QueryComplexity.SIMPLE: "claude-3-haiku",
            QueryComplexity.MEDIUM: "gpt-4o-mini",
            QueryComplexity.COMPLEX: "gpt-4o",
        }

    def classify_query(self, query: str) -> QueryComplexity:
        \"\"\"
        Classify query complexity.
        In production, use a small fine-tuned classifier.
        \"\"\"
        query_lower = query.lower()

        # Simple heuristics (replace with ML classifier)
        complex_indicators = [
            "analyze", "compare", "explain why", "write code",
            "step by step", "detailed", "comprehensive"
        ]
        simple_indicators = [
            "what is", "who is", "when", "where", "define",
            "yes or no", "list"
        ]

        if any(ind in query_lower for ind in complex_indicators):
            return QueryComplexity.COMPLEX
        elif any(ind in query_lower for ind in simple_indicators):
            return QueryComplexity.SIMPLE
        else:
            return QueryComplexity.MEDIUM

    def route(self, query: str) -> Tuple[str, QueryComplexity]:
        \"\"\"Route query to appropriate model.\"\"\"
        complexity = self.classify_query(query)
        model = self.model_map[complexity]
        return model, complexity

# Usage
router = ModelRouter()

queries = [
    "What is the capital of France?",
    "Summarize the key points of this article",
    "Analyze the performance implications of using async vs sync in Python",
]

for query in queries:
    model, complexity = router.route(query)
    print(f"Query: {query[:50]}...")
    print(f"  → Complexity: {complexity.value}, Model: {model}")
"""

    print(routing_code)


# =============================================================================
# PART 7: PRACTICAL EXAMPLES
# =============================================================================

def practical_examples():
    """
    Real-world model selection examples.
    """

    print("\nPRACTICAL MODEL SELECTION EXAMPLES")
    print("=" * 60)

    examples = [
        {
            "scenario": "Startup building AI customer support",
            "constraints": "Limited budget, need good quality, data privacy okay",
            "recommendation": "gpt-4o-mini for chat, text-embedding-3-small for search",
            "monthly_cost": "~$500 for 100K requests/month",
            "reasoning": "Best cost/quality ratio, can upgrade later"
        },
        {
            "scenario": "Enterprise with compliance requirements",
            "constraints": "Data must stay on-premise, have GPU budget",
            "recommendation": "Llama 3 70B self-hosted, mxbai-embed-large",
            "monthly_cost": "~$2,000 for GPU hosting (unlimited requests)",
            "reasoning": "Full data control, predictable costs at scale"
        },
        {
            "scenario": "Legal tech processing long documents",
            "constraints": "Documents often 200+ pages, need accuracy",
            "recommendation": "Gemini 1.5 Pro (1M context) + text-embedding-3-large",
            "monthly_cost": "~$3,000 for 50K doc processing/month",
            "reasoning": "Only option that handles full documents without chunking"
        },
        {
            "scenario": "Developer tools company (code-heavy)",
            "constraints": "Need best code quality, reasonable budget",
            "recommendation": "Claude 3.5 Sonnet + Claude 3 Haiku for simple tasks",
            "monthly_cost": "~$2,000 for 200K requests/month",
            "reasoning": "Claude is significantly better at code than alternatives"
        },
        {
            "scenario": "Research organization analyzing papers",
            "constraints": "Need highest quality, budget available",
            "recommendation": "Claude 3 Opus for analysis, GPT-4o for summaries",
            "monthly_cost": "~$10,000 for heavy usage",
            "reasoning": "Quality is paramount, use best models"
        },
    ]

    for ex in examples:
        print(f"\n{ex['scenario']}")
        print("-" * 50)
        print(f"  Constraints: {ex['constraints']}")
        print(f"  Recommendation: {ex['recommendation']}")
        print(f"  Est. Monthly Cost: {ex['monthly_cost']}")
        print(f"  Reasoning: {ex['reasoning']}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 0.4: MODEL SELECTION GUIDE")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("PART 1: Model Comparison")
    print("=" * 70)
    compare_models()

    print("\n" + "=" * 70)
    print("PART 2: Cost Calculator")
    print("=" * 70)
    cost_calculator()

    print("\n" + "=" * 70)
    print("PART 3: Recommendation Engine")
    print("=" * 70)
    model_recommendation_engine()

    print("\n" + "=" * 70)
    print("PART 4: Task-Specific Recommendations")
    print("=" * 70)
    task_specific_recommendations()

    print("\n" + "=" * 70)
    print("PART 5: Embedding Model Comparison")
    print("=" * 70)
    embedding_model_comparison()

    print("\n" + "=" * 70)
    print("PART 6: Model Routing Strategy")
    print("=" * 70)
    model_routing_strategy()

    print("\n" + "=" * 70)
    print("PART 7: Practical Examples")
    print("=" * 70)
    practical_examples()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. No single "best" model - choice depends on requirements

    2. For RAG applications:
       - Budget: gpt-4o-mini + text-embedding-3-small
       - Balanced: claude-3-5-sonnet + text-embedding-3-large
       - Privacy: llama-3-70b + nomic-embed-text (Ollama)

    3. Cost optimization strategies:
       - Use model routing (cheap model for simple queries)
       - Cache frequent queries
       - Batch similar requests
       - Consider self-hosting at scale

    4. Embedding models matter:
       - Quality affects retrieval, which affects final answers
       - OpenAI's text-embedding-3-small is great value
       - Local models (Ollama) are free and decent

    5. Test before committing:
       - Run your actual queries through multiple models
       - Measure quality AND cost
       - Consider latency requirements

    NEXT: Module 1 - RAG Pipeline Fundamentals
    You now have the foundation to understand the models you'll use!
    """)
