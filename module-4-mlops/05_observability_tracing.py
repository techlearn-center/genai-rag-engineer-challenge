"""
Module 4.5: Observability and Tracing for LLM Applications
==========================================================

This module covers monitoring, tracing, and debugging LLM applications
in production. Understanding what your LLM is doing is crucial for
quality, cost control, and debugging.

Learning Objectives:
- Set up LangSmith for tracing LangChain applications
- Implement Langfuse for open-source observability
- Use Phoenix for local debugging
- Build custom logging and monitoring
- Track costs, latency, and quality metrics

Prerequisites:
- Working RAG pipeline (Modules 1-4)
- pip install langsmith langfuse arize-phoenix opentelemetry-api
"""

import os
import time
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
from dataclasses import dataclass, field
from functools import wraps

# =============================================================================
# PART 1: WHY OBSERVABILITY MATTERS
# =============================================================================

"""
OBSERVABILITY FOR LLM APPLICATIONS
==================================

LLM applications are non-deterministic and complex. You NEED observability to:

1. DEBUG ISSUES
   - Why did the model give a wrong answer?
   - Which retrieved documents were used?
   - Was the prompt formatted correctly?

2. MONITOR QUALITY
   - Track answer accuracy over time
   - Detect model drift or degradation
   - Identify problematic query patterns

3. CONTROL COSTS
   - Track token usage per request
   - Identify expensive queries
   - Optimize prompts for efficiency

4. IMPROVE PERFORMANCE
   - Find latency bottlenecks
   - Optimize retrieval
   - A/B test different approaches

┌─────────────────────────────────────────────────────────────────────────────┐
│                    OBSERVABILITY STACK FOR LLMs                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌───────────────────────────────────────────────────────────────────┐     │
│   │                      YOUR RAG APPLICATION                          │     │
│   └───────────────────────────────────────────────────────────────────┘     │
│                                    │                                         │
│                    ┌───────────────┼───────────────┐                        │
│                    │               │               │                        │
│                    ▼               ▼               ▼                        │
│            ┌─────────────┐  ┌─────────────┐  ┌─────────────┐               │
│            │  LangSmith  │  │  Langfuse   │  │  Phoenix    │               │
│            │  (managed)  │  │(open source)│  │  (local)    │               │
│            └─────────────┘  └─────────────┘  └─────────────┘               │
│                    │               │               │                        │
│                    └───────────────┼───────────────┘                        │
│                                    ▼                                         │
│                         ┌─────────────────────┐                             │
│                         │  Dashboards &       │                             │
│                         │  Alerts             │                             │
│                         └─────────────────────┘                             │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘

TOOL COMPARISON:
- LangSmith: Best for LangChain, managed service, great UX
- Langfuse: Open source, self-hostable, good LangChain support
- Phoenix: Local debugging, great for development, Arize ecosystem
- Custom: Full control, integrate with existing monitoring
"""


# =============================================================================
# PART 2: LANGSMITH SETUP
# =============================================================================

def langsmith_setup():
    """
    Set up LangSmith for tracing LangChain applications.

    LangSmith is Anthropic's managed tracing platform, tightly
    integrated with LangChain.

    Setup:
    1. Create account at https://smith.langchain.com
    2. Get API key from settings
    3. Set environment variables
    """

    print("LANGSMITH SETUP")
    print("=" * 60)

    setup_code = """
# Step 1: Set environment variables
import os

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-langsmith-api-key"
os.environ["LANGCHAIN_PROJECT"] = "my-rag-project"  # Optional: organize traces

# Step 2: That's it! All LangChain operations are now traced.
# No code changes needed - tracing is automatic.

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# This will be automatically traced
llm = ChatOpenAI(model="gpt-4o-mini")
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "{question}")
])

chain = prompt | llm
response = chain.invoke({"question": "What is RAG?"})

# View traces at https://smith.langchain.com
"""

    print(setup_code)

    print("\nLANGSMITH FEATURES:")
    print("  - Automatic tracing of all LangChain operations")
    print("  - Visualize chain execution step by step")
    print("  - See prompts, responses, token counts")
    print("  - Track latency at each step")
    print("  - Create datasets from production traces")
    print("  - Run evaluations on datasets")


def langsmith_with_rag():
    """
    Example of LangSmith tracing with a full RAG pipeline.
    """

    print("\nLANGSMITH WITH RAG PIPELINE")
    print("=" * 60)

    rag_code = """
import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Enable LangSmith
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-key"
os.environ["LANGCHAIN_PROJECT"] = "rag-production"

# Setup RAG components
embeddings = OpenAIEmbeddings()
vectorstore = Chroma(embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatOpenAI(model="gpt-4o-mini")

prompt = ChatPromptTemplate.from_template(\"\"\"
Answer the question based on the context below.

Context: {context}

Question: {question}

Answer:
\"\"\")

# Build RAG chain
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# This trace will show:
# 1. Retriever: query embedding + vector search + retrieved docs
# 2. Prompt: formatted prompt with context
# 3. LLM: request/response with tokens
# 4. Parser: final output
response = rag_chain.invoke("What is machine learning?")

# Add custom metadata to traces
from langchain_core.tracers.context import tracing_v2_enabled

with tracing_v2_enabled(
    project_name="rag-production",
    tags=["production", "v2"],
    metadata={"user_id": "user123", "session_id": "abc"}
):
    response = rag_chain.invoke("Explain RAG systems")
"""

    print(rag_code)


# =============================================================================
# PART 3: LANGFUSE (OPEN SOURCE)
# =============================================================================

def langfuse_setup():
    """
    Set up Langfuse for open-source observability.

    Langfuse is an open-source alternative to LangSmith that
    you can self-host or use their cloud offering.
    """

    print("\nLANGFUSE SETUP (OPEN SOURCE)")
    print("=" * 60)

    setup_code = """
# Installation
# pip install langfuse

# Option 1: Cloud (easiest)
# Sign up at https://cloud.langfuse.com

# Option 2: Self-host with Docker
# docker run -d -p 3000:3000 langfuse/langfuse

import os
from langfuse import Langfuse
from langfuse.callback import CallbackHandler

# Initialize Langfuse
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-..."
os.environ["LANGFUSE_SECRET_KEY"] = "sk-..."
os.environ["LANGFUSE_HOST"] = "https://cloud.langfuse.com"  # or self-hosted URL

# Create callback handler for LangChain
langfuse_handler = CallbackHandler()

# Use with LangChain
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOpenAI(model="gpt-4o-mini")
prompt = ChatPromptTemplate.from_template("Tell me about {topic}")

chain = prompt | llm

# Pass handler to trace
response = chain.invoke(
    {"topic": "machine learning"},
    config={"callbacks": [langfuse_handler]}
)

# Flush to ensure all traces are sent
langfuse_handler.flush()
"""

    print(setup_code)

    # Direct API usage
    print("\nLANGFUSE DIRECT API (for non-LangChain code):")
    print("-" * 50)

    direct_code = """
from langfuse import Langfuse

langfuse = Langfuse()

# Create a trace for a user session
trace = langfuse.trace(
    name="rag-query",
    user_id="user123",
    metadata={"source": "web"},
    tags=["production"]
)

# Log a span for retrieval
retrieval_span = trace.span(
    name="retrieval",
    input={"query": "What is RAG?"}
)
# ... do retrieval ...
retrieval_span.end(output={"documents": retrieved_docs, "count": 3})

# Log a generation for the LLM call
generation = trace.generation(
    name="llm-response",
    model="gpt-4o-mini",
    input=[{"role": "user", "content": "..."}],
    output="RAG stands for...",
    usage={"input_tokens": 150, "output_tokens": 50}
)

# Add scores for quality tracking
trace.score(
    name="user-feedback",
    value=1,  # thumbs up
    comment="Helpful answer"
)

langfuse.flush()
"""

    print(direct_code)


# =============================================================================
# PART 4: PHOENIX (LOCAL DEBUGGING)
# =============================================================================

def phoenix_setup():
    """
    Set up Phoenix for local development and debugging.

    Phoenix is from Arize AI and provides a local UI for
    exploring traces during development.
    """

    print("\nPHOENIX SETUP (LOCAL DEBUGGING)")
    print("=" * 60)

    setup_code = """
# Installation
# pip install arize-phoenix opentelemetry-api opentelemetry-sdk

# Start Phoenix server
import phoenix as px

# Launch Phoenix in the background
session = px.launch_app()
# Opens UI at http://localhost:6006

# Setup OpenTelemetry tracing
from phoenix.otel import register
from opentelemetry import trace

tracer_provider = register(project_name="my-rag-app")
tracer = trace.get_tracer(__name__)

# Use with LangChain
from phoenix.otel import TracerProvider
from openinference.instrumentation.langchain import LangChainInstrumentor

# Auto-instrument LangChain
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

# Now all LangChain operations are traced!
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")
response = llm.invoke("Hello!")

# View traces at http://localhost:6006
"""

    print(setup_code)

    print("\nPHOENIX FEATURES:")
    print("  - Local UI - no cloud needed")
    print("  - OpenTelemetry based (standard)")
    print("  - Great for development/debugging")
    print("  - Export traces to Arize for production")
    print("  - Embedding visualization")


# =============================================================================
# PART 5: CUSTOM OBSERVABILITY
# =============================================================================

@dataclass
class LLMTrace:
    """Custom trace for LLM operations."""
    trace_id: str
    timestamp: datetime
    operation: str  # "retrieval", "llm", "chain"
    input_data: Dict[str, Any]
    output_data: Optional[Dict[str, Any]] = None
    latency_ms: float = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


class CustomObservability:
    """
    Build your own observability layer.

    Useful when you want full control or need to integrate
    with existing monitoring systems.
    """

    def __init__(self):
        self.traces: List[LLMTrace] = []
        self.costs = {"input": 0, "output": 0, "total": 0}

        # Pricing per 1M tokens (customize for your models)
        self.pricing = {
            "gpt-4o": {"input": 5.0, "output": 15.0},
            "gpt-4o-mini": {"input": 0.15, "output": 0.60},
            "claude-3-5-sonnet": {"input": 3.0, "output": 15.0},
        }

    def trace_llm_call(self, model: str):
        """Decorator to trace LLM calls."""

        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                import uuid

                trace_id = str(uuid.uuid4())[:8]
                start_time = time.time()

                trace = LLMTrace(
                    trace_id=trace_id,
                    timestamp=datetime.now(),
                    operation="llm",
                    input_data={"args": str(args)[:100], "kwargs": str(kwargs)[:100]},
                    metadata={"model": model}
                )

                try:
                    result = func(*args, **kwargs)

                    # Calculate metrics
                    latency = (time.time() - start_time) * 1000

                    # Extract token counts (model-specific)
                    tokens_in = getattr(result, 'usage', {}).get('prompt_tokens', 0)
                    tokens_out = getattr(result, 'usage', {}).get('completion_tokens', 0)

                    # Calculate cost
                    if model in self.pricing:
                        cost = (
                            (tokens_in / 1_000_000) * self.pricing[model]["input"] +
                            (tokens_out / 1_000_000) * self.pricing[model]["output"]
                        )
                    else:
                        cost = 0

                    trace.output_data = {"response": str(result)[:200]}
                    trace.latency_ms = latency
                    trace.tokens_in = tokens_in
                    trace.tokens_out = tokens_out
                    trace.cost_usd = cost

                    self.costs["input"] += (tokens_in / 1_000_000) * self.pricing.get(model, {}).get("input", 0)
                    self.costs["output"] += (tokens_out / 1_000_000) * self.pricing.get(model, {}).get("output", 0)
                    self.costs["total"] = self.costs["input"] + self.costs["output"]

                except Exception as e:
                    trace.error = str(e)
                    raise

                finally:
                    self.traces.append(trace)

                return result

            return wrapper
        return decorator

    def trace_retrieval(self, func):
        """Decorator to trace retrieval operations."""

        @wraps(func)
        def wrapper(*args, **kwargs):
            import uuid

            trace_id = str(uuid.uuid4())[:8]
            start_time = time.time()

            trace = LLMTrace(
                trace_id=trace_id,
                timestamp=datetime.now(),
                operation="retrieval",
                input_data={"query": str(args[0]) if args else str(kwargs)}
            )

            try:
                result = func(*args, **kwargs)
                latency = (time.time() - start_time) * 1000

                trace.output_data = {
                    "num_results": len(result) if hasattr(result, '__len__') else 1,
                    "results_preview": str(result)[:200]
                }
                trace.latency_ms = latency

            except Exception as e:
                trace.error = str(e)
                raise

            finally:
                self.traces.append(trace)

            return result

        return wrapper

    def get_summary(self) -> Dict:
        """Get summary statistics."""
        if not self.traces:
            return {"error": "No traces recorded"}

        llm_traces = [t for t in self.traces if t.operation == "llm"]
        retrieval_traces = [t for t in self.traces if t.operation == "retrieval"]

        return {
            "total_traces": len(self.traces),
            "llm_calls": len(llm_traces),
            "retrieval_calls": len(retrieval_traces),
            "total_tokens_in": sum(t.tokens_in for t in llm_traces),
            "total_tokens_out": sum(t.tokens_out for t in llm_traces),
            "total_cost_usd": sum(t.cost_usd for t in llm_traces),
            "avg_latency_ms": sum(t.latency_ms for t in self.traces) / len(self.traces),
            "errors": len([t for t in self.traces if t.error]),
        }

    def export_traces(self, filepath: str):
        """Export traces to JSON."""
        traces_data = []
        for t in self.traces:
            traces_data.append({
                "trace_id": t.trace_id,
                "timestamp": t.timestamp.isoformat(),
                "operation": t.operation,
                "input": t.input_data,
                "output": t.output_data,
                "latency_ms": t.latency_ms,
                "tokens_in": t.tokens_in,
                "tokens_out": t.tokens_out,
                "cost_usd": t.cost_usd,
                "metadata": t.metadata,
                "error": t.error
            })

        with open(filepath, 'w') as f:
            json.dump(traces_data, f, indent=2)

        print(f"Exported {len(traces_data)} traces to {filepath}")


def custom_observability_example():
    """Demonstrate custom observability."""

    print("\nCUSTOM OBSERVABILITY EXAMPLE")
    print("=" * 60)

    example_code = """
# Initialize observability
obs = CustomObservability()

# Decorate your functions
@obs.trace_llm_call(model="gpt-4o-mini")
def call_llm(prompt: str):
    # Your LLM call here
    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response

@obs.trace_retrieval
def search_documents(query: str):
    # Your retrieval here
    return vectorstore.similarity_search(query, k=3)

# Use normally - tracing is automatic
docs = search_documents("What is RAG?")
response = call_llm(f"Context: {docs}\\n\\nQuestion: What is RAG?")

# Get summary
print(obs.get_summary())
# {
#   "total_traces": 2,
#   "llm_calls": 1,
#   "retrieval_calls": 1,
#   "total_tokens_in": 150,
#   "total_tokens_out": 50,
#   "total_cost_usd": 0.000053,
#   "avg_latency_ms": 450.5,
#   "errors": 0
# }

# Export for analysis
obs.export_traces("traces.json")
"""

    print(example_code)


# =============================================================================
# PART 6: METRICS AND DASHBOARDS
# =============================================================================

def metrics_dashboard():
    """
    Key metrics to track for LLM applications.
    """

    print("\nKEY METRICS FOR LLM APPLICATIONS")
    print("=" * 60)

    metrics = """
┌─────────────────────────────────────────────────────────────────────────────┐
│                         KEY METRICS TO TRACK                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  LATENCY METRICS                                                            │
│  ───────────────                                                            │
│  • E2E Latency (P50, P95, P99)    - Total response time                    │
│  • Retrieval Latency               - Time to fetch documents               │
│  • LLM Latency                     - Time waiting for model                │
│  • Time to First Token (TTFT)      - Streaming responsiveness              │
│                                                                              │
│  COST METRICS                                                               │
│  ────────────                                                               │
│  • Cost per Request                - Track spending                        │
│  • Tokens per Request              - Input vs output breakdown             │
│  • Daily/Monthly Spend             - Budget tracking                       │
│  • Cost by Feature/User            - Attribution                           │
│                                                                              │
│  QUALITY METRICS                                                            │
│  ───────────────                                                            │
│  • User Feedback (thumbs up/down)  - Direct signal                         │
│  • Faithfulness Score              - Grounded in context?                  │
│  • Relevance Score                 - Retrieved right docs?                 │
│  • Hallucination Rate              - Made up info?                         │
│                                                                              │
│  OPERATIONAL METRICS                                                        │
│  ───────────────────                                                        │
│  • Error Rate                      - Failed requests                       │
│  • Rate Limit Hits                 - Capacity issues                       │
│  • Cache Hit Rate                  - Efficiency                            │
│  • Throughput (QPS)                - Load handling                         │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
"""

    print(metrics)

    # Example Prometheus metrics
    print("\nPROMETHEUS METRICS EXAMPLE:")
    print("-" * 50)

    prometheus_code = """
from prometheus_client import Counter, Histogram, Gauge, start_http_server

# Define metrics
llm_requests_total = Counter(
    'llm_requests_total',
    'Total LLM requests',
    ['model', 'status']
)

llm_latency_seconds = Histogram(
    'llm_latency_seconds',
    'LLM request latency',
    ['model'],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
)

llm_tokens_total = Counter(
    'llm_tokens_total',
    'Total tokens used',
    ['model', 'direction']  # direction: input/output
)

llm_cost_dollars = Counter(
    'llm_cost_dollars_total',
    'Total cost in dollars',
    ['model']
)

active_requests = Gauge(
    'llm_active_requests',
    'Currently processing requests'
)

# Usage in your code
def call_llm_with_metrics(model: str, prompt: str):
    active_requests.inc()

    try:
        with llm_latency_seconds.labels(model=model).time():
            response = llm.invoke(prompt)

        # Record success
        llm_requests_total.labels(model=model, status='success').inc()

        # Record tokens
        llm_tokens_total.labels(model=model, direction='input').inc(response.usage.prompt_tokens)
        llm_tokens_total.labels(model=model, direction='output').inc(response.usage.completion_tokens)

        # Record cost
        cost = calculate_cost(model, response.usage)
        llm_cost_dollars.labels(model=model).inc(cost)

        return response

    except Exception as e:
        llm_requests_total.labels(model=model, status='error').inc()
        raise

    finally:
        active_requests.dec()

# Start metrics server
start_http_server(8000)  # Prometheus scrapes from :8000/metrics
"""

    print(prometheus_code)


# =============================================================================
# PART 7: ALERTING
# =============================================================================

def alerting_setup():
    """
    Set up alerts for LLM applications.
    """

    print("\nALERTING SETUP")
    print("=" * 60)

    alerts = """
RECOMMENDED ALERTS:
──────────────────

1. ERROR RATE SPIKE
   Condition: error_rate > 5% for 5 minutes
   Severity: Critical
   Action: Page on-call

2. LATENCY DEGRADATION
   Condition: P95 latency > 5s for 10 minutes
   Severity: Warning
   Action: Slack notification

3. COST SPIKE
   Condition: hourly_cost > 2x daily_average
   Severity: Warning
   Action: Slack + email

4. RATE LIMIT APPROACHING
   Condition: rate_limit_usage > 80%
   Severity: Warning
   Action: Slack notification

5. QUALITY DEGRADATION
   Condition: avg_user_rating < 3.5 (out of 5) for 1 hour
   Severity: Warning
   Action: Slack + create ticket

6. HALLUCINATION SPIKE
   Condition: hallucination_rate > 10%
   Severity: Critical
   Action: Page on-call + reduce traffic
"""

    print(alerts)

    # Example alerting code
    print("\nALERT IMPLEMENTATION EXAMPLE:")
    print("-" * 50)

    alert_code = """
import asyncio
from datetime import datetime, timedelta

class LLMAlertManager:
    def __init__(self, slack_webhook: str):
        self.slack_webhook = slack_webhook
        self.thresholds = {
            "error_rate": 0.05,
            "p95_latency_ms": 5000,
            "hourly_cost_spike": 2.0,
        }

    async def check_error_rate(self, metrics: dict):
        if metrics["error_rate"] > self.thresholds["error_rate"]:
            await self.send_alert(
                severity="critical",
                title="High Error Rate Detected",
                message=f"Error rate: {metrics['error_rate']:.1%}",
            )

    async def check_latency(self, metrics: dict):
        if metrics["p95_latency_ms"] > self.thresholds["p95_latency_ms"]:
            await self.send_alert(
                severity="warning",
                title="High Latency Detected",
                message=f"P95 latency: {metrics['p95_latency_ms']}ms",
            )

    async def check_cost_spike(self, current_cost: float, avg_cost: float):
        if current_cost > avg_cost * self.thresholds["hourly_cost_spike"]:
            await self.send_alert(
                severity="warning",
                title="Cost Spike Detected",
                message=f"Current: ${current_cost:.2f}, Avg: ${avg_cost:.2f}",
            )

    async def send_alert(self, severity: str, title: str, message: str):
        import aiohttp

        color = {"critical": "#FF0000", "warning": "#FFA500"}.get(severity, "#808080")

        payload = {
            "attachments": [{
                "color": color,
                "title": f"[{severity.upper()}] {title}",
                "text": message,
                "ts": datetime.now().timestamp()
            }]
        }

        async with aiohttp.ClientSession() as session:
            await session.post(self.slack_webhook, json=payload)

# Usage
alert_manager = LLMAlertManager(slack_webhook="https://hooks.slack.com/...")

# In your monitoring loop
async def monitoring_loop():
    while True:
        metrics = get_current_metrics()
        await alert_manager.check_error_rate(metrics)
        await alert_manager.check_latency(metrics)
        await asyncio.sleep(60)  # Check every minute
"""

    print(alert_code)


# =============================================================================
# PART 8: DEBUGGING TECHNIQUES
# =============================================================================

def debugging_techniques():
    """
    Techniques for debugging LLM applications.
    """

    print("\nDEBUGGING TECHNIQUES")
    print("=" * 60)

    techniques = """
COMMON ISSUES AND HOW TO DEBUG THEM:
────────────────────────────────────

1. WRONG ANSWERS
   │
   ├─ Check retrieved documents
   │   └─ Are they relevant? Check similarity scores
   │
   ├─ Check prompt formatting
   │   └─ Is context properly included?
   │
   └─ Check model output
       └─ Is it following instructions?

   Debug steps:
   - Log full prompts (not just inputs)
   - Log retrieved documents with scores
   - Compare against known-good examples

2. SLOW RESPONSES
   │
   ├─ Profile each step
   │   ├─ Embedding: usually ~50-200ms
   │   ├─ Retrieval: usually ~50-500ms
   │   └─ LLM: usually ~500-3000ms
   │
   └─ Identify bottleneck
       └─ Is it retrieval? LLM? Network?

   Debug steps:
   - Add timing to each component
   - Check if issues are model-specific
   - Test with smaller context

3. HIGH COSTS
   │
   ├─ Token analysis
   │   ├─ How many tokens per request?
   │   └─ Input vs output ratio?
   │
   └─ Identify expensive queries
       └─ Long contexts? Verbose outputs?

   Debug steps:
   - Track tokens per request
   - Analyze prompt efficiency
   - Consider caching

4. INCONSISTENT OUTPUTS
   │
   ├─ Check temperature settings
   │   └─ Lower = more deterministic
   │
   └─ Check prompt clarity
       └─ Ambiguous instructions?

   Debug steps:
   - Run same query multiple times
   - Compare outputs for patterns
   - Tighten prompt constraints
"""

    print(techniques)

    # Debugging helper code
    print("\nDEBUGGING HELPER CODE:")
    print("-" * 50)

    debug_code = """
class RAGDebugger:
    \"\"\"Helper class for debugging RAG pipelines.\"\"\"

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.debug_log = []

    def log(self, step: str, data: dict):
        entry = {"step": step, "data": data, "timestamp": datetime.now()}
        self.debug_log.append(entry)

        if self.verbose:
            print(f"[DEBUG] {step}:")
            for k, v in data.items():
                print(f"  {k}: {str(v)[:100]}")

    def debug_retrieval(self, query: str, results: list, scores: list):
        self.log("retrieval", {
            "query": query,
            "num_results": len(results),
            "scores": scores,
            "top_result_preview": str(results[0])[:200] if results else None
        })

        # Check for issues
        if not results:
            print("⚠️ WARNING: No results retrieved!")
        elif scores[0] < 0.5:
            print("⚠️ WARNING: Low relevance scores - check query/embeddings")

    def debug_prompt(self, prompt: str, context: str, question: str):
        self.log("prompt", {
            "prompt_length": len(prompt),
            "context_length": len(context),
            "question": question,
            "prompt_preview": prompt[:500]
        })

        # Check for issues
        if len(context) > 10000:
            print("⚠️ WARNING: Very long context - may cause issues")
        if "{context}" in prompt and not context:
            print("⚠️ WARNING: Context placeholder but no context provided")

    def debug_response(self, response: str, expected_format: str = None):
        self.log("response", {
            "response_length": len(response),
            "response_preview": response[:300]
        })

        # Check for issues
        if "I don't know" in response or "I cannot" in response:
            print("ℹ️ INFO: Model declined to answer")
        if expected_format and expected_format not in response:
            print(f"⚠️ WARNING: Expected format '{expected_format}' not found")

    def export_debug_log(self, filepath: str):
        import json
        with open(filepath, 'w') as f:
            json.dump([
                {**e, "timestamp": e["timestamp"].isoformat()}
                for e in self.debug_log
            ], f, indent=2)

# Usage
debugger = RAGDebugger(verbose=True)

# In your RAG pipeline
results = retriever.search(query)
debugger.debug_retrieval(query, results, [r.score for r in results])

prompt = format_prompt(context, question)
debugger.debug_prompt(prompt, context, question)

response = llm.invoke(prompt)
debugger.debug_response(response)
"""

    print(debug_code)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 4.5: OBSERVABILITY AND TRACING FOR LLM APPLICATIONS")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("PART 1: LangSmith Setup")
    print("=" * 70)
    langsmith_setup()

    print("\n" + "=" * 70)
    print("PART 2: LangSmith with RAG")
    print("=" * 70)
    langsmith_with_rag()

    print("\n" + "=" * 70)
    print("PART 3: Langfuse (Open Source)")
    print("=" * 70)
    langfuse_setup()

    print("\n" + "=" * 70)
    print("PART 4: Phoenix (Local Debugging)")
    print("=" * 70)
    phoenix_setup()

    print("\n" + "=" * 70)
    print("PART 5: Custom Observability")
    print("=" * 70)
    custom_observability_example()

    print("\n" + "=" * 70)
    print("PART 6: Metrics and Dashboards")
    print("=" * 70)
    metrics_dashboard()

    print("\n" + "=" * 70)
    print("PART 7: Alerting")
    print("=" * 70)
    alerting_setup()

    print("\n" + "=" * 70)
    print("PART 8: Debugging Techniques")
    print("=" * 70)
    debugging_techniques()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. CHOOSE YOUR TOOL:
       - LangSmith: Best for LangChain, managed, great UX
       - Langfuse: Open source, self-hostable
       - Phoenix: Local development, no cloud needed
       - Custom: Full control, existing infrastructure

    2. KEY METRICS TO TRACK:
       - Latency (E2E, retrieval, LLM)
       - Cost (per request, daily, by feature)
       - Quality (user feedback, faithfulness)
       - Operations (errors, rate limits, cache hits)

    3. SET UP ALERTS:
       - Error rate spikes
       - Latency degradation
       - Cost anomalies
       - Quality drops

    4. DEBUG SYSTEMATICALLY:
       - Log full prompts and responses
       - Track retrieval quality
       - Profile each component
       - Compare against baselines

    NEXT: Module 5 - Cloud Platforms (AWS, GCP, Azure)
    """)
