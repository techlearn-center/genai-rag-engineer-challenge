# Generative AI Engineer Challenge

## Master RAG, LLMs, and Production AI Systems

This comprehensive challenge prepares you for **Generative AI Engineer** roles by covering the complete stack: RAG pipelines, LangChain/LlamaIndex, prompt engineering, guardrails, and MLOps.

**Target Role:** Generative AI Engineer, ML Engineer, AI Platform Engineer

---

## What You'll Learn

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    GENERATIVE AI ENGINEER SKILLS                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Module 1: RAG Pipeline Fundamentals                                    │
│  ────────────────────────────────────                                   │
│  • Document loading and chunking strategies                             │
│  • Embedding models (OpenAI, HuggingFace, local)                       │
│  • Vector databases (ChromaDB, Pinecone, FAISS)                        │
│  • Retrieval strategies and reranking                                   │
│                                                                         │
│  Module 2: LangChain & LlamaIndex                                       │
│  ─────────────────────────────────                                      │
│  • Chains, agents, and tools                                            │
│  • Document Q&A systems                                                 │
│  • Memory and conversation management                                   │
│  • Custom retrievers and callbacks                                      │
│                                                                         │
│  Module 3: Prompt Engineering & Safety                                  │
│  ─────────────────────────────────────                                  │
│  • Prompt templates and few-shot learning                              │
│  • Chain-of-thought reasoning                                           │
│  • Guardrails and safety filters                                        │
│  • Prompt injection defense                                             │
│                                                                         │
│  Module 4: MLOps for GenAI                                              │
│  ─────────────────────────────                                          │
│  • Dockerizing LLM applications                                         │
│  • FastAPI endpoints for inference                                      │
│  • Evaluation metrics (RAGAS, faithfulness)                            │
│  • Cost optimization and latency                                        │
│  • Observability and monitoring                                         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Prerequisites

```bash
# Python 3.10+
python --version

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
.\venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### API Keys Required

```bash
# Option 1: OpenAI (recommended for learning)
export OPENAI_API_KEY="sk-..."

# Option 2: Free alternatives
# - Ollama (local): https://ollama.ai
# - HuggingFace: export HUGGINGFACE_TOKEN="hf_..."
# - Google AI: export GOOGLE_API_KEY="..."
```

### Run Your First RAG Pipeline

```bash
cd module-1-rag-fundamentals
python 01_basic_rag.py
```

---

## Challenge Structure

```
genai-rag-engineer/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .env.example                       # API key template
│
├── module-1-rag-fundamentals/         # RAG basics
│   ├── 01_basic_rag.py               # Simple RAG pipeline
│   ├── 02_chunking_strategies.py     # Text splitting techniques
│   ├── 03_embedding_models.py        # Compare embeddings
│   ├── 04_vector_stores.py           # ChromaDB, FAISS
│   └── 05_retrieval_evaluation.py    # Measure retrieval quality
│
├── module-2-langchain/                # LangChain deep dive
│   ├── 01_chains_basics.py           # LLMChain, Sequential
│   ├── 02_document_qa.py             # RetrievalQA
│   ├── 03_agents_tools.py            # Agents and custom tools
│   ├── 04_memory.py                  # Conversation memory
│   └── 05_callbacks.py               # Logging and streaming
│
├── module-3-prompt-engineering/       # Prompts and safety
│   ├── 01_prompt_templates.py        # Structured prompts
│   ├── 02_few_shot.py                # Few-shot learning
│   ├── 03_chain_of_thought.py        # CoT reasoning
│   ├── 04_guardrails.py              # Safety filters
│   └── 05_prompt_injection.py        # Defense techniques
│
├── module-4-mlops/                    # Production deployment
│   ├── Dockerfile                    # Container setup
│   ├── app/
│   │   ├── main.py                   # FastAPI app
│   │   ├── rag_service.py            # RAG logic
│   │   └── config.py                 # Settings
│   ├── evaluation/
│   │   ├── ragas_eval.py             # RAGAS metrics
│   │   └── custom_metrics.py         # Your metrics
│   └── docker-compose.yml            # Full stack
│
├── interview-prep/                    # Interview questions
│   └── README.md                     # Q&A with hands-on
│
├── data/                              # Sample documents
│   ├── sample_docs/                  # PDF, TXT files
│   └── test_queries.json             # Test questions
│
└── solutions/                         # Complete solutions
```

---

## Module 1: RAG Pipeline Fundamentals

### What is RAG?

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    RAG (Retrieval-Augmented Generation)                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   User Query                                                            │
│       │                                                                 │
│       ▼                                                                 │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐                │
│   │   Embed     │───▶│   Search    │───▶│  Retrieve   │                │
│   │   Query     │    │   Vector DB │    │  Top-K Docs │                │
│   └─────────────┘    └─────────────┘    └─────────────┘                │
│                                               │                         │
│                                               ▼                         │
│                              ┌─────────────────────────────┐            │
│                              │     Augmented Prompt        │            │
│                              │  ┌───────────────────────┐  │            │
│                              │  │ Context: [retrieved]  │  │            │
│                              │  │ Question: [user]      │  │            │
│                              │  │ Answer:               │  │            │
│                              │  └───────────────────────┘  │            │
│                              └─────────────────────────────┘            │
│                                               │                         │
│                                               ▼                         │
│                              ┌─────────────────────────────┐            │
│                              │          LLM                │            │
│                              │   (GPT-4, Claude, Llama)   │            │
│                              └─────────────────────────────┘            │
│                                               │                         │
│                                               ▼                         │
│                                     Generated Answer                    │
│                                  (grounded in your data)                │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Why RAG?

| Approach | Pros | Cons |
|----------|------|------|
| **Fine-tuning** | Baked-in knowledge | Expensive, static, hallucinations |
| **RAG** | Fresh data, traceable, cheaper | Retrieval quality matters |
| **RAG + Fine-tuning** | Best of both | Most complex |

### Key Concepts

1. **Chunking**: Splitting documents into smaller pieces
2. **Embedding**: Converting text to vectors
3. **Vector Store**: Database for similarity search
4. **Retrieval**: Finding relevant chunks
5. **Generation**: LLM creates answer from context

---

## Module 2: LangChain & LlamaIndex

### When to Use What?

| Framework | Best For | Key Features |
|-----------|----------|--------------|
| **LangChain** | Complex chains, agents | Modular, many integrations |
| **LlamaIndex** | Document Q&A, RAG | Optimized for retrieval |
| **Both** | Production systems | Use strengths of each |

### Core LangChain Concepts

```python
# Chains: Sequential operations
chain = prompt | llm | output_parser

# Agents: LLM decides which tools to use
agent = create_react_agent(llm, tools, prompt)

# Memory: Conversation history
memory = ConversationBufferMemory()

# Retrievers: Get relevant documents
retriever = vectorstore.as_retriever(k=5)
```

---

## Module 3: Prompt Engineering & Safety

### Prompt Template Structure

```python
template = """You are a helpful assistant for {company}.

Context from knowledge base:
{context}

User question: {question}

Instructions:
- Only answer based on the context provided
- If you don't know, say "I don't have that information"
- Be concise and professional

Answer:"""
```

### Guardrails

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         GUARDRAILS PIPELINE                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   User Input                                                            │
│       │                                                                 │
│       ▼                                                                 │
│   ┌─────────────────────────────────────────┐                          │
│   │         INPUT VALIDATION                 │                          │
│   │  • Prompt injection detection            │                          │
│   │  • PII detection                         │                          │
│   │  • Content moderation                    │                          │
│   └─────────────────────────────────────────┘                          │
│       │                                                                 │
│       ▼                                                                 │
│   ┌─────────────────────────────────────────┐                          │
│   │         LLM PROCESSING                   │                          │
│   └─────────────────────────────────────────┘                          │
│       │                                                                 │
│       ▼                                                                 │
│   ┌─────────────────────────────────────────┐                          │
│   │         OUTPUT VALIDATION                │                          │
│   │  • Factuality check                      │                          │
│   │  • Toxicity filter                       │                          │
│   │  • Hallucination detection               │                          │
│   └─────────────────────────────────────────┘                          │
│       │                                                                 │
│       ▼                                                                 │
│   Safe Response                                                         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Module 4: MLOps for GenAI

### Production Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    PRODUCTION RAG ARCHITECTURE                          │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   Client                                                                │
│     │                                                                   │
│     ▼                                                                   │
│   ┌─────────────┐                                                       │
│   │   API GW    │  (Rate limiting, auth)                               │
│   └─────────────┘                                                       │
│     │                                                                   │
│     ▼                                                                   │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐                │
│   │  FastAPI    │───▶│   Redis     │    │  Postgres   │                │
│   │  Service    │    │   Cache     │    │  (metadata) │                │
│   └─────────────┘    └─────────────┘    └─────────────┘                │
│     │                                                                   │
│     ├──────────────────┬──────────────────┐                            │
│     ▼                  ▼                  ▼                            │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                    │
│   │  Vector DB  │  │  LLM API    │  │ Embeddings  │                    │
│   │  (Pinecone) │  │  (OpenAI)   │  │   API       │                    │
│   └─────────────┘  └─────────────┘  └─────────────┘                    │
│                                                                         │
│   ┌─────────────────────────────────────────────────────┐              │
│   │               OBSERVABILITY                          │              │
│   │   • Prometheus metrics                               │              │
│   │   • LangSmith / Langfuse tracing                    │              │
│   │   • Cost tracking                                    │              │
│   └─────────────────────────────────────────────────────┘              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Key Metrics to Track

| Metric | What It Measures | Target |
|--------|------------------|--------|
| **Latency P95** | Response time | < 3 seconds |
| **Faithfulness** | Answer matches context | > 0.8 |
| **Relevance** | Retrieved docs useful | > 0.7 |
| **Cost per query** | API spend | < $0.05 |
| **Hallucination rate** | Made-up facts | < 5% |

---

## Evaluation Framework (RAGAS)

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,        # Is answer supported by context?
    answer_relevancy,    # Does answer address question?
    context_precision,   # Are retrieved docs relevant?
    context_recall,      # Did we get all needed info?
)

result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_precision]
)
```

---

## Tasks Overview

### Module 1 Tasks
- [ ] Task 1.1: Build a basic RAG pipeline
- [ ] Task 1.2: Compare chunking strategies
- [ ] Task 1.3: Evaluate different embedding models
- [ ] Task 1.4: Set up ChromaDB and FAISS
- [ ] Task 1.5: Implement hybrid search (keyword + semantic)

### Module 2 Tasks
- [ ] Task 2.1: Create a document Q&A chain
- [ ] Task 2.2: Build a ReAct agent with tools
- [ ] Task 2.3: Add conversation memory
- [ ] Task 2.4: Implement streaming responses
- [ ] Task 2.5: Custom retriever with reranking

### Module 3 Tasks
- [ ] Task 3.1: Design prompt templates
- [ ] Task 3.2: Implement few-shot learning
- [ ] Task 3.3: Add chain-of-thought reasoning
- [ ] Task 3.4: Build guardrails pipeline
- [ ] Task 3.5: Defend against prompt injection

### Module 4 Tasks
- [ ] Task 4.1: Dockerize RAG application
- [ ] Task 4.2: Create FastAPI endpoints
- [ ] Task 4.3: Implement RAGAS evaluation
- [ ] Task 4.4: Add caching layer
- [ ] Task 4.5: Set up monitoring dashboard

---

## Cost-Free Learning Options

### Option 1: Ollama (100% Local, Free)

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Download models
ollama pull llama2
ollama pull nomic-embed-text

# Use in code
from langchain_ollama import OllamaLLM, OllamaEmbeddings

llm = OllamaLLM(model="llama2")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
```

### Option 2: HuggingFace (Free tier)

```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

### Option 3: OpenAI (Pay per use, ~$5-10 for full challenge)

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

llm = ChatOpenAI(model="gpt-3.5-turbo")  # Cheapest
embeddings = OpenAIEmbeddings()
```

---

## Interview Prep

See [interview-prep/README.md](interview-prep/README.md) for:

- Top 20 GenAI interview questions with answers
- Hands-on scenarios to practice
- System design questions
- Code challenges

---

## Resources

### Documentation
- [LangChain Docs](https://python.langchain.com/docs/)
- [LlamaIndex Docs](https://docs.llamaindex.ai/)
- [OpenAI API](https://platform.openai.com/docs)
- [ChromaDB](https://docs.trychroma.com/)

### Papers
- [RAG Original Paper](https://arxiv.org/abs/2005.11401)
- [Chain-of-Thought](https://arxiv.org/abs/2201.11903)
- [RAGAS Evaluation](https://arxiv.org/abs/2309.15217)

### Courses
- [DeepLearning.AI - LangChain](https://www.deeplearning.ai/short-courses/)
- [LlamaIndex Bootcamp](https://docs.llamaindex.ai/en/stable/getting_started/starter_tutorials/)

---

## Next Steps After This Challenge

1. **Build a Portfolio Project**: Document Q&A for a specific domain
2. **Contribute to Open Source**: LangChain, LlamaIndex, ChromaDB
3. **Get Certified**: AWS ML Specialty, Google Cloud ML
4. **Apply for Roles**: GenAI Engineer, ML Engineer, AI Platform

---

**Let's build AI systems that actually work in production! 🚀**
