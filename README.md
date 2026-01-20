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
│  Module 0: LLM Foundations (START HERE)                                 │
│  ──────────────────────────────────────                                 │
│  • Transformer architecture and attention                               │
│  • Tokenization and embeddings deep dive                               │
│  • Fine-tuning: LoRA, QLoRA, PEFT                                      │
│  • Model selection: GPT-4, Claude, Llama, Mistral                      │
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
│  • Observability: LangSmith, Langfuse, Phoenix                         │
│                                                                         │
│  Module 5: Cloud Platforms (AWS, GCP, Azure)                           │
│  ───────────────────────────────────────────                           │
│  • AWS: Bedrock, OpenSearch, Knowledge Bases                           │
│  • GCP: Vertex AI, Gemini, Vector Search                               │
│  • Azure: OpenAI Service, AI Search, AI Studio                         │
│  • Architecture patterns and cost comparison                           │
│                                                                         │
│  Module 6: Advanced RAG & Agents                                        │
│  ───────────────────────────────                                        │
│  • Advanced retrieval: HyDE, reranking, hybrid                         │
│  • Graph RAG with Neo4j                                                 │
│  • Multimodal RAG (images, PDFs, audio)                                │
│  • LlamaIndex deep dive                                                 │
│  • Agentic RAG patterns                                                 │
│                                                                         │
│  Module 7: Capstone Projects                                            │
│  ───────────────────────────                                            │
│  • Project 1: Customer Support Chatbot                                  │
│  • Project 2: Code Repository Assistant                                 │
│  • Project 3: Multimodal Document Search                               │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Prerequisites (Before You Start)

### What You Should Know

| Skill | Level Required | If You Need to Learn |
|-------|----------------|----------------------|
| Python | Basic (functions, loops, packages) | [Python for Beginners](https://www.python.org/about/gettingstarted/) |
| Command Line | Basic (cd, pip, python) | [Command Line Basics](https://tutorial.djangogirls.org/en/intro_to_command_line/) |
| Git | Optional | [Git Handbook](https://guides.github.com/introduction/git-handbook/) |

### Software Requirements

- Python 3.10 or higher
- 8GB RAM minimum (16GB recommended for local models)
- 10GB disk space for models

---

## Quick Start (Step-by-Step for Beginners)

### Step 1: Set Up Your Environment

```bash
# 1. Open terminal and navigate to this folder
cd genai-rag-engineer

# 2. Create a virtual environment (isolates packages)
python -m venv venv

# 3. Activate it
# Windows:
.\venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# You should see (venv) at the start of your prompt
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
# This takes 2-5 minutes - installs LangChain, ChromaDB, etc.
```

### Step 3: Choose Your LLM (Pick ONE)

**Option A: Ollama - FREE, Runs Locally (RECOMMENDED)**
```bash
# 1. Download Ollama from https://ollama.ai
# 2. Install it, then in terminal:
ollama pull llama3.2          # Language model (~2GB)
ollama pull nomic-embed-text  # Embedding model (~300MB)
# 3. That's it! Code auto-detects Ollama
```

**Option B: OpenAI - Paid (~$5-10 for full challenge)**
```bash
# 1. Get API key from https://platform.openai.com/api-keys
# 2. Create .env file in project root:
echo "OPENAI_API_KEY=sk-your-key-here" > .env
```

**Option C: HuggingFace - Free tier**
```bash
# 1. Get token from https://huggingface.co/settings/tokens
# 2. Create .env file:
echo "HUGGINGFACE_TOKEN=hf_your-token" > .env
```

### Step 4: Run Your First RAG Pipeline!

```bash
cd module-1-rag-fundamentals
python 01_basic_rag.py
```

**What you should see:**
```
Using Ollama (local)...
Step 2: Created 5 sample documents
Step 3: Split into 8 chunks
Step 4: Created vector store
Step 5: RAG chain ready!

Query: What is RAG?
Answer: RAG (Retrieval-Augmented Generation) is a technique...
```

### Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'langchain'` | Run `pip install -r requirements.txt` |
| `Ollama connection refused` | Start Ollama app or run `ollama serve` |
| `OpenAI API key invalid` | Check `.env` file has correct key |
| `Out of memory` | Use smaller Ollama model: `ollama pull phi3` |

---

## Challenge Structure

```
genai-rag-engineer/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .env.example                       # API key template
│
├── module-0-llm-foundations/          # LLM basics - START HERE (4 files)
│   ├── 01_transformer_architecture.py # How transformers work, attention
│   ├── 02_tokenization_embeddings.py  # BPE, tiktoken, embedding spaces
│   ├── 03_fine_tuning_basics.py       # LoRA, QLoRA, PEFT techniques
│   └── 04_model_selection.py          # GPT-4 vs Claude vs Llama comparison
│
├── module-1-rag-fundamentals/         # RAG basics (3 files)
│   ├── 01_basic_rag.py               # Complete RAG pipeline from scratch
│   ├── 02_chunking_strategies.py     # Text splitting techniques compared
│   └── 03_embedding_models.py        # OpenAI vs HuggingFace vs Ollama
│
├── module-2-langchain/                # LangChain deep dive (4 files)
│   ├── 01_chains_basics.py           # LCEL syntax, chain patterns
│   ├── 02_document_qa.py             # Full document Q&A system
│   ├── 03_agents_tools.py            # ReAct agents, custom tools
│   └── 04_memory_systems.py          # Buffer, window, summary memory
│
├── module-3-prompt-engineering/       # Prompts and safety (4 files)
│   ├── 01_prompt_templates.py        # Structured prompt design
│   ├── 02_few_shot_learning.py       # Dynamic example selection
│   ├── 03_chain_of_thought.py        # CoT, self-consistency, ToT
│   └── 04_guardrails_safety.py       # Injection defense, PII, rate limiting
│
├── module-4-mlops/                    # Production deployment (5 files)
│   ├── 01_fastapi_deployment.py      # Complete FastAPI RAG service
│   ├── 02_docker_containerization.py # Dockerfile & docker-compose generator
│   ├── 03_evaluation_ragas.py        # RAGAS metrics implementation
│   ├── 04_cost_optimization.py       # Caching, routing, token tracking
│   └── 05_observability_tracing.py   # LangSmith, Langfuse, Phoenix tracing
│
├── module-5-cloud-platforms/          # Cloud services (3 files)
│   ├── 01_aws_genai_services.py      # Bedrock, OpenSearch, architecture
│   ├── 02_gcp_genai_services.py      # Vertex AI, Gemini, Vector Search
│   └── 03_azure_genai_services.py    # Azure OpenAI, AI Search, comparison
│
├── module-6-advanced-rag/             # Advanced RAG techniques (6 files)
│   ├── 01_advanced_retrieval.py      # HyDE, reranking, hybrid search
│   ├── 02_graph_rag.py               # Knowledge graphs with Neo4j
│   ├── 03_multimodal_rag.py          # Images, PDFs, audio processing
│   ├── 04_vector_db_comparison.py    # Chroma vs Pinecone vs Qdrant vs Weaviate
│   ├── 05_llamaindex_deep_dive.py    # LlamaIndex advanced features
│   └── 06_agentic_rag.py             # Self-correcting & autonomous RAG
│
├── module-7-capstone-projects/        # Real-world projects (3 projects)
│   ├── project_1_doc_chatbot/        # Customer support chatbot with guardrails
│   ├── project_2_code_assistant/     # Code repository Q&A system
│   └── project_3_multimodal_search/  # Search engine for docs with images/tables
│
├── interview-prep/                    # Interview preparation
│   ├── README.md                     # Top interview Q&A
│   └── solutions/                    # Coding challenge solutions
│       ├── challenge_1_solution.py   # Build RAG pipeline
│       ├── challenge_2_solution.py   # Implement guardrails
│       └── challenge_3_solution.py   # Evaluate retrieval quality
│
└── data/                              # Sample documents
    ├── README.md                     # Data usage guide
    └── sample-docs/                  # Practice documents
        ├── ml_fundamentals.txt       # Machine learning guide
        ├── rag_systems.txt           # RAG architecture guide
        └── langchain_guide.txt       # LangChain framework guide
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

### Module 1 Files Explained

| File | What You'll Learn | Key Skills |
|------|-------------------|------------|
| `01_basic_rag.py` | Build a complete RAG pipeline step-by-step. Load documents, chunk them, embed, store in ChromaDB, and query with LLM | Document loading, chunking, vector stores, retrieval chains |
| `02_chunking_strategies.py` | Compare 5 different text splitters and understand when to use each. See how chunk size affects retrieval quality | CharacterTextSplitter, RecursiveCharacterTextSplitter, TokenTextSplitter, semantic chunking |
| `03_embedding_models.py` | Compare OpenAI, HuggingFace, and Ollama embeddings. Measure similarity and understand trade-offs | Embedding selection, cosine similarity, cost vs quality |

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

### Module 2 Files Explained

| File | What You'll Learn | Key Skills |
|------|-------------------|------------|
| `01_chains_basics.py` | Master LCEL (LangChain Expression Language) with the pipe operator. Build simple chains, multi-step chains, parallel execution, and routing | LCEL syntax, RunnablePassthrough, RunnableLambda, chain composition |
| `02_document_qa.py` | Build a production-ready document Q&A system. Load multiple document types, create retrievers, add conversation memory | TextLoader, WebBaseLoader, RetrievalQA, ConversationalRetrievalChain |
| `03_agents_tools.py` | Create AI agents that can use tools. Build custom tools, understand ReAct pattern, handle errors | @tool decorator, StructuredTool, AgentExecutor, tool selection |
| `04_memory_systems.py` | Implement different memory types for chatbots. Understand when to use each type | BufferMemory, WindowMemory, SummaryMemory, EntityMemory, CombinedMemory |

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

### Module 3 Files Explained

| File | What You'll Learn | Key Skills |
|------|-------------------|------------|
| `01_prompt_templates.py` | Design effective prompts with proper structure. Learn the 5 components of good prompts and common anti-patterns | Role, context, task, format, constraints; PromptTemplate, ChatPromptTemplate |
| `02_few_shot_learning.py` | Use examples to teach LLMs new tasks. Implement static and dynamic example selection | FewShotPromptTemplate, SemanticSimilarityExampleSelector, example diversity |
| `03_chain_of_thought.py` | Improve reasoning with step-by-step prompting. Implement self-consistency and understand when CoT helps | Zero-shot CoT, few-shot CoT, self-consistency voting, Tree-of-Thought |
| `04_guardrails_safety.py` | Build production-safe LLM apps. Detect attacks, filter PII, block toxic content, rate limit | Prompt injection defense, regex patterns, PII masking, RateLimiter class |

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

### Module 4 Files Explained

| File | What You'll Learn | Key Skills |
|------|-------------------|------------|
| `01_fastapi_deployment.py` | Deploy RAG as a REST API. Build production endpoints with proper request/response models, health checks, async handling | FastAPI, Pydantic models, lifespan events, CORS, background tasks |
| `02_docker_containerization.py` | Containerize your RAG app. Generates Dockerfile, docker-compose.yml with Ollama, ChromaDB, Redis, monitoring | Multi-stage builds, docker-compose services, health checks, volumes |
| `03_evaluation_ragas.py` | Measure RAG quality with metrics. Implement Recall@K, MRR, NDCG, faithfulness scoring | RAGAS framework, retrieval metrics, evaluation pipelines, test set creation |
| `04_cost_optimization.py` | Reduce LLM API costs by 50%+. Token tracking, caching, model routing, prompt compression | TokenTracker, LLMCache, ModelRouter, cost-per-query analysis |

---

## Module 5: Cloud Platforms (AWS, GCP, Azure)

### Cloud GenAI Services Comparison

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    CLOUD GENAI SERVICES COMPARISON                      │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  AWS                     GCP                      Azure                 │
│  ───                     ───                      ─────                 │
│  • Bedrock               • Vertex AI              • Azure OpenAI        │
│  • OpenSearch Serverless • Gemini                 • AI Search           │
│  • Knowledge Bases       • Vector Search          • AI Studio           │
│  • SageMaker            • AI Search              • Prompt Flow         │
│                                                                         │
│  Best For:              Best For:                Best For:             │
│  Enterprise scale,      Multimodal (Gemini),     Enterprise + OpenAI,  │
│  multiple model         Google ecosystem,        Microsoft ecosystem,  │
│  providers              BigQuery integration     Hybrid search         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### When to Choose Which Platform?

| Scenario | Recommended Platform | Why |
|----------|---------------------|-----|
| Already using AWS | **AWS Bedrock** | Native integration, same billing |
| Need GPT-4/OpenAI | **Azure OpenAI** | Exclusive enterprise OpenAI access |
| Multimodal (images/video) | **GCP Vertex AI** | Gemini excels at multimodal |
| Want multiple LLMs | **AWS Bedrock** | Anthropic, AI21, Cohere in one place |
| Hybrid search needs | **Azure AI Search** | Best keyword + vector + semantic |
| Cost-sensitive | **GCP Vertex AI** | Often lowest per-token pricing |

### Module 5 Files Explained

| File | What You'll Learn | Key Skills |
|------|-------------------|------------|
| `01_aws_genai_services.py` | Build RAG on AWS with Bedrock for LLMs, OpenSearch for vectors, and Knowledge Bases for managed RAG. Learn architecture patterns for serverless and containerized deployments | Bedrock API, boto3, OpenSearch Serverless, Knowledge Base configuration, Lambda integration |
| `02_gcp_genai_services.py` | Build RAG on GCP with Vertex AI, Gemini models, and Vector Search. Understand GCP's multimodal strengths and BigQuery integration | Vertex AI SDK, Gemini API, Vector Search indexes, Cloud Run deployment, Vertex AI Search |
| `03_azure_genai_services.py` | Build RAG on Azure with Azure OpenAI and AI Search's hybrid search. Learn enterprise deployment with AI Studio and Prompt Flow. Includes 3-cloud comparison | Azure OpenAI SDK, AI Search (keyword + vector + semantic), AI Studio, Prompt Flow, compliance features |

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

## Learning Path

### Recommended Order

**Week 1: Foundations (Start Here)**
```
Day 1: Module 0 (LLM Foundations)
  → 01_transformer_architecture.py: How LLMs work internally
  → 02_tokenization_embeddings.py : Tokenizers and embeddings
  → 03_fine_tuning_basics.py      : When and how to fine-tune
  → 04_model_selection.py         : Choose the right model

Day 2-3: Module 1 (RAG Fundamentals)
  → 01_basic_rag.py         : Understand the complete pipeline
  → 02_chunking_strategies.py: Learn text splitting
  → 03_embedding_models.py   : Compare embedding options
```

**Week 2: Frameworks**
```
Day 4-5: Module 2 (LangChain)
  → 01_chains_basics.py     : Master LCEL syntax
  → 02_document_qa.py       : Build document Q&A
  → 03_agents_tools.py      : Create autonomous agents
  → 04_memory_systems.py    : Add conversation memory
```

**Week 3: Production Skills**
```
Day 6-7: Module 3 (Prompt Engineering)
  → 01_prompt_templates.py  : Design effective prompts
  → 02_few_shot_learning.py : Teach LLMs with examples
  → 03_chain_of_thought.py  : Improve reasoning
  → 04_guardrails_safety.py : Make apps production-safe

Day 8: Module 4 (MLOps)
  → 01_fastapi_deployment.py: Deploy as API
  → 02_docker_containerization.py: Containerize
  → 03_evaluation_ragas.py  : Measure quality
  → 04_cost_optimization.py : Reduce costs
  → 05_observability_tracing.py: Monitor with LangSmith/Langfuse
```

**Week 4: Cloud Deployment**
```
Day 9-10: Module 5 (Cloud Platforms)
  → 01_aws_genai_services.py  : AWS Bedrock, OpenSearch, Knowledge Bases
  → 02_gcp_genai_services.py  : GCP Vertex AI, Gemini, Vector Search
  → 03_azure_genai_services.py: Azure OpenAI, AI Search, 3-cloud comparison
```

**Week 5: Advanced Techniques**
```
Day 11-13: Module 6 (Advanced RAG)
  → 01_advanced_retrieval.py  : HyDE, reranking, hybrid search
  → 02_graph_rag.py           : Knowledge graphs with Neo4j
  → 03_multimodal_rag.py      : Images, PDFs, audio
  → 04_vector_db_comparison.py: Compare vector databases
  → 05_llamaindex_deep_dive.py: LlamaIndex advanced features
  → 06_agentic_rag.py         : Self-correcting & autonomous RAG
```

**Week 6: Capstone Projects**
```
Day 14-21: Module 7 (Capstone Projects)
  → project_1_doc_chatbot/    : Build customer support chatbot
  → project_2_code_assistant/ : Build code Q&A system
  → project_3_multimodal_search/: Build multimodal search engine
```

**Interview Prep**
```
→ interview-prep/README.md           : Study top questions
→ interview-prep/solutions/          : Practice coding challenges
```

### Completion Checklist

**Module 0: LLM Foundations**
- [ ] Understand transformer architecture and attention mechanism
- [ ] Learn tokenization: BPE, tiktoken, context windows
- [ ] Know when to fine-tune vs use RAG
- [ ] Compare models and understand cost/performance trade-offs

**Module 1: RAG Fundamentals**
- [ ] Run 01_basic_rag.py and understand each step
- [ ] Experiment with different chunk sizes in 02_chunking_strategies.py
- [ ] Compare embeddings and pick one for your use case

**Module 2: LangChain**
- [ ] Build a chain using LCEL pipe operator
- [ ] Create a document Q&A system with your own documents
- [ ] Build an agent with at least 2 custom tools
- [ ] Add memory to maintain conversation context

**Module 3: Prompt Engineering**
- [ ] Write prompts using the 5-component structure
- [ ] Implement few-shot learning for a classification task
- [ ] Use chain-of-thought for a math/reasoning problem
- [ ] Build a complete guardrails pipeline

**Module 4: MLOps**
- [ ] Deploy your RAG system with FastAPI
- [ ] Generate Docker files and run with docker-compose
- [ ] Evaluate your system with RAGAS metrics
- [ ] Implement caching to reduce API costs
- [ ] Set up observability with LangSmith or Langfuse

**Module 5: Cloud Platforms**
- [ ] Understand AWS Bedrock and when to use Knowledge Bases vs custom RAG
- [ ] Learn GCP Vertex AI and Gemini's multimodal capabilities
- [ ] Implement Azure AI Search with hybrid search (keyword + vector + semantic)
- [ ] Compare costs, features, and best-fit scenarios across all 3 clouds

**Module 6: Advanced RAG**
- [ ] Implement HyDE and query transformation
- [ ] Build a Graph RAG system with Neo4j
- [ ] Process multimodal documents (images, PDFs)
- [ ] Compare vector databases and choose one for production
- [ ] Use LlamaIndex for complex retrieval patterns
- [ ] Build an agentic RAG system that self-corrects

**Module 7: Capstone Projects**
- [ ] Complete Project 1: Customer Support Chatbot
- [ ] Complete Project 2: Code Repository Assistant
- [ ] Complete Project 3: Multimodal Document Search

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
