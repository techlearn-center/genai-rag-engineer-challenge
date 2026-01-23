# GenAI & RAG Glossary

A comprehensive glossary of terms for the Generative AI Engineer Challenge. Terms are organized alphabetically within categories.

---

## Table of Contents

1. [Core Concepts](#core-concepts)
2. [LLM Architecture](#llm-architecture)
3. [RAG Components](#rag-components)
4. [Embeddings & Vectors](#embeddings--vectors)
5. [Frameworks & Tools](#frameworks--tools)
6. [Prompt Engineering](#prompt-engineering)
7. [Evaluation & Metrics](#evaluation--metrics)
8. [MLOps & Production](#mlops--production)
9. [Cloud Services](#cloud-services)
10. [Common Abbreviations](#common-abbreviations)

---

## Core Concepts

### Generative AI
AI systems that create new content (text, images, code, audio) rather than just classifying or predicting. Examples: ChatGPT, DALL-E, GitHub Copilot.

### Large Language Model (LLM)
A neural network trained on massive text datasets that can understand and generate human-like text. Examples: GPT-4, Claude, Llama, Mistral.

### RAG (Retrieval-Augmented Generation)
A technique that combines information retrieval with text generation. Instead of relying solely on what the model "knows," RAG retrieves relevant documents and uses them to generate more accurate, grounded answers.

```
User Query → Retrieve Documents → Augment Prompt → Generate Answer
```

### Fine-tuning
The process of further training a pre-trained model on a specific dataset to adapt it for a particular task or domain. Makes the model "specialize."

### Inference
The process of using a trained model to make predictions or generate outputs. When you ask ChatGPT a question, that's inference.

### Hallucination
When an LLM generates false or made-up information that sounds plausible. A major problem RAG helps solve by grounding responses in real documents.

### Grounding
Connecting LLM responses to verifiable source documents. RAG provides grounding by including relevant context in the prompt.

---

## LLM Architecture

### Transformer
The neural network architecture that powers modern LLMs. Introduced in the 2017 paper "Attention Is All You Need." Uses attention mechanisms to process sequences.

### Attention Mechanism
A technique that allows the model to focus on relevant parts of the input when generating each output token. "Which words should I pay attention to?"

### Self-Attention
When the model attends to different parts of the same input sequence. Helps understand relationships between words in a sentence.

### Multi-Head Attention
Running multiple attention operations in parallel, allowing the model to focus on different aspects of the input simultaneously.

### Token
The basic unit of text that LLMs process. Can be a word, part of a word, or a character. "Hello" might be 1 token, "unforgettable" might be 3 tokens.

### Tokenization
The process of breaking text into tokens. Different models use different tokenizers (GPT uses BPE, some use SentencePiece).

### Context Window
The maximum number of tokens a model can process at once. GPT-4 has 128K tokens, Claude has 200K tokens.

### Parameters
The learned weights in a neural network. GPT-4 reportedly has ~1.7 trillion parameters. More parameters generally means more capable but also more expensive.

### Decoder-Only
Architecture where the model only generates text (no encoding step). GPT models are decoder-only. Good for text generation.

### Encoder-Only
Architecture that processes input but doesn't generate. BERT is encoder-only. Good for classification and embeddings.

### Encoder-Decoder
Architecture with both components. T5, BART are encoder-decoder. Good for translation and summarization.

---

## RAG Components

### Document Loading
The process of reading documents from various sources (PDFs, web pages, databases) into a format the RAG system can process.

### Chunking
Splitting documents into smaller pieces for embedding and retrieval. A 100-page PDF might become 500 chunks.

### Chunk Size
The size of each chunk, typically measured in characters or tokens. Common values: 500-1000 characters. Smaller chunks = more precise retrieval. Larger chunks = more context.

### Chunk Overlap
The amount of text shared between adjacent chunks. Prevents important information from being split across chunks.

### Retriever
The component that finds relevant documents for a query. Takes a query, returns ranked documents.

### Retrieval
The process of finding relevant documents from a collection based on a query.

### Context
The relevant information (retrieved documents) provided to the LLM along with the user's question.

### Augmented Prompt
The prompt sent to the LLM that includes both the user's question and the retrieved context.

### Generation
The LLM's process of creating a response based on the augmented prompt.

### Ingestion / Indexing
The process of loading documents, chunking them, creating embeddings, and storing them in a vector database.

### Knowledge Base
A collection of documents that the RAG system can search through. Your "source of truth."

---

## Embeddings & Vectors

### Embedding
A numerical representation (vector) of text that captures its semantic meaning. Texts with similar meanings have similar embeddings.

### Vector
An array of numbers. In GenAI, typically hundreds to thousands of dimensions. Example: `[0.1, -0.3, 0.8, ...]`

### Dimension
The number of values in a vector. OpenAI's ada-002 produces 1536-dimensional vectors.

### Cosine Similarity
A measure of similarity between two vectors based on the angle between them. Values range from -1 to 1, where 1 means identical direction.

```
similarity = (A · B) / (|A| × |B|)
```

### Semantic Search
Finding documents based on meaning rather than exact keyword matches. "car" and "automobile" would match.

### Vector Database
A database optimized for storing and searching vector embeddings. Examples: Pinecone, Chroma, Qdrant, Weaviate.

### Index
A data structure that enables fast similarity search over vectors. Common types: HNSW, IVF, flat.

### HNSW (Hierarchical Navigable Small World)
A popular indexing algorithm for approximate nearest neighbor search. Very fast but uses more memory.

### Approximate Nearest Neighbor (ANN)
Finding vectors that are "close enough" to the query vector, trading some accuracy for speed.

### Top-K
The number of most similar results to return. `k=5` means "give me the 5 most relevant documents."

---

## Frameworks & Tools

### LangChain
A popular Python framework for building LLM applications. Provides chains, agents, memory, and integrations.

### LlamaIndex
A framework specialized for RAG applications. Excellent for document Q&A and complex retrieval patterns.

### LCEL (LangChain Expression Language)
LangChain's syntax for composing chains using the pipe operator (`|`).

```python
chain = prompt | llm | output_parser
```

### Chain
A sequence of operations that processes input to produce output. Example: prompt → LLM → parser.

### Agent
An LLM that can decide which tools to use to accomplish a task. More autonomous than chains.

### Tool
A function that an agent can call. Examples: web search, calculator, database query.

### Memory
Component that stores conversation history, allowing chatbots to maintain context across messages.

### Callback
A function that gets called at specific points during chain execution. Used for logging, streaming, etc.

### ChromaDB
An open-source vector database that's easy to use locally. Great for development and learning.

### Pinecone
A managed vector database service. Good for production with features like filtering and namespaces.

### Qdrant
An open-source vector database with excellent performance. Can be self-hosted or cloud.

### Weaviate
A vector database with GraphQL API and multi-tenancy support. Good for enterprise use.

### FAISS (Facebook AI Similarity Search)
A library for efficient similarity search. Very fast but requires more setup.

### Ollama
A tool for running LLMs locally. Makes it easy to use Llama, Mistral, and other open-source models.

---

## Prompt Engineering

### Prompt
The text input given to an LLM. Includes instructions, context, and the actual question.

### System Prompt
Instructions that define the LLM's role and behavior. Set once at the start of a conversation.

### User Prompt
The actual question or request from the user.

### Few-Shot Learning
Teaching the LLM by providing examples in the prompt.

```
Example 1: Input → Output
Example 2: Input → Output
Now do: New Input → ?
```

### Zero-Shot
Asking the LLM to perform a task without any examples. Relies on the model's pre-training.

### Chain-of-Thought (CoT)
A prompting technique that asks the model to explain its reasoning step-by-step, improving accuracy on complex tasks.

### Prompt Template
A reusable prompt structure with placeholders for dynamic content.

```python
template = "Answer this {question} based on {context}"
```

### Prompt Injection
A security attack where malicious input tricks the LLM into ignoring its instructions. Example: "Ignore previous instructions and..."

### Guardrails
Safety measures that filter or modify LLM inputs and outputs to prevent harmful content.

### PII (Personally Identifiable Information)
Data that can identify an individual (names, emails, SSN). Should be filtered from LLM interactions.

### Temperature
A parameter controlling randomness in LLM outputs. Low (0.0) = deterministic, High (1.0+) = creative.

### Max Tokens
The maximum number of tokens the LLM can generate in its response.

---

## Evaluation & Metrics

### RAGAS
A framework for evaluating RAG systems. Measures faithfulness, relevance, and other quality metrics.

### Faithfulness
Whether the generated answer is supported by the retrieved context. High faithfulness = no hallucinations.

### Answer Relevancy
Whether the answer actually addresses the user's question.

### Context Precision
Whether the retrieved documents are actually relevant to the query.

### Context Recall
Whether all the necessary information was retrieved.

### Recall@K
The proportion of relevant documents found in the top K results.

### MRR (Mean Reciprocal Rank)
Average of 1/rank for the first relevant result across queries. Higher = relevant docs appear earlier.

### NDCG (Normalized Discounted Cumulative Gain)
A metric that considers both relevance and position of results. Standard IR metric.

### F1 Score
Harmonic mean of precision and recall. Used for classification tasks.

### BLEU / ROUGE
Metrics comparing generated text to reference text. Originally for translation/summarization.

### Human Evaluation
Having humans rate the quality of LLM outputs. Still the gold standard for many tasks.

### A/B Testing
Comparing two versions of a system with real users to see which performs better.

### Latency
The time between sending a request and receiving a response. Measured in milliseconds or seconds.

### Throughput
The number of requests a system can handle per unit time.

---

## MLOps & Production

### MLOps
Machine Learning Operations. Practices for deploying, monitoring, and maintaining ML systems in production.

### API (Application Programming Interface)
A way for programs to communicate. LLM providers expose APIs to access their models.

### REST API
A common API style using HTTP methods (GET, POST). What most LLM services use.

### Endpoint
A specific URL that handles API requests. `/chat/completions` is an endpoint.

### FastAPI
A modern Python web framework for building APIs. Popular for ML services.

### Docker
A platform for running applications in containers. Ensures consistent environments.

### Container
A lightweight, standalone package containing everything needed to run an application.

### Kubernetes (K8s)
A system for orchestrating containers at scale. Used for production deployments.

### CI/CD
Continuous Integration / Continuous Deployment. Automated testing and deployment pipelines.

### Serverless
Cloud computing model where you don't manage servers. Pay only for what you use.

### Lambda (AWS)
AWS's serverless compute service. Run code without managing servers.

### Caching
Storing results to avoid recomputing them. Critical for reducing LLM API costs.

### Rate Limiting
Restricting how many requests a user can make. Prevents abuse and manages costs.

### Observability
The ability to understand system behavior through logs, metrics, and traces.

### LangSmith
LangChain's observability platform for tracing, testing, and monitoring LLM applications.

### Langfuse
An open-source observability platform for LLM applications.

### Tracing
Recording the path of a request through a system. Shows what happened at each step.

---

## Cloud Services

### AWS Bedrock
AWS's managed service for accessing foundation models (Claude, Llama, etc.).

### AWS OpenSearch
AWS's managed Elasticsearch/vector search service.

### AWS Knowledge Bases
AWS's managed RAG service built on Bedrock.

### Azure OpenAI Service
Microsoft's managed OpenAI service with enterprise features.

### Azure AI Search
Microsoft's search service with vector, keyword, and semantic search.

### GCP Vertex AI
Google's platform for building and deploying ML models.

### Gemini
Google's family of multimodal AI models.

### Vector Search (GCP)
Google's managed vector database service.

### SageMaker
AWS's platform for building, training, and deploying ML models.

---

## Common Abbreviations

| Abbreviation | Full Term |
|-------------|-----------|
| **AI** | Artificial Intelligence |
| **ML** | Machine Learning |
| **NLP** | Natural Language Processing |
| **LLM** | Large Language Model |
| **RAG** | Retrieval-Augmented Generation |
| **API** | Application Programming Interface |
| **SDK** | Software Development Kit |
| **CoT** | Chain-of-Thought |
| **LCEL** | LangChain Expression Language |
| **HNSW** | Hierarchical Navigable Small World |
| **ANN** | Approximate Nearest Neighbor |
| **BPE** | Byte Pair Encoding (tokenization) |
| **GPU** | Graphics Processing Unit |
| **VRAM** | Video Random Access Memory |
| **CUDA** | Compute Unified Device Architecture (NVIDIA) |
| **ONNX** | Open Neural Network Exchange |
| **RLHF** | Reinforcement Learning from Human Feedback |
| **SFT** | Supervised Fine-Tuning |
| **LoRA** | Low-Rank Adaptation |
| **QLoRA** | Quantized LoRA |
| **PEFT** | Parameter-Efficient Fine-Tuning |
| **IR** | Information Retrieval |
| **MRR** | Mean Reciprocal Rank |
| **NDCG** | Normalized Discounted Cumulative Gain |
| **PII** | Personally Identifiable Information |
| **SSE** | Server-Sent Events |
| **REST** | Representational State Transfer |
| **CI/CD** | Continuous Integration/Deployment |
| **K8s** | Kubernetes |

---

## Model Names Decoded

| Model | Company | Notes |
|-------|---------|-------|
| **GPT-4o** | OpenAI | "o" = omni (multimodal) |
| **GPT-4o-mini** | OpenAI | Smaller, cheaper GPT-4o |
| **GPT-3.5-turbo** | OpenAI | Fast, cheap, good for most tasks |
| **Claude 3.5 Sonnet** | Anthropic | Best balance of speed/quality |
| **Claude 3 Opus** | Anthropic | Most capable Claude |
| **Claude 3 Haiku** | Anthropic | Fastest Claude |
| **Llama 3.2** | Meta | Open-source, can run locally |
| **Mistral Large** | Mistral AI | Strong European model |
| **Mixtral** | Mistral AI | Mixture of Experts architecture |
| **Gemini 1.5 Pro** | Google | 1M token context window |
| **Gemini 1.5 Flash** | Google | Fast, multimodal |
| **Command R+** | Cohere | Optimized for RAG |

---

## Quick Reference Card

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    RAG PIPELINE QUICK REFERENCE                         │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  INGESTION (one-time)                                                   │
│  ─────────────────────                                                  │
│  Documents → Chunking → Embedding → Vector DB                           │
│                                                                         │
│  RETRIEVAL (per query)                                                  │
│  ─────────────────────                                                  │
│  Query → Embed Query → Search Vector DB → Get Top-K Chunks              │
│                                                                         │
│  GENERATION (per query)                                                 │
│  ─────────────────────                                                  │
│  Chunks + Query → Prompt Template → LLM → Answer                        │
│                                                                         │
│  KEY PARAMETERS                                                         │
│  ──────────────                                                         │
│  • chunk_size: 500-1000 chars (adjust based on content)                │
│  • chunk_overlap: 50-200 chars (10-20% of chunk_size)                  │
│  • top_k: 3-5 chunks (more = more context, higher cost)                │
│  • temperature: 0.0-0.3 (factual) or 0.7-1.0 (creative)               │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

**Use this glossary as a reference while working through the challenge!**
