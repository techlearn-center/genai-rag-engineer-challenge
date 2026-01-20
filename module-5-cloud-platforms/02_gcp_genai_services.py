"""
Module 5: Cloud Platforms - Google Cloud GenAI Services
=======================================================

Learn GCP services for building production GenAI applications.
Google Cloud offers deep integration with Google's AI research.

Key Services Covered:
- Vertex AI (ML platform + LLMs)
- Gemini API (Google's flagship model)
- Vector Search (managed vector DB)
- Document AI (document processing)
- Cloud Run (serverless containers)

Run: python 02_gcp_genai_services.py

Note: Requires GCP account and credentials configured.
"""

# ============================================
# GCP GENAI SERVICES OVERVIEW
# ============================================

print("=" * 70)
print("GOOGLE CLOUD GENAI SERVICES FOR RAG APPLICATIONS")
print("=" * 70)

overview = """
┌─────────────────────────────────────────────────────────────────────────┐
│                  GOOGLE CLOUD GENAI SERVICE LANDSCAPE                   │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  FOUNDATION MODELS (LLMs)                                               │
│  ────────────────────────                                               │
│  • Gemini (via Vertex AI)  → Google's flagship multimodal model        │
│  • PaLM 2                  → Text and code generation                  │
│  • Codey                   → Code-specific model                        │
│  • Imagen                  → Image generation                           │
│                                                                         │
│  VECTOR DATABASES                                                       │
│  ────────────────────                                                   │
│  • Vertex AI Vector Search → Managed, highly scalable                  │
│  • AlloyDB + pgvector      → PostgreSQL compatible                     │
│  • Cloud SQL + pgvector    → Simpler PostgreSQL option                 │
│                                                                         │
│  RAG-SPECIFIC SERVICES                                                  │
│  ─────────────────────                                                  │
│  • Vertex AI Search        → Enterprise search (like Kendra)           │
│  • Vertex AI Conversation  → Managed chatbot with RAG                  │
│  • Document AI             → Extract text from documents               │
│                                                                         │
│  COMPUTE & INFRASTRUCTURE                                               │
│  ────────────────────────                                               │
│  • Cloud Run               → Serverless containers (recommended)       │
│  • Cloud Functions         → Serverless functions                       │
│  • GKE                     → Kubernetes for complex workloads          │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
"""
print(overview)

# ============================================
# PART 1: VERTEX AI & GEMINI
# ============================================

print("\n" + "=" * 70)
print("PART 1: Vertex AI & Gemini - Google's AI Platform")
print("=" * 70)

vertex_info = """
VERTEX AI
Google's unified ML platform for building and deploying AI models.

GEMINI MODELS (via Vertex AI):
- Gemini 1.5 Pro: Best quality, multimodal (text, image, video, audio)
- Gemini 1.5 Flash: Fast and cost-effective
- Gemini 1.0 Pro: Previous generation, still capable

PRICING (approximate):
- Gemini 1.5 Flash: $0.075 / 1M input tokens
- Gemini 1.5 Pro: $3.50 / 1M input tokens
- Text Embeddings: $0.025 / 1M tokens

WHY USE VERTEX AI?
✓ State-of-the-art Gemini models
✓ Multimodal capabilities (images, video, audio)
✓ Deep GCP integration
✓ Grounding with Google Search
✓ Built-in evaluation tools
"""
print(vertex_info)

vertex_code = '''
# ============================================
# VERTEX AI / GEMINI CODE EXAMPLES
# ============================================

# ----- Setup -----
# pip install google-cloud-aiplatform

import vertexai
from vertexai.generative_models import GenerativeModel, Part

# Initialize Vertex AI
vertexai.init(project="your-project-id", location="us-central1")

# ----- Using Gemini Directly -----

def generate_with_gemini(prompt: str) -> str:
    """Generate text using Gemini."""

    model = GenerativeModel("gemini-1.5-flash")

    response = model.generate_content(prompt)
    return response.text

# ----- Multimodal (Image + Text) -----

def analyze_image(image_path: str, question: str) -> str:
    """Analyze an image with Gemini."""

    model = GenerativeModel("gemini-1.5-pro")

    # Load image
    with open(image_path, "rb") as f:
        image_data = f.read()

    image_part = Part.from_data(image_data, mime_type="image/jpeg")

    response = model.generate_content([image_part, question])
    return response.text

# ----- Text Embeddings -----

from vertexai.language_models import TextEmbeddingModel

def get_embeddings(texts: list) -> list:
    """Get embeddings using Vertex AI."""

    model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")

    embeddings = model.get_embeddings(texts)
    return [e.values for e in embeddings]

# ----- With LangChain -----

from langchain_google_vertexai import VertexAI, VertexAIEmbeddings

# LLM
llm = VertexAI(
    model_name="gemini-1.5-flash",
    project="your-project-id",
    location="us-central1"
)

# Embeddings
embeddings = VertexAIEmbeddings(
    model_name="textembedding-gecko@003",
    project="your-project-id"
)

# Use in RAG pipeline
response = llm.invoke("What is RAG?")
vectors = embeddings.embed_documents(["doc1", "doc2"])
'''
print(vertex_code)

# ============================================
# PART 2: VERTEX AI VECTOR SEARCH
# ============================================

print("\n" + "=" * 70)
print("PART 2: Vertex AI Vector Search - Managed Vector Database")
print("=" * 70)

vector_search_info = """
VERTEX AI VECTOR SEARCH
Highly scalable vector database for production workloads.

FEATURES:
- Supports billions of vectors
- Low latency (<10ms for queries)
- Filtering support
- Streaming updates
- Automatic sharding and replication

ARCHITECTURE:
1. Create Index (define dimensions, algorithm)
2. Deploy to Endpoint
3. Upsert vectors via streaming or batch
4. Query for nearest neighbors

PRICING:
- Index deployment: ~$0.30/hr per replica
- Storage: $0.10/GB/month
- Queries: Based on node hours

WHEN TO USE:
✓ High-scale production (millions of vectors)
✓ Need low latency
✓ Require filtering + vector search
✗ Small scale / prototyping (use Chroma)
"""
print(vector_search_info)

vector_search_code = '''
# ============================================
# VERTEX AI VECTOR SEARCH CODE
# ============================================

from google.cloud import aiplatform

# Initialize
aiplatform.init(project="your-project-id", location="us-central1")

# ----- Create Index -----

def create_vector_index(
    display_name: str,
    dimensions: int = 768,
    approximate_neighbors_count: int = 10
):
    """Create a Vector Search index."""

    index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
        display_name=display_name,
        dimensions=dimensions,
        approximate_neighbors_count=approximate_neighbors_count,
        distance_measure_type="DOT_PRODUCT_DISTANCE",
        leaf_node_embedding_count=1000,
        leaf_nodes_to_search_percent=10,
    )
    return index

# ----- Deploy Index to Endpoint -----

def deploy_index(index_id: str, endpoint_display_name: str):
    """Deploy index to an endpoint for querying."""

    # Create endpoint
    endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
        display_name=endpoint_display_name,
        public_endpoint_enabled=True
    )

    # Deploy index
    index = aiplatform.MatchingEngineIndex(index_id)
    endpoint.deploy_index(
        index=index,
        deployed_index_id="deployed_index_1",
        display_name="Deployed RAG Index"
    )

    return endpoint

# ----- Query Index -----

def query_vectors(
    endpoint_id: str,
    query_embedding: list,
    num_neighbors: int = 10
):
    """Query the vector index."""

    endpoint = aiplatform.MatchingEngineIndexEndpoint(endpoint_id)

    response = endpoint.find_neighbors(
        deployed_index_id="deployed_index_1",
        queries=[query_embedding],
        num_neighbors=num_neighbors
    )

    return response[0]  # Returns list of (id, distance) tuples

# ----- With LangChain -----

from langchain_google_vertexai import VectorSearchVectorStore

vectorstore = VectorSearchVectorStore.from_components(
    project_id="your-project-id",
    region="us-central1",
    index_id="your-index-id",
    endpoint_id="your-endpoint-id",
    embedding=embeddings
)

# Search
results = vectorstore.similarity_search("What is RAG?", k=5)
'''
print(vector_search_code)

# ============================================
# PART 3: VERTEX AI SEARCH (Enterprise)
# ============================================

print("\n" + "=" * 70)
print("PART 3: Vertex AI Search - Enterprise Search & RAG")
print("=" * 70)

search_info = """
VERTEX AI SEARCH (formerly Enterprise Search)
Fully managed search and RAG for enterprise use cases.

CAPABILITIES:
- Ingest from: GCS, BigQuery, websites, APIs
- Automatic document processing
- Semantic + keyword search
- Built-in RAG with grounding
- Multi-turn conversations
- Analytics and quality metrics

SETUP PROCESS:
1. Create Data Store (select data source)
2. Create Search App or Conversation App
3. Data is automatically indexed
4. Query via API or widget

USE CASES:
- Customer support chatbots
- Internal knowledge search
- Product catalog search
- Document Q&A

PRICING:
- Data indexing: $2.50 per 1000 documents
- Queries: $4.00 per 1000 queries
- Enterprise features: Additional costs
"""
print(search_info)

# ============================================
# PART 4: GCP ARCHITECTURE PATTERNS
# ============================================

print("\n" + "=" * 70)
print("PART 4: GCP RAG Architecture Patterns")
print("=" * 70)

architectures = """
PATTERN 1: SERVERLESS RAG WITH CLOUD RUN (Recommended)
──────────────────────────────────────────────────────

┌─────────────┐    ┌─────────────┐    ┌──────────────────┐
│ Cloud Load  │───▶│  Cloud Run  │───▶│  Vertex AI       │
│  Balancer   │    │  (FastAPI)  │    │  (Gemini)        │
└─────────────┘    └─────────────┘    └──────────────────┘
                         │
                         │            ┌──────────────────┐
                         └───────────▶│ Vector Search    │
                                      │ or AlloyDB       │
                                      └──────────────────┘

Benefits:
- Scale to zero (cost effective)
- Auto-scaling
- Easy deployment from container

Cost: ~$30-150/month for moderate traffic


PATTERN 2: VERTEX AI SEARCH (Fully Managed)
───────────────────────────────────────────

┌─────────────┐    ┌──────────────────┐    ┌──────────────────┐
│    GCS      │───▶│ Vertex AI        │◀───│    Client        │
│ (documents) │    │ Search           │    │ (API/Widget)     │
└─────────────┘    └──────────────────┘    └──────────────────┘

Benefits:
- Zero infrastructure
- Built-in RAG pipeline
- Enterprise features

Cost: Based on documents and queries


PATTERN 3: CUSTOM RAG WITH GKE
──────────────────────────────

┌─────────────┐    ┌─────────────┐    ┌──────────────────┐
│   Ingress   │───▶│     GKE     │───▶│  Vertex AI       │
│ Controller  │    │  (pods)     │    │  Endpoints       │
└─────────────┘    └─────────────┘    └──────────────────┘
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│   Redis     │  │  AlloyDB    │  │    GCS      │
│ (cache)     │  │ (pgvector)  │  │  (docs)     │
└─────────────┘  └─────────────┘  └─────────────┘

Benefits:
- Maximum control
- Custom model deployment
- Complex orchestration

Cost: ~$500+/month
"""
print(architectures)

# ============================================
# PART 5: GCP VS AWS COMPARISON
# ============================================

print("\n" + "=" * 70)
print("PART 5: GCP vs AWS for GenAI")
print("=" * 70)

comparison = """
FEATURE COMPARISON:

┌────────────────────────┬───────────────────┬───────────────────┐
│ Feature                │ GCP               │ AWS               │
├────────────────────────┼───────────────────┼───────────────────┤
│ Flagship Model         │ Gemini 1.5        │ Claude 3 (via     │
│                        │ (native)          │ Bedrock)          │
├────────────────────────┼───────────────────┼───────────────────┤
│ Multimodal             │ ✓ Native          │ ✓ Via Claude      │
├────────────────────────┼───────────────────┼───────────────────┤
│ Vector Database        │ Vertex Vector     │ OpenSearch        │
│                        │ Search            │ Serverless        │
├────────────────────────┼───────────────────┼───────────────────┤
│ Managed RAG            │ Vertex AI Search  │ Bedrock KB        │
├────────────────────────┼───────────────────┼───────────────────┤
│ Serverless Compute     │ Cloud Run         │ Lambda            │
├────────────────────────┼───────────────────┼───────────────────┤
│ Pricing Model          │ Pay per token     │ Pay per token     │
├────────────────────────┼───────────────────┼───────────────────┤
│ Free Tier              │ Generous          │ Limited           │
└────────────────────────┴───────────────────┴───────────────────┘

WHEN TO CHOOSE GCP:
✓ Need Gemini's multimodal capabilities
✓ Heavy BigQuery/GCS usage
✓ Prefer Cloud Run over Lambda
✓ Want integrated ML platform (Vertex AI)

WHEN TO CHOOSE AWS:
✓ Need Claude (best reasoning)
✓ Already invested in AWS
✓ Enterprise compliance requirements
✓ More mature enterprise features
"""
print(comparison)

# ============================================
# INTERVIEW TIPS
# ============================================

print("\n" + "=" * 70)
print("INTERVIEW TIPS: GCP GenAI")
print("=" * 70)

interview_tips = """
COMMON INTERVIEW QUESTIONS:

1. "How would you build a RAG system on GCP?"

   Answer:
   - Simple: Vertex AI Search (fully managed)
   - Flexible: Cloud Run + Gemini + Vector Search
   - Custom: GKE + Vertex AI Endpoints + AlloyDB

2. "Gemini vs GPT-4 vs Claude - when to use each?"

   Gemini:
   - Best for multimodal (image, video, audio)
   - Native GCP integration
   - Good at code and reasoning

   GPT-4:
   - Largest ecosystem
   - Best for general tasks
   - Strong function calling

   Claude:
   - Best at reasoning and analysis
   - Longest context (200K tokens)
   - Most honest/helpful

3. "How does Vertex AI Vector Search scale?"

   Answer:
   - Supports billions of vectors
   - Automatic sharding
   - Low latency (<10ms)
   - Streaming updates supported
   - Filtering + vector search combined

4. "What's the cost model for Gemini?"

   Answer:
   - Pay per token (input + output)
   - Gemini Flash: Cheapest (~$0.075/1M input)
   - Gemini Pro: Higher quality (~$3.50/1M input)
   - Free tier available for development
   - Provisioned throughput for predictable costs

5. "Cloud Run vs Cloud Functions for GenAI?"

   Cloud Run:
   - Containers (any language, any framework)
   - Longer timeout (60 min vs 9 min)
   - Better for LLM workloads
   - WebSocket support

   Cloud Functions:
   - Simpler deployment
   - Event-driven
   - Better for lightweight triggers
   - Limited for long-running inference
"""
print(interview_tips)

print("\n" + "=" * 70)
print("✓ GCP GenAI module complete!")
print("  Next: Run 03_azure_genai_services.py for Microsoft Azure")
print("=" * 70)
