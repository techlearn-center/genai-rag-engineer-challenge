"""
Module 5: Cloud Platforms - Azure GenAI Services
================================================

Learn Azure services for building production GenAI applications.
Azure offers deep integration with OpenAI and enterprise tools.

Key Services Covered:
- Azure OpenAI Service (GPT-4, embeddings)
- Azure AI Search (vector + semantic search)
- Azure Machine Learning (ML platform)
- Azure Container Apps (serverless containers)
- Azure Functions (serverless)

Run: python 03_azure_genai_services.py

Note: Requires Azure account and credentials configured.
"""

# ============================================
# AZURE GENAI SERVICES OVERVIEW
# ============================================

print("=" * 70)
print("AZURE GENAI SERVICES FOR RAG APPLICATIONS")
print("=" * 70)

overview = """
┌─────────────────────────────────────────────────────────────────────────┐
│                  AZURE GENAI SERVICE LANDSCAPE                          │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  FOUNDATION MODELS (LLMs)                                               │
│  ────────────────────────                                               │
│  • Azure OpenAI Service   → GPT-4, GPT-3.5, DALL-E, Whisper            │
│  • Azure ML Model Catalog → Llama, Mistral, Phi                        │
│  • Azure AI Studio        → Unified AI development platform            │
│                                                                         │
│  VECTOR DATABASES                                                       │
│  ────────────────────                                                   │
│  • Azure AI Search        → Managed vector + semantic search           │
│  • Azure Cosmos DB        → NoSQL with vector search                   │
│  • Azure PostgreSQL       → With pgvector extension                    │
│                                                                         │
│  RAG-SPECIFIC SERVICES                                                  │
│  ─────────────────────                                                  │
│  • Azure AI Search        → Hybrid search (keyword + vector)           │
│  • Azure AI Studio        → Visual RAG builder                         │
│  • Prompt Flow            → Orchestration framework                    │
│                                                                         │
│  COMPUTE & INFRASTRUCTURE                                               │
│  ────────────────────────                                               │
│  • Azure Container Apps   → Serverless containers (recommended)        │
│  • Azure Functions        → Serverless functions                        │
│  • AKS                    → Kubernetes for complex workloads           │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
"""
print(overview)

# ============================================
# PART 1: AZURE OPENAI SERVICE
# ============================================

print("\n" + "=" * 70)
print("PART 1: Azure OpenAI Service - Enterprise GPT")
print("=" * 70)

aoai_info = """
AZURE OPENAI SERVICE
Enterprise-grade access to OpenAI models with Azure security.

AVAILABLE MODELS:
- GPT-4 Turbo (128K context)
- GPT-4o (multimodal)
- GPT-3.5 Turbo (fast, cheap)
- text-embedding-ada-002 (embeddings)
- text-embedding-3-small/large (newer embeddings)
- DALL-E 3 (images)
- Whisper (speech-to-text)

WHY AZURE OPENAI (vs direct OpenAI)?
✓ Enterprise compliance (SOC 2, HIPAA, etc.)
✓ Private networking (VNet integration)
✓ Content filtering built-in
✓ Regional deployment options
✓ Managed capacity (PTU - Provisioned Throughput Units)
✓ Same models, enterprise wrapper

PRICING (similar to OpenAI):
- GPT-4 Turbo: $0.01/1K input, $0.03/1K output
- GPT-3.5 Turbo: $0.0005/1K input, $0.0015/1K output
- Embeddings: $0.0001/1K tokens
"""
print(aoai_info)

aoai_code = '''
# ============================================
# AZURE OPENAI CODE EXAMPLES
# ============================================

# ----- Setup -----
# pip install openai

from openai import AzureOpenAI
import os

# Initialize client
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-02-15-preview",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")  # https://your-resource.openai.azure.com/
)

# ----- Chat Completion -----

def chat_completion(prompt: str, system_message: str = "You are a helpful assistant.") -> str:
    """Generate chat completion using Azure OpenAI."""

    response = client.chat.completions.create(
        model="gpt-4-turbo",  # This is your deployment name
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        max_tokens=500
    )

    return response.choices[0].message.content

# ----- Embeddings -----

def get_embeddings(texts: list) -> list:
    """Get embeddings using Azure OpenAI."""

    response = client.embeddings.create(
        model="text-embedding-ada-002",  # Your deployment name
        input=texts
    )

    return [item.embedding for item in response.data]

# ----- With LangChain -----

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

# LLM
llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment="gpt-4-turbo",  # Your deployment name
    api_version="2024-02-15-preview",
    temperature=0
)

# Embeddings
embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment="text-embedding-ada-002",
    api_version="2024-02-15-preview"
)

# ----- Content Filtering -----
# Azure OpenAI has built-in content filtering
# Categories: hate, sexual, violence, self-harm

try:
    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[{"role": "user", "content": "Some prompt"}]
    )
except Exception as e:
    if "content_filter" in str(e):
        print("Content was filtered by Azure safety systems")
'''
print(aoai_code)

# ============================================
# PART 2: AZURE AI SEARCH
# ============================================

print("\n" + "=" * 70)
print("PART 2: Azure AI Search - Vector + Semantic Search")
print("=" * 70)

search_info = """
AZURE AI SEARCH (formerly Cognitive Search)
The most feature-rich search service for RAG on Azure.

KEY FEATURES:
- Vector search (native, not an extension)
- Semantic ranking (reranking with ML)
- Hybrid search (keyword + vector + semantic)
- Built-in document cracking (PDF, Office, etc.)
- AI enrichment pipeline (OCR, entity extraction)
- Integrated vectorization (auto-embed documents)

WHY AZURE AI SEARCH FOR RAG?
✓ Best-in-class hybrid search
✓ Integrated with Azure OpenAI
✓ Document processing built-in
✓ Semantic ranker improves relevance
✓ Enterprise security (RBAC, private endpoints)

PRICING TIERS:
- Free: 50 MB, good for testing
- Basic: $73/month, 2 GB
- Standard: $250+/month, higher scale
- Semantic ranker: Additional $250/month

INTEGRATED VECTORIZATION (new):
- Automatically chunks and embeds documents
- No code required for basic RAG
- Uses Azure OpenAI for embeddings
"""
print(search_info)

search_code = '''
# ============================================
# AZURE AI SEARCH CODE EXAMPLES
# ============================================

# pip install azure-search-documents

from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch
)
from azure.core.credentials import AzureKeyCredential

# ----- Setup -----

endpoint = "https://your-search-service.search.windows.net"
api_key = "your-api-key"
index_name = "rag-index"

# ----- Create Index with Vector Search -----

def create_vector_index():
    """Create search index with vector and semantic search."""

    index_client = SearchIndexClient(endpoint, AzureKeyCredential(api_key))

    # Vector search configuration
    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(name="hnsw-config")
        ],
        profiles=[
            VectorSearchProfile(
                name="vector-profile",
                algorithm_configuration_name="hnsw-config"
            )
        ]
    )

    # Semantic search configuration
    semantic_config = SemanticConfiguration(
        name="semantic-config",
        prioritized_fields=SemanticPrioritizedFields(
            content_fields=[SemanticField(field_name="content")]
        )
    )

    # Index definition
    index = SearchIndex(
        name=index_name,
        fields=[
            SearchField(name="id", type=SearchFieldDataType.String, key=True),
            SearchField(name="content", type=SearchFieldDataType.String, searchable=True),
            SearchField(name="title", type=SearchFieldDataType.String, searchable=True),
            SearchField(
                name="content_vector",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=1536,
                vector_search_profile_name="vector-profile"
            )
        ],
        vector_search=vector_search,
        semantic_search=SemanticSearch(configurations=[semantic_config])
    )

    index_client.create_or_update_index(index)

# ----- Hybrid Search (Vector + Keyword + Semantic) -----

def hybrid_search(query: str, query_vector: list, top_k: int = 5):
    """Perform hybrid search combining all search modes."""

    search_client = SearchClient(endpoint, index_name, AzureKeyCredential(api_key))

    results = search_client.search(
        search_text=query,  # Keyword search
        vector_queries=[{
            "vector": query_vector,
            "k_nearest_neighbors": top_k,
            "fields": "content_vector"
        }],
        query_type="semantic",  # Enable semantic ranking
        semantic_configuration_name="semantic-config",
        top=top_k
    )

    return [{"content": r["content"], "score": r["@search.score"]} for r in results]

# ----- With LangChain -----

from langchain_community.vectorstores import AzureSearch

vectorstore = AzureSearch(
    azure_search_endpoint=endpoint,
    azure_search_key=api_key,
    index_name=index_name,
    embedding_function=embeddings,
    semantic_configuration_name="semantic-config"
)

# Add documents
vectorstore.add_documents(documents)

# Hybrid search
results = vectorstore.hybrid_search(
    query="What is RAG?",
    k=5
)
'''
print(search_code)

# ============================================
# PART 3: AZURE AI STUDIO & PROMPT FLOW
# ============================================

print("\n" + "=" * 70)
print("PART 3: Azure AI Studio & Prompt Flow")
print("=" * 70)

studio_info = """
AZURE AI STUDIO
Unified platform for building AI applications visually.

FEATURES:
- Visual RAG builder (no code)
- Prompt Flow for orchestration
- Model catalog (GPT, Llama, Mistral)
- Evaluation and testing tools
- Deployment to endpoints

PROMPT FLOW
LangChain-like orchestration with visual editor.

CAPABILITIES:
- Visual DAG editor
- Python code nodes
- LLM integration nodes
- Vector search nodes
- Built-in evaluation
- Versioning and deployment

USE CASES:
- Rapid prototyping of RAG pipelines
- Experimenting with prompts
- A/B testing different approaches
- Production deployment

AZURE AI STUDIO RAG SETUP (No Code):
1. Upload documents to blob storage
2. Create AI Search index (auto-vectorization)
3. Connect to Azure OpenAI
4. Deploy as endpoint
5. Query via API

This creates a production RAG system in <30 minutes!
"""
print(studio_info)

# ============================================
# PART 4: AZURE ARCHITECTURE PATTERNS
# ============================================

print("\n" + "=" * 70)
print("PART 4: Azure RAG Architecture Patterns")
print("=" * 70)

architectures = """
PATTERN 1: AZURE AI STUDIO RAG (Fastest to Deploy)
──────────────────────────────────────────────────

┌─────────────┐    ┌──────────────────┐    ┌──────────────────┐
│Blob Storage │───▶│ Azure AI Search  │◀───│   Client         │
│ (documents) │    │ (auto-vectorize) │    │ (API/SDK)        │
└─────────────┘    └──────────────────┘    └──────────────────┘
                           │
                           ▼
                   ┌──────────────────┐
                   │  Azure OpenAI    │
                   │  (GPT-4)         │
                   └──────────────────┘

Setup time: 30 minutes
Cost: ~$300-500/month
Best for: Quick POC, simple use cases


PATTERN 2: CONTAINER APPS + AI SEARCH (Recommended)
───────────────────────────────────────────────────

┌─────────────┐    ┌─────────────────┐    ┌──────────────────┐
│ API Mgmt    │───▶│ Container Apps  │───▶│  Azure OpenAI    │
│ (gateway)   │    │ (FastAPI)       │    │                  │
└─────────────┘    └─────────────────┘    └──────────────────┘
                          │
         ┌────────────────┼────────────────┐
         ▼                ▼                ▼
  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
  │Azure Cache  │  │ AI Search   │  │ Cosmos DB   │
  │ (Redis)     │  │ (vectors)   │  │ (metadata)  │
  └─────────────┘  └─────────────┘  └─────────────┘

Setup time: 1-2 days
Cost: ~$400-800/month
Best for: Production workloads


PATTERN 3: ENTERPRISE RAG WITH AKS
──────────────────────────────────

┌─────────────┐    ┌─────────────┐    ┌──────────────────┐
│ Front Door  │───▶│    AKS      │───▶│  Azure OpenAI    │
│ (CDN+WAF)   │    │ (K8s pods)  │    │  (private link)  │
└─────────────┘    └─────────────┘    └──────────────────┘
                          │
         ┌────────────────┼────────────────┐
         ▼                ▼                ▼
  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
  │ Key Vault   │  │ AI Search   │  │ Monitor     │
  │ (secrets)   │  │ (S3 tier)   │  │ (logging)   │
  └─────────────┘  └─────────────┘  └─────────────┘

Setup time: 1-2 weeks
Cost: ~$1000+/month
Best for: Large enterprise, compliance requirements
"""
print(architectures)

# ============================================
# PART 5: THREE CLOUD COMPARISON
# ============================================

print("\n" + "=" * 70)
print("PART 5: AWS vs GCP vs Azure - Complete Comparison")
print("=" * 70)

comparison = """
GENAI SERVICE COMPARISON:

┌────────────────────┬─────────────────┬─────────────────┬─────────────────┐
│ Feature            │ AWS             │ GCP             │ Azure           │
├────────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ LLM Service        │ Bedrock         │ Vertex AI       │ Azure OpenAI    │
├────────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ Top Model          │ Claude 3        │ Gemini 1.5      │ GPT-4           │
├────────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ Vector DB          │ OpenSearch      │ Vector Search   │ AI Search       │
├────────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ Managed RAG        │ Bedrock KB      │ Vertex Search   │ AI Studio       │
├────────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ Hybrid Search      │ OpenSearch      │ Manual          │ AI Search ✓✓    │
├────────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ Serverless         │ Lambda          │ Cloud Run       │ Container Apps  │
├────────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ Enterprise Focus   │ High            │ Medium          │ Highest         │
├────────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ M365 Integration   │ No              │ No              │ Yes ✓           │
└────────────────────┴─────────────────┴─────────────────┴─────────────────┘

WHEN TO CHOOSE EACH:

AWS:
✓ Need Claude (best reasoning)
✓ Multi-model flexibility (Bedrock)
✓ Already heavy AWS user
✓ Want managed RAG (Bedrock KB)

GCP:
✓ Need Gemini multimodal
✓ Big data stack (BigQuery, Vertex)
✓ Research/ML-heavy workloads
✓ Cost-sensitive (generous free tier)

AZURE:
✓ Need GPT-4 with enterprise security
✓ Microsoft ecosystem (M365, Teams)
✓ Compliance requirements
✓ Best hybrid search (AI Search)
✓ Enterprise customers familiar with Microsoft

COST COMPARISON (estimated monthly for moderate RAG workload):

┌────────────────────┬─────────────────┬─────────────────┬─────────────────┐
│ Component          │ AWS             │ GCP             │ Azure           │
├────────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ LLM (10K queries)  │ $100-300        │ $50-200         │ $100-300        │
│ Vector DB          │ $200-400        │ $100-300        │ $250-400        │
│ Compute            │ $50-150         │ $30-100         │ $50-150         │
│ Storage/Other      │ $20-50          │ $20-50          │ $20-50          │
├────────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ TOTAL              │ $370-900        │ $200-650        │ $420-900        │
└────────────────────┴─────────────────┴─────────────────┴─────────────────┘

Note: GCP often cheapest, Azure most features, AWS most models
"""
print(comparison)

# ============================================
# INTERVIEW TIPS
# ============================================

print("\n" + "=" * 70)
print("INTERVIEW TIPS: Azure GenAI & Multi-Cloud")
print("=" * 70)

interview_tips = """
COMMON INTERVIEW QUESTIONS:

1. "How would you build a RAG system on Azure?"

   Answer:
   - Fastest: Azure AI Studio (visual, managed)
   - Production: Container Apps + AI Search + Azure OpenAI
   - Enterprise: AKS + AI Search Standard + private endpoints

2. "Azure OpenAI vs direct OpenAI API?"

   Azure OpenAI:
   - Enterprise compliance (HIPAA, SOC 2)
   - Data doesn't leave your tenant
   - Private networking (VNet)
   - Regional deployment
   - SLA guarantees
   - Content filtering

   Direct OpenAI:
   - Faster feature updates
   - Simpler setup
   - ChatGPT plugins ecosystem
   - Lower barrier to entry

3. "What makes Azure AI Search special for RAG?"

   Answer:
   - Best hybrid search (keyword + vector + semantic)
   - Semantic ranker improves relevance 10-20%
   - Built-in document cracking (PDF, Office)
   - Integrated vectorization (new)
   - Tight Azure OpenAI integration

4. "How do you choose between AWS, GCP, and Azure?"

   Consider:
   - Existing cloud investment
   - Model preferences (Claude vs Gemini vs GPT-4)
   - Enterprise requirements
   - Team expertise
   - Cost constraints
   - Specific features needed

5. "Multi-cloud GenAI - is it a good idea?"

   Pros:
   - Access to all models (Claude + Gemini + GPT-4)
   - Avoid vendor lock-in
   - Redundancy

   Cons:
   - Operational complexity
   - Higher costs (egress, management)
   - Security surface area
   - Usually not recommended unless required

ARCHITECTURE INTERVIEW QUESTION:
"Design a multi-region, highly available RAG system"

Answer framework:
1. Global load balancer (Front Door/CloudFront/Cloud Load Balancer)
2. Regional deployments (active-active or active-passive)
3. Replicated vector store
4. Cached embeddings
5. Async document processing
6. Monitoring and alerting across regions
"""
print(interview_tips)

print("\n" + "=" * 70)
print("✓ Azure GenAI module complete!")
print("✓ Module 5 (Cloud Platforms) complete!")
print("=" * 70)
