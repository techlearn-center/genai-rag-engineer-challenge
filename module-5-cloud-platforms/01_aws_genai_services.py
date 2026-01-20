"""
Module 5: Cloud Platforms - AWS GenAI Services
==============================================

Learn AWS services for building production GenAI applications.
AWS offers the most comprehensive GenAI service portfolio.

Key Services Covered:
- Amazon Bedrock (managed LLMs)
- Amazon SageMaker (ML platform)
- Amazon OpenSearch (vector search)
- Amazon Kendra (enterprise search)
- AWS Lambda (serverless inference)

Run: python 01_aws_genai_services.py

Note: Requires AWS account and credentials configured.
"""

# ============================================
# AWS GENAI SERVICES OVERVIEW
# ============================================

print("=" * 70)
print("AWS GENAI SERVICES FOR RAG APPLICATIONS")
print("=" * 70)

overview = """
┌─────────────────────────────────────────────────────────────────────────┐
│                    AWS GENAI SERVICE LANDSCAPE                          │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  FOUNDATION MODELS (LLMs)                                               │
│  ────────────────────────                                               │
│  • Amazon Bedrock         → Managed access to Claude, Llama, Titan     │
│  • SageMaker JumpStart    → Deploy open-source models                   │
│  • SageMaker Endpoints    → Custom model hosting                        │
│                                                                         │
│  VECTOR DATABASES                                                       │
│  ────────────────────                                                   │
│  • OpenSearch Serverless  → Managed vector search (recommended)        │
│  • Amazon Aurora pgvector → PostgreSQL with vector extension           │
│  • Amazon Neptune         → Graph + vector (knowledge graphs)          │
│                                                                         │
│  RAG-SPECIFIC SERVICES                                                  │
│  ─────────────────────                                                  │
│  • Amazon Kendra          → Enterprise search with ML ranking          │
│  • Bedrock Knowledge Bases→ Fully managed RAG (easiest option)         │
│                                                                         │
│  COMPUTE & INFRASTRUCTURE                                               │
│  ────────────────────────                                               │
│  • Lambda                 → Serverless inference                        │
│  • ECS/EKS                → Container-based deployment                 │
│  • EC2 (GPU instances)    → Custom training/inference                  │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
"""
print(overview)

# ============================================
# PART 1: AMAZON BEDROCK
# ============================================

print("\n" + "=" * 70)
print("PART 1: Amazon Bedrock - Managed Foundation Models")
print("=" * 70)

bedrock_info = """
WHAT IS BEDROCK?
Amazon Bedrock provides API access to foundation models from:
- Anthropic (Claude 3 Opus, Sonnet, Haiku)
- Meta (Llama 3)
- Amazon (Titan)
- Cohere (Command, Embed)
- Stability AI (Stable Diffusion)

WHY USE BEDROCK?
✓ No infrastructure to manage
✓ Pay per token (no GPU costs)
✓ Built-in guardrails
✓ Private - your data stays in your AWS account
✓ Easy to switch between models

PRICING (approximate, varies by model):
- Claude 3 Haiku: $0.25 / 1M input tokens
- Claude 3 Sonnet: $3.00 / 1M input tokens
- Titan Embeddings: $0.10 / 1M tokens
"""
print(bedrock_info)

# Bedrock code example
bedrock_code = '''
# ============================================
# BEDROCK EXAMPLE CODE
# ============================================

import boto3
import json

# Initialize Bedrock client
bedrock = boto3.client(
    service_name='bedrock-runtime',
    region_name='us-east-1'
)

# ----- Using Claude via Bedrock -----

def invoke_claude(prompt: str, max_tokens: int = 500) -> str:
    """Invoke Claude model through Bedrock."""

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": [
            {"role": "user", "content": prompt}
        ]
    })

    response = bedrock.invoke_model(
        modelId="anthropic.claude-3-sonnet-20240229-v1:0",
        body=body
    )

    response_body = json.loads(response['body'].read())
    return response_body['content'][0]['text']

# ----- Using Titan Embeddings -----

def get_embeddings(text: str) -> list:
    """Get embeddings using Amazon Titan."""

    body = json.dumps({
        "inputText": text
    })

    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v1",
        body=body
    )

    response_body = json.loads(response['body'].read())
    return response_body['embedding']

# ----- Using with LangChain -----

from langchain_aws import BedrockLLM, BedrockEmbeddings

# LLM
llm = BedrockLLM(
    model_id="anthropic.claude-3-sonnet-20240229-v1:0",
    region_name="us-east-1"
)

# Embeddings
embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v1",
    region_name="us-east-1"
)

# Use in RAG pipeline
from langchain_community.vectorstores import Chroma

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings
)

retriever = vectorstore.as_retriever()
'''
print(bedrock_code)

# ============================================
# PART 2: BEDROCK KNOWLEDGE BASES
# ============================================

print("\n" + "=" * 70)
print("PART 2: Bedrock Knowledge Bases - Fully Managed RAG")
print("=" * 70)

kb_info = """
BEDROCK KNOWLEDGE BASES
The easiest way to build RAG on AWS - fully managed!

HOW IT WORKS:
1. Upload documents to S3
2. Create Knowledge Base in Bedrock console
3. Bedrock automatically:
   - Chunks your documents
   - Creates embeddings
   - Stores in OpenSearch Serverless
4. Query via API - RAG happens automatically!

SUPPORTED DATA SOURCES:
- Amazon S3 (PDF, TXT, HTML, MD, DOC, CSV)
- Web crawler
- Confluence
- SharePoint
- Salesforce

ARCHITECTURE:
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   S3 Bucket │───▶│ Knowledge Base   │───▶│ OpenSearch      │
│  (documents)│    │  (auto-process)  │    │ (vectors)       │
└─────────────┘    └──────────────────┘    └─────────────────┘
                            │
                            ▼
                   ┌──────────────────┐
                   │   Bedrock LLM    │
                   │  (generation)    │
                   └──────────────────┘
"""
print(kb_info)

kb_code = '''
# ============================================
# BEDROCK KNOWLEDGE BASES CODE
# ============================================

import boto3

# Initialize client
bedrock_agent = boto3.client('bedrock-agent-runtime', region_name='us-east-1')

def query_knowledge_base(
    knowledge_base_id: str,
    query: str,
    model_arn: str = "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0"
) -> dict:
    """
    Query a Bedrock Knowledge Base.
    Returns answer with source citations.
    """

    response = bedrock_agent.retrieve_and_generate(
        input={
            'text': query
        },
        retrieveAndGenerateConfiguration={
            'type': 'KNOWLEDGE_BASE',
            'knowledgeBaseConfiguration': {
                'knowledgeBaseId': knowledge_base_id,
                'modelArn': model_arn,
                'retrievalConfiguration': {
                    'vectorSearchConfiguration': {
                        'numberOfResults': 5  # Top K documents
                    }
                }
            }
        }
    )

    return {
        'answer': response['output']['text'],
        'citations': response.get('citations', [])
    }

# Usage
result = query_knowledge_base(
    knowledge_base_id="YOUR_KB_ID",
    query="What is our refund policy?"
)

print(f"Answer: {result['answer']}")
print(f"Sources: {result['citations']}")
'''
print(kb_code)

# ============================================
# PART 3: AMAZON OPENSEARCH FOR VECTORS
# ============================================

print("\n" + "=" * 70)
print("PART 3: Amazon OpenSearch Serverless - Vector Database")
print("=" * 70)

opensearch_info = """
AMAZON OPENSEARCH SERVERLESS
Managed vector database with automatic scaling.

FEATURES:
- Serverless (no cluster management)
- Auto-scaling based on load
- k-NN (vector) search support
- Hybrid search (keyword + vector)
- Built-in security (IAM, VPC)

PRICING:
- Compute: $0.24/hr per OCU (OpenSearch Compute Unit)
- Storage: $0.024/GB/month
- Minimum: 2 OCUs for search, 2 for indexing

WHEN TO USE:
✓ Production workloads needing high availability
✓ Variable traffic patterns
✓ Need hybrid search capabilities
✗ Very cost-sensitive prototypes (use Chroma locally)
"""
print(opensearch_info)

opensearch_code = '''
# ============================================
# OPENSEARCH SERVERLESS CODE
# ============================================

from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth
import boto3

# Get AWS credentials
credentials = boto3.Session().get_credentials()
region = 'us-east-1'

awsauth = AWS4Auth(
    credentials.access_key,
    credentials.secret_key,
    region,
    'aoss',  # OpenSearch Serverless
    session_token=credentials.token
)

# Connect to OpenSearch Serverless
client = OpenSearch(
    hosts=[{'host': 'your-collection.us-east-1.aoss.amazonaws.com', 'port': 443}],
    http_auth=awsauth,
    use_ssl=True,
    verify_certs=True,
    connection_class=RequestsHttpConnection
)

# Create index with vector field
index_body = {
    "settings": {
        "index": {
            "knn": True,
            "knn.algo_param.ef_search": 512
        }
    },
    "mappings": {
        "properties": {
            "embedding": {
                "type": "knn_vector",
                "dimension": 1536,  # Match your embedding model
                "method": {
                    "engine": "faiss",
                    "name": "hnsw",
                    "parameters": {
                        "ef_construction": 512,
                        "m": 16
                    }
                }
            },
            "text": {"type": "text"},
            "metadata": {"type": "object"}
        }
    }
}

client.indices.create(index="documents", body=index_body)

# ----- With LangChain -----

from langchain_community.vectorstores import OpenSearchVectorSearch

vectorstore = OpenSearchVectorSearch(
    opensearch_url="https://your-collection.us-east-1.aoss.amazonaws.com",
    index_name="documents",
    embedding_function=embeddings,
    http_auth=awsauth,
    use_ssl=True,
    verify_certs=True,
    connection_class=RequestsHttpConnection
)

# Add documents
vectorstore.add_documents(documents)

# Search
results = vectorstore.similarity_search("What is RAG?", k=5)
'''
print(opensearch_code)

# ============================================
# PART 4: AWS ARCHITECTURE PATTERNS
# ============================================

print("\n" + "=" * 70)
print("PART 4: AWS RAG Architecture Patterns")
print("=" * 70)

architectures = """
PATTERN 1: SERVERLESS RAG (Recommended for most cases)
─────────────────────────────────────────────────────

┌─────────┐    ┌─────────────┐    ┌──────────────────┐
│ API GW  │───▶│   Lambda    │───▶│ Bedrock          │
└─────────┘    └─────────────┘    │ Knowledge Base   │
                     │            └──────────────────┘
                     │                    │
                     │            ┌──────────────────┐
                     └───────────▶│ OpenSearch       │
                                  │ Serverless       │
                                  └──────────────────┘

Cost: ~$50-200/month for moderate traffic
Scaling: Automatic
Complexity: Low


PATTERN 2: CONTAINER-BASED RAG (For custom models)
──────────────────────────────────────────────────

┌─────────┐    ┌─────────────┐    ┌──────────────────┐
│   ALB   │───▶│    ECS      │───▶│ SageMaker        │
└─────────┘    │  (FastAPI)  │    │ Endpoint         │
               └─────────────┘    └──────────────────┘
                     │
                     │            ┌──────────────────┐
                     └───────────▶│ Aurora           │
                                  │ (pgvector)       │
                                  └──────────────────┘

Cost: ~$200-500/month
Scaling: Auto-scaling groups
Complexity: Medium


PATTERN 3: HIGH-PERFORMANCE RAG (For enterprise)
────────────────────────────────────────────────

┌─────────┐    ┌─────────────┐    ┌──────────────────┐
│CloudFront│──▶│ API Gateway │───▶│ Step Functions   │
└─────────┘    └─────────────┘    │ (orchestration)  │
                                  └──────────────────┘
                                          │
               ┌──────────────────────────┼──────────────────────────┐
               ▼                          ▼                          ▼
        ┌─────────────┐          ┌──────────────┐          ┌──────────────┐
        │  Lambda     │          │  SageMaker   │          │  Kendra      │
        │ (preprocess)│          │  (inference) │          │  (search)    │
        └─────────────┘          └──────────────┘          └──────────────┘
               │                          │                          │
               ▼                          ▼                          ▼
        ┌─────────────┐          ┌──────────────┐          ┌──────────────┐
        │ElastiCache  │          │  OpenSearch  │          │     S3       │
        │  (cache)    │          │  (vectors)   │          │   (docs)     │
        └─────────────┘          └──────────────┘          └──────────────┘

Cost: ~$1000+/month
Scaling: Multi-region capable
Complexity: High
"""
print(architectures)

# ============================================
# PART 5: COST OPTIMIZATION ON AWS
# ============================================

print("\n" + "=" * 70)
print("PART 5: AWS Cost Optimization for GenAI")
print("=" * 70)

cost_tips = """
COST OPTIMIZATION STRATEGIES:

1. MODEL SELECTION
   ┌────────────────────┬─────────────┬──────────────┐
   │ Use Case           │ Model       │ Cost/1M tok  │
   ├────────────────────┼─────────────┼──────────────┤
   │ Simple Q&A         │ Claude Haiku│ $0.25        │
   │ Complex reasoning  │ Claude Sonnet│ $3.00       │
   │ Code generation    │ Claude Opus │ $15.00       │
   └────────────────────┴─────────────┴──────────────┘
   → Route queries to cheapest capable model

2. CACHING
   - ElastiCache for repeated queries
   - S3 for embedding cache
   - CloudFront for static responses
   → Can reduce costs by 40-60%

3. BATCH PROCESSING
   - Use Bedrock batch inference for non-real-time
   - 50% cheaper than real-time
   - Good for document processing

4. RESERVED CAPACITY
   - Bedrock Provisioned Throughput for high volume
   - Commit to usage for discounts
   - Break-even: ~$1000/month in usage

5. RIGHT-SIZE INFRASTRUCTURE
   - OpenSearch Serverless vs Provisioned
   - Lambda memory optimization
   - SageMaker instance selection

MONTHLY COST ESTIMATES:

┌────────────────────────────┬───────────────┐
│ Workload                   │ Est. Cost     │
├────────────────────────────┼───────────────┤
│ Dev/Test (100 queries/day) │ $20-50        │
│ Small prod (1K queries/day)│ $100-300      │
│ Medium (10K queries/day)   │ $500-1500     │
│ Large (100K queries/day)   │ $3000-10000   │
└────────────────────────────┴───────────────┘
"""
print(cost_tips)

# ============================================
# INTERVIEW TIPS
# ============================================

print("\n" + "=" * 70)
print("INTERVIEW TIPS: AWS GenAI")
print("=" * 70)

interview_tips = """
COMMON INTERVIEW QUESTIONS:

1. "How would you build a RAG system on AWS?"

   Answer:
   - For quick start: Bedrock Knowledge Bases (fully managed)
   - For control: Lambda + Bedrock + OpenSearch Serverless
   - For enterprise: Add Kendra for hybrid search

2. "Bedrock vs SageMaker - when to use each?"

   Bedrock:
   - Managed foundation models
   - Pay per token, no infrastructure
   - Quick to start, limited customization

   SageMaker:
   - Custom models, fine-tuning
   - More control, more complexity
   - Better for specialized domains

3. "How do you handle data privacy with LLMs on AWS?"

   Answer:
   - Bedrock: Data stays in your account, not used for training
   - VPC endpoints for private connectivity
   - IAM for access control
   - CloudTrail for audit logging
   - Encryption at rest and in transit

4. "How do you optimize costs for GenAI on AWS?"

   Answer:
   - Model routing (Haiku for simple, Sonnet for complex)
   - Caching with ElastiCache
   - Batch inference for non-real-time
   - Right-size OpenSearch clusters
   - Monitor with CloudWatch + Cost Explorer

5. "What's the difference between Kendra and OpenSearch?"

   Kendra:
   - Enterprise search with ML ranking
   - Understands natural language
   - Built-in connectors (SharePoint, S3, etc.)
   - Higher cost, easier setup

   OpenSearch:
   - General-purpose search + vectors
   - More flexible, more configuration
   - Lower cost, more complexity
   - Better for custom RAG pipelines
"""
print(interview_tips)

print("\n" + "=" * 70)
print("✓ AWS GenAI module complete!")
print("  Next: Run 02_gcp_genai_services.py for Google Cloud")
print("=" * 70)
