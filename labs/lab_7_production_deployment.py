"""
Lab 7: Production Deployment
============================

OBJECTIVE:
Build a production-ready RAG API with FastAPI, including streaming, caching, and observability.

TIME: 90 minutes
DIFFICULTY: Advanced

WHAT YOU'LL LEARN:
- Building FastAPI endpoints for RAG
- Implementing streaming responses
- Adding semantic caching
- Setting up observability/logging
- Handling concurrent requests

INSTRUCTIONS:
1. Complete each component implementation
2. Test the API endpoints
3. Measure performance with and without caching
4. Add observability and test logging

NOTE: This lab creates a complete FastAPI application.
Run it with: uvicorn lab_7_production_deployment:app --reload
"""

import os
import time
import json
import hashlib
import asyncio
from typing import List, Dict, Optional, AsyncGenerator
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from functools import lru_cache
from contextlib import asynccontextmanager
from dotenv import load_dotenv
import logging

load_dotenv()

# ============================================================================
# TODO 1: Import required libraries
# ============================================================================

# YOUR CODE HERE:
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================================
# LOGGING & OBSERVABILITY
# ============================================================================

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("rag_api")


@dataclass
class RequestLog:
    """Log entry for a request"""
    request_id: str
    timestamp: str
    endpoint: str
    query: Optional[str]
    latency_ms: float
    status: str
    cache_hit: bool = False
    tokens_used: Optional[int] = None
    error: Optional[str] = None


class ObservabilityMiddleware:
    """
    Middleware for logging and observability.
    """

    def __init__(self):
        self.logs: List[RequestLog] = []
        self.metrics = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "cache_hits": 0,
            "total_latency_ms": 0,
        }

    def log_request(self, log: RequestLog):
        """Log a request and update metrics"""
        # ====================================================================
        # TODO 2: Implement request logging
        # ====================================================================

        # YOUR CODE HERE:
        self.logs.append(log)
        self.metrics["total_requests"] += 1
        self.metrics["total_latency_ms"] += log.latency_ms

        if log.status == "success":
            self.metrics["successful_requests"] += 1
        else:
            self.metrics["failed_requests"] += 1

        if log.cache_hit:
            self.metrics["cache_hits"] += 1

        # Keep only last 1000 logs
        if len(self.logs) > 1000:
            self.logs = self.logs[-1000:]

        logger.info(
            f"[{log.request_id}] {log.endpoint} - "
            f"{log.latency_ms:.0f}ms - {log.status}"
            f"{' (cached)' if log.cache_hit else ''}"
        )

    def get_metrics(self) -> Dict:
        """Get current metrics"""
        avg_latency = (
            self.metrics["total_latency_ms"] / max(1, self.metrics["total_requests"])
        )
        cache_rate = (
            self.metrics["cache_hits"] / max(1, self.metrics["total_requests"])
        )

        return {
            **self.metrics,
            "avg_latency_ms": round(avg_latency, 2),
            "cache_hit_rate": round(cache_rate, 4),
        }


# Global observability instance
observability = ObservabilityMiddleware()


# ============================================================================
# SEMANTIC CACHING
# ============================================================================

class SemanticCache:
    """
    Semantic cache that finds similar queries and returns cached responses.
    """

    def __init__(self, similarity_threshold: float = 0.95, ttl_seconds: int = 3600):
        # ====================================================================
        # TODO 3: Implement semantic cache initialization
        # ====================================================================

        # YOUR CODE HERE:
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.cache: Dict[str, Dict] = {}  # hash -> {response, embedding, timestamp}
        self.embeddings = None  # Lazy initialization

    def _get_embeddings(self):
        """Lazy load embeddings model"""
        if self.embeddings is None:
            self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        return self.embeddings

    def _compute_hash(self, text: str) -> str:
        """Compute hash for exact matching"""
        return hashlib.md5(text.lower().strip().encode()).hexdigest()

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Compute cosine similarity"""
        import numpy as np
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def get(self, query: str) -> Optional[str]:
        """
        Get cached response for a query.

        Args:
            query: User query

        Returns:
            Cached response if found and similar enough, None otherwise
        """
        # ====================================================================
        # TODO 4: Implement semantic cache lookup
        # ====================================================================
        # Hint:
        # 1. First check exact match (hash)
        # 2. Then check semantic similarity

        # YOUR CODE HERE:
        now = datetime.now()

        # Clean expired entries
        expired = [
            h for h, entry in self.cache.items()
            if (now - entry["timestamp"]).total_seconds() > self.ttl_seconds
        ]
        for h in expired:
            del self.cache[h]

        # Check exact match first
        query_hash = self._compute_hash(query)
        if query_hash in self.cache:
            logger.debug(f"Cache exact hit: {query[:30]}...")
            return self.cache[query_hash]["response"]

        # Check semantic similarity
        if not self.cache:
            return None

        query_embedding = self._get_embeddings().embed_query(query)

        best_match = None
        best_similarity = 0

        for hash_key, entry in self.cache.items():
            similarity = self._cosine_similarity(query_embedding, entry["embedding"])
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = entry

        if best_similarity >= self.similarity_threshold:
            logger.debug(f"Cache semantic hit (sim={best_similarity:.3f}): {query[:30]}...")
            return best_match["response"]

        return None

    def set(self, query: str, response: str):
        """
        Cache a response.

        Args:
            query: User query
            response: Generated response
        """
        # ====================================================================
        # TODO 5: Implement cache storage
        # ====================================================================

        # YOUR CODE HERE:
        query_hash = self._compute_hash(query)
        query_embedding = self._get_embeddings().embed_query(query)

        self.cache[query_hash] = {
            "response": response,
            "embedding": query_embedding,
            "timestamp": datetime.now(),
        }

        # Limit cache size
        if len(self.cache) > 1000:
            # Remove oldest entries
            sorted_entries = sorted(
                self.cache.items(),
                key=lambda x: x[1]["timestamp"]
            )
            for hash_key, _ in sorted_entries[:100]:
                del self.cache[hash_key]


# Global cache instance
semantic_cache = SemanticCache(similarity_threshold=0.92)


# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class QueryRequest(BaseModel):
    """Request model for queries"""
    query: str = Field(..., min_length=1, max_length=1000)
    use_cache: bool = Field(default=True)
    stream: bool = Field(default=False)
    top_k: int = Field(default=3, ge=1, le=10)


class QueryResponse(BaseModel):
    """Response model for queries"""
    answer: str
    sources: List[Dict]
    cached: bool = False
    latency_ms: float


class IngestRequest(BaseModel):
    """Request model for document ingestion"""
    content: str = Field(..., min_length=1)
    metadata: Dict = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    timestamp: str


# ============================================================================
# RAG PIPELINE
# ============================================================================

class RAGPipeline:
    """
    Production RAG pipeline with caching and observability.
    """

    def __init__(self):
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.llm = OllamaLLM(model="llama3.2")

        # Initialize vector store with sample data
        self.vectorstore = None
        self._initialize_vectorstore()

        # Build prompt
        self.prompt = ChatPromptTemplate.from_template("""
        Answer the question based on the context below.
        If you cannot find the answer, say "I don't have information about that."

        Context:
        {context}

        Question: {question}

        Answer:
        """)

    def _initialize_vectorstore(self):
        """Initialize vector store with sample documents"""
        sample_docs = [
            Document(
                page_content="RAG combines retrieval with generation to produce grounded responses.",
                metadata={"source": "rag_guide", "topic": "rag"}
            ),
            Document(
                page_content="Vector databases store embeddings for fast similarity search.",
                metadata={"source": "vector_db_guide", "topic": "infrastructure"}
            ),
            Document(
                page_content="LangChain provides tools for building LLM applications.",
                metadata={"source": "langchain_docs", "topic": "frameworks"}
            ),
            Document(
                page_content="Embeddings capture semantic meaning as numerical vectors.",
                metadata={"source": "ml_guide", "topic": "ml"}
            ),
        ]

        self.vectorstore = Chroma.from_documents(
            documents=sample_docs,
            embedding=self.embeddings,
        )

    def query(self, query: str, top_k: int = 3) -> Dict:
        """
        Execute a RAG query.

        Args:
            query: User query
            top_k: Number of documents to retrieve

        Returns:
            Dictionary with answer and sources
        """
        # ====================================================================
        # TODO 6: Implement RAG query
        # ====================================================================

        # YOUR CODE HERE:
        # Retrieve documents
        docs = self.vectorstore.similarity_search(query, k=top_k)

        # Format context
        context = "\n\n".join([d.page_content for d in docs])

        # Generate answer
        chain = self.prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": query})

        # Format sources
        sources = [
            {
                "content": d.page_content[:100] + "..." if len(d.page_content) > 100 else d.page_content,
                "metadata": d.metadata
            }
            for d in docs
        ]

        return {
            "answer": answer,
            "sources": sources,
        }

    async def query_stream(self, query: str, top_k: int = 3) -> AsyncGenerator[str, None]:
        """
        Execute a RAG query with streaming response.

        Args:
            query: User query
            top_k: Number of documents to retrieve

        Yields:
            Chunks of the response
        """
        # ====================================================================
        # TODO 7: Implement streaming RAG query
        # ====================================================================

        # YOUR CODE HERE:
        # Retrieve documents
        docs = self.vectorstore.similarity_search(query, k=top_k)
        context = "\n\n".join([d.page_content for d in docs])

        # Format prompt
        formatted_prompt = self.prompt.format(context=context, question=query)

        # Stream response
        # Note: This simulates streaming for Ollama which may not support true streaming
        # In production, use an LLM that supports streaming natively

        full_response = self.llm.invoke(formatted_prompt)

        # Simulate streaming by yielding word by word
        words = full_response.split()
        for i, word in enumerate(words):
            yield word + " "
            await asyncio.sleep(0.02)  # Small delay for streaming effect

    def ingest(self, content: str, metadata: Dict = None) -> Dict:
        """
        Ingest a new document.

        Args:
            content: Document content
            metadata: Document metadata

        Returns:
            Ingestion result
        """
        # ====================================================================
        # TODO 8: Implement document ingestion
        # ====================================================================

        # YOUR CODE HERE:
        # Split content
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_text(content)

        # Create documents
        docs = [
            Document(
                page_content=chunk,
                metadata=metadata or {}
            )
            for chunk in chunks
        ]

        # Add to vector store
        self.vectorstore.add_documents(docs)

        return {
            "status": "success",
            "chunks_created": len(docs),
        }


# Global RAG pipeline (lazy initialization)
rag_pipeline: Optional[RAGPipeline] = None


def get_rag_pipeline() -> RAGPipeline:
    """Get or create RAG pipeline"""
    global rag_pipeline
    if rag_pipeline is None:
        rag_pipeline = RAGPipeline()
    return rag_pipeline


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler"""
    # Startup
    logger.info("Starting RAG API...")
    get_rag_pipeline()  # Initialize pipeline
    logger.info("RAG pipeline initialized")
    yield
    # Shutdown
    logger.info("Shutting down RAG API...")


app = FastAPI(
    title="RAG API",
    description="Production-ready RAG API with caching and observability",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.now().isoformat()
    )


@app.get("/metrics")
async def get_metrics():
    """Get API metrics"""
    return observability.get_metrics()


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Query the RAG system.

    Args:
        request: Query request

    Returns:
        Query response with answer and sources
    """
    # ========================================================================
    # TODO 9: Implement query endpoint with caching and observability
    # ========================================================================

    # YOUR CODE HERE:
    import uuid
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()
    cached = False
    error = None

    try:
        # Check cache
        if request.use_cache:
            cached_response = semantic_cache.get(request.query)
            if cached_response:
                cached = True
                latency_ms = (time.time() - start_time) * 1000

                observability.log_request(RequestLog(
                    request_id=request_id,
                    timestamp=datetime.now().isoformat(),
                    endpoint="/query",
                    query=request.query,
                    latency_ms=latency_ms,
                    status="success",
                    cache_hit=True
                ))

                return QueryResponse(
                    answer=cached_response,
                    sources=[],
                    cached=True,
                    latency_ms=latency_ms
                )

        # Execute RAG query
        pipeline = get_rag_pipeline()
        result = pipeline.query(request.query, request.top_k)

        # Cache the response
        if request.use_cache:
            semantic_cache.set(request.query, result["answer"])

        latency_ms = (time.time() - start_time) * 1000

        observability.log_request(RequestLog(
            request_id=request_id,
            timestamp=datetime.now().isoformat(),
            endpoint="/query",
            query=request.query,
            latency_ms=latency_ms,
            status="success",
            cache_hit=False
        ))

        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            cached=False,
            latency_ms=latency_ms
        )

    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000
        error = str(e)

        observability.log_request(RequestLog(
            request_id=request_id,
            timestamp=datetime.now().isoformat(),
            endpoint="/query",
            query=request.query,
            latency_ms=latency_ms,
            status="error",
            error=error
        ))

        raise HTTPException(status_code=500, detail=error)


@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    """
    Query the RAG system with streaming response.

    Args:
        request: Query request

    Returns:
        Streaming response
    """
    # ========================================================================
    # TODO 10: Implement streaming query endpoint
    # ========================================================================

    # YOUR CODE HERE:
    async def generate():
        pipeline = get_rag_pipeline()
        async for chunk in pipeline.query_stream(request.query, request.top_k):
            yield chunk

    return StreamingResponse(
        generate(),
        media_type="text/plain"
    )


@app.post("/ingest")
async def ingest(request: IngestRequest):
    """
    Ingest a new document.

    Args:
        request: Ingest request

    Returns:
        Ingestion result
    """
    import uuid
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    try:
        pipeline = get_rag_pipeline()
        result = pipeline.ingest(request.content, request.metadata)

        latency_ms = (time.time() - start_time) * 1000

        observability.log_request(RequestLog(
            request_id=request_id,
            timestamp=datetime.now().isoformat(),
            endpoint="/ingest",
            query=None,
            latency_ms=latency_ms,
            status="success"
        ))

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cache/stats")
async def cache_stats():
    """Get cache statistics"""
    return {
        "size": len(semantic_cache.cache),
        "similarity_threshold": semantic_cache.similarity_threshold,
        "ttl_seconds": semantic_cache.ttl_seconds,
    }


@app.delete("/cache")
async def clear_cache():
    """Clear the cache"""
    semantic_cache.cache.clear()
    return {"status": "cache cleared"}


# ============================================================================
# TESTING UTILITIES
# ============================================================================

def test_api_locally():
    """Test the API without running the server"""
    print("\n🧪 Testing API locally...\n")

    # Initialize
    pipeline = get_rag_pipeline()

    # Test 1: Basic query
    print("Test 1: Basic query")
    result = pipeline.query("What is RAG?")
    print(f"  Answer: {result['answer'][:100]}...")
    print(f"  Sources: {len(result['sources'])}")
    assert result["answer"], "Should return answer"
    print("  ✅ Passed")

    # Test 2: Cache miss then hit
    print("\nTest 2: Caching")
    semantic_cache.cache.clear()

    # First query - cache miss
    response1 = semantic_cache.get("What is RAG?")
    assert response1 is None, "Should be cache miss"
    print("  First query: cache miss ✅")

    # Store response
    semantic_cache.set("What is RAG?", result["answer"])
    print("  Stored in cache")

    # Second query - cache hit
    response2 = semantic_cache.get("What is RAG?")
    assert response2 is not None, "Should be cache hit"
    print("  Second query: cache hit ✅")

    # Similar query - semantic hit
    response3 = semantic_cache.get("Explain RAG to me")
    print(f"  Similar query: {'cache hit' if response3 else 'cache miss'}")

    # Test 3: Document ingestion
    print("\nTest 3: Document ingestion")
    result = pipeline.ingest("Test document content for ingestion.", {"source": "test"})
    assert result["chunks_created"] > 0
    print(f"  Created {result['chunks_created']} chunks ✅")

    # Test 4: Metrics
    print("\nTest 4: Observability")
    observability.log_request(RequestLog(
        request_id="test123",
        timestamp=datetime.now().isoformat(),
        endpoint="/query",
        query="test",
        latency_ms=100,
        status="success"
    ))
    metrics = observability.get_metrics()
    print(f"  Total requests: {metrics['total_requests']}")
    print(f"  Avg latency: {metrics['avg_latency_ms']}ms")
    print("  ✅ Passed")

    print("\n✅ All local tests passed!")


def main():
    """Run the lab"""
    print("🚀 Lab 7: Production Deployment")
    print("=" * 50)

    # Run local tests first
    test_api_locally()

    # Start server
    print("\n" + "=" * 50)
    print("Starting FastAPI server...")
    print("API docs: http://localhost:8000/docs")
    print("Press Ctrl+C to stop")
    print("=" * 50)

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
