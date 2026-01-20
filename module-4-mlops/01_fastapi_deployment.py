"""
Module 4: MLOps - FastAPI Deployment
====================================

Learn to deploy RAG systems with FastAPI.
Production deployment is crucial for GenAI roles.

Key Concepts:
- FastAPI application structure
- Async endpoints for LLM calls
- Request/response models
- Error handling
- Health checks

Run: uvicorn 01_fastapi_deployment:app --reload
Test: curl http://localhost:8000/query -X POST -H "Content-Type: application/json" -d '{"query": "What is RAG?"}'
"""

import os
import time
from typing import Optional, List
from contextlib import asynccontextmanager

# FastAPI imports
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ============================================
# CONFIGURATION
# ============================================

class Settings:
    """Application settings - in production, use environment variables."""
    APP_NAME: str = "RAG API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # LLM Settings
    USE_OLLAMA: bool = True
    OLLAMA_MODEL: str = "llama3.2"
    OPENAI_MODEL: str = "gpt-3.5-turbo"

    # RAG Settings
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K: int = 3

settings = Settings()

# ============================================
# PYDANTIC MODELS (Request/Response)
# ============================================

class QueryRequest(BaseModel):
    """Request model for RAG queries."""
    query: str = Field(..., min_length=1, max_length=1000, description="The question to answer")
    top_k: Optional[int] = Field(default=3, ge=1, le=10, description="Number of documents to retrieve")
    include_sources: Optional[bool] = Field(default=True, description="Include source documents in response")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is machine learning?",
                "top_k": 3,
                "include_sources": True
            }
        }

class SourceDocument(BaseModel):
    """Model for source documents."""
    content: str
    metadata: dict = {}
    score: Optional[float] = None

class QueryResponse(BaseModel):
    """Response model for RAG queries."""
    answer: str
    sources: Optional[List[SourceDocument]] = None
    processing_time_ms: float
    model_used: str

class DocumentRequest(BaseModel):
    """Request model for adding documents."""
    content: str = Field(..., min_length=10, description="Document content to add")
    metadata: Optional[dict] = Field(default={}, description="Optional metadata")

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    llm_available: bool
    vector_store_available: bool

# ============================================
# RAG SERVICE (Business Logic)
# ============================================

class RAGService:
    """
    RAG service encapsulating all RAG logic.
    In production, this would be more sophisticated.
    """

    def __init__(self):
        self.llm = None
        self.embeddings = None
        self.vectorstore = None
        self._initialized = False

    async def initialize(self):
        """Initialize LLM and vector store."""
        if self._initialized:
            return

        print("Initializing RAG service...")

        # Initialize LLM
        if settings.USE_OLLAMA:
            from langchain_community.llms import Ollama
            from langchain_community.embeddings import OllamaEmbeddings
            self.llm = Ollama(model=settings.OLLAMA_MODEL)
            self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        else:
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings
            self.llm = ChatOpenAI(model=settings.OPENAI_MODEL, temperature=0)
            self.embeddings = OpenAIEmbeddings()

        # Initialize vector store with sample data
        from langchain_community.vectorstores import Chroma
        from langchain.text_splitter import RecursiveCharacterTextSplitter

        # Sample documents for demo
        sample_docs = [
            "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
            "RAG (Retrieval-Augmented Generation) combines retrieval with generation for better LLM responses.",
            "Vector databases store embeddings for efficient similarity search.",
            "LangChain is a framework for building applications with large language models.",
            "Prompt engineering is the art of crafting effective prompts for LLMs.",
        ]

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )

        from langchain.schema import Document
        docs = [Document(page_content=doc) for doc in sample_docs]
        splits = text_splitter.split_documents(docs)

        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            collection_name="rag_demo"
        )

        self._initialized = True
        print("RAG service initialized!")

    async def query(self, query: str, top_k: int = 3) -> dict:
        """Execute RAG query."""
        if not self._initialized:
            await self.initialize()

        # Retrieve relevant documents
        docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=top_k)

        # Format context
        context = "\n\n".join([doc.page_content for doc, _ in docs_with_scores])

        # Generate answer
        prompt = f"""Based on the following context, answer the question.
If the answer is not in the context, say "I don't have information on that."

Context:
{context}

Question: {query}

Answer:"""

        answer = self.llm.invoke(prompt)

        # Format sources
        sources = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score)
            }
            for doc, score in docs_with_scores
        ]

        return {
            "answer": answer,
            "sources": sources,
            "model_used": settings.OLLAMA_MODEL if settings.USE_OLLAMA else settings.OPENAI_MODEL
        }

    async def add_document(self, content: str, metadata: dict = {}):
        """Add a document to the vector store."""
        if not self._initialized:
            await self.initialize()

        from langchain.schema import Document
        from langchain.text_splitter import RecursiveCharacterTextSplitter

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )

        doc = Document(page_content=content, metadata=metadata)
        splits = text_splitter.split_documents([doc])

        self.vectorstore.add_documents(splits)
        return len(splits)

    def health_check(self) -> dict:
        """Check service health."""
        return {
            "llm_available": self.llm is not None,
            "vector_store_available": self.vectorstore is not None
        }

# Global service instance
rag_service = RAGService()

# ============================================
# FASTAPI APPLICATION
# ============================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - initialize on startup."""
    print("Starting up...")
    await rag_service.initialize()
    yield
    print("Shutting down...")

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="RAG-powered Q&A API",
    lifespan=lifespan
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# API ENDPOINTS
# ============================================

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health status."""
    health = rag_service.health_check()
    return HealthResponse(
        status="healthy" if all(health.values()) else "degraded",
        version=settings.APP_VERSION,
        **health
    )

@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_documents(request: QueryRequest):
    """
    Query the RAG system with a question.

    - **query**: The question to answer
    - **top_k**: Number of documents to retrieve (1-10)
    - **include_sources**: Whether to include source documents
    """
    start_time = time.time()

    try:
        result = await rag_service.query(request.query, request.top_k)

        processing_time = (time.time() - start_time) * 1000

        sources = None
        if request.include_sources:
            sources = [SourceDocument(**s) for s in result["sources"]]

        return QueryResponse(
            answer=result["answer"],
            sources=sources,
            processing_time_ms=processing_time,
            model_used=result["model_used"]
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@app.post("/documents", tags=["Documents"])
async def add_document(request: DocumentRequest, background_tasks: BackgroundTasks):
    """
    Add a document to the knowledge base.

    Documents are processed in the background.
    """
    try:
        chunks_added = await rag_service.add_document(
            request.content,
            request.metadata
        )
        return {
            "status": "success",
            "message": f"Document added successfully",
            "chunks_created": chunks_added
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to add document: {str(e)}")

@app.get("/", tags=["Root"])
async def root():
    """API root - returns basic info."""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health"
    }

# ============================================
# MAIN ENTRY POINT
# ============================================

if __name__ == "__main__":
    import uvicorn

    print("""
    ╔═══════════════════════════════════════════╗
    ║           RAG API Server                  ║
    ╠═══════════════════════════════════════════╣
    ║  Endpoints:                               ║
    ║  - GET  /         → API info              ║
    ║  - GET  /health   → Health check          ║
    ║  - POST /query    → Ask questions         ║
    ║  - POST /documents→ Add documents         ║
    ║  - GET  /docs     → Swagger UI            ║
    ╚═══════════════════════════════════════════╝
    """)

    uvicorn.run(
        "01_fastapi_deployment:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG
    )
