"""
Customer Support Chatbot - Main Application
============================================

A production-ready RAG-based customer support chatbot with:
- Document ingestion and retrieval
- Conversation memory
- Guardrails (prompt injection, PII, content moderation)
- FastAPI deployment with streaming

Run with: uvicorn app:app --reload
"""

import os
import sys
from pathlib import Path
from typing import Optional, List, AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from rag_pipeline import RAGPipeline
from guardrails import GuardrailsPipeline
from config import settings

# ============================================================================
# Pydantic Models
# ============================================================================

class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: Optional[str] = Field(default=None)
    stream: bool = Field(default=False)


class ChatResponse(BaseModel):
    """Response model for chat endpoint"""
    response: str
    conversation_id: str
    sources: List[dict] = Field(default_factory=list)
    guardrails_triggered: List[str] = Field(default_factory=list)


class IngestRequest(BaseModel):
    """Request model for document ingestion"""
    documents: List[str]
    metadata: Optional[List[dict]] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    rag_initialized: bool
    document_count: int


# ============================================================================
# Application Setup
# ============================================================================

# Global instances
rag_pipeline: Optional[RAGPipeline] = None
guardrails: Optional[GuardrailsPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources"""
    global rag_pipeline, guardrails

    print("🚀 Initializing Customer Support Chatbot...")

    # Initialize RAG pipeline
    rag_pipeline = RAGPipeline(
        persist_directory=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.COLLECTION_NAME,
    )

    # Initialize guardrails
    guardrails = GuardrailsPipeline()

    # Load sample documents if no documents exist
    if rag_pipeline.get_document_count() == 0:
        print("📚 Loading sample documents...")
        sample_docs_path = Path(__file__).parent.parent.parent / "data" / "sample-docs"
        if sample_docs_path.exists():
            rag_pipeline.ingest_directory(str(sample_docs_path))
            print(f"✅ Loaded {rag_pipeline.get_document_count()} document chunks")

    print("✅ Chatbot ready!")

    yield

    # Cleanup
    print("🛑 Shutting down...")


app = FastAPI(
    title="Customer Support Chatbot",
    description="RAG-based customer support chatbot with guardrails",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        rag_initialized=rag_pipeline is not None,
        document_count=rag_pipeline.get_document_count() if rag_pipeline else 0,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint

    Processes user message through:
    1. Input guardrails (prompt injection, PII detection)
    2. RAG retrieval and generation
    3. Output guardrails (hallucination check, toxicity)
    """
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    # Input guardrails
    input_result = guardrails.check_input(request.message)
    if not input_result["safe"]:
        return ChatResponse(
            response=input_result["filtered_message"],
            conversation_id=request.conversation_id or "new",
            sources=[],
            guardrails_triggered=input_result["triggered"],
        )

    # RAG query
    try:
        result = rag_pipeline.query(
            query=input_result["cleaned_input"],
            conversation_id=request.conversation_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG error: {str(e)}")

    # Output guardrails
    output_result = guardrails.check_output(
        response=result["response"],
        context=result["context"],
    )

    # Combine triggered guardrails
    all_triggered = input_result["triggered"] + output_result["triggered"]

    return ChatResponse(
        response=output_result["filtered_response"],
        conversation_id=result["conversation_id"],
        sources=result["sources"],
        guardrails_triggered=all_triggered,
    )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Streaming chat endpoint"""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    # Input guardrails
    input_result = guardrails.check_input(request.message)
    if not input_result["safe"]:
        async def error_stream():
            yield f"data: {input_result['filtered_message']}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(error_stream(), media_type="text/event-stream")

    # Streaming RAG response
    async def generate():
        async for chunk in rag_pipeline.query_stream(
            query=input_result["cleaned_input"],
            conversation_id=request.conversation_id,
        ):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/ingest")
async def ingest_documents(request: IngestRequest):
    """
    Ingest new documents into the knowledge base
    """
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    try:
        count = rag_pipeline.ingest_texts(
            texts=request.documents,
            metadatas=request.metadata,
        )
        return {
            "status": "success",
            "documents_ingested": count,
            "total_documents": rag_pipeline.get_document_count(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")


@app.delete("/documents")
async def clear_documents():
    """Clear all documents from the knowledge base"""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    rag_pipeline.clear()
    return {"status": "success", "message": "All documents cleared"}


@app.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get conversation history"""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    history = rag_pipeline.get_conversation_history(conversation_id)
    return {"conversation_id": conversation_id, "messages": history}


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
