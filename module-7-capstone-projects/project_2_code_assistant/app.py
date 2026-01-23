"""
Code Repository Assistant - Main Application
=============================================

A RAG-based code assistant that helps developers understand codebases:
- AST-aware code parsing
- Semantic code search
- Multi-file context retrieval
- Code explanation and documentation

Run with: uvicorn app:app --reload
"""

import os
import sys
from pathlib import Path
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

sys.path.insert(0, str(Path(__file__).parent))

from code_rag import CodeRAGPipeline
from config import settings

# ============================================================================
# Pydantic Models
# ============================================================================

class QueryRequest(BaseModel):
    """Request for code query"""
    query: str = Field(..., min_length=1, max_length=2000)
    file_filter: Optional[str] = Field(default=None, description="Glob pattern to filter files")
    max_files: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    """Response for code query"""
    answer: str
    relevant_files: List[dict]
    code_snippets: List[dict]


class IndexRequest(BaseModel):
    """Request to index a repository"""
    repo_path: str
    file_extensions: List[str] = Field(default=[".py", ".js", ".ts", ".java", ".go"])


class ExplainRequest(BaseModel):
    """Request to explain code"""
    code: str
    language: Optional[str] = None
    context: Optional[str] = None


# ============================================================================
# Application Setup
# ============================================================================

code_rag: Optional[CodeRAGPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup"""
    global code_rag

    print("🚀 Initializing Code Repository Assistant...")

    code_rag = CodeRAGPipeline(
        persist_directory=settings.CHROMA_PERSIST_DIR,
    )

    print("✅ Code Assistant ready!")

    yield

    print("🛑 Shutting down...")


app = FastAPI(
    title="Code Repository Assistant",
    description="RAG-based assistant for understanding codebases",
    version="1.0.0",
    lifespan=lifespan,
)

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

@app.get("/health")
async def health_check():
    """Health check"""
    return {
        "status": "healthy",
        "indexed_files": code_rag.get_file_count() if code_rag else 0,
    }


@app.post("/index")
async def index_repository(request: IndexRequest):
    """
    Index a code repository

    Parses code files, extracts functions/classes, and creates embeddings.
    """
    if code_rag is None:
        raise HTTPException(status_code=503, detail="Code RAG not initialized")

    try:
        result = code_rag.index_repository(
            repo_path=request.repo_path,
            extensions=request.file_extensions,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_code(request: QueryRequest):
    """
    Query the codebase

    Examples:
    - "How does authentication work?"
    - "Where is the database connection defined?"
    - "What does the UserService class do?"
    """
    if code_rag is None:
        raise HTTPException(status_code=503, detail="Code RAG not initialized")

    try:
        result = code_rag.query(
            query=request.query,
            file_filter=request.file_filter,
            max_files=request.max_files,
        )
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain")
async def explain_code(request: ExplainRequest):
    """
    Explain a code snippet

    Provides:
    - What the code does
    - Key functions/methods used
    - Potential improvements
    """
    if code_rag is None:
        raise HTTPException(status_code=503, detail="Code RAG not initialized")

    try:
        explanation = code_rag.explain_code(
            code=request.code,
            language=request.language,
            context=request.context,
        )
        return {"explanation": explanation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/files")
async def list_indexed_files():
    """List all indexed files"""
    if code_rag is None:
        raise HTTPException(status_code=503, detail="Code RAG not initialized")

    return {"files": code_rag.get_indexed_files()}


@app.delete("/index")
async def clear_index():
    """Clear the code index"""
    if code_rag is None:
        raise HTTPException(status_code=503, detail="Code RAG not initialized")

    code_rag.clear()
    return {"status": "success", "message": "Index cleared"}


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=True)
