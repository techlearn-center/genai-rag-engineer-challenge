"""
Multimodal Document Search - Main Application
==============================================

A RAG system for documents containing mixed content:
- Text extraction from PDFs
- Image/chart description via vision models
- Table extraction and structured queries
- Unified semantic search

Run with: uvicorn app:app --reload
"""

import os
import sys
from pathlib import Path
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

sys.path.insert(0, str(Path(__file__).parent))

from multimodal_rag import MultimodalRAGPipeline
from config import settings

# ============================================================================
# Pydantic Models
# ============================================================================

class SearchRequest(BaseModel):
    """Search request"""
    query: str = Field(..., min_length=1, max_length=2000)
    content_types: List[str] = Field(
        default=["text", "image", "table"],
        description="Types of content to search"
    )
    max_results: int = Field(default=5, ge=1, le=20)


class SearchResponse(BaseModel):
    """Search response"""
    answer: str
    results: List[dict]
    content_breakdown: dict


class DocumentInfo(BaseModel):
    """Document information"""
    filename: str
    pages: int
    content_types: dict
    indexed_at: str


# ============================================================================
# Application
# ============================================================================

multimodal_rag: Optional[MultimodalRAGPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup"""
    global multimodal_rag

    print("🚀 Initializing Multimodal Document Search...")

    multimodal_rag = MultimodalRAGPipeline(
        persist_directory=settings.CHROMA_PERSIST_DIR,
    )

    print("✅ Multimodal Search ready!")
    yield
    print("🛑 Shutting down...")


app = FastAPI(
    title="Multimodal Document Search",
    description="Search documents with text, images, and tables",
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
        "documents_indexed": multimodal_rag.get_document_count() if multimodal_rag else 0,
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and index a document

    Supports: PDF, images (PNG, JPG), text files
    """
    if multimodal_rag is None:
        raise HTTPException(status_code=503, detail="Not initialized")

    # Validate file type
    allowed_extensions = [".pdf", ".png", ".jpg", ".jpeg", ".txt", ".md"]
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {allowed_extensions}"
        )

    try:
        # Save temporarily
        temp_path = Path(f"/tmp/{file.filename}")
        with open(temp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Index the document
        result = multimodal_rag.index_document(str(temp_path))

        # Cleanup
        temp_path.unlink()

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    """
    Search across all indexed documents

    Searches text, image descriptions, and table content.
    """
    if multimodal_rag is None:
        raise HTTPException(status_code=503, detail="Not initialized")

    try:
        result = multimodal_rag.search(
            query=request.query,
            content_types=request.content_types,
            max_results=request.max_results,
        )
        return SearchResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
async def list_documents():
    """List all indexed documents"""
    if multimodal_rag is None:
        raise HTTPException(status_code=503, detail="Not initialized")

    return {"documents": multimodal_rag.get_indexed_documents()}


@app.get("/documents/{doc_id}")
async def get_document(doc_id: str):
    """Get document details"""
    if multimodal_rag is None:
        raise HTTPException(status_code=503, detail="Not initialized")

    doc = multimodal_rag.get_document_info(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document from the index"""
    if multimodal_rag is None:
        raise HTTPException(status_code=503, detail="Not initialized")

    success = multimodal_rag.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/ask-image")
async def ask_about_image(
    question: str,
    file: UploadFile = File(...)
):
    """
    Ask a question about an uploaded image

    Uses vision model to analyze the image and answer.
    """
    if multimodal_rag is None:
        raise HTTPException(status_code=503, detail="Not initialized")

    try:
        content = await file.read()
        answer = multimodal_rag.analyze_image(content, question)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8002, reload=True)
