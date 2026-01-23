"""
Streaming Implementation for RAG
================================

This module demonstrates how to implement streaming responses in RAG applications.
Streaming improves user experience by showing responses as they're generated.

Topics covered:
1. Basic LLM streaming
2. Streaming with LangChain
3. FastAPI Server-Sent Events (SSE)
4. Async streaming generators
5. Error handling in streams
"""

import os
import asyncio
from typing import AsyncGenerator, Generator, Optional, Dict, Any
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# Basic Streaming with LangChain
# ============================================================================

def basic_streaming_example():
    """
    Basic streaming with LangChain LLMs.

    Streaming shows output as it's generated, improving perceived latency.
    """
    from langchain_ollama import OllamaLLM

    llm = OllamaLLM(model="llama3.2")

    print("🔄 Basic Streaming Example")
    print("-" * 40)

    prompt = "Explain what RAG is in 3 sentences."

    # Stream the response
    print("Response: ", end="", flush=True)
    for chunk in llm.stream(prompt):
        print(chunk, end="", flush=True)
    print("\n")


def chat_model_streaming():
    """
    Streaming with chat models (message-based).

    Chat models return AIMessageChunk objects when streaming.
    """
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage

    chat = ChatOllama(model="llama3.2")

    print("🔄 Chat Model Streaming")
    print("-" * 40)

    messages = [HumanMessage(content="What are the benefits of RAG? List 3.")]

    print("Response: ", end="", flush=True)
    for chunk in chat.stream(messages):
        print(chunk.content, end="", flush=True)
    print("\n")


# ============================================================================
# Streaming RAG Pipeline
# ============================================================================

class StreamingRAGPipeline:
    """
    RAG pipeline with streaming support.

    This class demonstrates how to combine retrieval with streaming generation.
    """

    def __init__(self, vectorstore, llm=None):
        """
        Initialize streaming RAG pipeline.

        Args:
            vectorstore: Vector store for retrieval
            llm: Language model (defaults to Ollama)
        """
        from langchain_ollama import OllamaLLM
        from langchain_core.prompts import ChatPromptTemplate

        self.vectorstore = vectorstore
        self.llm = llm or OllamaLLM(model="llama3.2")

        self.prompt = ChatPromptTemplate.from_template("""
        Answer the question based on the context below.
        If you cannot find the answer, say "I don't have information about that."

        Context:
        {context}

        Question: {question}

        Answer:
        """)

    def stream_response(self, query: str, k: int = 3) -> Generator[str, None, None]:
        """
        Stream a RAG response.

        Args:
            query: User query
            k: Number of documents to retrieve

        Yields:
            Response chunks as strings
        """
        # Step 1: Retrieve documents (not streamed)
        docs = self.vectorstore.similarity_search(query, k=k)
        context = "\n\n".join([d.page_content for d in docs])

        # Step 2: Format prompt
        formatted_prompt = self.prompt.format(context=context, question=query)

        # Step 3: Stream LLM response
        for chunk in self.llm.stream(formatted_prompt):
            yield chunk

    def stream_with_sources(self, query: str, k: int = 3) -> Generator[Dict[str, Any], None, None]:
        """
        Stream response with source information.

        Yields sources first, then streams the response.

        Args:
            query: User query
            k: Number of documents to retrieve

        Yields:
            Dict with either 'sources' or 'chunk' key
        """
        # Retrieve and yield sources first
        docs = self.vectorstore.similarity_search(query, k=k)
        sources = [
            {"content": d.page_content[:100], "metadata": d.metadata}
            for d in docs
        ]
        yield {"sources": sources}

        # Stream the response
        context = "\n\n".join([d.page_content for d in docs])
        formatted_prompt = self.prompt.format(context=context, question=query)

        for chunk in self.llm.stream(formatted_prompt):
            yield {"chunk": chunk}


# ============================================================================
# Async Streaming
# ============================================================================

class AsyncStreamingRAG:
    """
    Async RAG pipeline for use in async web frameworks like FastAPI.
    """

    def __init__(self, vectorstore, llm=None):
        from langchain_ollama import OllamaLLM

        self.vectorstore = vectorstore
        self.llm = llm or OllamaLLM(model="llama3.2")

    async def astream_response(self, query: str, k: int = 3) -> AsyncGenerator[str, None]:
        """
        Async streaming response.

        Args:
            query: User query
            k: Number of documents to retrieve

        Yields:
            Response chunks
        """
        # Retrieve documents
        docs = self.vectorstore.similarity_search(query, k=k)
        context = "\n\n".join([d.page_content for d in docs])

        # Build prompt
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_template("""
        Context: {context}
        Question: {question}
        Answer:
        """)
        formatted = prompt.format(context=context, question=query)

        # Async stream
        # Note: Some LLMs support native async streaming
        # For Ollama, we simulate with sync streaming in async context
        for chunk in self.llm.stream(formatted):
            yield chunk
            await asyncio.sleep(0)  # Yield control to event loop


# ============================================================================
# FastAPI Streaming Endpoints
# ============================================================================

def create_streaming_api():
    """
    Create FastAPI app with streaming endpoints.

    Returns:
        FastAPI application
    """
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    app = FastAPI(title="Streaming RAG API")

    class QueryRequest(BaseModel):
        query: str
        top_k: int = 3

    # Initialize (in production, use lifespan or dependency injection)
    rag_pipeline = None

    def get_pipeline():
        nonlocal rag_pipeline
        if rag_pipeline is None:
            from langchain_chroma import Chroma
            from langchain_ollama import OllamaEmbeddings
            from langchain_core.documents import Document

            # Create sample vectorstore
            docs = [
                Document(page_content="RAG combines retrieval with generation."),
                Document(page_content="Vector databases store embeddings."),
            ]
            embeddings = OllamaEmbeddings(model="nomic-embed-text")
            vectorstore = Chroma.from_documents(docs, embeddings)
            rag_pipeline = StreamingRAGPipeline(vectorstore)
        return rag_pipeline

    @app.post("/query/stream")
    async def stream_query(request: QueryRequest):
        """
        Stream a RAG response using Server-Sent Events (SSE).
        """
        pipeline = get_pipeline()

        def generate():
            for chunk in pipeline.stream_response(request.query, request.top_k):
                # Format as SSE
                yield f"data: {chunk}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )

    @app.post("/query/stream-json")
    async def stream_query_json(request: QueryRequest):
        """
        Stream response with JSON chunks (sources + text).
        """
        import json
        pipeline = get_pipeline()

        def generate():
            for item in pipeline.stream_with_sources(request.query, request.top_k):
                yield f"data: {json.dumps(item)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream"
        )

    return app


# ============================================================================
# Client-Side Streaming Consumption
# ============================================================================

def consume_stream_requests():
    """
    Example of consuming a streaming API with requests library.
    """
    import requests

    print("🔄 Consuming Stream with requests")
    print("-" * 40)

    # Note: This requires the streaming API to be running
    try:
        response = requests.post(
            "http://localhost:8000/query/stream",
            json={"query": "What is RAG?"},
            stream=True,
            timeout=30
        )

        print("Response: ", end="", flush=True)
        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    print(data, end="", flush=True)
        print()

    except requests.exceptions.ConnectionError:
        print("Note: Streaming API not running. Start with uvicorn first.")


async def consume_stream_httpx():
    """
    Example of consuming a streaming API with httpx (async).
    """
    import httpx

    print("🔄 Consuming Stream with httpx (async)")
    print("-" * 40)

    try:
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                "http://localhost:8000/query/stream",
                json={"query": "What is RAG?"},
                timeout=30
            ) as response:
                print("Response: ", end="", flush=True)
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        print(data, end="", flush=True)
                print()

    except httpx.ConnectError:
        print("Note: Streaming API not running. Start with uvicorn first.")


# ============================================================================
# Streaming with Callbacks
# ============================================================================

class StreamingCallbackHandler:
    """
    Custom callback handler for streaming.

    Callbacks provide hooks into the LLM's execution.
    """

    def __init__(self, on_token=None, on_end=None):
        """
        Initialize callback handler.

        Args:
            on_token: Function called for each token
            on_end: Function called when generation ends
        """
        self.on_token = on_token or (lambda x: print(x, end="", flush=True))
        self.on_end = on_end or (lambda: print())
        self.tokens = []

    def handle_token(self, token: str):
        """Handle a new token"""
        self.tokens.append(token)
        self.on_token(token)

    def handle_end(self):
        """Handle end of generation"""
        self.on_end()

    def get_full_response(self) -> str:
        """Get the complete response"""
        return "".join(self.tokens)


def streaming_with_callback():
    """
    Demonstrate streaming with custom callback.
    """
    from langchain_ollama import OllamaLLM

    print("🔄 Streaming with Callback")
    print("-" * 40)

    llm = OllamaLLM(model="llama3.2")

    # Create callback
    callback = StreamingCallbackHandler()

    # Stream with callback
    print("Response: ", end="", flush=True)
    for chunk in llm.stream("What is a vector database?"):
        callback.handle_token(chunk)
    callback.handle_end()

    print(f"\nTotal length: {len(callback.get_full_response())} chars")


# ============================================================================
# Error Handling in Streams
# ============================================================================

def streaming_with_error_handling():
    """
    Demonstrate proper error handling in streaming.
    """
    from langchain_ollama import OllamaLLM

    print("🔄 Streaming with Error Handling")
    print("-" * 40)

    llm = OllamaLLM(model="llama3.2")

    def safe_stream(prompt: str) -> Generator[str, None, None]:
        """Stream with error handling"""
        try:
            for chunk in llm.stream(prompt):
                yield chunk
        except Exception as e:
            yield f"\n[Error: {str(e)}]"
        finally:
            # Cleanup if needed
            pass

    print("Response: ", end="", flush=True)
    for chunk in safe_stream("Explain embeddings briefly."):
        print(chunk, end="", flush=True)
    print()


# ============================================================================
# Streaming Performance Comparison
# ============================================================================

def compare_streaming_vs_batch():
    """
    Compare streaming vs batch response times.

    Streaming has better time-to-first-token but same total time.
    """
    import time
    from langchain_ollama import OllamaLLM

    print("🔄 Streaming vs Batch Comparison")
    print("-" * 40)

    llm = OllamaLLM(model="llama3.2")
    prompt = "Explain what RAG is in 2 sentences."

    # Batch (non-streaming)
    print("\n📦 Batch Mode:")
    start = time.time()
    response = llm.invoke(prompt)
    batch_time = time.time() - start
    print(f"Response: {response[:100]}...")
    print(f"Total time: {batch_time:.2f}s")

    # Streaming
    print("\n🔄 Streaming Mode:")
    start = time.time()
    first_token_time = None
    full_response = []

    print("Response: ", end="", flush=True)
    for i, chunk in enumerate(llm.stream(prompt)):
        if i == 0:
            first_token_time = time.time() - start
        full_response.append(chunk)
        print(chunk, end="", flush=True)

    stream_time = time.time() - start
    print()
    print(f"Time to first token: {first_token_time:.2f}s")
    print(f"Total time: {stream_time:.2f}s")

    # Summary
    print("\n📊 Summary:")
    print(f"Batch total: {batch_time:.2f}s")
    print(f"Stream first token: {first_token_time:.2f}s (user sees response faster)")
    print(f"Stream total: {stream_time:.2f}s")


# ============================================================================
# Main Demo
# ============================================================================

def main():
    """Run streaming demonstrations"""
    print("=" * 60)
    print("🚀 STREAMING IMPLEMENTATION FOR RAG")
    print("=" * 60)

    # Basic examples
    print("\n" + "=" * 60)
    basic_streaming_example()

    print("\n" + "=" * 60)
    chat_model_streaming()

    print("\n" + "=" * 60)
    streaming_with_callback()

    print("\n" + "=" * 60)
    streaming_with_error_handling()

    print("\n" + "=" * 60)
    compare_streaming_vs_batch()

    # RAG streaming demo
    print("\n" + "=" * 60)
    print("🔄 RAG Pipeline Streaming Demo")
    print("-" * 40)

    # Create sample vectorstore
    from langchain_chroma import Chroma
    from langchain_ollama import OllamaEmbeddings
    from langchain_core.documents import Document

    docs = [
        Document(page_content="RAG (Retrieval-Augmented Generation) combines retrieval with generation for grounded responses."),
        Document(page_content="Vector databases like Chroma and Pinecone store embeddings for similarity search."),
        Document(page_content="Embeddings are dense vector representations that capture semantic meaning."),
    ]
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = Chroma.from_documents(docs, embeddings)

    # Stream RAG response
    rag = StreamingRAGPipeline(vectorstore)

    print("\nQuery: What is RAG?")
    print("Response: ", end="", flush=True)
    for chunk in rag.stream_response("What is RAG?"):
        print(chunk, end="", flush=True)
    print()

    # Stream with sources
    print("\nQuery: What do vector databases do?")
    for item in rag.stream_with_sources("What do vector databases do?"):
        if "sources" in item:
            print(f"📚 Sources: {len(item['sources'])} documents retrieved")
        elif "chunk" in item:
            print(item["chunk"], end="", flush=True)
    print()

    # Cleanup
    vectorstore.delete_collection()

    print("\n" + "=" * 60)
    print("✅ Streaming demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
