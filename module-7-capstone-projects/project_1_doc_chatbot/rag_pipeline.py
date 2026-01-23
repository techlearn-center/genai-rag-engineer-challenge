"""
RAG Pipeline for Customer Support Chatbot
==========================================

Complete RAG implementation with:
- Document ingestion (text, PDF, markdown)
- Chunking with RecursiveCharacterTextSplitter
- ChromaDB vector storage
- Conversation memory
- Streaming support
"""

import os
import uuid
from typing import List, Dict, Optional, AsyncGenerator
from pathlib import Path

# LangChain imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage

# Vector store
from langchain_chroma import Chroma

# Document loaders
from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader,
    PyPDFLoader,
    UnstructuredMarkdownLoader,
)

from config import settings, get_llm, get_embeddings


class RAGPipeline:
    """
    Production RAG pipeline with conversation memory
    """

    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        collection_name: str = "support_docs",
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        # Initialize embeddings
        self.embeddings = get_embeddings()

        # Initialize vector store
        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_function=self.embeddings,
        )

        # Initialize LLM
        self.llm = get_llm()

        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # Conversation memory (in-memory for simplicity)
        self.conversations: Dict[str, List] = {}

        # Build the chain
        self._build_chain()

    def _build_chain(self):
        """Build the RAG chain"""

        # System prompt for customer support
        self.system_prompt = """You are a helpful customer support assistant.
Your role is to answer questions based ONLY on the provided context.

Guidelines:
- Be friendly, professional, and concise
- If the context doesn't contain the answer, say "I don't have information about that in my knowledge base. Would you like me to connect you with a human agent?"
- Never make up information
- If asked about pricing, policies, or account-specific information, refer to the context
- Format responses clearly with bullet points when listing multiple items

Context from knowledge base:
{context}

Previous conversation:
{chat_history}
"""

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("human", "{question}"),
        ])

        # Build retriever
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": settings.TOP_K},
        )

    def _format_docs(self, docs) -> str:
        """Format retrieved documents into context string"""
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown")
            content = doc.page_content
            formatted.append(f"[Source {i}: {source}]\n{content}")
        return "\n\n---\n\n".join(formatted)

    def _format_chat_history(self, conversation_id: str) -> str:
        """Format conversation history"""
        if conversation_id not in self.conversations:
            return "No previous conversation."

        history = self.conversations[conversation_id][-6:]  # Last 3 exchanges
        formatted = []
        for msg in history:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            formatted.append(f"{role}: {msg.content}")
        return "\n".join(formatted) if formatted else "No previous conversation."

    def query(
        self,
        query: str,
        conversation_id: Optional[str] = None,
    ) -> Dict:
        """
        Query the RAG pipeline

        Args:
            query: User's question
            conversation_id: Optional conversation ID for memory

        Returns:
            Dictionary with response, sources, and conversation_id
        """
        # Generate conversation ID if not provided
        if conversation_id is None:
            conversation_id = str(uuid.uuid4())

        # Initialize conversation if new
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []

        # Retrieve relevant documents
        docs = self.retriever.invoke(query)

        # Format context and history
        context = self._format_docs(docs)
        chat_history = self._format_chat_history(conversation_id)

        # Generate response
        chain = self.prompt | self.llm | StrOutputParser()
        response = chain.invoke({
            "context": context,
            "chat_history": chat_history,
            "question": query,
        })

        # Update conversation history
        self.conversations[conversation_id].append(HumanMessage(content=query))
        self.conversations[conversation_id].append(AIMessage(content=response))

        # Extract sources
        sources = [
            {
                "content": doc.page_content[:200] + "...",
                "source": doc.metadata.get("source", "Unknown"),
            }
            for doc in docs
        ]

        return {
            "response": response,
            "conversation_id": conversation_id,
            "sources": sources,
            "context": context,
        }

    async def query_stream(
        self,
        query: str,
        conversation_id: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Stream query response

        Args:
            query: User's question
            conversation_id: Optional conversation ID

        Yields:
            Response chunks
        """
        # Generate conversation ID if not provided
        if conversation_id is None:
            conversation_id = str(uuid.uuid4())

        # Initialize conversation if new
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []

        # Retrieve relevant documents
        docs = self.retriever.invoke(query)

        # Format context and history
        context = self._format_docs(docs)
        chat_history = self._format_chat_history(conversation_id)

        # Stream response
        chain = self.prompt | self.llm | StrOutputParser()
        full_response = ""

        async for chunk in chain.astream({
            "context": context,
            "chat_history": chat_history,
            "question": query,
        }):
            full_response += chunk
            yield chunk

        # Update conversation history
        self.conversations[conversation_id].append(HumanMessage(content=query))
        self.conversations[conversation_id].append(AIMessage(content=full_response))

    def ingest_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[dict]] = None,
    ) -> int:
        """
        Ingest text documents

        Args:
            texts: List of text content
            metadatas: Optional metadata for each text

        Returns:
            Number of chunks added
        """
        # Create documents
        if metadatas is None:
            metadatas = [{"source": f"text_{i}"} for i in range(len(texts))]

        # Split into chunks
        from langchain_core.documents import Document
        docs = [Document(page_content=text, metadata=meta)
                for text, meta in zip(texts, metadatas)]
        chunks = self.text_splitter.split_documents(docs)

        # Add to vector store
        self.vectorstore.add_documents(chunks)

        return len(chunks)

    def ingest_directory(self, directory_path: str) -> int:
        """
        Ingest all documents from a directory

        Args:
            directory_path: Path to directory

        Returns:
            Number of chunks added
        """
        all_docs = []

        # Load text files
        txt_loader = DirectoryLoader(
            directory_path,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        try:
            all_docs.extend(txt_loader.load())
        except Exception as e:
            print(f"Warning: Error loading txt files: {e}")

        # Load markdown files
        md_loader = DirectoryLoader(
            directory_path,
            glob="**/*.md",
            loader_cls=UnstructuredMarkdownLoader,
        )
        try:
            all_docs.extend(md_loader.load())
        except Exception as e:
            print(f"Warning: Error loading md files: {e}")

        # Load PDF files
        pdf_loader = DirectoryLoader(
            directory_path,
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
        )
        try:
            all_docs.extend(pdf_loader.load())
        except Exception as e:
            print(f"Warning: Error loading pdf files: {e}")

        if not all_docs:
            print(f"No documents found in {directory_path}")
            return 0

        # Split into chunks
        chunks = self.text_splitter.split_documents(all_docs)

        # Add to vector store
        self.vectorstore.add_documents(chunks)

        return len(chunks)

    def get_document_count(self) -> int:
        """Get the number of documents in the vector store"""
        try:
            return self.vectorstore._collection.count()
        except:
            return 0

    def get_conversation_history(self, conversation_id: str) -> List[Dict]:
        """Get conversation history"""
        if conversation_id not in self.conversations:
            return []

        return [
            {
                "role": "user" if isinstance(msg, HumanMessage) else "assistant",
                "content": msg.content,
            }
            for msg in self.conversations[conversation_id]
        ]

    def clear(self):
        """Clear all documents from vector store"""
        self.vectorstore.delete_collection()
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
        )
        self.conversations = {}


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Test the RAG pipeline
    print("🔧 Testing RAG Pipeline...")

    # Initialize
    rag = RAGPipeline(persist_directory="./test_chroma_db")

    # Ingest some test documents
    test_docs = [
        "Our return policy allows returns within 30 days of purchase. Items must be in original condition with tags attached.",
        "Shipping is free for orders over $50. Standard shipping takes 5-7 business days.",
        "We offer 24/7 customer support via email at support@example.com or chat on our website.",
        "Premium members get 20% off all purchases and free express shipping.",
    ]

    print(f"📚 Ingesting {len(test_docs)} documents...")
    chunks = rag.ingest_texts(test_docs)
    print(f"✅ Created {chunks} chunks")

    # Test queries
    test_queries = [
        "What is your return policy?",
        "How long does shipping take?",
        "How can I contact support?",
    ]

    for query in test_queries:
        print(f"\n❓ Query: {query}")
        result = rag.query(query)
        print(f"💬 Response: {result['response']}")
        print(f"📎 Sources: {len(result['sources'])}")

    # Cleanup
    import shutil
    shutil.rmtree("./test_chroma_db", ignore_errors=True)
    print("\n✅ Test complete!")
