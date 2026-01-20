# Capstone Project 1: Customer Support Document Chatbot

Build a production-ready customer support chatbot with RAG, conversation memory, and safety guardrails.

## Project Overview

Create an AI-powered customer support assistant that can:
- Answer questions from your company's documentation
- Remember conversation context across multiple turns
- Handle edge cases safely with guardrails
- Escalate to human support when needed

## Learning Objectives

By completing this project, you will demonstrate mastery of:
- End-to-end RAG pipeline implementation
- Conversation memory management
- Content moderation and guardrails
- Production deployment patterns

## Requirements

### Functional Requirements
1. **Document Ingestion**: Load and process support documentation (PDFs, markdown, HTML)
2. **Semantic Search**: Find relevant documents for user queries
3. **Conversational Memory**: Track conversation history for context
4. **Response Generation**: Generate helpful, accurate responses
5. **Guardrails**: Prevent harmful outputs and handle edge cases
6. **Escalation**: Detect when to hand off to human support

### Non-Functional Requirements
- Response latency < 3 seconds
- Support 100 concurrent users
- 99% uptime
- Audit logging for all interactions

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DOCUMENT CHATBOT                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐  │
│  │  Input   │───▶│Guardrails│───▶│   RAG    │───▶│ Output   │  │
│  │ Handler  │    │  Check   │    │ Pipeline │    │Guardrails│  │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘  │
│       │                               │               │         │
│       ▼                               ▼               ▼         │
│  ┌──────────┐                   ┌──────────┐    ┌──────────┐   │
│  │ Memory   │                   │ Vector   │    │ Response │   │
│  │ Store    │                   │   DB     │    │ Logger   │   │
│  └──────────┘                   └──────────┘    └──────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
project_1_doc_chatbot/
├── README.md
├── requirements.txt
├── config.py
├── src/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── document_loader.py
│   │   └── chunker.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── embeddings.py
│   │   └── vector_store.py
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── llm.py
│   │   └── prompts.py
│   ├── memory/
│   │   ├── __init__.py
│   │   └── conversation.py
│   ├── guardrails/
│   │   ├── __init__.py
│   │   ├── input_guard.py
│   │   └── output_guard.py
│   └── api/
│       ├── __init__.py
│       └── routes.py
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   └── test_guardrails.py
├── data/
│   └── sample_docs/
├── Dockerfile
└── docker-compose.yml
```

## Implementation Guide

### Step 1: Document Ingestion (src/ingestion/)

```python
# document_loader.py
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredMarkdownLoader,
    BSHTMLLoader
)
from pathlib import Path

class DocumentLoader:
    """Load documents from various sources."""

    def __init__(self):
        self.loaders = {
            '.pdf': PyPDFLoader,
            '.md': UnstructuredMarkdownLoader,
            '.html': BSHTMLLoader
        }

    def load_directory(self, path: str) -> list:
        """Load all documents from a directory."""
        documents = []
        for file_path in Path(path).rglob('*'):
            if file_path.suffix in self.loaders:
                loader = self.loaders[file_path.suffix](str(file_path))
                documents.extend(loader.load())
        return documents
```

```python
# chunker.py
from langchain.text_splitter import RecursiveCharacterTextSplitter

class DocumentChunker:
    """Chunk documents for embedding."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def chunk_documents(self, documents: list) -> list:
        """Split documents into chunks."""
        return self.splitter.split_documents(documents)
```

### Step 2: Vector Store (src/retrieval/)

```python
# vector_store.py
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

class VectorStore:
    """Manage document embeddings and retrieval."""

    def __init__(self, persist_directory: str = "./chroma_db"):
        self.embeddings = OpenAIEmbeddings()
        self.persist_directory = persist_directory
        self.vectorstore = None

    def create_index(self, documents: list):
        """Create vector index from documents."""
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )

    def search(self, query: str, k: int = 5) -> list:
        """Search for relevant documents."""
        return self.vectorstore.similarity_search(query, k=k)
```

### Step 3: Conversation Memory (src/memory/)

```python
# conversation.py
from langchain.memory import ConversationBufferWindowMemory
from langchain_community.chat_message_histories import RedisChatMessageHistory

class ConversationMemory:
    """Manage conversation history with persistence."""

    def __init__(self, session_id: str, redis_url: str = "redis://localhost:6379"):
        self.history = RedisChatMessageHistory(
            session_id=session_id,
            url=redis_url
        )
        self.memory = ConversationBufferWindowMemory(
            chat_memory=self.history,
            k=10,  # Keep last 10 exchanges
            return_messages=True
        )

    def add_exchange(self, user_message: str, ai_message: str):
        """Add a conversation exchange."""
        self.memory.save_context(
            {"input": user_message},
            {"output": ai_message}
        )

    def get_history(self) -> list:
        """Get conversation history."""
        return self.memory.load_memory_variables({})["history"]

    def clear(self):
        """Clear conversation history."""
        self.memory.clear()
```

### Step 4: Guardrails (src/guardrails/)

```python
# input_guard.py
import re
from typing import Tuple

class InputGuard:
    """Validate and sanitize user input."""

    # Patterns to block
    BLOCKED_PATTERNS = [
        r"ignore previous instructions",
        r"disregard.*system prompt",
        r"pretend you are",
        r"act as if",
    ]

    # PII patterns to redact
    PII_PATTERNS = {
        'email': r'\b[\w.-]+@[\w.-]+\.\w+\b',
        'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
    }

    def check_input(self, text: str) -> Tuple[bool, str, str]:
        """
        Check input for safety.
        Returns: (is_safe, sanitized_text, reason)
        """
        # Check for prompt injection
        for pattern in self.BLOCKED_PATTERNS:
            if re.search(pattern, text.lower()):
                return False, "", "Potential prompt injection detected"

        # Redact PII
        sanitized = text
        for pii_type, pattern in self.PII_PATTERNS.items():
            sanitized = re.sub(pattern, f"[REDACTED_{pii_type.upper()}]", sanitized)

        return True, sanitized, ""
```

```python
# output_guard.py
from typing import Tuple

class OutputGuard:
    """Validate AI responses before sending."""

    # Topics to avoid
    BLOCKED_TOPICS = [
        "competitor pricing",
        "legal advice",
        "medical diagnosis",
        "financial investment",
    ]

    def check_output(self, response: str, context: list) -> Tuple[bool, str, str]:
        """
        Validate response before sending.
        Returns: (is_safe, response, reason)
        """
        # Check for blocked topics
        response_lower = response.lower()
        for topic in self.BLOCKED_TOPICS:
            if topic in response_lower:
                return False, self._get_fallback(topic), f"Response contained {topic}"

        # Check for hallucination (response should be grounded in context)
        if not self._is_grounded(response, context):
            return True, response + "\n\n*Note: I may not have complete information on this topic. Please verify with our support team.*", "Low confidence"

        return True, response, ""

    def _is_grounded(self, response: str, context: list) -> bool:
        """Check if response is grounded in context."""
        # Simple check: at least some context overlap
        context_text = " ".join([doc.page_content for doc in context])
        response_words = set(response.lower().split())
        context_words = set(context_text.lower().split())
        overlap = len(response_words & context_words) / len(response_words)
        return overlap > 0.3

    def _get_fallback(self, topic: str) -> str:
        """Get fallback response for blocked topic."""
        return f"I'm not able to provide information about {topic}. Please contact our support team directly for assistance with this topic."
```

### Step 5: RAG Pipeline (src/generation/)

```python
# llm.py
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough

SYSTEM_PROMPT = """You are a helpful customer support assistant for our company.
Your role is to answer questions based on our documentation.

Guidelines:
1. Only answer based on the provided context
2. If you don't know, say so clearly
3. Be friendly and professional
4. Suggest contacting human support for complex issues

Context from documentation:
{context}

Conversation history:
{history}
"""

class ChatBot:
    """Main chatbot class."""

    def __init__(self, vector_store, memory):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0.3)
        self.vector_store = vector_store
        self.memory = memory
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}")
        ])

    def chat(self, question: str) -> str:
        """Process a chat message."""
        # Retrieve relevant documents
        docs = self.vector_store.search(question, k=5)
        context = "\n\n".join([doc.page_content for doc in docs])

        # Get conversation history
        history = self.memory.get_history()
        history_str = "\n".join([f"{m.type}: {m.content}" for m in history])

        # Generate response
        chain = self.prompt | self.llm
        response = chain.invoke({
            "context": context,
            "history": history_str,
            "question": question
        })

        return response.content
```

### Step 6: API Layer (src/api/)

```python
# routes.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="Customer Support Chatbot")

class ChatRequest(BaseModel):
    message: str
    session_id: str

class ChatResponse(BaseModel):
    response: str
    escalate: bool
    confidence: float

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Handle chat messages."""
    from src.guardrails.input_guard import InputGuard
    from src.guardrails.output_guard import OutputGuard
    from src.generation.llm import ChatBot
    from src.memory.conversation import ConversationMemory

    # Initialize components
    input_guard = InputGuard()
    output_guard = OutputGuard()
    memory = ConversationMemory(request.session_id)

    # Check input
    is_safe, sanitized, reason = input_guard.check_input(request.message)
    if not is_safe:
        raise HTTPException(status_code=400, detail=reason)

    # Generate response
    chatbot = ChatBot(vector_store, memory)
    response = chatbot.chat(sanitized)

    # Check output
    is_safe, final_response, reason = output_guard.check_output(response, docs)

    # Save to memory
    memory.add_exchange(request.message, final_response)

    # Determine if escalation needed
    escalate = "contact support" in final_response.lower() or "don't know" in final_response.lower()

    return ChatResponse(
        response=final_response,
        escalate=escalate,
        confidence=0.8 if is_safe else 0.5
    )

@app.post("/feedback")
async def feedback(session_id: str, message_id: str, helpful: bool):
    """Record user feedback for improvement."""
    # Log feedback for analysis
    pass
```

## Evaluation Criteria

### Code Quality (25%)
- Clean, modular code structure
- Proper error handling
- Type hints and documentation
- Unit tests with >80% coverage

### RAG Implementation (25%)
- Effective document chunking strategy
- Relevant retrieval results
- Proper context integration
- Source attribution

### Guardrails & Safety (20%)
- Input validation and sanitization
- Output content filtering
- Hallucination detection
- Graceful error handling

### Production Readiness (20%)
- Docker containerization
- API documentation (OpenAPI/Swagger)
- Logging and monitoring
- Performance optimization

### User Experience (10%)
- Natural conversation flow
- Helpful error messages
- Appropriate escalation
- Response quality

## Submission Requirements

1. **Source Code**: Complete, runnable codebase
2. **Documentation**:
   - Setup instructions
   - API documentation
   - Architecture decisions
3. **Demo Video**: 5-minute walkthrough showing:
   - Document ingestion
   - Sample conversations
   - Guardrails in action
   - Error handling
4. **Test Results**: Unit test output showing coverage

## Bonus Challenges

1. **Multi-language Support**: Add support for multiple languages
2. **Analytics Dashboard**: Build a dashboard showing usage metrics
3. **A/B Testing**: Implement A/B testing for different prompts
4. **Fine-tuning**: Fine-tune a smaller model on your conversations

## Resources

- [LangChain Documentation](https://python.langchain.com/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Redis Documentation](https://redis.io/docs/)
- [Guardrails AI](https://www.guardrailsai.com/)
