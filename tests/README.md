# RAG Testing Guide

This folder contains example tests demonstrating how to test RAG systems effectively.

## Test Categories

### 1. Unit Tests
Test individual components in isolation:
- Embedding generation
- Text chunking
- Retrieval functions
- Prompt formatting

### 2. Integration Tests
Test component interactions:
- End-to-end RAG pipelines
- API endpoints
- Database connections

### 3. Evaluation Tests
Measure quality metrics:
- Retrieval accuracy
- Answer faithfulness
- Response relevance

---

## Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_rag_pipeline.py

# Run with verbose output
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src/

# Run only unit tests
pytest tests/ -m unit

# Run only integration tests
pytest tests/ -m integration
```

---

## Test Files

| File | Description |
|------|-------------|
| `test_embeddings.py` | Tests for embedding generation |
| `test_chunking.py` | Tests for text splitting |
| `test_retrieval.py` | Tests for document retrieval |
| `test_rag_pipeline.py` | End-to-end pipeline tests |
| `test_guardrails.py` | Safety guardrail tests |
| `test_api.py` | FastAPI endpoint tests |

---

## Best Practices

### 1. Use Fixtures for Common Setup

```python
import pytest
from langchain_ollama import OllamaEmbeddings

@pytest.fixture
def embeddings():
    return OllamaEmbeddings(model="nomic-embed-text")

@pytest.fixture
def sample_documents():
    return [
        Document(page_content="RAG is retrieval augmented generation"),
        Document(page_content="Vector databases store embeddings"),
    ]
```

### 2. Mock External Services

```python
from unittest.mock import Mock, patch

def test_with_mock_llm():
    with patch('langchain_ollama.OllamaLLM') as mock_llm:
        mock_llm.return_value.invoke.return_value = "Mocked response"
        # Test code here
```

### 3. Test Edge Cases

- Empty queries
- Very long documents
- Special characters
- Missing metadata
- Rate limits

### 4. Use Meaningful Assertions

```python
# Bad
assert result is not None

# Good
assert len(result.documents) == 3
assert result.documents[0].metadata["source"] == "expected_source"
assert "RAG" in result.answer
```

---

## Setting Up Test Environment

### 1. Install Test Dependencies

```bash
pip install pytest pytest-asyncio pytest-cov httpx
```

### 2. Create Test Configuration

```python
# conftest.py
import pytest
import os

@pytest.fixture(scope="session", autouse=True)
def setup_test_env():
    """Set up test environment variables"""
    os.environ["TESTING"] = "true"
    yield
    os.environ.pop("TESTING", None)
```

### 3. Use Separate Test Database

```python
@pytest.fixture
def test_vectorstore(tmp_path):
    """Create isolated vector store for testing"""
    return Chroma(
        persist_directory=str(tmp_path / "test_chroma"),
        embedding_function=OllamaEmbeddings(model="nomic-embed-text")
    )
```

---

## Evaluation Dataset Format

Create evaluation datasets as JSON:

```json
{
  "version": "1.0",
  "samples": [
    {
      "question": "What is RAG?",
      "ground_truth": "RAG is retrieval augmented generation...",
      "relevant_doc_ids": ["doc1", "doc2"],
      "difficulty": "easy"
    }
  ]
}
```

---

## Coverage Goals

| Component | Target Coverage |
|-----------|-----------------|
| Core RAG pipeline | 80%+ |
| Guardrails | 90%+ |
| API endpoints | 85%+ |
| Utility functions | 70%+ |

---

**Happy Testing!**
