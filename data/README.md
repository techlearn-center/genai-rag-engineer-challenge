# Sample Data

This folder contains sample documents for practicing RAG systems.

## Documents

| File | Topic | Size | Use Case |
|------|-------|------|----------|
| `ml_fundamentals.txt` | Machine Learning | ~3KB | General ML Q&A |
| `rag_systems.txt` | RAG Architecture | ~4KB | RAG-specific Q&A |
| `langchain_guide.txt` | LangChain Framework | ~3KB | Framework Q&A |

## Usage

These documents are used by the challenge modules for:

1. **Module 1** - Building RAG pipelines
2. **Challenge 1** - Document Q&A solution
3. **Practice** - Testing your own implementations

## Loading Documents

```python
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# Load all text files
loader = DirectoryLoader(
    "data/sample-docs",
    glob="*.txt",
    loader_cls=TextLoader
)
documents = loader.load()
```

## Adding Your Own Documents

To practice with your own documents:

1. Add files to `sample-docs/` folder
2. Supported formats: `.txt`, `.pdf`, `.md`
3. For PDFs, install `pypdf`: `pip install pypdf`

## Tips

- Start with small documents to understand the pipeline
- Experiment with different chunk sizes
- Try queries that span multiple documents
- Test edge cases (questions not in the docs)
