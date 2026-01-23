# Troubleshooting Guide

Common errors and solutions for the GenAI RAG Engineer Challenge.

---

## Table of Contents

1. [Installation & Dependency Errors](#installation--dependency-errors)
2. [API Key & Authentication Issues](#api-key--authentication-issues)
3. [Ollama Issues](#ollama-issues)
4. [Vector Database Issues](#vector-database-issues)
5. [Memory & Performance Issues](#memory--performance-issues)
6. [RAG Pipeline Issues](#rag-pipeline-issues)
7. [Windows vs Mac/Linux Issues](#windows-vs-maclinux-issues)
8. [Docker Issues](#docker-issues)
9. [Import & Module Errors](#import--module-errors)

---

## Installation & Dependency Errors

### `ModuleNotFoundError: No module named 'langchain'`

**Cause:** Dependencies not installed or wrong virtual environment.

**Solution:**
```bash
# Make sure you're in the virtual environment
# Windows:
.\venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### `ERROR: Could not find a version that satisfies the requirement`

**Cause:** Python version mismatch or outdated pip.

**Solution:**
```bash
# Check Python version (need 3.10+)
python --version

# Upgrade pip
pip install --upgrade pip

# If still failing, try:
pip install -r requirements.txt --no-cache-dir
```

### `error: Microsoft Visual C++ 14.0 or greater is required`

**Cause:** Windows missing C++ build tools (needed for some packages).

**Solution:**
1. Download [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
2. Install "Desktop development with C++"
3. Restart terminal and try again

### `AttributeError: module 'langchain' has no attribute 'xxx'`

**Cause:** LangChain version mismatch. The library has been reorganized.

**Solution:**
```bash
# Update to latest versions
pip install --upgrade langchain langchain-core langchain-community langchain-openai

# Check what's installed
pip show langchain
```

**Common import changes:**
```python
# OLD (deprecated)
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings

# NEW (correct)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
```

---

## API Key & Authentication Issues

### `openai.AuthenticationError: Invalid API key`

**Cause:** Missing, incorrect, or expired API key.

**Solution:**
```bash
# 1. Check your .env file exists
cat .env  # or type .env on Windows

# 2. Verify the key format (should start with sk-)
# OPENAI_API_KEY=sk-proj-xxxxx...

# 3. Test the key
python -c "from openai import OpenAI; client = OpenAI(); print(client.models.list())"
```

### `openai.RateLimitError: Rate limit exceeded`

**Cause:** Too many requests or quota exceeded.

**Solution:**
```python
# Add retry logic
from tenacity import retry, wait_exponential, stop_after_attempt

@retry(wait=wait_exponential(min=1, max=60), stop=stop_after_attempt(5))
def call_openai(prompt):
    return client.chat.completions.create(...)

# Or use a smaller/cheaper model
llm = ChatOpenAI(model="gpt-3.5-turbo")  # Instead of gpt-4
```

### `openai.APIError: The model 'gpt-4' does not exist`

**Cause:** Your API key doesn't have GPT-4 access.

**Solution:**
```python
# Use a model you have access to
llm = ChatOpenAI(model="gpt-3.5-turbo")  # Available to all
# OR
llm = ChatOpenAI(model="gpt-4o-mini")    # Cheaper GPT-4 variant
```

### Environment variables not loading

**Cause:** `.env` file not being read.

**Solution:**
```python
# Make sure python-dotenv is installed
pip install python-dotenv

# Load at the TOP of your script
from dotenv import load_dotenv
load_dotenv()  # Must be called before using os.getenv()

import os
api_key = os.getenv("OPENAI_API_KEY")
print(f"Key loaded: {api_key[:10]}..." if api_key else "KEY NOT FOUND!")
```

---

## Ollama Issues

### `ConnectionRefusedError: [Errno 111] Connection refused`

**Cause:** Ollama server not running.

**Solution:**
```bash
# Start Ollama
ollama serve

# Or if using the app, make sure it's running in the system tray

# Verify it's running
curl http://localhost:11434/api/tags
```

### `Error: model 'llama2' not found`

**Cause:** Model not downloaded.

**Solution:**
```bash
# Download the model
ollama pull llama2

# Or use a different model
ollama pull llama3.2
ollama pull mistral
ollama pull phi3  # Smaller, faster

# List available models
ollama list
```

### `Error: insufficient memory`

**Cause:** Model too large for your RAM/VRAM.

**Solution:**
```bash
# Use a smaller model
ollama pull phi3        # 2.7GB
ollama pull tinyllama   # 1.1GB

# Or use quantized versions
ollama pull llama2:7b-q4_0  # Quantized, smaller
```

### Ollama extremely slow

**Cause:** Running on CPU instead of GPU.

**Solution:**
```bash
# Check if GPU is being used
ollama ps

# For NVIDIA GPUs, ensure CUDA is installed
nvidia-smi  # Should show your GPU

# Reinstall Ollama if GPU not detected
# Download fresh from https://ollama.ai
```

---

## Vector Database Issues

### ChromaDB: `sqlite3.OperationalError: database is locked`

**Cause:** Multiple processes accessing the same database.

**Solution:**
```python
# Use a unique path for each process
import uuid
client = chromadb.PersistentClient(path=f"./chroma_db_{uuid.uuid4().hex[:8]}")

# Or use in-memory for development
client = chromadb.Client()
```

### ChromaDB: `Collection already exists`

**Cause:** Trying to create a collection that exists.

**Solution:**
```python
# Use get_or_create
collection = client.get_or_create_collection(name="my_collection")

# Or delete first
client.delete_collection(name="my_collection")
collection = client.create_collection(name="my_collection")
```

### Pinecone: `ApiException: (401) Unauthorized`

**Cause:** Invalid or missing Pinecone API key.

**Solution:**
```python
# Check your API key
import os
print(os.getenv("PINECONE_API_KEY"))

# Initialize correctly
from pinecone import Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
```

### Pinecone: `Index not found`

**Cause:** Index doesn't exist or wrong region.

**Solution:**
```python
# List existing indexes
print(pc.list_indexes().names())

# Create if missing
if "my-index" not in pc.list_indexes().names():
    pc.create_index(
        name="my-index",
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
```

### `ValueError: Embedding dimension mismatch`

**Cause:** Document embeddings have different dimensions than the index.

**Solution:**
```python
# Check your embedding dimensions
embedding = embeddings.embed_query("test")
print(f"Embedding dimension: {len(embedding)}")

# Common dimensions:
# - OpenAI text-embedding-ada-002: 1536
# - OpenAI text-embedding-3-small: 1536
# - OpenAI text-embedding-3-large: 3072
# - all-MiniLM-L6-v2: 384
# - nomic-embed-text: 768

# Make sure your vector DB index matches!
```

---

## Memory & Performance Issues

### `OutOfMemoryError` or `MemoryError`

**Cause:** Loading too much data or large models.

**Solution:**
```python
# Process documents in batches
def process_in_batches(documents, batch_size=100):
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        yield batch

for batch in process_in_batches(all_documents):
    vectorstore.add_documents(batch)

# Use smaller embedding models
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")  # Only 80MB
```

### Embedding takes forever

**Cause:** Processing too many documents at once.

**Solution:**
```python
# Add progress tracking
from tqdm import tqdm

texts = [doc.page_content for doc in documents]
embeddings_list = []

for i in tqdm(range(0, len(texts), 100)):
    batch = texts[i:i+100]
    batch_embeddings = embeddings.embed_documents(batch)
    embeddings_list.extend(batch_embeddings)
```

### LLM response extremely slow

**Cause:** Large context, slow model, or network issues.

**Solution:**
```python
# 1. Reduce context size
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})  # Fewer docs

# 2. Use faster model
llm = ChatOpenAI(model="gpt-3.5-turbo")  # Faster than GPT-4

# 3. Use streaming for perceived speed
for chunk in llm.stream("Your prompt"):
    print(chunk.content, end="", flush=True)

# 4. Set timeout
llm = ChatOpenAI(model="gpt-4", timeout=30)
```

---

## RAG Pipeline Issues

### Retrieved documents are irrelevant

**Cause:** Poor chunking, wrong embedding model, or insufficient data.

**Solutions:**
```python
# 1. Adjust chunk size (try different values)
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # Try 300-1000
    chunk_overlap=100,   # 10-20% of chunk_size
)

# 2. Use better embedding model
from langchain_openai import OpenAIEmbeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# 3. Add metadata filtering
retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 5,
        "filter": {"source": "important_doc.pdf"}
    }
)

# 4. Use hybrid search (keyword + vector)
from langchain.retrievers import BM25Retriever, EnsembleRetriever

bm25 = BM25Retriever.from_documents(documents)
vector_retriever = vectorstore.as_retriever()

ensemble = EnsembleRetriever(
    retrievers=[bm25, vector_retriever],
    weights=[0.5, 0.5]
)
```

### LLM ignores context and makes up answers

**Cause:** Weak prompt or context not being used.

**Solution:**
```python
# Use a stronger prompt
template = """You are a helpful assistant. Answer the question based ONLY on the following context.
If the context doesn't contain the answer, say "I don't have information about that in my knowledge base."

Context:
{context}

Question: {question}

Answer (based only on the context above):"""

# Also try:
# - Putting context AFTER the question
# - Adding "Do not make up information"
# - Using system messages for instructions
```

### `TypeError: 'NoneType' object is not iterable`

**Cause:** Retriever returning None or empty results.

**Solution:**
```python
# Add null checks
docs = retriever.invoke(query)
if not docs:
    return "No relevant documents found."

context = "\n".join([doc.page_content for doc in docs if doc])
```

---

## Windows vs Mac/Linux Issues

### Path issues: `FileNotFoundError`

**Cause:** Windows uses backslashes, Mac/Linux use forward slashes.

**Solution:**
```python
# Always use pathlib (cross-platform)
from pathlib import Path

data_path = Path("data") / "documents" / "file.txt"
# Works on all platforms!

# Or use raw strings on Windows
path = r"C:\Users\name\documents"  # Note the 'r' prefix
```

### `UnicodeDecodeError: 'charmap' codec can't decode`

**Cause:** Windows default encoding issues.

**Solution:**
```python
# Specify encoding explicitly
with open("file.txt", "r", encoding="utf-8") as f:
    content = f.read()

# For document loaders
from langchain_community.document_loaders import TextLoader
loader = TextLoader("file.txt", encoding="utf-8")
```

### Shell commands don't work

**Cause:** Different shell syntax.

**Solution:**
```bash
# Windows PowerShell
$env:OPENAI_API_KEY="sk-xxx"

# Windows CMD
set OPENAI_API_KEY=sk-xxx

# Mac/Linux
export OPENAI_API_KEY=sk-xxx

# Better: Use .env file (works everywhere)
# Create .env file with:
OPENAI_API_KEY=sk-xxx
```

### `PermissionError: [Errno 13] Permission denied`

**Cause:** File locked by another process or admin rights needed.

**Solution:**
```bash
# Windows: Run as Administrator
# OR close other applications using the file

# Mac/Linux: Check permissions
ls -la filename
chmod 644 filename  # Read/write for owner
```

---

## Docker Issues

### `docker: command not found`

**Cause:** Docker not installed or not in PATH.

**Solution:**
1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/)
2. Restart terminal
3. Verify: `docker --version`

### `Cannot connect to Docker daemon`

**Cause:** Docker Desktop not running.

**Solution:**
```bash
# Start Docker Desktop application
# Wait for it to fully start (whale icon stops animating)

# Then verify
docker ps
```

### Container can't connect to Ollama

**Cause:** Container networking issues.

**Solution:**
```yaml
# In docker-compose.yml, use host network
services:
  app:
    network_mode: "host"
    environment:
      - OLLAMA_HOST=http://localhost:11434

# Or use host.docker.internal
environment:
  - OLLAMA_HOST=http://host.docker.internal:11434
```

### `Error: No space left on device`

**Cause:** Docker images/containers using too much disk.

**Solution:**
```bash
# Clean up unused resources
docker system prune -a

# Remove specific images
docker images  # List images
docker rmi <image_id>

# Remove all stopped containers
docker container prune
```

---

## Import & Module Errors

### `ImportError: cannot import name 'xxx' from 'langchain'`

**Cause:** LangChain package reorganization.

**Common fixes:**
```python
# Embeddings
# OLD: from langchain.embeddings import OpenAIEmbeddings
from langchain_openai import OpenAIEmbeddings

# Chat models
# OLD: from langchain.chat_models import ChatOpenAI
from langchain_openai import ChatOpenAI

# Vector stores
# OLD: from langchain.vectorstores import Chroma
from langchain_chroma import Chroma
# OR
from langchain_community.vectorstores import Chroma

# Document loaders
# OLD: from langchain.document_loaders import TextLoader
from langchain_community.document_loaders import TextLoader

# Text splitters
# OLD: from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
# OR (still works)
from langchain.text_splitter import RecursiveCharacterTextSplitter
```

### `ModuleNotFoundError: No module named 'langchain_openai'`

**Cause:** Missing package.

**Solution:**
```bash
pip install langchain-openai langchain-community langchain-chroma
```

### Circular import errors

**Cause:** Files importing each other.

**Solution:**
```python
# Move imports inside functions if needed
def my_function():
    from other_module import something
    return something()

# Or reorganize your code structure
```

---

## Quick Diagnostic Script

Run this to check your setup:

```python
#!/usr/bin/env python3
"""Diagnostic script for GenAI RAG Challenge"""

import sys
print(f"Python version: {sys.version}")

# Check packages
packages = [
    "langchain",
    "langchain_openai",
    "langchain_community",
    "chromadb",
    "openai",
    "tiktoken",
]

print("\nPackage versions:")
for pkg in packages:
    try:
        module = __import__(pkg.replace("-", "_"))
        version = getattr(module, "__version__", "installed")
        print(f"  {pkg}: {version}")
    except ImportError:
        print(f"  {pkg}: NOT INSTALLED")

# Check environment variables
import os
print("\nEnvironment variables:")
for var in ["OPENAI_API_KEY", "PINECONE_API_KEY", "HUGGINGFACE_TOKEN"]:
    value = os.getenv(var)
    if value:
        print(f"  {var}: {value[:10]}...")
    else:
        print(f"  {var}: NOT SET")

# Check Ollama
print("\nOllama status:")
try:
    import requests
    response = requests.get("http://localhost:11434/api/tags", timeout=2)
    if response.status_code == 200:
        models = response.json().get("models", [])
        print(f"  Running with {len(models)} models")
        for m in models[:3]:
            print(f"    - {m['name']}")
    else:
        print("  Running but returned error")
except:
    print("  NOT RUNNING (start with 'ollama serve')")

print("\nDiagnostics complete!")
```

Save as `diagnose.py` and run: `python diagnose.py`

---

## Still Stuck?

1. **Search the error message** on Google/Stack Overflow
2. **Check GitHub Issues** for the relevant library
3. **Ask in Discord/Slack communities** (LangChain, OpenAI, etc.)
4. **Try the minimal example** - isolate the problem

---

**Happy debugging!**
