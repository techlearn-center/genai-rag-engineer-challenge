"""
Module 2: LangChain - Document Q&A System
=========================================

Learn to build a complete document Q&A system with LangChain.
This is the most common interview coding challenge for GenAI roles.

Key Concepts:
- Document loaders (PDF, text, web)
- Text splitting strategies
- Vector stores integration
- Retrieval chains
- Conversation memory

Run: python 02_document_qa.py
"""

import os
from typing import List, Optional

# ============================================
# SETUP - Choose your LLM provider
# ============================================

USE_OLLAMA = True  # Set to False to use OpenAI

if USE_OLLAMA:
    from langchain_community.llms import Ollama
    from langchain_community.embeddings import OllamaEmbeddings

    llm = Ollama(model="llama3.2")  # or "mistral", "phi3"
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
else:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    embeddings = OpenAIEmbeddings()

# ============================================
# PART 1: Document Loaders
# ============================================

print("=" * 60)
print("PART 1: Document Loaders")
print("=" * 60)

# Text Loader - simplest case
from langchain_community.document_loaders import TextLoader

# Create a sample document
sample_doc = """
Machine Learning Fundamentals
=============================

Machine learning is a subset of artificial intelligence that enables
systems to learn and improve from experience without being explicitly
programmed.

Types of Machine Learning:
1. Supervised Learning - Uses labeled data to train models
2. Unsupervised Learning - Finds patterns in unlabeled data
3. Reinforcement Learning - Learns through trial and error

Common Algorithms:
- Linear Regression: For predicting continuous values
- Decision Trees: For classification and regression
- Neural Networks: For complex pattern recognition
- K-Means: For clustering similar data points

Best Practices:
- Always split data into training and test sets
- Use cross-validation to avoid overfitting
- Feature engineering is often more important than algorithm choice
- Start simple, then increase complexity if needed
"""

# Save sample document
os.makedirs("sample_docs", exist_ok=True)
with open("sample_docs/ml_guide.txt", "w") as f:
    f.write(sample_doc)

# Load it
loader = TextLoader("sample_docs/ml_guide.txt")
documents = loader.load()
print(f"Loaded {len(documents)} document(s)")
print(f"Content preview: {documents[0].page_content[:200]}...")

# Web Loader (for loading web pages)
print("\n--- Web Loader Example ---")
from langchain_community.document_loaders import WebBaseLoader

try:
    web_loader = WebBaseLoader("https://en.wikipedia.org/wiki/Python_(programming_language)")
    # Uncomment to actually load (requires internet)
    # web_docs = web_loader.load()
    print("WebBaseLoader configured (uncomment to load)")
except Exception as e:
    print(f"Web loading note: {e}")

# PDF Loader (common in enterprise)
print("\n--- PDF Loader Example ---")
# from langchain_community.document_loaders import PyPDFLoader
# pdf_loader = PyPDFLoader("path/to/document.pdf")
# pdf_docs = pdf_loader.load()
print("PyPDFLoader available - requires: pip install pypdf")

# ============================================
# PART 2: Text Splitting
# ============================================

print("\n" + "=" * 60)
print("PART 2: Text Splitting")
print("=" * 60)

from langchain.text_splitter import RecursiveCharacterTextSplitter

# Create text splitter with overlap
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,      # Max characters per chunk
    chunk_overlap=50,    # Overlap to maintain context
    length_function=len,
    separators=["\n\n", "\n", " ", ""]  # Split priority
)

# Split documents
splits = text_splitter.split_documents(documents)
print(f"Split into {len(splits)} chunks")

for i, chunk in enumerate(splits[:3]):  # Show first 3
    print(f"\n--- Chunk {i+1} ---")
    print(f"Length: {len(chunk.page_content)} chars")
    print(f"Preview: {chunk.page_content[:100]}...")

# ============================================
# PART 3: Vector Store
# ============================================

print("\n" + "=" * 60)
print("PART 3: Vector Store")
print("=" * 60)

from langchain_community.vectorstores import Chroma

# Create vector store from documents
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    collection_name="ml_guide"
)

print(f"Created vector store with {len(splits)} vectors")

# Test similarity search
query = "What are the types of machine learning?"
results = vectorstore.similarity_search(query, k=2)

print(f"\nQuery: {query}")
print(f"\nTop {len(results)} results:")
for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content[:200])

# ============================================
# PART 4: Basic Retrieval Chain
# ============================================

print("\n" + "=" * 60)
print("PART 4: Basic Retrieval Chain")
print("=" * 60)

from langchain.chains import RetrievalQA

# Create retriever from vector store
retriever = vectorstore.as_retriever(
    search_type="similarity",  # or "mmr" for diversity
    search_kwargs={"k": 3}     # Return top 3 results
)

# Create QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",  # "stuff" = combine all docs into context
    retriever=retriever,
    return_source_documents=True
)

# Ask questions
questions = [
    "What is machine learning?",
    "What algorithms are commonly used?",
    "What are some best practices?"
]

for question in questions:
    print(f"\nQ: {question}")
    try:
        result = qa_chain.invoke({"query": question})
        print(f"A: {result['result'][:300]}...")
    except Exception as e:
        print(f"Error: {e}")

# ============================================
# PART 5: Conversational Retrieval (with Memory)
# ============================================

print("\n" + "=" * 60)
print("PART 5: Conversational Retrieval Chain")
print("=" * 60)

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# Create memory to track conversation
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer"
)

# Create conversational chain
conv_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    return_source_documents=True
)

# Multi-turn conversation
conversation = [
    "What is supervised learning?",
    "Can you give me an example algorithm for that?",
    "How does it compare to unsupervised learning?"
]

print("Starting conversation...")
for question in conversation:
    print(f"\nHuman: {question}")
    try:
        result = conv_chain.invoke({"question": question})
        print(f"AI: {result['answer'][:300]}...")
    except Exception as e:
        print(f"Error: {e}")

# ============================================
# PART 6: Custom Prompt Template
# ============================================

print("\n" + "=" * 60)
print("PART 6: Custom Prompt Template")
print("=" * 60)

from langchain.prompts import PromptTemplate

# Custom prompt for Q&A
custom_prompt = PromptTemplate(
    template="""You are a helpful AI assistant specializing in machine learning.
Use the following context to answer the question. Be concise and technical.

Context:
{context}

Question: {question}

Instructions:
- If the answer is in the context, provide it with technical accuracy
- If the answer is not in the context, say "I don't have information on that"
- Include specific examples or algorithms when relevant

Answer:""",
    input_variables=["context", "question"]
)

# Create chain with custom prompt
from langchain.chains import RetrievalQA

custom_qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": custom_prompt}
)

# Test custom prompt
test_questions = [
    "Explain neural networks",
    "What is quantum computing?"  # Not in our docs
]

for q in test_questions:
    print(f"\nQ: {q}")
    try:
        result = custom_qa.invoke({"query": q})
        print(f"A: {result['result'][:300]}...")
    except Exception as e:
        print(f"Error: {e}")

# ============================================
# INTERVIEW TIPS
# ============================================

print("\n" + "=" * 60)
print("INTERVIEW TIPS: Document Q&A Systems")
print("=" * 60)

tips = """
Key Points to Discuss:

1. DOCUMENT LOADERS
   - Know multiple loaders: PDF, Web, CSV, JSON
   - Discuss metadata preservation
   - Handle encoding issues

2. CHUNKING STRATEGY
   - Chunk size affects retrieval precision
   - Overlap prevents context loss at boundaries
   - RecursiveCharacterTextSplitter is most versatile

3. RETRIEVAL METHODS
   - Similarity search (cosine distance)
   - MMR (Maximal Marginal Relevance) for diversity
   - Hybrid search (keyword + semantic)

4. CHAIN TYPES
   - "stuff": Combine all docs (simple, may exceed token limit)
   - "map_reduce": Process each doc separately, combine results
   - "refine": Iteratively improve answer with each doc

5. MEMORY TYPES
   - ConversationBufferMemory: Store all messages
   - ConversationSummaryMemory: Summarize older messages
   - ConversationBufferWindowMemory: Keep last N exchanges

6. COMMON INTERVIEW QUESTIONS
   - "How do you handle documents that exceed the context window?"
     → Use map_reduce chain or summarization

   - "How do you improve retrieval quality?"
     → Better chunking, reranking, hybrid search

   - "How do you handle multi-modal documents?"
     → Separate processing for text, tables, images
"""
print(tips)

# Cleanup
import shutil
if os.path.exists("sample_docs"):
    shutil.rmtree("sample_docs")

print("\n✓ Module completed! Practice building Q&A systems with different documents.")
