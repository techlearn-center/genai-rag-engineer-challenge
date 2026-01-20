"""
Module 1.1: Basic RAG Pipeline
==============================

Build your first RAG (Retrieval-Augmented Generation) pipeline from scratch.

Learning Objectives:
- Understand the RAG workflow
- Load and chunk documents
- Create embeddings
- Store in vector database
- Query with context augmentation

Run: python 01_basic_rag.py
"""

import os
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# STEP 1: Choose Your LLM and Embedding Provider
# =============================================================================

def get_llm_and_embeddings():
    """
    Returns LLM and Embedding models.
    Tries OpenAI first, falls back to Ollama (local/free).
    """

    # Option 1: OpenAI (requires API key)
    if os.getenv("OPENAI_API_KEY"):
        print("Using OpenAI...")
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0  # More deterministic for RAG
        )
        embeddings = OpenAIEmbeddings()
        return llm, embeddings

    # Option 2: Ollama (local, free)
    try:
        print("Trying Ollama (local)...")
        from langchain_ollama import OllamaLLM, OllamaEmbeddings

        llm = OllamaLLM(model="llama2")
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        return llm, embeddings
    except Exception as e:
        print(f"Ollama not available: {e}")

    # Option 3: HuggingFace (free, but slower)
    print("Using HuggingFace (free)...")
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.llms import HuggingFaceHub

    # Note: HuggingFace Hub requires token for some models
    llm = HuggingFaceHub(
        repo_id="google/flan-t5-base",
        model_kwargs={"temperature": 0}
    )
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return llm, embeddings


# =============================================================================
# STEP 2: Sample Documents (replace with your own)
# =============================================================================

SAMPLE_DOCUMENTS = [
    """
    RAG (Retrieval-Augmented Generation) is a technique that combines
    information retrieval with text generation. Instead of relying solely
    on the knowledge encoded in model weights, RAG retrieves relevant
    documents from an external knowledge base and uses them as context
    for generating responses. This approach reduces hallucinations and
    allows the model to access up-to-date information.
    """,
    """
    Vector embeddings are numerical representations of text that capture
    semantic meaning. Similar texts have similar embeddings (close in
    vector space). Common embedding models include OpenAI's text-embedding-ada-002,
    Sentence Transformers, and Cohere embeddings. The choice of embedding
    model significantly impacts retrieval quality.
    """,
    """
    ChromaDB is an open-source vector database designed for AI applications.
    It stores embeddings and metadata, enabling fast similarity search.
    ChromaDB can run embedded (in-process) or as a server. It's popular
    for prototyping RAG systems due to its simplicity and Python-first design.
    """,
    """
    Chunking is the process of splitting documents into smaller pieces
    for embedding and retrieval. Common strategies include: fixed-size
    chunks (e.g., 500 characters), sentence-based splitting, and
    recursive character splitting. The optimal chunk size depends on
    your use case - smaller chunks for precise retrieval, larger for
    more context.
    """,
    """
    LangChain is a framework for building LLM applications. It provides
    abstractions for chains (sequences of operations), agents (LLMs that
    decide actions), retrievers (document fetching), and memory
    (conversation history). LangChain integrates with many LLM providers
    and vector stores.
    """
]


# =============================================================================
# STEP 3: Build the RAG Pipeline
# =============================================================================

def build_basic_rag():
    """
    Build a complete RAG pipeline step by step.
    """
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import Chroma
    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate

    print("\n" + "="*60)
    print("BUILDING BASIC RAG PIPELINE")
    print("="*60)

    # Get LLM and embeddings
    llm, embeddings = get_llm_and_embeddings()

    # ----- STEP 3.1: Chunk the documents -----
    print("\n[Step 1] Chunking documents...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,        # Characters per chunk
        chunk_overlap=50,      # Overlap between chunks
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    # Split all documents
    chunks = []
    for doc in SAMPLE_DOCUMENTS:
        doc_chunks = text_splitter.split_text(doc.strip())
        chunks.extend(doc_chunks)

    print(f"   Created {len(chunks)} chunks from {len(SAMPLE_DOCUMENTS)} documents")
    print(f"   Sample chunk: '{chunks[0][:100]}...'")

    # ----- STEP 3.2: Create vector store -----
    print("\n[Step 2] Creating vector store with embeddings...")

    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        collection_name="rag_basics"
    )

    print(f"   Stored {len(chunks)} vectors in ChromaDB")

    # ----- STEP 3.3: Create retriever -----
    print("\n[Step 3] Creating retriever...")

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}  # Return top 3 most similar chunks
    )

    print("   Retriever configured (top-3 similarity search)")

    # ----- STEP 3.4: Create RAG prompt -----
    print("\n[Step 4] Creating RAG prompt template...")

    prompt_template = """Use the following context to answer the question.
If you cannot find the answer in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    print("   Prompt template created")

    # ----- STEP 3.5: Create RAG chain -----
    print("\n[Step 5] Building RAG chain...")

    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # Stuff all retrieved docs into context
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    print("   RAG chain ready!")

    return rag_chain, vectorstore


# =============================================================================
# STEP 4: Test the RAG Pipeline
# =============================================================================

def test_rag_pipeline(rag_chain):
    """
    Test the RAG pipeline with sample questions.
    """
    print("\n" + "="*60)
    print("TESTING RAG PIPELINE")
    print("="*60)

    test_questions = [
        "What is RAG and why is it useful?",
        "How does chunking work?",
        "What is ChromaDB?",
        "What is the capital of France?"  # Should say "don't know"
    ]

    for i, question in enumerate(test_questions, 1):
        print(f"\n{'─'*60}")
        print(f"Question {i}: {question}")
        print('─'*60)

        result = rag_chain.invoke({"query": question})

        print(f"\nAnswer: {result['result']}")

        print(f"\nRetrieved {len(result['source_documents'])} source chunks:")
        for j, doc in enumerate(result['source_documents'], 1):
            preview = doc.page_content[:100].replace('\n', ' ')
            print(f"   {j}. '{preview}...'")


# =============================================================================
# STEP 5: Understand What Happened
# =============================================================================

def explain_rag_flow():
    """
    Print explanation of RAG flow for learning.
    """
    explanation = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    RAG PIPELINE FLOW                             ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  1. INDEXING (done once)                                         ║
    ║     ├─ Load documents                                            ║
    ║     ├─ Split into chunks (300 chars with 50 overlap)            ║
    ║     ├─ Create embeddings for each chunk                          ║
    ║     └─ Store in vector database (ChromaDB)                       ║
    ║                                                                  ║
    ║  2. RETRIEVAL (per query)                                        ║
    ║     ├─ User asks: "What is RAG?"                                 ║
    ║     ├─ Embed the question                                        ║
    ║     ├─ Search vector DB for similar chunks                       ║
    ║     └─ Return top-K most relevant chunks                         ║
    ║                                                                  ║
    ║  3. GENERATION (per query)                                       ║
    ║     ├─ Build prompt with retrieved context                       ║
    ║     ├─ Send to LLM                                               ║
    ║     └─ LLM generates answer grounded in context                  ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝

    KEY INSIGHT: The LLM never "memorized" our documents. It reads them
    fresh each time, just like a person looking up information in a book.
    This is why RAG can work with constantly changing data!
    """
    print(explanation)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("MODULE 1.1: BASIC RAG PIPELINE")
    print("="*60)

    # Build the pipeline
    rag_chain, vectorstore = build_basic_rag()

    # Test it
    test_rag_pipeline(rag_chain)

    # Explain what happened
    explain_rag_flow()

    # Interactive mode
    print("\n" + "="*60)
    print("INTERACTIVE MODE")
    print("="*60)
    print("Ask your own questions! Type 'quit' to exit.\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            break
        if not question:
            continue

        result = rag_chain.invoke({"query": question})
        print(f"\nAnswer: {result['result']}\n")

    print("\nGreat job completing Module 1.1! 🎉")
    print("Next: Run 02_chunking_strategies.py to learn about different chunking methods.")
