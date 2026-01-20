"""
Challenge 1 Solution: Build a Simple RAG Pipeline
=================================================

Task: Build a RAG pipeline that can answer questions about a given document.

Requirements:
1. Load and chunk the document
2. Create embeddings and store in vector DB
3. Retrieve relevant chunks for a query
4. Generate an answer using an LLM

Time: 30 minutes
"""

import os
from typing import List

# ============================================
# CONFIGURATION
# ============================================

USE_OLLAMA = True  # Set to False to use OpenAI

# ============================================
# STEP 1: Setup LLM and Embeddings
# ============================================

def setup_models():
    """Initialize LLM and embedding models."""
    if USE_OLLAMA:
        from langchain_community.llms import Ollama
        from langchain_community.embeddings import OllamaEmbeddings

        llm = Ollama(model="llama3.2")
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
    else:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        embeddings = OpenAIEmbeddings()

    return llm, embeddings

# ============================================
# STEP 2: Load and Chunk Document
# ============================================

def load_and_chunk_document(file_path: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List:
    """
    Load a document and split into chunks.

    Args:
        file_path: Path to the document
        chunk_size: Maximum characters per chunk
        chunk_overlap: Overlap between chunks

    Returns:
        List of document chunks
    """
    from langchain_community.document_loaders import TextLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    # Load document
    loader = TextLoader(file_path, encoding='utf-8')
    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Loaded document and created {len(chunks)} chunks")

    return chunks

# ============================================
# STEP 3: Create Vector Store
# ============================================

def create_vector_store(chunks: List, embeddings):
    """
    Create a vector store from document chunks.

    Args:
        chunks: List of document chunks
        embeddings: Embedding model

    Returns:
        Vector store instance
    """
    from langchain_community.vectorstores import Chroma

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="rag_challenge"
    )

    print(f"Created vector store with {len(chunks)} vectors")
    return vectorstore

# ============================================
# STEP 4: Create Retrieval Chain
# ============================================

def create_rag_chain(llm, vectorstore, k: int = 3):
    """
    Create a RAG chain for question answering.

    Args:
        llm: Language model
        vectorstore: Vector store for retrieval
        k: Number of documents to retrieve

    Returns:
        RAG chain
    """
    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate

    # Custom prompt template
    prompt_template = """Use the following context to answer the question.
If you don't know the answer based on the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # Create retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

    # Create chain
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    return chain

# ============================================
# STEP 5: Query Function
# ============================================

def query_rag(chain, question: str) -> dict:
    """
    Query the RAG system.

    Args:
        chain: RAG chain
        question: User question

    Returns:
        Dictionary with answer and sources
    """
    result = chain.invoke({"query": question})

    return {
        "question": question,
        "answer": result["result"],
        "sources": [doc.page_content[:100] + "..." for doc in result["source_documents"]]
    }

# ============================================
# COMPLETE PIPELINE
# ============================================

def build_rag_pipeline(document_path: str):
    """
    Build complete RAG pipeline.

    Args:
        document_path: Path to document file

    Returns:
        RAG chain ready for queries
    """
    print("Building RAG Pipeline...")
    print("-" * 40)

    # Step 1: Setup models
    print("1. Setting up models...")
    llm, embeddings = setup_models()

    # Step 2: Load and chunk document
    print("2. Loading and chunking document...")
    chunks = load_and_chunk_document(document_path)

    # Step 3: Create vector store
    print("3. Creating vector store...")
    vectorstore = create_vector_store(chunks, embeddings)

    # Step 4: Create RAG chain
    print("4. Creating RAG chain...")
    chain = create_rag_chain(llm, vectorstore)

    print("-" * 40)
    print("RAG Pipeline ready!")

    return chain

# ============================================
# MAIN - Demo with sample document
# ============================================

if __name__ == "__main__":
    # Create a sample document for testing
    sample_content = """
    Machine Learning Fundamentals
    =============================

    Machine learning is a subset of artificial intelligence that enables
    systems to learn and improve from experience without being explicitly
    programmed. It focuses on developing algorithms that can access data
    and use it to learn for themselves.

    Types of Machine Learning
    -------------------------

    1. Supervised Learning
    Supervised learning uses labeled data to train models. The algorithm
    learns from training data that includes both inputs and expected outputs.
    Common algorithms include linear regression, decision trees, and
    neural networks.

    2. Unsupervised Learning
    Unsupervised learning finds patterns in unlabeled data. The algorithm
    must discover structure in the data without guidance. Common techniques
    include clustering (K-means) and dimensionality reduction (PCA).

    3. Reinforcement Learning
    Reinforcement learning trains agents through trial and error. The agent
    learns by receiving rewards or penalties for its actions. It's used in
    robotics, game playing, and autonomous vehicles.

    Best Practices
    --------------

    - Always split data into training and test sets (typically 80/20)
    - Use cross-validation to get reliable performance estimates
    - Feature engineering often matters more than algorithm choice
    - Start with simple models before trying complex ones
    - Monitor for overfitting using validation metrics
    """

    # Save sample document
    os.makedirs("../data/sample-docs", exist_ok=True)
    doc_path = "../data/sample-docs/ml_guide.txt"
    with open(doc_path, "w") as f:
        f.write(sample_content)

    print("=" * 60)
    print("RAG Pipeline Challenge Solution")
    print("=" * 60)

    # Build pipeline
    try:
        chain = build_rag_pipeline(doc_path)

        # Test queries
        test_questions = [
            "What is machine learning?",
            "What are the types of machine learning?",
            "What is reinforcement learning used for?",
            "What are some best practices for ML?"
        ]

        print("\n" + "=" * 60)
        print("Testing RAG Pipeline")
        print("=" * 60)

        for question in test_questions:
            print(f"\nQ: {question}")
            result = query_rag(chain, question)
            print(f"A: {result['answer'][:300]}...")
            print(f"Sources: {len(result['sources'])} chunks retrieved")

    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure you have Ollama running with llama3.2 and nomic-embed-text models,")
        print("or set USE_OLLAMA = False and provide an OpenAI API key.")

    print("\n" + "=" * 60)
    print("Challenge Complete!")
    print("=" * 60)
