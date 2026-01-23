"""
Lab 1: Build RAG with Your Own PDF
===================================

OBJECTIVE:
Build a complete RAG pipeline that can answer questions about a PDF document.

TIME: 30 minutes
DIFFICULTY: Beginner

WHAT YOU'LL LEARN:
- Loading PDF documents
- Chunking text properly
- Creating a vector store
- Building a retrieval chain

INSTRUCTIONS:
1. Download any PDF (a company report, research paper, or documentation)
2. Complete the TODOs below
3. Test with your own questions
4. Run the tests at the bottom

HINTS:
- Use PyPDFLoader for PDF loading
- RecursiveCharacterTextSplitter works well for most documents
- Start with chunk_size=1000, chunk_overlap=200
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# TODO 1: Import the required libraries
# ============================================================================
# Hint: You'll need:
# - PyPDFLoader from langchain_community.document_loaders
# - RecursiveCharacterTextSplitter from langchain_text_splitters
# - Chroma from langchain_chroma
# - ChatOpenAI or OllamaLLM for the LLM
# - OpenAIEmbeddings or OllamaEmbeddings
# - ChatPromptTemplate, StrOutputParser from langchain_core

# YOUR CODE HERE:
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Choose your LLM (uncomment one):
# Option A: OpenAI
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Option B: Ollama (free, local)
from langchain_ollama import OllamaLLM, OllamaEmbeddings


def build_rag_pipeline(pdf_path: str):
    """
    Build a complete RAG pipeline for a PDF document

    Args:
        pdf_path: Path to the PDF file

    Returns:
        A function that takes a question and returns an answer
    """

    # ========================================================================
    # TODO 2: Load the PDF document
    # ========================================================================
    # Hint: Use PyPDFLoader(pdf_path).load()

    # YOUR CODE HERE:
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print(f"📄 Loaded {len(documents)} pages from PDF")

    # ========================================================================
    # TODO 3: Split into chunks
    # ========================================================================
    # Hint: Create a RecursiveCharacterTextSplitter with:
    # - chunk_size=1000
    # - chunk_overlap=200
    # Then use splitter.split_documents(documents)

    # YOUR CODE HERE:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)

    print(f"📝 Created {len(chunks)} chunks")

    # ========================================================================
    # TODO 4: Create embeddings and vector store
    # ========================================================================
    # Hint: Choose embeddings based on your LLM choice:
    # - OpenAI: OpenAIEmbeddings()
    # - Ollama: OllamaEmbeddings(model="nomic-embed-text")
    #
    # Then create Chroma vector store:
    # vectorstore = Chroma.from_documents(chunks, embeddings)

    # YOUR CODE HERE:
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    # OR: embeddings = OpenAIEmbeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    print(f"🗄️ Created vector store with {len(chunks)} embeddings")

    # ========================================================================
    # TODO 5: Create the retriever
    # ========================================================================
    # Hint: vectorstore.as_retriever(search_kwargs={"k": 3})

    # YOUR CODE HERE:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # ========================================================================
    # TODO 6: Create the prompt template
    # ========================================================================
    # Hint: Include placeholders for {context} and {question}

    # YOUR CODE HERE:
    prompt = ChatPromptTemplate.from_template("""
    Answer the question based only on the following context. If you cannot
    find the answer in the context, say "I don't have information about that."

    Context:
    {context}

    Question: {question}

    Answer:
    """)

    # ========================================================================
    # TODO 7: Create the LLM
    # ========================================================================
    # Hint: Choose based on your setup:
    # - OpenAI: ChatOpenAI(model="gpt-3.5-turbo")
    # - Ollama: OllamaLLM(model="llama3.2")

    # YOUR CODE HERE:
    llm = OllamaLLM(model="llama3.2")
    # OR: llm = ChatOpenAI(model="gpt-3.5-turbo")

    # ========================================================================
    # TODO 8: Build the RAG chain
    # ========================================================================
    # Hint: The chain should:
    # 1. Pass the question through
    # 2. Retrieve relevant documents
    # 3. Format with the prompt
    # 4. Generate with LLM
    # 5. Parse output

    # YOUR CODE HERE:
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("✅ RAG pipeline ready!")

    return chain


def main():
    """Main function to run the lab"""

    # ========================================================================
    # TODO 9: Update with your PDF path
    # ========================================================================
    # Download any PDF and put the path here
    # Example: A research paper, company report, or documentation PDF

    pdf_path = "your_document.pdf"  # <-- CHANGE THIS

    # Check if file exists
    if not Path(pdf_path).exists():
        print(f"❌ File not found: {pdf_path}")
        print("\n📋 Instructions:")
        print("1. Download any PDF document")
        print("2. Update the pdf_path variable above")
        print("3. Run this script again")

        # Use sample content for testing
        print("\n🧪 Running with sample content instead...")
        run_with_sample_content()
        return

    # Build the pipeline
    print(f"\n🔨 Building RAG pipeline for: {pdf_path}")
    chain = build_rag_pipeline(pdf_path)

    # Interactive Q&A
    print("\n💬 Ask questions about your document (type 'quit' to exit):\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ["quit", "exit", "q"]:
            break
        if not question:
            continue

        answer = chain.invoke(question)
        print(f"\nAssistant: {answer}\n")


def run_with_sample_content():
    """Run with sample content for testing"""
    from langchain_core.documents import Document

    # Sample documents
    sample_docs = [
        Document(
            page_content="""
            RAG (Retrieval-Augmented Generation) is a technique that combines
            information retrieval with text generation. It works by first
            retrieving relevant documents from a knowledge base, then using
            those documents as context for the LLM to generate accurate responses.
            """,
            metadata={"source": "sample", "page": 1}
        ),
        Document(
            page_content="""
            The benefits of RAG include:
            1. Reduced hallucinations - answers are grounded in real documents
            2. Up-to-date information - can use fresh data without retraining
            3. Transparency - can cite sources for answers
            4. Cost efficiency - cheaper than fine-tuning for most use cases
            """,
            metadata={"source": "sample", "page": 2}
        ),
        Document(
            page_content="""
            Key components of a RAG system:
            - Document loader: Reads and parses documents
            - Text splitter: Chunks documents into smaller pieces
            - Embedding model: Converts text to vectors
            - Vector store: Stores and searches embeddings
            - LLM: Generates answers from context
            """,
            metadata={"source": "sample", "page": 3}
        ),
    ]

    # Setup
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = Chroma.from_documents(sample_docs, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    prompt = ChatPromptTemplate.from_template("""
    Context: {context}

    Question: {question}

    Answer based on the context:
    """)

    llm = OllamaLLM(model="llama3.2")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # Test questions
    test_questions = [
        "What is RAG?",
        "What are the benefits of RAG?",
        "What are the key components?",
    ]

    print("\n🧪 Testing with sample content:\n")
    for q in test_questions:
        print(f"Q: {q}")
        answer = chain.invoke(q)
        print(f"A: {answer}\n")


# ============================================================================
# Tests
# ============================================================================

def test_lab():
    """Test the lab implementation"""
    print("\n🧪 Running tests...\n")

    # Test 1: Imports work
    try:
        from langchain_community.document_loaders import PyPDFLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_chroma import Chroma
        print("✅ Test 1: Imports successful")
    except ImportError as e:
        print(f"❌ Test 1 Failed: {e}")
        return False

    # Test 2: Can create embeddings
    try:
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        test_embedding = embeddings.embed_query("test")
        assert len(test_embedding) > 0
        print("✅ Test 2: Embeddings working")
    except Exception as e:
        print(f"❌ Test 2 Failed: {e}")
        return False

    # Test 3: Can create vector store
    try:
        from langchain_core.documents import Document
        docs = [Document(page_content="Test content")]
        vs = Chroma.from_documents(docs, embeddings)
        results = vs.similarity_search("test", k=1)
        assert len(results) > 0
        print("✅ Test 3: Vector store working")
    except Exception as e:
        print(f"❌ Test 3 Failed: {e}")
        return False

    print("\n✅ All tests passed!")
    return True


if __name__ == "__main__":
    # Run tests first
    test_lab()

    # Then run main
    print("\n" + "="*60)
    main()
